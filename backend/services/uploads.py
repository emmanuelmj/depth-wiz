"""Validated aligned RGB/height ingestion; no model is needed for supplied heights."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from fastapi import HTTPException
from PIL import Image

from backend.services import dem
from backend.services.exporter import export_displacement_png
from backend.services.scene_source import check_dimensions, finite_number, read_height

MAX_UPLOAD_BYTES = 20 * 1024 * 1024


def validate_optical(path: Path):
    try:
        if path.suffix.lower() == ".h5":
            import h5py

            with h5py.File(path, "r") as handle:
                key = "image" if "image" in handle else next(iter(handle))
                dataset = handle[key]
                shape = dataset.shape
                if dataset.dtype.kind not in "uif" or dataset.dtype.itemsize > 4:
                    raise HTTPException(422, "HDF5 RGB data must use fixed-size uint8/uint16/float32 samples")
                if len(shape) != 3:
                    raise HTTPException(422, "HDF5 optical data must be a three-dimensional RGB array")
                if shape[0] in (3, 4):
                    check_dimensions(shape[2], shape[1])
                elif shape[2] in (3, 4):
                    check_dimensions(shape[1], shape[0])
                else:
                    raise HTTPException(422, "HDF5 optical data must contain RGB channels")
        elif path.suffix.lower() in (".tif", ".tiff") and dem.have_rasterio():
            import rasterio

            with rasterio.open(path) as dataset:
                check_dimensions(dataset.width, dataset.height)
                if dataset.count not in (1, 3, 4):
                    raise HTTPException(422, "Optical TIFF requires one, three or four bands")
        else:
            with Image.open(path) as image:
                check_dimensions(*image.size)
                image.verify()
    except HTTPException:
        raise
    except (OSError, ValueError, KeyError, StopIteration) as exc:
        raise HTTPException(422, "Invalid optical image") from exc


def ingest_aligned_height(optical_path: Path, height_path: Path, directory: Path, *,
                          encoding: str | None, units: str | None, scale: float | None,
                          offset: float | None, gsd_m: float | None, product: str,
                          calibrated: bool) -> dict:
    if units not in ("m", "relative"):
        raise HTTPException(422, "height_units must explicitly be m or relative")
    if encoding not in ("png16-normalized", "float32"):
        raise HTTPException(422, "height_encoding must explicitly be png16-normalized or float32")
    if product not in ("DSM", "rDSM", "AGL"):
        raise HTTPException(422, "height_product must be DSM, rDSM or AGL")
    if calibrated and (units != "m" or product == "rDSM"):
        raise HTTPException(422, "Relative heights cannot be declared calibrated")
    if product == "DSM" and units != "m":
        raise HTTPException(422, "Use rDSM for relative heights")
    if gsd_m is not None and (not finite_number(gsd_m, positive=True) or gsd_m > 100_000):
        raise HTTPException(422, "gsd_m must be finite and positive (at most 100000)")
    if encoding == "png16-normalized":
        if height_path.suffix.lower() != ".png" or scale is None or offset is None:
            raise HTTPException(422, "PNG16 heights require height_scale and height_offset")
        input_encoding = {"encoding": encoding, "scale": scale, "offset": offset, "units": units}
    else:
        if height_path.suffix.lower() not in (".tif", ".tiff") or scale is not None or offset is not None:
            raise HTTPException(422, "float32 heights require TIFF and must not specify scale/offset")
        input_encoding = {"encoding": encoding, "units": units}
    surface, native_georef = read_height(height_path, input_encoding)
    declared_units = str(native_georef.get("band_units") or native_georef.get("tags", {}).get("UNITS") or "").lower()
    if declared_units and declared_units not in ({"m", "metres", "meters", "metre", "meter"} if units == "m" else {"relative", "unitless", "1"}):
        raise HTTPException(422, "Declared height units conflict with TIFF units")
    rgb = dem.read_rgb(optical_path)
    if rgb.shape[:2] != surface.shape:
        raise HTTPException(422, "Optical and height dimensions must match; no automatic resampling is performed")
    if product == "AGL" and np.any(surface < 0):
        raise HTTPException(422, "AGL heights cannot be negative")
    optical_georef, height_georef = dem.read_georef(optical_path), dem.read_georef(height_path)
    if optical_georef.get("georeferenced") and height_georef.get("georeferenced"):
        if optical_georef["crs"] != height_georef["crs"] or not np.allclose(
                tuple(optical_georef["transform"]), tuple(height_georef["transform"]), rtol=0, atol=1e-9):
            raise HTTPException(422, "Optical and height georeferencing are not aligned")
    georef = height_georef if height_georef.get("georeferenced") else optical_georef
    measured_gsd = native_georef.get("gsd_m") or georef.get("gsd_m")
    if measured_gsd and gsd_m and not math.isclose(measured_gsd, gsd_m, rel_tol=0.02):
        raise HTTPException(422, "Supplied GSD disagrees with raster georeferencing")
    gsd_m = measured_gsd or gsd_m
    Image.fromarray(rgb).save(directory / "optical.png")
    native_file = dem.write_geotiff(directory / "surface.tif", surface, georef, units=units, nodata=None,
                                    description=f"User-supplied aligned {product}; units={units}; calibration unverified")
    low, high = float(surface.min()), float(surface.max())
    span = high - low
    export_displacement_png((surface - low) / span if span else np.zeros_like(surface),
                            str(directory / "disp_16bit.png"))
    stats = {"product": product, "calibrated": calibrated}
    if units == "m":
        stats.update(min_m=low, max_m=high, mean_m=float(surface.mean()))
    result = {
        "engine_used": "user-supplied aligned height raster (no inference)",
        "width": rgb.shape[1], "height": rgb.shape[0],
        "georeferenced": bool(georef.get("georeferenced")), "crs": georef.get("crs"),
        "bounds_wgs84": georef.get("bounds_wgs84"), "gsd_m": gsd_m,
        "gsd_source": ("georeferencing" if measured_gsd else "uploader-declared") if gsd_m else None,
        "units": units, "product": product, "calibrated": calibrated,
        "label": f"User-supplied {product} ({'metres' if units == 'm' else 'relative units'}; uploader-declared, not independently verified)",
        "warnings": ["Height units, vertical reference and calibration are uploader-declared, not independently validated."],
        "input_height_encoding": input_encoding,
        "height_encoding": {"encoding": "png16-normalized", "scale": span, "offset": low, "units": units},
        "native_stats": {"min": low, "max": high, "mean": float(surface.mean()), "units": units},
        "elevation_stats": stats, "surface_is_agl": product == "AGL",
        "optical_file": "optical.png", "disp_file": "disp_16bit.png",
        "dsm_file": Path(native_file).name if native_file else None,
        "agl_native_file": Path(native_file).name if native_file and product == "AGL" else None,
    }
    (directory / "stats.json").write_text(json.dumps(result, indent=1, allow_nan=False, default=str))
    return result
