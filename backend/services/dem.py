"""Georeferencing + terrain: reads GeoTIFF metadata, fetches a coarse DTM (Copernicus GLO-30) for the footprint,
resamples it to the image grid and produces DSM = DTM + AGL. Everything degrades gracefully without rasterio/network.

Copernicus DEM GLO-30 is open (CC-BY-like, ESA/Airbus) and served as 1x1 degree COGs from a public S3 bucket, so no
API key is needed. Vertical RMSE ~2-4 m, much better than SRTM (~6-9 m) - and the DTM error dominates absolute-DSM
error, so this choice matters more than most model tweaks.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np

GLO30 = "https://copernicus-dem-30m.s3.amazonaws.com/{name}/{name}.tif"


def have_rasterio() -> bool:
    try:
        import rasterio  # noqa: F401

        return True
    except ImportError:
        return False


def read_georef(path: Path) -> Dict[str, Any]:
    """Returns {"georeferenced": bool, "crs": str|None, "transform": Affine|None, "bounds_wgs84": (w,s,e,n)|None,
    "gsd_m": float|None, "width", "height"}. Non-raster inputs -> georeferenced False."""
    out: Dict[str, Any] = {"georeferenced": False, "crs": None, "transform": None, "bounds_wgs84": None, "gsd_m": None}
    if path.suffix.lower() not in (".tif", ".tiff") or not have_rasterio():
        return out
    import rasterio
    from rasterio.warp import transform_bounds

    try:
        with rasterio.open(path) as ds:
            out.update(width=ds.width, height=ds.height)
            if ds.crs is None or ds.transform.is_identity:
                return out
            out["crs"] = ds.crs.to_string()
            out["transform"] = ds.transform
            out["bounds_wgs84"] = transform_bounds(ds.crs, "EPSG:4326", *ds.bounds, densify_pts=21)
            if ds.crs.is_projected:
                out["gsd_m"] = float(abs(ds.transform.a))
            else:  # degrees -> metres at the tile's latitude
                lat = 0.5 * (out["bounds_wgs84"][1] + out["bounds_wgs84"][3])
                out["gsd_m"] = float(abs(ds.transform.a) * 111_320 * math.cos(math.radians(lat)))
            out["georeferenced"] = True
    except Exception as e:  # noqa: BLE001
        out["error"] = f"{type(e).__name__}: {e}"
    return out


def read_rgb(path: Path) -> np.ndarray:
    """Any supported input -> (H,W,3) uint8. GeoTIFFs may be 16-bit / multi-band; we take the first 3 bands and
    percentile-stretch each to 8 bit (standard for Cartosat/WorldView-class products)."""
    suffix = path.suffix.lower()
    if suffix == ".h5":
        import h5py

        with h5py.File(path, "r") as f:
            key = "image" if "image" in f else next(iter(f.keys()))
            arr = f[key][()]
        if arr.ndim == 3 and arr.shape[0] in (3, 4):
            arr = np.transpose(arr, (1, 2, 0))
        return _to_uint8(arr[..., :3])
    if suffix in (".tif", ".tiff") and have_rasterio():
        import rasterio

        with rasterio.open(path) as ds:
            arr = ds.read(list(range(1, min(3, ds.count) + 1)))
        arr = np.transpose(arr, (1, 2, 0))
        if arr.shape[2] == 1:
            arr = np.repeat(arr, 3, axis=2)
        return _to_uint8(arr)
    from PIL import Image

    return np.array(Image.open(path).convert("RGB"))


def _to_uint8(arr: np.ndarray) -> np.ndarray:
    if arr.dtype == np.uint8:
        return np.ascontiguousarray(arr)
    out = np.empty(arr.shape, dtype=np.uint8)
    for c in range(arr.shape[2]):
        band = arr[..., c].astype(np.float32)
        valid = np.isfinite(band) & (band > 0)
        lo, hi = (np.percentile(band[valid], (1, 99)) if valid.any() else (0.0, 1.0))
        out[..., c] = np.clip((band - lo) / max(hi - lo, 1e-6) * 255.0, 0, 255).astype(np.uint8)
    return out


def _glo30_tile_name(lat: float, lon: float) -> str:
    la, lo = math.floor(lat), math.floor(lon)
    return f"Copernicus_DSM_COG_10_{'N' if la >= 0 else 'S'}{abs(la):02d}_00_{'E' if lo >= 0 else 'W'}{abs(lo):03d}_00_DEM"


def fetch_dtm(georef: Dict[str, Any], shape: Tuple[int, int]) -> Tuple[Optional[np.ndarray], Dict[str, Any]]:
    """Coarse terrain resampled (bilinear) onto the image grid. Returns (dtm float32 (H,W) | None, meta)."""
    meta: Dict[str, Any] = {"source": "Copernicus GLO-30", "tiles": []}
    if not georef.get("georeferenced") or not have_rasterio():
        meta["error"] = "not georeferenced" if not georef.get("georeferenced") else "rasterio unavailable"
        return None, meta
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.merge import merge
    from rasterio.warp import reproject

    w, s, e, n = georef["bounds_wgs84"]
    pad = 0.002  # ~200 m margin so bilinear edges are covered
    names = sorted({_glo30_tile_name(lat, lon) for lat in (s - pad, n + pad) for lon in (w - pad, e + pad)})
    srcs = []
    try:
        for name in names:
            url = GLO30.format(name=name)
            try:
                srcs.append(rasterio.open(f"/vsicurl/{url}"))
                meta["tiles"].append(name)
            except Exception as ex:  # noqa: BLE001  (ocean tiles do not exist)
                meta.setdefault("missing_tiles", []).append(f"{name}: {type(ex).__name__}")
        if not srcs:
            meta["error"] = "no GLO-30 tiles reachable"
            return None, meta
        if len(srcs) == 1:
            src = srcs[0]
            win = src.window(w - pad, s - pad, e + pad, n + pad)
            dem = src.read(1, window=win, boundless=True, fill_value=src.nodata if src.nodata is not None else 0)
            dem_tf = src.window_transform(win)
            dem_crs, nodata = src.crs, src.nodata
        else:
            dem, dem_tf = merge(srcs, bounds=(w - pad, s - pad, e + pad, n + pad))
            dem = dem[0]
            dem_crs, nodata = srcs[0].crs, srcs[0].nodata
        dem = dem.astype(np.float32)
        if nodata is not None:
            dem[dem == nodata] = np.nan
        dtm = np.full(shape, np.nan, dtype=np.float32)
        reproject(dem, dtm, src_transform=dem_tf, src_crs=dem_crs, src_nodata=np.nan,
                  dst_transform=georef["transform"], dst_crs=georef["crs"], dst_nodata=np.nan,
                  resampling=Resampling.bilinear)
        if np.isnan(dtm).all():
            meta["error"] = "DTM has no valid pixels over the footprint"
            return None, meta
        # fill any residual holes with the footprint median so DSM = DTM + AGL is defined everywhere
        med = float(np.nanmedian(dtm))
        meta.update(fill_frac=round(float(np.isnan(dtm).mean()), 4), dtm_min_m=round(float(np.nanmin(dtm)), 1),
                    dtm_max_m=round(float(np.nanmax(dtm)), 1), dtm_median_m=round(med, 1), vertical_datum="EGM2008")
        return np.where(np.isnan(dtm), med, dtm).astype(np.float32), meta
    except Exception as ex:  # noqa: BLE001
        meta["error"] = f"{type(ex).__name__}: {ex}"
        return None, meta
    finally:
        for s_ in srcs:
            s_.close()


def write_geotiff(path: Path, arr: np.ndarray, georef: Dict[str, Any], nodata: float = -9999.0,
                  description: str = "") -> Optional[str]:
    """float32 raster with the input's CRS/transform (or no georeferencing for rDSM). Returns the path written."""
    if not have_rasterio():
        np.save(path.with_suffix(".npy"), arr.astype(np.float32))
        return str(path.with_suffix(".npy"))
    import rasterio

    data = np.where(np.isfinite(arr), arr, nodata).astype(np.float32)
    kw = dict(driver="GTiff", height=arr.shape[0], width=arr.shape[1], count=1, dtype="float32", nodata=nodata,
              compress="deflate", predictor=3, tiled=True, blockxsize=256, blockysize=256)
    if georef.get("georeferenced"):
        kw.update(crs=georef["crs"], transform=georef["transform"])
    with rasterio.open(path, "w", **kw) as dst:
        dst.write(data, 1)
        if description:
            dst.set_band_description(1, description)
        dst.update_tags(SOURCE="DepthWizard single-view height estimation", UNITS="metres")
    return str(path)


def slope_degrees(dsm: np.ndarray, gsd_m: float) -> np.ndarray:
    gy, gx = np.gradient(dsm.astype(np.float32), gsd_m)
    return np.degrees(np.arctan(np.hypot(gx, gy))).astype(np.float32)
