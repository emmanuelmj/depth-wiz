"""Bounded, local-only access to the catalogue's native scene rasters."""
from __future__ import annotations

import hashlib
import json
import math
import re
import sys
import threading
from collections import OrderedDict
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import HTTPException
from PIL import Image

from backend.db import queries

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = PROJECT_ROOT / "data"
STATIC_ROOT = PROJECT_ROOT / "backend" / "static"
MAX_PIXELS = 4_194_304
MAX_SIDE = 4096
MAX_ASSET_BYTES = 128 * 1024 * 1024
MAX_METADATA_BYTES = 256 * 1024
MAX_CACHE_BYTES = 96 * 1024 * 1024
MAX_CACHE_SCENES = 2
SCENE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,79}$")
_lock = threading.RLock()
_cache: OrderedDict[str, "SceneSource"] = OrderedDict()


def validate_scene_id(scene_id: str) -> None:
    if not SCENE_ID.fullmatch(scene_id):
        raise HTTPException(400, "Invalid scene identifier")


def scene_row(scene_id: str) -> dict:
    validate_scene_id(scene_id)
    row = queries.get_scene_by_id(scene_id)
    if not row or row["id"] != scene_id:
        raise HTTPException(404, "Scene not found")
    return row


def resolve_asset(value: str | None, *, required: bool = False) -> Path | None:
    if not value:
        if required:
            raise HTTPException(404, "Scene asset is missing")
        return None
    if not isinstance(value, str) or "\\" in value or any(c in value for c in ("?", "#", "\0")):
        raise HTTPException(422, "Invalid scene asset path")
    clean = value.lstrip("/")
    if ".." in Path(clean).parts:
        raise HTTPException(422, "Invalid scene asset path")
    candidates = []
    if clean.startswith("data/"):
        candidates = [(DATA_ROOT, clean[5:])]
    elif clean.startswith("static/"):
        candidates = [(STATIC_ROOT, clean[7:])]
    elif clean.startswith("backend/static/"):
        candidates = [(STATIC_ROOT, clean[15:])]
    elif clean.startswith("demo_data/"):
        candidates = [(STATIC_ROOT, clean), (PROJECT_ROOT / "frontend" / "public", clean)]
    else:
        raise HTTPException(422, "Scene assets must be local data or static URLs")
    for root, suffix in candidates:
        path = (root / suffix).resolve()
        if not path.is_relative_to(root.resolve()):
            raise HTTPException(422, "Scene asset escapes its data directory")
        if path.is_file():
            if path.stat().st_size > MAX_ASSET_BYTES:
                raise HTTPException(413, "Scene asset exceeds the supported file size")
            return path
    if required:
        raise HTTPException(404, "Scene asset is missing")
    return None


def check_dimensions(width: int, height: int) -> None:
    if min(width, height) < 2:
        raise HTTPException(422, "Rasters must have at least two rows and columns")
    if max(width, height) > MAX_SIDE or width * height > MAX_PIXELS:
        raise HTTPException(413, f"Raster limit: {MAX_SIDE} pixels per side, {MAX_PIXELS} pixels total")


def finite_number(value: Any, *, positive: bool = False) -> bool:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return False
    try:
        return math.isfinite(value) and (not positive or value > 0)
    except OverflowError:
        return False


def validate_metadata(metadata: dict):
    def check_values(value, depth=0):
        if depth > 12:
            raise HTTPException(422, "Scene metadata is too deeply nested")
        if isinstance(value, (float, int)) and not finite_number(value) and not isinstance(value, bool):
            raise HTTPException(422, "Scene metadata must contain finite numbers")
        if isinstance(value, (dict, list)):
            for child in value.values() if isinstance(value, dict) else value:
                check_values(child, depth + 1)
    check_values(metadata)
    for key in ("elevation_stats", "height_encoding", "native_stats", "model"):
        if metadata.get(key) is not None and not isinstance(metadata[key], dict):
            raise HTTPException(422, f"Invalid scene metadata: {key} must be an object")
    for key in ("units", "product", "label", "engine_used", "gsd_source"):
        if metadata.get(key) is not None and (not isinstance(metadata[key], str) or len(metadata[key]) > 1024):
            raise HTTPException(422, f"Invalid scene metadata: {key}")
    if "warnings" in metadata and (not isinstance(metadata["warnings"], list)
                                    or not all(isinstance(w, str) for w in metadata["warnings"])):
        raise HTTPException(422, "Invalid scene metadata warnings")
    units = metadata.get("units")
    encoded_units = (metadata.get("height_encoding") or {}).get("units")
    if units is not None and units not in ("m", "relative") or encoded_units is not None and encoded_units not in ("m", "relative"):
        raise HTTPException(422, "Unsupported native height units")
    if units and encoded_units and units != encoded_units:
        raise HTTPException(422, "Conflicting height unit metadata")
    for key in ("calibrated", "surface_is_agl"):
        if key in metadata and not isinstance(metadata[key], bool):
            raise HTTPException(422, f"Invalid scene metadata: {key} must be boolean")
    if metadata.get("gsd_m") is not None and not finite_number(metadata["gsd_m"], positive=True):
        raise HTTPException(422, "Invalid ground sampling distance")
    stats = metadata.get("elevation_stats") or {}
    if stats.get("dtm") is not None and not isinstance(stats["dtm"], dict):
        raise HTTPException(422, "Invalid terrain provenance")


def _invalid_json_constant(value):
    raise ValueError(f"Non-finite JSON constant: {value}")


def read_stats(row: dict) -> tuple[dict, Path | None]:
    for value in (row.get("height_texture"), row.get("dsm_path"), row.get("optical_path")):
        asset = resolve_asset(value)
        if not asset:
            continue
        path = asset.parent / "stats.json"
        if not path.is_file():
            continue
        if not path.resolve().is_relative_to(asset.parent.resolve()):
            raise HTTPException(422, "Invalid metadata path")
        if path.stat().st_size > MAX_METADATA_BYTES:
            raise HTTPException(413, "Scene metadata is too large")
        try:
            metadata = json.loads(path.read_text(), parse_constant=_invalid_json_constant)
            if not isinstance(metadata, dict):
                raise ValueError("expected an object")
            validate_metadata(metadata)
            return metadata, path
        except (ValueError, OSError, RecursionError) as exc:
            raise HTTPException(422, "Invalid scene metadata") from exc
    return {}, None


def adjacent_file(parent: Path, name: Any) -> Path | None:
    if not name:
        return None
    if not isinstance(name, str) or Path(name).name != name or "\\" in name:
        raise HTTPException(422, "Invalid adjacent asset filename")
    path = (parent / name).resolve()
    if not path.is_relative_to(parent.resolve()):
        raise HTTPException(422, "Adjacent asset escapes its scene directory")
    if path.is_file():
        if path.stat().st_size > MAX_ASSET_BYTES:
            raise HTTPException(413, "Scene asset exceeds the supported file size")
        return path
    return None


def read_height(path: Path, encoding: dict | None = None) -> tuple[np.ndarray, dict]:
    """PNG decoding is explicit; float32 TIFF values are never normalized."""
    info: dict = {}
    try:
        if path.suffix.lower() in (".tif", ".tiff"):
            import rasterio

            with rasterio.open(path) as ds:
                check_dimensions(ds.width, ds.height)
                if ds.count != 1 or ds.dtypes[0] != "float32":
                    raise HTTPException(422, "Height TIFF must contain one float32 band")
                if ds.scales[0] != 1 or ds.offsets[0] != 0:
                    raise HTTPException(422, "Height TIFF must contain native float32 values, not scaled band encodings")
                values = ds.read(1, masked=True)
                if np.ma.getmaskarray(values).any():
                    raise HTTPException(422, "Height raster contains nodata; supply a complete aligned surface")
                arr = np.asarray(values, dtype=np.float32)
                if ds.crs and not ds.transform.is_identity:
                    info = {"crs": ds.crs.to_string(), "transform": tuple(ds.transform)[:6]}
                    if ds.crs.is_projected:
                        unit_factor = ds.crs.linear_units_factor[1]
                        sx = math.hypot(ds.transform.a, ds.transform.d) * unit_factor
                        sy = math.hypot(ds.transform.b, ds.transform.e) * unit_factor
                        if sx > 0 and math.isclose(sx, sy, rel_tol=0.02):
                            info["gsd_m"] = sx
                        else:
                            info["warning"] = "Non-square ground pixels: no single verified GSD."
                info["tags"] = ds.tags()
                info["band_units"] = ds.units[0]
        elif path.suffix.lower() == ".png":
            if not isinstance(encoding, dict) or encoding.get("encoding") != "png16-normalized":
                raise HTTPException(422, "PNG heights require explicit png16-normalized scale/offset metadata")
            scale, offset = encoding.get("scale"), encoding.get("offset")
            if not finite_number(scale) or scale < 0 or not finite_number(offset):
                raise HTTPException(422, "Invalid PNG height scale/offset")
            with Image.open(path) as image:
                check_dimensions(*image.size)
                if image.format != "PNG" or image.mode not in ("I;16", "I;16L", "I;16B", "I"):
                    raise HTTPException(422, "Height PNG must be a single-channel 16-bit PNG")
                # Pillow's I mode alone does not distinguish an 8-bit file converted by a caller.
                with path.open("rb") as stream:
                    header = stream.read(26)
                if len(header) < 26 or header[24:26] != b"\x10\x00":
                    raise HTTPException(422, "Height PNG must use 16-bit grayscale encoding")
                raw = np.asarray(image, dtype=np.float32)
            arr = (raw.astype(np.float64) * (scale / 65535.0) + offset).astype(np.float32)
        elif path.suffix.lower() == ".npy":
            arr = np.load(path, mmap_mode="r", allow_pickle=False)
            if arr.ndim != 2 or arr.dtype != np.float32:
                raise HTTPException(422, "Native NumPy height source must contain a float32 matrix")
            check_dimensions(arr.shape[1], arr.shape[0])
        else:
            raise HTTPException(422, "Height source must be float32 TIFF or explicitly encoded PNG16")
        if arr.ndim != 2 or not np.isfinite(arr).all():
            raise HTTPException(422, "Height raster must contain finite native samples")
        return np.ascontiguousarray(arr), info
    except HTTPException:
        raise
    except (OSError, ValueError, ImportError) as exc:
        raise HTTPException(422, f"Cannot read height source: {type(exc).__name__}") from exc


def bilinear(array: np.ndarray, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    """Sample a Cartesian grid at pixel-center coordinates, clamping only image edges."""
    xs = np.clip(np.asarray(xs, dtype=np.float64), 0, array.shape[1] - 1)
    ys = np.clip(np.asarray(ys, dtype=np.float64), 0, array.shape[0] - 1)
    x0, y0 = np.floor(xs).astype(int), np.floor(ys).astype(int)
    x1, y1 = np.minimum(x0 + 1, array.shape[1] - 1), np.minimum(y0 + 1, array.shape[0] - 1)
    fx, fy = xs - x0, ys - y0
    return ((array[np.ix_(y0, x0)] * (1 - fx) + array[np.ix_(y0, x1)] * fx) * (1 - fy[:, None])
            + (array[np.ix_(y1, x0)] * (1 - fx) + array[np.ix_(y1, x1)] * fx) * fy[:, None])


@dataclass
class SceneSource:
    row: dict
    metadata: dict
    revision: str
    signature: tuple
    surface: np.ndarray
    rgb: np.ndarray
    source: dict
    georef: dict
    height_path: Path
    agl: np.ndarray | None = None
    manifest: dict | None = None
    objects: dict | None = None
    cache_bytes: int = field(init=False)
    terrain_surface: np.ndarray | None = None
    buildings: dict | None = None
    canopy_mask: np.ndarray | None = None
    trees: dict | None = None
    canopy_surface: np.ndarray | None = None

    def __post_init__(self):
        self.cache_bytes = sum(array.nbytes for array in (self.surface, self.rgb, self.agl, self.terrain_surface, self.canopy_mask, self.canopy_surface)
                               if array is not None)
        seen = set()

        def packet_bytes(value):
            if id(value) in seen:
                return 0
            seen.add(id(value))
            size = sys.getsizeof(value)
            if isinstance(value, dict):
                size += sum(packet_bytes(key) + packet_bytes(child) for key, child in value.items())
            elif isinstance(value, (list, tuple)):
                size += sum(packet_bytes(child) for child in value)
            return size

        self.cache_bytes += packet_bytes(self.objects) + packet_bytes(self.buildings) + packet_bytes(self.trees)

    @property
    def width(self):
        return self.surface.shape[1]

    @property
    def height(self):
        return self.surface.shape[0]


def ground_reference_info(source: SceneSource) -> dict:
    if source.agl is None or source.source["units"] != "m":
        return {
            "available": False,
            "reason": "Ground view needs an aligned metric AGL reference. A relative surface or DSM alone cannot identify bare terrain.",
        }
    local_plane = (source.source.get("product") == "AGL" or source.metadata.get("surface_is_agl") is True
                   or source.agl is source.surface)
    return {
        "available": True, "kind": "local-plane" if local_plane else "source-minus-agl", "estimated": True,
        "label": ("AGL-only input: flat local ground reference, not recovered mountain or terrain elevation."
                  if local_plane else
                  "Ground = source surface minus aligned AGL; terrain slopes and broad relief are retained without global smoothing."),
    }


def _load(scene_id: str) -> SceneSource:
    row = scene_row(scene_id)
    metadata, stats_path = read_stats(row)
    optical = resolve_asset(row.get("optical_path"), required=True)
    height = resolve_asset(row.get("dsm_path"))
    if stats_path and (height is None or height.suffix.lower() not in (".tif", ".tiff")):
        height = adjacent_file(stats_path.parent, metadata.get("dsm_file"))
    if height is None:
        height = resolve_asset(row.get("height_texture"), required=True)
    agl_path = None
    if stats_path:
        agl_path = adjacent_file(stats_path.parent, metadata.get("agl_native_file"))
        if not agl_path:
            agl_path = adjacent_file(stats_path.parent, "agl_metric.tif")
    paths = list(dict.fromkeys(p for p in (optical, height, stats_path, agl_path) if p))
    row_key = json.dumps(row, sort_keys=True, default=str)
    signature = (row_key, json.dumps(metadata, sort_keys=True, default=str),
                 tuple((str(p), p.stat().st_size, p.stat().st_mtime_ns, p.stat().st_ctime_ns) for p in paths))
    previous = _cache.get(scene_id)
    if previous and previous.signature == signature:
        _cache.move_to_end(scene_id)
        return previous
    try:
        with Image.open(optical) as image:
            check_dimensions(*image.size)
            rgb = np.asarray(image.convert("RGB")).copy()
    except HTTPException:
        raise
    except (ValueError, OSError) as exc:
        raise HTTPException(422, "Cannot decode scene optical image") from exc
    surface, georef = read_height(height, metadata.get("height_encoding"))
    if surface.shape != rgb.shape[:2]:
        raise HTTPException(422, "Optical and height raster dimensions do not match")
    if metadata.get("width", surface.shape[1]) != surface.shape[1] or metadata.get("height", surface.shape[0]) != surface.shape[0]:
        raise HTTPException(422, "Scene dimensions disagree with source raster")
    stats = metadata.get("elevation_stats") or {}
    warnings = [str(w)[:400] for w in metadata.get("warnings", [])[:20]]
    product = metadata.get("product") or stats.get("product") or "unknown"
    explicit_units = metadata.get("units") or (metadata.get("height_encoding") or {}).get("units")
    heuristic = "heuristic" in str(metadata.get("engine_used", "")).lower()
    calibrated = metadata.get("calibrated", stats.get("calibrated", False)) is True
    if explicit_units in ("m", "relative"):
        units = explicit_units
    elif product == "DSM" and georef.get("crs") and (stats.get("dtm") or {}).get("source") and not heuristic:
        units = "m"
        warnings.append("Legacy DSM provenance; calibration metadata is inherited, not independently validated.")
    else:
        units, calibrated = "relative", False
        warnings.append("Legacy height units/calibration are unverified; native samples are shown as relative values.")
    if units == "relative" or heuristic:
        units, calibrated = "relative", False
    if product == "rDSM":
        calibrated = False
        warnings.append("rDSM is relative to local ground, not absolute terrain elevation.")
    from backend.services.source_identity import identify_rgb
    identity = identify_rgb(rgb)
    if metadata.get("source_identity") is not None and metadata["source_identity"] != identity:
        raise HTTPException(409, "Stored source identity does not match the decoded RGB")
    gsd = georef.get("gsd_m")
    if not gsd and not georef.get("warning") and metadata.get("gsd_source") and finite_number(metadata.get("gsd_m"), positive=True):
        gsd = float(metadata["gsd_m"])
    if gsd is None:
        if identity:
            gsd = identity["gsd_m"]
            warnings = [warning for warning in warnings if warning !=
                        "Ground sampling distance is unknown; no metric slope or horizontal distances are available."]
            warnings.append("GSD restored from an exact reviewed RGB match to published dataset resolution; no geographic coordinates were inferred.")
        else:
            warnings.append("Ground sampling distance is unknown/unverified; horizontal coordinates are pixels.")
    if georef.get("warning"):
        warnings.append(georef["warning"])
    if units != "m" or gsd is None:
        warnings.append("Vertical exaggeration is a visual scale, not a metric aspect ratio.")
    if (stats.get("dtm") or {}).get("error"):
        warnings.append("Terrain reference unavailable: " + str(stats["dtm"]["error"])[:200])
    label = metadata.get("label") or (
        "Model/DEM surface estimate (metres; not independently validated)" if units == "m"
        else "Native relative height surface (not calibrated metres)")
    agl = None
    if agl_path:
        agl = surface if agl_path == height else read_height(agl_path)[0]
        if agl.shape != surface.shape:
            raise HTTPException(422, "AGL and height raster dimensions do not match")
    elif metadata.get("product") == "AGL" or (explicit_units and product == "rDSM" and metadata.get("surface_is_agl")):
        agl = surface
    if agl is not None and (agl < 0).any():
        raise HTTPException(422, "AGL raster contains negative heights")
    digest = hashlib.sha256(row_key.encode())
    digest.update(b"scene-stream-v1.1")
    if identity:
        digest.update(json.dumps({"source_identity": identity, "gsd_m": gsd}, sort_keys=True).encode())
    for path in paths:
        digest.update(str(path.relative_to(PROJECT_ROOT)).encode())
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(256 * 1024), b""):
                digest.update(block)
    after = tuple((str(p), p.stat().st_size, p.stat().st_mtime_ns, p.stat().st_ctime_ns) for p in paths)
    if after != signature[2]:
        raise HTTPException(409, "Scene source changed during preparation; retry")
    source = SceneSource(row, metadata, digest.hexdigest()[:24], signature, surface, rgb, {
        "width": surface.shape[1], "height": surface.shape[0], "gsd_m": gsd,
        "gsd_source": metadata.get("gsd_source") or (identity["gsd_source"] if identity else None),
        "source_identity": identity,
        "product": product, "calibrated": calibrated, "units": units, "representation": "surface",
        "label": str(label)[:400], "warnings": list(dict.fromkeys(warnings)),
        "height_encoding": metadata.get("height_encoding"),
        "provenance": {"engine": metadata.get("engine_used"), "model": metadata.get("model"),
                       "terrain": stats.get("dtm"), "source_format": height.suffix.lower().lstrip(".")},
    }, georef, height, agl)
    source.source["ground_reference"] = ground_reference_info(source)
    prediction = agl if agl is not None else surface
    source.source["prediction_reference"] = {
        "product": "AGL" if agl is not None else product,
        "height_range": [float(prediction.min()), float(prediction.max())],
        "asset": "agl.bin" if agl is not None and agl is not surface else "height.bin",
    }
    for array in (source.surface, source.rgb, source.agl):
        if array is not None:
            array.setflags(write=False)
    _cache.pop(scene_id, None)
    while _cache and (len(_cache) >= MAX_CACHE_SCENES or
                      sum(item.cache_bytes for item in _cache.values()) + source.cache_bytes > MAX_CACHE_BYTES):
        _cache.popitem(last=False)
    if source.cache_bytes <= MAX_CACHE_BYTES:
        _cache[scene_id] = source
    return source


@contextmanager
def open_source(scene_id: str):
    # A bounded source cache and a single preparation worker prevent concurrent full-image decodes.
    if not _lock.acquire(timeout=5):
        raise HTTPException(503, "Scene preparation is busy; retry shortly", headers={"Retry-After": "2"})
    try:
        yield _load(scene_id)
    except FileNotFoundError as exc:
        raise HTTPException(404, "Scene asset is missing") from exc
    except OSError as exc:
        raise HTTPException(422, "Scene asset could not be read") from exc
    finally:
        _lock.release()


@contextmanager
def open_view(scene_id: str, view: str = "surface"):
    if view == "surface":
        with open_source(scene_id) as source:
            yield source
        return
    if view not in ("structured", "terrain", "canopy"):
        raise HTTPException(422, "view must be surface, structured, terrain or canopy")
    with open_source(scene_id) as source:
        original = source
    # Never hold the raw-source lock during a model/structured preparation.
    # Raw diagnostics and health requests remain independently available.
    if view == "terrain":
        from backend.services.ground_view import open_terrain
        with open_terrain(original) as terrain:
            yield terrain
        return
    if view == "canopy":
        from backend.services.canopy_view import open_canopy
        with open_canopy(original) as canopy:
            yield canopy
        return
    from backend.services.reconstruction import open_structured
    with open_structured(original, local_ground=ground_reference_info(original).get("kind") == "local-plane") as structured:
        yield structured


def clear_cache() -> None:
    with _lock:
        _cache.clear()
