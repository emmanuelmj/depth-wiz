"""
SRTM 30m Global Elevation Baseline Module.
Fetches SRTM1 (30m, 1-arc-second) terrain elevation tiles on demand from AWS Open Data (skadi).
Computes absolute Above-Sea-Level (ASL) ground baseline for monocular DSM reconstruction.
"""

from __future__ import annotations

import gzip
import io
import urllib.request
from pathlib import Path
from typing import Optional, List, Tuple

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.merge import merge
from rasterio.transform import Affine
from rasterio.warp import reproject

CACHE_DIR = Path("backend/cache/srtm")
_SRTM_NODATA = -32768.0
_BASE_URL = "https://s3.amazonaws.com/elevation-tiles-prod/skadi"
_SAMPLE = 1.0 / 3600.0  # ~30m resolution in degrees
_MAX_TILES = 16


def _tile_name(lat: int, lon: int) -> str:
    """Returns standard SRTM tile name e.g. N38W078."""
    lat_n = f"N{lat:02d}" if lat >= 0 else f"S{-lat:02d}"
    lon_west = lon
    lon_n = f"W{abs(lon_west):03d}" if lon_west < 0 else f"E{lon_west:03d}"
    return f"{lat_n}{lon_n}"


def _parse_hgt(data: bytes) -> np.ndarray:
    arr = np.frombuffer(data, dtype=">i2").reshape(3601, 3601).astype(np.float64)
    arr[arr == _SRTM_NODATA] = np.nan
    return arr


def _download_tile(tile: str) -> Path:
    band = tile[:3]  # e.g. N38
    url = f"{_BASE_URL}/{band}/{tile}.hgt.gz"
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    tif_path = CACHE_DIR / f"{tile}.tif"

    if not tif_path.exists():
        print(f"[SRTM] Downloading baseline tile {tile} from AWS Skadi...")
        req = urllib.request.Request(
            url,
            headers={"User-Agent": "DepthWiz/1.0 (ElevationFetcher)"}
        )
        with urllib.request.urlopen(req, timeout=30) as r:
            raw = r.read()
        data = gzip.decompress(raw) if raw[:2] == b"\x1f\x8b" else raw
        arr = _parse_hgt(data)
        lat = int(tile[1:3]) if tile[0] == "N" else -int(tile[1:3])
        lon = -int(tile[4:7]) if tile[3] == "W" else int(tile[4:7])
        if tile[0] == "S":
            lat = -(lat + 1)
        transform = Affine(_SAMPLE, 0, lon, 0, -_SAMPLE, lat + 1)

        with rasterio.open(
            tif_path, "w", driver="GTiff", height=arr.shape[0], width=arr.shape[1],
            count=1, dtype=rasterio.float64, crs="EPSG:4326", transform=transform,
            compress="deflate", nodata=np.nan
        ) as dst:
            dst.write(arr, 1)

    return tif_path


def _covering_tiles(west: float, south: float, east: float, north: float) -> List[str]:
    names = []
    for lat in range(int(np.floor(south)), int(np.ceil(north))):
        for lon in range(int(np.floor(west)), int(np.ceil(east))):
            names.append(_tile_name(lat, lon))
    return names


def fetch_srtm_baseline(
    west: float, south: float, east: float, north: float,
    target_shape: Optional[Tuple[int, int]] = None
) -> Optional[np.ndarray]:
    """
    Downloads covering SRTM tiles, stitches them, and bilinearly resamples onto (H, W).
    Returns a 2D numpy array of absolute ground elevations (in meters).
    Returns None if offline or download fails.
    """
    try:
        tiles = _covering_tiles(west, south, east, north)
        if not tiles or len(tiles) > _MAX_TILES:
            return None

        tif_paths = [_download_tile(t) for t in tiles]
        if not tif_paths:
            return None

        if len(tif_paths) == 1:
            with rasterio.open(tif_paths[0]) as src:
                src_arr = src.read(1)
                src_trans = src.transform
                src_crs = src.crs
        else:
            src_files = [rasterio.open(p) for p in tif_paths]
            merged_arr, merged_trans = merge(src_files)
            src_arr = merged_arr[0]
            src_trans = merged_trans
            src_crs = src_files[0].crs
            for f in src_files:
                f.close()

        if target_shape is None:
            return src_arr

        H, W = target_shape
        dst_arr = np.empty((H, W), dtype=np.float32)
        dst_trans = Affine(
            (east - west) / W, 0, west,
            0, -(north - south) / H, north
        )

        reproject(
            source=src_arr,
            destination=dst_arr,
            src_transform=src_trans,
            src_crs=src_crs,
            dst_transform=dst_trans,
            dst_crs="EPSG:4326",
            resampling=Resampling.bilinear
        )

        # Replace any residual NaN with local median
        if np.isnan(dst_arr).any():
            valid = dst_arr[~np.isnan(dst_arr)]
            fill_val = float(np.median(valid)) if len(valid) > 0 else 50.0
            dst_arr = np.nan_to_num(dst_arr, nan=fill_val)

        return dst_arr
    except Exception as e:
        print(f"[SRTM] Baseline fetch bypassed ({e}). Falling back to local datum.")
        return None
