import numpy as np
from PIL import Image
from pathlib import Path
from typing import Tuple, Optional
import rasterio
from rasterio.transform import from_bounds


def export_displacement_png(d_rel: np.ndarray, output_path: str) -> str:
    """
    Saves a normalized relative depth array (0.0 to 1.0) as an uncompressed
    16-bit grayscale PNG for Three.js GPU vertex displacement.
    """
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    d_clamped = np.clip(d_rel, 0.0, 1.0)
    d_uint16 = (d_clamped * 65535.0).astype(np.uint16)
    Image.fromarray(d_uint16).save(output_path)
    return output_path


def export_metric_geotiff(
    output_path: str,
    z_metric: np.ndarray,
    bounds: Tuple[float, float, float, float] = (72.5012, 23.0114, 72.5428, 23.0456),
    crs: str = "EPSG:4326"
) -> str:
    """
    Exports a float32 calibrated Digital Surface Model (DSM) as a GIS-standard GeoTIFF.
    Compatible directly with QGIS, ArcGIS, and GDAL tooling.
    """
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    H, W = z_metric.shape[:2]
    west, south, east, north = bounds
    transform = from_bounds(west, south, east, north, width=W, height=H)

    with rasterio.open(
        out_file,
        "w",
        driver="GTiff",
        height=H,
        width=W,
        count=1,
        dtype=rasterio.float32,
        crs=crs,
        transform=transform,
        compress="deflate",
        nodata=-9999.0
    ) as dst:
        dst.write(z_metric.astype(np.float32), 1)

    return str(out_file)
