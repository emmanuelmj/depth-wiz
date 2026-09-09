import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
import numpy as np
from scipy.ndimage import gaussian_filter


CALIBRATION_JSON = Path("backend/models/calibration.json")


def load_global_calibration() -> Tuple[float, float]:
    """Loads the pre-fitted GAMUS linear calibration (slope, intercept)."""
    if CALIBRATION_JSON.exists():
        try:
            data = json.loads(CALIBRATION_JSON.read_text())
            return float(data.get("slope", 0.9684)), float(data.get("intercept", 0.13))
        except Exception:
            pass
    return 0.9684, 0.13


def affine_fit(d_rel: np.ndarray, dem_coarse: np.ndarray, nodata: float = -9999.0) -> Tuple[np.ndarray, float, float]:
    """
    Fits metric scale s and translation offset t such that:
        Z_metric = s * d_rel + t
    matches dem_coarse on valid pixels.
    """
    mask = (dem_coarse > nodata) & np.isfinite(d_rel) & np.isfinite(dem_coarse)
    if mask.sum() < 100:
        raise ValueError("Insufficient valid pixels for metric calibration (need >= 100)")

    poly = np.polyfit(d_rel[mask], dem_coarse[mask], deg=1)
    scale_s = float(poly[0])
    offset_t = float(poly[1])

    z_metric = scale_s * d_rel + offset_t
    return z_metric.astype(np.float32), scale_s, offset_t


def affine_fit_ransac(d_rel: np.ndarray, dem_coarse: np.ndarray,
                      nodata: float = -9999.0,
                      max_trials: int = 100,
                      residual_threshold: float = 5.0) -> Tuple[np.ndarray, float, float]:
    """
    RANSAC affine fit for scenes containing large water bodies, clouds, or nodata gores.
    """
    mask = (dem_coarse > nodata) & np.isfinite(d_rel) & np.isfinite(dem_coarse)
    x = d_rel[mask]
    y = dem_coarse[mask]
    n = len(x)

    if n < 100:
        return affine_fit(d_rel, dem_coarse, nodata)

    best_inliers = 0
    best_s = 1.0
    best_t = 0.0

    rng = np.random.default_rng(42)

    for _ in range(max_trials):
        idx = rng.choice(n, size=2, replace=False)
        x_sample = x[idx]
        y_sample = y[idx]

        if np.abs(x_sample[1] - x_sample[0]) < 1e-6:
            continue

        s = (y_sample[1] - y_sample[0]) / (x_sample[1] - x_sample[0])
        t = y_sample[0] - s * x_sample[0]

        residuals = np.abs(y - (s * x + t))
        inliers = np.sum(residuals < residual_threshold)

        if inliers > best_inliers:
            best_inliers = inliers
            best_s = s
            best_t = t

    residuals = np.abs(y - (best_s * x + best_t))
    inlier_mask = residuals < residual_threshold
    if inlier_mask.sum() > 2:
        poly = np.polyfit(x[inlier_mask], y[inlier_mask], deg=1)
        best_s, best_t = float(poly[0]), float(poly[1])

    z_metric = best_s * d_rel + best_t
    return z_metric.astype(np.float32), float(best_s), float(best_t)


def gcp_refit(
    depth: np.ndarray,
    points: List[Tuple[float, float]],
    heights: List[float],
    radius: float = 3.0
) -> Tuple[float, float, np.ndarray]:
    """
    Least-squares calibration from user-supplied Ground Control Points (GCPs).
    depth values are sampled as a Gaussian-smoothed neighborhood around each clicked pixel.
    With >=2 points: fits slope and intercept.
    With 1 point: preserves standard slope and adjusts intercept offset.
    Returns (slope, intercept, recalibrated_elevation_map).
    """
    default_slope, default_intercept = load_global_calibration()

    if len(points) == 0:
        z = default_slope * depth + default_intercept
        return default_slope, default_intercept, z.astype(np.float32)

    H, W = depth.shape[:2]
    smoothed = gaussian_filter(depth.astype(np.float64), sigma=radius)

    xs = []
    for px, py in points:
        ix = int(np.clip(round(px), 0, W - 1))
        iy = int(np.clip(round(py), 0, H - 1))
        xs.append(float(smoothed[iy, ix]))

    xs = np.array(xs, dtype=np.float64)
    ys = np.array(heights, dtype=np.float64)

    if len(points) == 1:
        # Keep default slope, shift intercept
        slope = default_slope
        intercept = float(ys[0] - slope * xs[0])
    else:
        var_x = float(np.var(xs))
        if var_x < 1e-6:
            # Collinear / identical depths: shift intercept only
            slope = default_slope
            intercept = float(np.mean(ys - slope * xs))
        else:
            poly = np.polyfit(xs, ys, deg=1)
            slope = float(poly[0])
            intercept = float(poly[1])

    recalibrated = np.clip(slope * depth + intercept, 0.0, None)
    return slope, intercept, recalibrated.astype(np.float32)
