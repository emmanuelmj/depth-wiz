"""Bounded local roof structure fitted exclusively to semantic-interior samples."""
from __future__ import annotations

import math

import numpy as np
from scipy.spatial import cKDTree

GRID_MODEL = "interior-supported-grid"
MAX_GRID_CELLS = 256
MAX_GRID_VERTICES = 324
MIN_GRID_SAMPLES = 64
GRID_NEIGHBORS = 24
MIN_GRID_STEP_PX = 8


def roof_grid(region: tuple, width: int, height: int, *, axis_cells=16) -> dict:
    rows, columns = region
    span_x, span_y = columns.stop - columns.start, rows.stop - rows.start
    step = max(MIN_GRID_STEP_PX, math.ceil(max(span_x, span_y) / axis_cells),
               math.ceil(math.sqrt(span_x * span_y / MAX_GRID_CELLS)))
    x = np.r_[np.arange(columns.start, columns.stop, step), columns.stop] - 0.5
    y = np.r_[np.arange(rows.start, rows.stop, step), rows.stop] - 0.5
    return {"x": np.clip(x, 0, width - 1).tolist(), "y": np.clip(y, 0, height - 1).tolist()}


def fit_grid(grid: dict, px: np.ndarray, py: np.ndarray, heights: np.ndarray) -> dict:
    xx, yy = np.meshgrid(grid["x"], grid["y"])
    points = np.column_stack((xx.ravel(), yy.ravel()))
    distance, neighbors = cKDTree(np.column_stack((px, py))).query(
        points, k=min(GRID_NEIGHBORS, len(heights)))
    values = heights[neighbors]
    step = max(float(np.max(np.diff(grid["x"]))), float(np.max(np.diff(grid["y"]))))
    dx, dy = (px[neighbors] - points[:, :1]) / step, (py[neighbors] - points[:, 1:]) / step
    design = np.stack((np.ones_like(dx), dx, dy), axis=-1)
    spatial = 1 / (1 + (distance / step) ** 2)
    weights = spatial.copy()
    floor = max(1e-6, float(np.max(np.abs(heights))) * np.finfo(np.float32).eps * 2)
    for _ in range(3):
        weighted = design * weights[..., None]
        matrix = np.einsum("nki,nkj->nij", weighted, design)
        target = np.einsum("nki,nk->ni", weighted, values)
        coefficients = np.einsum("nij,nj->ni", np.linalg.pinv(matrix, hermitian=True), target)
        residual = values - np.einsum("nki,ni->nk", design, coefficients)
        scale = np.maximum(floor, 1.4826 * np.median(np.abs(residual - np.median(residual, axis=1)[:, None]), axis=1))
        weights = spatial * np.minimum(1, 1.5 * scale[:, None] / np.maximum(np.abs(residual), floor))
    # Edge controls may lie outside the eroded mask. Never extrapolate their
    # heights beyond the actual local interior observations supporting them.
    fitted = np.clip(coefficients[:, 0], values.min(axis=1), values.max(axis=1))
    return {**grid, "heights": fitted.tolist(), "support": {
        "samples_per_control": min(GRID_NEIGHBORS, len(heights)),
        "max_nearest_interior_distance_px": float(distance[:, 0].max()),
        "boundary_policy": "Local interior fits, clamped to their supporting interior observations; no boundary height samples.",
    }}


def grid_values(grid: dict, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    xs, ys = np.asarray(grid["x"]), np.asarray(grid["y"])
    ix = np.clip(np.searchsorted(xs, x, side="right") - 1, 0, len(xs) - 2)
    iy = np.clip(np.searchsorted(ys, y, side="right") - 1, 0, len(ys) - 2)
    tx = np.clip((x - xs[ix]) / (xs[ix + 1] - xs[ix]), 0, 1)
    ty = np.clip((y - ys[iy]) / (ys[iy + 1] - ys[iy]), 0, 1)
    heights = np.asarray(grid["heights"]).reshape(len(ys), len(xs))
    a, b, c, d = heights[iy, ix], heights[iy, ix + 1], heights[iy + 1, ix], heights[iy + 1, ix + 1]
    return np.where(tx >= ty, a + (b - a) * tx + (d - b) * ty, a + (d - c) * tx + (c - a) * ty)
