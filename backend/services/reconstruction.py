"""Source-fitted roofs/walls and replacement terrain; raw rasters stay untouched."""
from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import threading
from collections import Counter, OrderedDict
from contextlib import contextmanager
from pathlib import Path

import numpy as np
from fastapi import HTTPException
from scipy import ndimage

from backend.services import semantic_model
from backend.services.building_footprints import inside_ring as _inside_ring, vector_footprint
from backend.services.building_roofs import (
    GRID_MODEL, MAX_GRID_CELLS, MAX_GRID_VERTICES, MIN_GRID_SAMPLES, fit_grid, grid_values, roof_grid,
)
from backend.services.tree_detection import ALGORITHM_VERSION as TREE_ALGORITHM_VERSION, TreeIdentification, identify_trees
from backend.services.scene_source import DATA_ROOT, SceneSource, ground_reference_info
from backend.services.scene_stream import (
    MAX_MESH_BUILDINGS, MAX_MESH_RING_VERTICES, MAX_MESH_RINGS, MAX_MESH_VERTICES,
    _contour_rings, _polygon_area, _simple_polygon, _simplify,
)

ALGORITHM_VERSION = "semantic-vector-architectural-roofs-v11.1"
CACHE_ROOT = DATA_ROOT / "reconstruction"
MAX_CACHE_BYTES = 64 * 1024 * 1024
MAX_CACHE_SCENES = 2
MAX_DISK_BYTES = 128 * 1024 * 1024
MAX_DISK_REVISIONS = 4
MAX_COMPONENTS = 512
MAX_ROOF_SAMPLES = 4096
MAX_TOTAL_ROOF_SAMPLES = 262_144
MAX_REGION_WORK_PIXELS = 8_388_608
MAX_OUTLINE_VERTICES = 32_768
MAX_JSON_BYTES = 4 * 1024 * 1024
MAX_FOUNDATION_SAMPLES = 2048
MAX_TOTAL_FOUNDATION_SAMPLES = 262_144
MAX_FOUNDATION_RADIUS_PX = 32
MIN_FOUNDATION_SAMPLES = 16
MAX_BUILDING_VERTICES = 2048
MIN_ROOF_INTERIOR_SAMPLES = 16
MAX_BUILDING_PARTS = 512
MAX_PARTITION_WORK_PIXELS = 8_388_608
MAX_PARTITION_CHECKS = 4096
MAX_BOUNDARY_EDGES = 32_768
MAX_FOOTPRINT_COORDINATES = 65_536
ROOF_GRID_TARGET_FRACTION = 0.03
MAX_RENDER_TRIANGLES = 80_000
ROOF_DETAIL_RESERVE_FRACTION = 0.2
_lock = threading.RLock()
_preparation_lock = threading.Lock()
_cache: OrderedDict = OrderedDict()


def _components(mask: np.ndarray):
    labels, _ = ndimage.label(mask)
    counts = np.bincount(labels.ravel())
    eligible = np.flatnonzero(counts >= 8)
    eligible = eligible[eligible != 0]
    order = np.argsort(-counts[eligible], kind="stable")
    truncated = len(order) > MAX_COMPONENTS
    eligible = eligible[order[:MAX_COMPONENTS]]
    if not len(eligible):
        return np.zeros(mask.shape, np.int32), [], truncated
    lookup = np.zeros(len(counts), np.int32)
    lookup[eligible] = np.arange(1, len(eligible) + 1)
    selected = lookup[labels]
    regions = ndimage.find_objects(selected)
    return selected, regions, truncated


def _design(x: np.ndarray, y: np.ndarray, hinge: tuple | None = None) -> np.ndarray:
    columns = [np.ones_like(x), x, y]
    if hinge is not None:
        for dx, dy, pivot in np.atleast_2d(hinge):
            columns.append(np.maximum(0, dx * x + dy * y - pivot))
    return np.column_stack(columns)


def _robust_fit(design: np.ndarray, heights: np.ndarray) -> np.ndarray | None:
    if len(heights) < max(8, design.shape[1] * 3) or np.linalg.matrix_rank(design) != design.shape[1]:
        return None
    coefficients = np.linalg.lstsq(design, heights, rcond=None)[0]
    floor = max(1e-6, float(np.max(np.abs(heights))) * np.finfo(np.float32).eps * 2)
    for _ in range(6):
        residual = heights - design @ coefficients
        scale = max(floor, 1.4826 * float(np.median(np.abs(residual - np.median(residual)))))
        weights = np.minimum(1, 1.5 * scale / np.maximum(np.abs(residual), floor))
        root = np.sqrt(weights)
        updated = np.linalg.lstsq(design * root[:, None], heights * root, rcond=None)[0]
        if np.max(np.abs(updated - coefficients)) < floor * 0.01:
            coefficients = updated
            break
        coefficients = updated
    return coefficients if np.isfinite(coefficients).all() else None


def _source_score(residual: np.ndarray) -> float:
    ordered = np.sort(np.abs(residual))
    return float(np.mean(ordered[:max(1, int(len(ordered) * 0.9))]))

def _architectural_fit(x, y, heights, held_out, coefficients, hinge, center, span, tolerance, simple_score):
    def accepted(fitted, hinges, score):
        residual = heights - _design(x, y, hinges) @ fitted
        quantile_error = float(np.max(np.abs(np.percentile(heights - residual, (2, 98)) -
                                             np.percentile(heights, (2, 98)))))
        if (score > tolerance or quantile_error > tolerance or
                np.percentile(np.abs(residual), 95) > tolerance * 2):
            return None
        multi = hinges is not None and np.ndim(hinges) == 2
        result = {
            "model": "continuous-multi-plane" if multi else "continuous-two-plane" if hinges is not None else "robust-plane",
            "coefficients": fitted.tolist(), "origin_px": list(center), "scale_px": list(span),
            "height_range": [float(heights.min()), float(heights.max())],
            "source_fit": {
                "held_out_trimmed_mae_native": score, "p95_abs_native": float(np.percentile(np.abs(residual), 95)),
                "max_abs_native": float(np.max(np.abs(residual))), "quantile_error_native": quantile_error,
                "acceptance_tolerance_native": tolerance,
                "meaning": "Architectural display fit to source roof interior, not ground-truth height accuracy",
            },
        }
        result["hinges" if multi else "hinge"] = np.asarray(hinges).tolist() if hinges is not None else None
        return result

    simple = accepted(coefficients, hinge, simple_score)
    if simple is not None:
        return simple
    covariance = np.cov(np.stack((x * span[0], y * span[1])))
    major = np.linalg.eigh(covariance)[1][:, -1]
    first = major * np.asarray(span)
    second = np.array([-major[1], major[0]]) * np.asarray(span)
    first /= np.linalg.norm(first)
    second /= np.linalg.norm(second)
    projected = [first[0] * x + first[1] * y, second[0] * x + second[1] * y]
    best = None
    for a in np.quantile(projected[0], (0.35, 0.5, 0.65)):
        for b in np.quantile(projected[1], (0.35, 0.5, 0.65)):
            hinges = [[*first, float(a)], [*second, float(b)]]
            design = _design(x, y, hinges)
            fitted = _robust_fit(design[~held_out], heights[~held_out])
            if fitted is None:
                continue
            score = _source_score(heights[held_out] - design[held_out] @ fitted)
            if score >= simple_score * 0.65 or best is not None and score >= best["source_fit"]["held_out_trimmed_mae_native"]:
                continue
            fitted = _robust_fit(design, heights)
            if fitted is not None:
                candidate = accepted(fitted, hinges, score)
                if candidate is not None:
                    best = candidate
    return best


def _roof_fit(surface: np.ndarray, occupied: np.ndarray, region: tuple, sample_budget: int, *, compact=False):
    # Monocular predictions blur roof/wall transitions. Fit the semantic roof's
    # interior, not those transition pixels, then extend only within its mask.
    distance = ndimage.distance_transform_edt(np.pad(occupied, 1))[1:-1, 1:-1]
    erosion = max(1.5, min(6.0, float(distance.max()) * 0.35))
    interior = occupied & (distance >= erosion)
    yy, xx = np.nonzero(interior)
    if len(xx) < MIN_ROOF_INTERIOR_SAMPLES or sample_budget < MIN_ROOF_INTERIOR_SAMPLES:
        return None, 0
    select = np.linspace(0, len(xx) - 1, min(len(xx), MAX_ROOF_SAMPLES, sample_budget)).astype(int)
    px, py = xx[select] + region[1].start, yy[select] + region[0].start
    heights = surface[py, px].astype(np.float64)
    center = ((region[1].start + region[1].stop - 1) / 2, (region[0].start + region[0].stop - 1) / 2)
    span = (max(1, (region[1].stop - region[1].start - 1) / 2),
            max(1, (region[0].stop - region[0].start - 1) / 2))
    x, y = (px - center[0]) / span[0], (py - center[1]) / span[1]
    held_out = ((px * 73856093) ^ (py * 19349663)) % 5 == 0
    if np.count_nonzero(held_out) < 4 or np.count_nonzero(~held_out) < 12:
        held_out[:] = False
        held_out[::5] = True
    matrix = _design(x, y)
    coefficients = _robust_fit(matrix[~held_out], heights[~held_out])
    if coefficients is None:
        return None, len(heights)
    score = _source_score(heights[held_out] - matrix[held_out] @ coefficients)
    best = (score, coefficients, None)
    if len(heights) >= 64:
        # A continuous two-plane hinge is accepted only for substantial held-out
        # SOURCE-fit improvement. It does not imply a surveyed/ground-truth roof.
        covariance = np.cov(np.stack((px, py)))
        major = np.linalg.eigh(covariance)[1][:, -1]
        major_direction = major * np.asarray(span)
        minor_direction = np.array([-major[1], major[0]]) * np.asarray(span)
        directions = [(1.0, 0.0), (0.0, 1.0), *(tuple(direction / np.linalg.norm(direction))
                                               for direction in (major_direction, minor_direction))]
        for dx, dy in directions:
            projection = dx * x + dy * y
            for pivot in np.quantile(projection, (0.35, 0.5, 0.65)):
                hinge = (dx, dy, float(pivot))
                candidate = _design(x, y, hinge)
                fitted = _robust_fit(candidate[~held_out], heights[~held_out])
                if fitted is None:
                    continue
                candidate_score = _source_score(heights[held_out] - candidate[held_out] @ fitted)
                numerical_floor = max(1e-6, float(np.max(np.abs(heights))) * np.finfo(np.float32).eps * 4)
                if candidate_score < best[0] and candidate_score < score * 0.65 and score - candidate_score > numerical_floor:
                    best = (candidate_score, fitted, hinge)
    _, _, hinge = best
    design = _design(x, y, hinge)
    coefficients = _robust_fit(design, heights)
    if coefficients is None:
        return None, len(heights)
    residual = heights - design @ coefficients
    local_x, local_y = px - region[1].start, py - region[0].start
    inside = ((local_x > 0) & (local_x < occupied.shape[1] - 1)
              & (local_y > 0) & (local_y < occupied.shape[0] - 1))
    candidates = np.flatnonzero(inside)
    if len(candidates):
        cx, cy = local_x[candidates], local_y[candidates]
        candidates = candidates[occupied[cy - 1, cx] & occupied[cy + 1, cx]
                                & occupied[cy, cx - 1] & occupied[cy, cx + 1]]
    if len(candidates):
        cx, cy = px[candidates], py[candidates]
        center_values = surface[cy, cx].astype(np.float64)
        second = np.concatenate((surface[cy, cx - 1] + surface[cy, cx + 1] - 2 * center_values,
                                 surface[cy - 1, cx] + surface[cy + 1, cx] - 2 * center_values))
        noise = float(np.median(np.abs(second)) / 1.652)
    else:
        noise = float(np.median(np.abs(residual)))
    tolerance = float(max(noise * 3, float(np.percentile(heights, 98) - np.percentile(heights, 2)) * 0.18,
                          float(np.max(np.abs(heights))) * np.finfo(np.float32).eps * 8, 1e-5))
    local_grid = None
    simple_score = best[0]
    simple_coefficients = coefficients.copy()
    simple_hinge = hinge
    simple_quantile_error = float(np.max(np.abs(np.percentile(heights - residual, (2, 98)) -
                                               np.percentile(heights, (2, 98)))))
    budget_selected_simple = False
    if len(heights) >= MIN_GRID_SAMPLES:
        precision = max(1e-6, float(np.max(np.abs(heights))) * np.finfo(np.float32).eps * 4)
        target = (tolerance if compact else
                  max(noise * 3, float(np.percentile(heights, 98) - np.percentile(heights, 2)) * ROOF_GRID_TARGET_FRACTION, precision))
        chosen = None
        resolutions = (2, 3, 4, 6, 8, 12, 16) if compact else (4, 8, 16)
        for axis_cells in resolutions:
            grid = roof_grid(region, surface.shape[1], surface.shape[0], axis_cells=axis_cells)
            trained = fit_grid(grid, px[~held_out], py[~held_out], heights[~held_out])
            grid_score = _source_score(heights[held_out] - grid_values(trained, px[held_out], py[held_out]))
            if grid_score < best[0] * 0.65 and best[0] - grid_score > precision and grid_score <= tolerance:
                if (compact and simple_score <= tolerance and simple_quantile_error <= tolerance
                        and grid_score >= simple_score * 0.5):
                    budget_selected_simple = True
                    break
                if chosen is None or grid_score < chosen[0]:
                    chosen = (grid_score, grid)
                if grid_score <= target:
                    break
        if chosen is not None:
            grid_score, grid = chosen
            local_grid = fit_grid(grid, px, py, heights)
            residual = heights - grid_values(local_grid, px, py)
            best = (grid_score, None, None)
    if best[0] > tolerance:
        return None, len(heights)
    fit = {"model": "continuous-two-plane" if hinge is not None else "robust-plane",
           "coefficients": coefficients.tolist(), "origin_px": list(center), "scale_px": list(span),
           "hinge": list(hinge) if hinge is not None else None, "samples": len(heights),
           "source_fit": {"mae_native": float(np.mean(np.abs(residual))),
                          "p95_abs_native": float(np.percentile(np.abs(residual), 95)),
                          "rmse_native": float(np.sqrt(np.mean(residual * residual))),
                          "held_out_trimmed_mae_native": best[0],
                          "local_roughness_estimate_native": noise, "acceptance_tolerance_native": tolerance,
                          "acceptance_rule": "Visual regularization: within 18% of interior source range or 3x local roughness.",
                          "meaning": "Fit to this source raster, NOT ground-truth accuracy."}}
    fit["interior_support"] = {"pixels": len(xx), "minimum_pixels": MIN_ROOF_INTERIOR_SAMPLES,
                               "boundary_distance_px": erosion, "boundary_samples_used": 0}
    if budget_selected_simple:
        fit["source_fit"]["budget_selected_simple_fit"] = True
        fit["source_fit"]["simple_model_quantile_error_native"] = simple_quantile_error
        fit["source_fit"]["model_selection"] = (
            "The plane/hinge passes the unchanged SOURCE-fit tolerance and preserves interior 2nd/98th height quantiles within that tolerance; "
            "a dense scene reserves finer detail for grids that at least halve that error.")
    if local_grid is not None:
        fit.update(model=GRID_MODEL, grid=local_grid)
        fit.pop("coefficients")
        fit.pop("hinge")
        fit["source_fit"]["model_selection"] = "At least 35% held-out SOURCE-fit improvement over the best supported plane/hinge."
        fit["source_fit"]["plane_or_hinge_held_out_trimmed_mae_native"] = simple_score
        fit["source_fit"]["held_out_improvement_fraction"] = 1 - best[0] / simple_score
        fit["source_fit"]["grid_resolution_target_native"] = target
        fit["source_fit"]["compact_budget_fit"] = bool(compact)
        fit["source_fit"]["grid_resolution_selection"] = (
            "Coarsest 2/3/4/6/8/12/16-cell SOURCE-validated candidate under a dense scene's mesh budget; unchanged acceptance tolerance and 35% improvement requirement."
            if compact else
            f"Coarsest 4/8/16-cell candidate within {ROOF_GRID_TARGET_FRACTION:.0%} of interior range or 3x roughness; "
            "otherwise best bounded candidate satisfying the unchanged roof acceptance tolerance.")
        architectural = _architectural_fit(x, y, heights, held_out, simple_coefficients, simple_hinge,
                                           center, span, tolerance, simple_score)
        if architectural is not None:
            fit["architectural_fit"] = architectural
    return fit, len(heights)


def _roof_values(fit: dict, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    if fit.get("model") == GRID_MODEL:
        return grid_values(fit["grid"], x, y)
    nx = (x - fit["origin_px"][0]) / fit["scale_px"][0]
    ny = (y - fit["origin_px"][1]) / fit["scale_px"][1]
    return _design(nx, ny, fit.get("hinges") or fit.get("hinge")) @ np.asarray(fit["coefficients"])


def _mesh_polygons(occupied: np.ndarray, region: tuple, width: int, height: int) -> list[np.ndarray] | None:
    rings = _contour_rings(occupied)
    if not rings or len(rings) > MAX_MESH_RINGS or sum(map(len, rings)) > MAX_BUILDING_VERTICES:
        return None
    rings.sort(key=lambda ring: -abs(_polygon_area(ring)))
    polygons = []
    for index, ring in enumerate(rings):
        if (_polygon_area(ring) > 0) != (index == 0):
            return None
        polygon = np.clip(ring + (region[1].start, region[0].start), (0, 0), (width - 1, height - 1))
        polygon = polygon[np.any(polygon != np.roll(polygon, 1, axis=0), axis=1)]
        before, after = polygon - np.roll(polygon, 1, axis=0), np.roll(polygon, -1, axis=0) - polygon
        polygon = polygon[before[:, 0] * after[:, 1] != before[:, 1] * after[:, 0]]
        # Mesh boundaries follow exact pixel edges. Unlike optional annotations,
        # they must never simplify away a courtyard or low-confidence hole.
        if not _simple_polygon(polygon, max_vertices=MAX_MESH_RING_VERTICES):
            return None
        if abs(_polygon_area(polygon)) < 1e-6:
            return None
        if index and not _inside_ring(polygon, polygons[0]).all():
            return None
        polygons.append(polygon)
    vertices = np.concatenate(polygons)
    if len(np.unique(vertices, axis=0)) != len(vertices):
        return None
    return polygons


def _partition_footprint(occupied: np.ndarray, region: tuple, width: int, height: int, roof: dict, *, work_budget=None):
    """Partition exact occupied pixels, not simplified contours or enclosing boxes."""
    if roof["model"] != GRID_MODEL:
        try:
            polygons = _mesh_polygons(occupied, region, width, height)
        except OverflowError:
            polygons = None
        if polygons is not None:
            return [polygons], 0
        pending = [(occupied, region)]
    else:
        x = [region[1].start, *[math.ceil(v) for v in roof["grid"]["x"][1:-1]], region[1].stop]
        y = [region[0].start, *[math.ceil(v) for v in roof["grid"]["y"][1:-1]], region[0].stop]
        pending = []
        for top, bottom in zip(y, y[1:]):
            for left, right in zip(x, x[1:]):
                mask = occupied[top - region[0].start:bottom - region[0].start,
                                left - region[1].start:right - region[1].start]
                if mask.any():
                    pending.append((mask, (slice(top, bottom), slice(left, right))))
    budget = MAX_PARTITION_WORK_PIXELS if work_budget is None else min(work_budget, MAX_PARTITION_WORK_PIXELS)
    parts, work, checks, coordinate_entries, vertices = [], 0, 0, 0, set()
    while pending:
        mask, window = pending.pop()
        checks += 1
        if work + mask.size > budget or checks > MAX_PARTITION_CHECKS or len(parts) >= MAX_BUILDING_PARTS:
            return None, work
        work += mask.size
        try:
            polygons = _mesh_polygons(mask, window, width, height)
        except OverflowError:
            polygons = None
        if polygons is not None:
            coordinate_entries += sum(map(len, polygons))
            vertices.update(map(tuple, np.concatenate(polygons)))
            if len(vertices) > MAX_MESH_VERTICES or coordinate_entries > MAX_FOOTPRINT_COORDINATES:
                return None, work
            parts.append(polygons)
            continue
        labels, count = ndimage.label(mask)
        if count > 1:
            for label, child in enumerate(ndimage.find_objects(labels), 1):
                subregion = (slice(window[0].start + child[0].start, window[0].start + child[0].stop),
                             slice(window[1].start + child[1].start, window[1].start + child[1].stop))
                pending.append((labels[child] == label, subregion))
            continue
        axis = int(mask.shape[1] > mask.shape[0])
        middle = mask.shape[axis] // 2
        if middle == 0:
            return None, work
        for start, stop in ((0, middle), (middle, mask.shape[axis])):
            child = [slice(None), slice(None)]
            child[axis] = slice(start, stop)
            submask = mask[tuple(child)]
            if submask.any():
                subregion = list(window)
                subregion[axis] = slice(window[axis].start + start, window[axis].start + stop)
                pending.append((submask, tuple(subregion)))
    parts.sort(key=lambda rings: (*rings[0].min(axis=0), *rings[0].max(axis=0)))
    return parts, work


def _boundary_edges(occupied: np.ndarray, region: tuple, width: int, height: int):
    padded = np.pad(occupied, 1)
    edges = []
    for axis, offset, reverse, neighbor in (
        (0, 0, False, padded[:-2, 1:-1]), (0, 1, True, padded[2:, 1:-1]),
        (1, 0, True, padded[1:-1, :-2]), (1, 1, False, padded[1:-1, 2:]),
    ):
        boundary = occupied & ~neighbor
        if axis:
            boundary = boundary.T
        changes = np.diff(np.pad(boundary.astype(np.int8), ((0, 0), (1, 1))), axis=1)
        rows, starts = np.nonzero(changes == 1)
        _, stops = np.nonzero(changes == -1)
        for row, start, stop in zip(rows, starts, stops):
            a, b = np.array([[start - 0.5, row + offset - 0.5], [stop - 0.5, row + offset - 0.5]])
            if axis:
                a, b = a[::-1], b[::-1]
            a, b = np.clip([a + (region[1].start, region[0].start), b + (region[1].start, region[0].start)],
                           (0, 0), (width - 1, height - 1))
            if np.array_equal(a, b):
                continue
            edges.append([b.tolist(), a.tolist()] if reverse else [a.tolist(), b.tolist()])
            if len(edges) > MAX_BOUNDARY_EDGES:
                return None
    return edges


def _boundary_edge_count(mask: np.ndarray) -> int:
    padded = np.pad(mask, 1)
    count = 0
    for axis, neighbor in ((0, padded[:-2, 1:-1]), (0, padded[2:, 1:-1]),
                           (1, padded[1:-1, :-2]), (1, padded[1:-1, 2:])):
        boundary = mask & ~neighbor
        if axis:
            boundary = boundary.T
        count += int(boundary[:, 0].sum() + np.count_nonzero(boundary[:, 1:] & ~boundary[:, :-1]))
    return count


def _grid_check_points(fit: dict, polygons: list[np.ndarray]) -> np.ndarray:
    grid = fit["grid"]
    points = [np.concatenate(polygons)]
    for ring in polygons:
        for a, b in zip(ring, np.roll(ring, -1, axis=0)):
            ticks = [0.0, 1.0]
            delta = b - a
            for axis, knots in enumerate((grid["x"], grid["y"])):
                if abs(delta[axis]) > 1e-12:
                    ticks.extend(t for t in (np.asarray(knots) - a[axis]) / delta[axis] if 0 < t < 1)
            ticks = sorted(set(ticks))
            additions = []
            for start, end in zip(ticks, ticks[1:]):
                middle = a + (start + end) / 2 * delta
                ix = int(np.clip(np.searchsorted(grid["x"], middle[0], side="right") - 1, 0, len(grid["x"]) - 2))
                iy = int(np.clip(np.searchsorted(grid["y"], middle[1], side="right") - 1, 0, len(grid["y"]) - 2))
                origin = np.array([grid["x"][ix], grid["y"][iy]])
                scale = np.array([grid["x"][ix + 1], grid["y"][iy + 1]]) - origin
                first, last = (a + start * delta - origin) / scale, (a + end * delta - origin) / scale
                da, db = first[0] - first[1], last[0] - last[1]
                if da * db < 0:
                    additions.append(start + (end - start) * da / (da - db))
            points.append(a + np.asarray(ticks + additions)[:, None] * delta)
    xx, yy = np.meshgrid(grid["x"], grid["y"])
    nodes = np.column_stack((xx.ravel(), yy.ravel()))
    inside = _inside_ring(nodes, polygons[0])
    for hole in polygons[1:]:
        inside &= ~_inside_ring(nodes, hole)
    points.append(nodes[inside])
    return np.unique(np.concatenate(points), axis=0)


def _roof_check_points(fit: dict, polygons: list[np.ndarray]) -> np.ndarray:
    """All possible extrema of clamped piecewise roofs minus a foundation plane."""
    if fit.get("model") == GRID_MODEL:
        return _grid_check_points(fit, polygons)
    origin, scale = np.asarray(fit["origin_px"]), np.asarray(fit["scale_px"])
    rings = [(polygon - origin) / scale for polygon in polygons]
    planes = [np.asarray(fit["coefficients"][:3])]
    lines = []
    hinges = fit.get("hinges") or ([fit["hinge"]] if fit.get("hinge") is not None else [])
    for i, (dx, dy, pivot) in enumerate(hinges):
        hinge = np.asarray([-pivot, dx, dy])
        planes.extend([plane + fit["coefficients"][3 + i] * hinge for plane in planes[:]])
        lines.append(hinge)
    for plane in planes:
        for limit in fit["height_range"]:
            lines.append(plane - (limit, 0, 0))
    points = [np.concatenate(rings)]
    for ring in rings:
        following = np.roll(ring, -1, axis=0)
        for line in lines:
            a, b = line[0] + ring @ line[1:], line[0] + following @ line[1:]
            crosses = (a * b <= 0) & (np.abs(a - b) > 1e-12)
            fraction = a[crosses] / (a[crosses] - b[crosses])
            points.append(ring[crosses] + fraction[:, None] * (following[crosses] - ring[crosses]))
    for index, first in enumerate(lines):
        for second in lines[index + 1:]:
            matrix = np.stack((first[1:], second[1:]))
            if abs(float(np.linalg.det(matrix))) < 1e-12:
                continue
            point = np.linalg.solve(matrix, -np.asarray([first[0], second[0]]))[None, :]
            if _inside_ring(point, rings[0])[0] and not any(_inside_ring(point, hole)[0] for hole in rings[1:]):
                points.append(point)
    return np.unique(np.concatenate(points), axis=0) * scale + origin


def _foundation_fit(source: SceneSource, occupied: np.ndarray, region: tuple, nearby_ground: np.ndarray,
                    roof: dict, polygons: list[np.ndarray], sample_budget: int, *, local_ground=False, check_points=None):
    radius = MAX_FOUNDATION_RADIUS_PX
    window = (slice(max(0, region[0].start - radius), min(source.height, region[0].stop + radius)),
              slice(max(0, region[1].start - radius), min(source.width, region[1].stop + radius)))
    local = np.zeros(source.surface[window].shape, bool)
    local[region[0].start - window[0].start:region[0].stop - window[0].start,
          region[1].start - window[1].start:region[1].stop - window[1].start] = occupied
    nearby = ndimage.distance_transform_edt(~local) <= radius
    neighbors = nearby_ground[window] & nearby & ~local
    candidates = []
    if (source.agl is not None and not np.shares_memory(source.agl, source.surface)
            and source.source.get("product") != "AGL" and not source.metadata.get("surface_is_agl", False)):
        reference = source.surface[window].astype(np.float64) - source.agl[window]
        candidates.append(("source-surface-minus-AGL", reference, nearby))
    candidates.append(("nearby-confident-ground-road", source.surface[window], neighbors))
    points = _roof_check_points(roof, polygons) if check_points is None else check_points
    roof_heights = np.clip(_roof_values(roof, points[:, 0], points[:, 1]), *roof["height_range"])
    if local_ground:
        clearance = float(roof_heights.min())
        if clearance <= max(1e-5, float(np.max(np.abs(roof_heights))) * np.finfo(np.float32).eps * 8):
            return None, 0, "roof-not-above-local-ground"
        return {
            "model": "robust-plane", "coefficients": [0.0, 0.0, 0.0],
            "origin_px": list(roof["origin_px"]), "scale_px": list(roof["scale_px"]),
            "height_range": [0.0, 0.0], "observed_height_range": [0.0, 0.0],
            "method": "local-agl-zero-plane", "samples": 0, "estimated": True,
            "minimum_roof_clearance_native": clearance,
            "label": "AGL display foundation at local zero, not recovered absolute ground elevation",
        }, 0, None
    used, reason = 0, "insufficient-ground-samples"
    for method, reference, mask in candidates:
        yy, xx = np.nonzero(mask)
        count = min(len(xx), MAX_FOUNDATION_SAMPLES, sample_budget - used)
        if count < MIN_FOUNDATION_SAMPLES:
            continue
        selected = np.linspace(0, len(xx) - 1, count).astype(int)
        values = reference[yy[selected], xx[selected]].astype(np.float64)
        px, py = xx[selected] + window[1].start, yy[selected] + window[0].start
        x = (px - roof["origin_px"][0]) / roof["scale_px"][0]
        y = (py - roof["origin_px"][1]) / roof["scale_px"][1]
        matrix = _design(x, y)
        used += count
        coefficients = _robust_fit(matrix, values)
        if coefficients is None:
            reason = "insufficient-ground-spatial-support"
            continue
        residual = values - matrix @ coefficients
        observed = reference[mask]
        observed_range = [float(observed.min()), float(observed.max())]
        precision = float(max(1e-5, float(np.max(np.abs(values))) * np.finfo(np.float32).eps * 8))
        tolerance = max(precision, float(np.percentile(values, 98) - np.percentile(values, 2)) * 0.18)
        if _source_score(residual) > tolerance:
            reason = "nonplanar-ground-evidence"
            continue
        fit = {"model": "robust-plane", "coefficients": coefficients.tolist(),
               "origin_px": list(roof["origin_px"]), "scale_px": list(roof["scale_px"]),
               "estimated": True, "method": method, "samples": count, "search_radius_px": radius,
               "observed_height_range": observed_range,
               "label": "Estimated ground plane fitted to local source evidence; not surveyed foundation elevation",
               "source_fit": {"mae_native": float(np.mean(np.abs(residual))),
                              "p95_abs_native": float(np.percentile(np.abs(residual), 95)),
                              "trimmed_mae_native": _source_score(residual),
                              "acceptance_tolerance_native": tolerance,
                              "meaning": "Local ground SOURCE-fit residual, not ground-truth accuracy."}}
        ground_heights = _roof_values(fit, points[:, 0], points[:, 1])
        low, high = float(ground_heights.min()), float(ground_heights.max())
        if low < observed_range[0] - precision or high > observed_range[1] + precision:
            reason = "foundation-exceeds-observed-ground-range"
            continue
        clearance = float(np.min(roof_heights - ground_heights))
        if clearance <= max(precision, float(np.max(np.abs(roof_heights))) * np.finfo(np.float32).eps * 8):
            reason = "foundation-not-below-roof"
            continue
        fit["height_range"] = [low, high]
        fit["minimum_roof_clearance_native"] = clearance
        return fit, used, None
    return None, used, reason


def _architectural_assets(source: SceneSource, semantics: semantic_model.SemanticResult, surface: np.ndarray,
                          components: np.ndarray, regions: list, roof_fits: dict, masks: dict, *, local_ground=False):
    terrain = surface.copy()
    buildings, methods, rejected = [], Counter(), Counter()
    work, samples, vertices, replaced, boundary_count, partition_work, coordinate_entries = 0, 0, 0, 0, 0, 0, 0
    nearby_ground = masks["ground"] | masks["road"]
    limited = False
    for index, region in enumerate(regions, start=1):
        if index not in roof_fits:
            rejected["unsupported-roof"] += 1
            continue
        work += ((min(source.height, region[0].stop + MAX_FOUNDATION_RADIUS_PX) - max(0, region[0].start - MAX_FOUNDATION_RADIUS_PX))
                 * (min(source.width, region[1].stop + MAX_FOUNDATION_RADIUS_PX) - max(0, region[1].start - MAX_FOUNDATION_RADIUS_PX)))
        if (work > MAX_REGION_WORK_PIXELS or samples > MAX_TOTAL_FOUNDATION_SAMPLES - MIN_FOUNDATION_SAMPLES
                or len(buildings) >= MAX_MESH_BUILDINGS or vertices >= MAX_MESH_VERTICES):
            limited = True
            rejected["architecture-work-budget"] += len(regions) - index + 1
            break
        occupied = components[region] == index
        roof = roof_fits[index]
        vector = (vector_footprint(occupied, region, source.width, source.height,
                                  max_rings=MAX_MESH_RINGS, max_vertices=MAX_MESH_RING_VERTICES,
                                  max_total_vertices=MAX_BUILDING_VERTICES)
                  if occupied.size <= MAX_PARTITION_WORK_PIXELS - partition_work else None)
        if vector is not None:
            parts, used_work = [vector[0]], occupied.size
        else:
            parts, used_work = _partition_footprint(occupied, region, source.width, source.height, roof,
                                                  work_budget=MAX_PARTITION_WORK_PIXELS - partition_work)
        partition_work += used_work
        if parts is None or partition_work > MAX_PARTITION_WORK_PIXELS:
            limited = True
            rejected["exact-footprint-partition-budget"] += 1
            continue
        polygons = parts[0]
        coordinates = np.concatenate([ring for rings in parts for ring in rings])
        count = len(np.unique(coordinates, axis=0))
        edges = _boundary_edges(occupied, region, source.width, source.height) if len(parts) > 1 else None
        edge_count = len(edges) if edges is not None else sum(map(len, polygons))
        if (len(parts) > 1 and edges is None) or boundary_count + edge_count > MAX_BOUNDARY_EDGES:
            limited = True
            rejected["boundary-edge-budget"] += 1
            continue
        if vertices + count > MAX_MESH_VERTICES or coordinate_entries + len(coordinates) > MAX_FOOTPRINT_COORDINATES:
            limited = True
            rejected["mesh-vertex-budget"] += 1
            continue
        check_points = np.unique(np.concatenate([_roof_check_points(roof, rings) for rings in parts]), axis=0)
        foundation, used, reason = _foundation_fit(source, occupied, region, nearby_ground, roof, polygons,
                                                 MAX_TOTAL_FOUNDATION_SAMPLES - samples, local_ground=local_ground,
                                                 check_points=check_points)
        samples += used
        if foundation is None:
            rejected[reason] += 1
            continue
        if roof.get("architectural_fit"):
            alternate = roof["architectural_fit"]
            points = np.unique(np.concatenate([_roof_check_points(alternate, rings) for rings in parts]), axis=0)
            top = np.clip(_roof_values(alternate, points[:, 0], points[:, 1]), *alternate["height_range"])
            bottom = _roof_values(foundation, points[:, 0], points[:, 1])
            if np.any(top <= bottom + 1e-5):
                roof = {key: value for key, value in roof.items() if key != "architectural_fit"}
        yy, xx = np.nonzero(occupied)
        px, py = xx + region[1].start, yy + region[0].start
        ground = _roof_values(foundation, px, py).astype(np.float32)
        if not np.isfinite(ground).all() or np.any(ground >= surface[py, px]):
            rejected["foundation-not-below-roof"] += 1
            continue
        polygon, holes = polygons[0].tolist(), [hole.tolist() for hole in polygons[1:]]
        identifier = hashlib.sha256(source.revision.encode() + semantics.fingerprint.encode() + b"building"
                                    + np.asarray([region[0].start, region[1].start, *occupied.shape], dtype="<i4").tobytes()
                                    + np.packbits(occupied).tobytes()).hexdigest()[:20]
        probability = semantics.confidence[py, px]
        building = {"id": identifier, "kind": "building", "polygon": polygon, "holes": holes,
                    "bounds_px": [*coordinates.min(axis=0).tolist(), *coordinates.max(axis=0).tolist()],
                    "roof_fit": roof, "foundation_fit": foundation, "estimated": True,
                    "label": "Estimated source-fitted building roof and walls; learned footprint, not surveyed geometry",
                    "mask": {"source_pixels": len(px), "confidence_threshold": semantics.threshold,
                             "mean_probability": float(probability.mean()), "min_probability": float(probability.min()),
                             "boundary_method": "Exact confident semantic pixel-edge rings, including all holes",
                             "uncertainty": "Model probabilities are not boundary accuracy; low-confidence pixels remain relief."}}
        if len(parts) > 1:
            building.pop("polygon")
            building.pop("holes")
            building["footprint_parts"] = [{"polygon": rings[0].tolist(), "holes": [ring.tolist() for ring in rings[1:]]}
                                           for rings in parts]
            building["boundary_edges"] = edges
            building["mask"]["boundary_method"] = "Exact confident pixel-edge partitions; union minus every part's holes"
        building["mask"]["partition_count"] = len(parts)
        if vector is not None:
            building["mask"]["display_fit"] = vector[1]
            building["mask"]["boundary_method"] = "Bounded vector outer ring; original courtyard holes"
        buildings.append(building)
        # Publication and removal share this accepted record: no footprint is
        # lowered when its complete replacement cannot be represented.
        terrain[py, px] = ground
        replaced += len(px)
        vertices += count
        coordinate_entries += len(coordinates)
        boundary_count += edge_count
        methods[foundation["method"]] += 1
    packet = {"version": 1, "representation": "building-meshes", "objects": buildings,
              "estimated": True, "units": source.source["units"], "source_revision": source.revision,
              "coordinate_system": "Native source pixel centers; native source height units",
              "footprint_contract": "Use footprint_parts when present, otherwise polygon/holes; one id per connected parent.",
              "wall_boundaries": "Only oriented boundary_edges for partitioned objects, otherwise outer/courtyard rings; no partition or tile-cut walls"}
    diagnostics = {"methods": dict(methods), "rejections": dict(rejected), "samples": samples,
                   "replaced_terrain_pixels": replaced, "limited": limited, "partition_work_pixels": partition_work,
                   "footprint_vertices": vertices, "footprint_coordinate_entries": coordinate_entries, "boundary_edges": boundary_count,
                   "partitioned_buildings": sum("footprint_parts" in building for building in buildings),
                   "footprint_parts": sum(building["mask"]["partition_count"] for building in buildings),
                   "limits": {"min_samples": MIN_FOUNDATION_SAMPLES, "max_samples_per_fit": MAX_FOUNDATION_SAMPLES,
                              "max_total_samples": MAX_TOTAL_FOUNDATION_SAMPLES,
                              "max_search_radius_px": MAX_FOUNDATION_RADIUS_PX,
                              "max_work_pixels": MAX_REGION_WORK_PIXELS,
                              "max_ring_vertices": MAX_MESH_RING_VERTICES, "max_rings": MAX_MESH_RINGS,
                              "max_building_vertices_per_part": MAX_BUILDING_VERTICES, "max_total_vertices": MAX_MESH_VERTICES,
                              "vertex_count_basis": "Unique source XY vertices within each parent building, not repeated partition seam coordinates",
                              "max_footprint_coordinate_entries": MAX_FOOTPRINT_COORDINATES,
                              "max_parts_per_building": MAX_BUILDING_PARTS, "max_partition_checks": MAX_PARTITION_CHECKS,
                              "max_partition_work_pixels": MAX_PARTITION_WORK_PIXELS, "max_boundary_edges": MAX_BOUNDARY_EDGES,
                              "max_roof_grid_vertices": MAX_GRID_VERTICES, "max_roof_grid_cells": MAX_GRID_CELLS,
                              "minimum_roof_interior_samples": MIN_ROOF_INTERIOR_SAMPLES},
                   "provenance": ("AGL-only display foundations at local zero, strictly below supported roofs; not absolute or surveyed terrain."
                                  if local_ground else
                                  "Estimated source-ground planes, constrained to observed local ground range and strictly below fitted roofs.")}
    return terrain, packet, diagnostics


def _masked_median(surface: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    median = surface.copy()
    neighbor_median = surface.copy()
    counts = np.ones(surface.shape, np.uint8)
    height, width = surface.shape
    padded_values = np.pad(surface, 1, mode="edge")
    padded_mask = np.pad(mask, 1)
    for row in range(0, height, 64):
        end = min(height, row + 64)
        neighbors = [surface[row:end].copy()]
        count = np.ones((end - row, width), np.uint8)
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            valid = padded_mask[row + 1 + dy:end + 1 + dy, 1 + dx:width + 1 + dx]
            values = padded_values[row + 1 + dy:end + 1 + dy, 1 + dx:width + 1 + dx]
            neighbors.append(np.where(valid, values, np.nan))
            count += valid
        median[row:end] = np.nanmedian(np.stack(neighbors), axis=0)
        stack = np.stack(neighbors[1:])
        stack[0, count == 1] = surface[row:end][count == 1]
        neighbor_median[row:end] = np.nanmedian(stack, axis=0)
        counts[row:end] = count
    return median, neighbor_median, counts


def _conservative_surface(surface: np.ndarray, mask: np.ndarray, *, kind: str) -> np.ndarray:
    if not mask.any():
        return surface
    median, neighbor_median, counts = _masked_median(surface, mask)
    residual = np.abs(surface - median)
    active = mask & (counts >= 3)
    if not active.any():
        return surface
    observed = surface[mask]
    span = float(np.percentile(observed, 98) - np.percentile(observed, 2))
    noise = float(np.median(residual[active]))
    floor = max(1e-6, float(np.max(np.abs(observed))) * np.finfo(np.float32).eps * 2)
    fraction = {"road": 0.01, "ground": 0.02, "vegetation": 0.12}[kind]
    threshold = max(noise * 8, span * fraction, floor * 8)
    result = surface.copy()
    spikes = active & (residual > threshold)
    result[spikes] = neighbor_median[spikes]
    iterations, strength = {"road": (4, 0.45), "ground": (2, 0.12), "vegetation": (1, 0.08)}[kind]
    range_scale = max(noise * 6, span * 0.01, floor * 8)
    for _ in range(iterations):
        delta = np.zeros_like(surface)
        weight_sum = np.zeros_like(surface)
        # Four-connected, same-class edges: diffusion cannot cross a building,
        # unknown region or a gap between disconnected road corridors.
        for axis in (0, 1):
            left = (slice(None, -1), slice(None)) if axis == 0 else (slice(None), slice(None, -1))
            right = (slice(1, None), slice(None)) if axis == 0 else (slice(None), slice(1, None))
            valid = mask[left] & mask[right]
            difference = result[right] - result[left]
            weight = np.exp(-np.square(np.minimum(np.abs(difference) / range_scale, 20))) * valid
            update = weight * difference
            delta[left] += update
            delta[right] -= update
            weight_sum[left] += weight
            weight_sum[right] += weight
        change = strength * delta / np.maximum(weight_sum, 1)
        result[active] += change[active]
    return result


def _polygon_heights(polygon: np.ndarray, surface: np.ndarray, region: tuple, occupied: np.ndarray,
                     fit: dict | None) -> list:
    if fit is not None:
        values = _roof_values(fit, polygon[:, 0], polygon[:, 1])
        return np.clip(values, *fit["height_range"]).tolist()
    result = []
    for x, y in polygon:
        candidates = []
        for py in (math.floor(y), math.ceil(y)):
            for px in (math.floor(x), math.ceil(x)):
                ry, rx = py - region[0].start, px - region[1].start
                if 0 <= ry < occupied.shape[0] and 0 <= rx < occupied.shape[1] and occupied[ry, rx]:
                    candidates.append(((px - x) ** 2 + (py - y) ** 2, py, px))
        if not candidates:
            return []
        _, py, px = min(candidates)
        result.append(float(surface[py, px]))
    return result


def reconstruct(source: SceneSource, semantics: semantic_model.SemanticResult, *,
                trees: TreeIdentification | None = None, local_ground=False) -> tuple[np.ndarray, dict, dict, np.ndarray, dict]:
    original = source.surface
    labels, confidence = semantics.labels, semantics.confidence
    if labels.shape != original.shape or confidence.shape != original.shape:
        raise HTTPException(422, "Semantic reconstruction requires pixel-aligned labels/confidence")
    if local_ground and ground_reference_info(source).get("kind") != "local-plane":
        raise HTTPException(422, "A local zero foundation is only valid in the explicitly requested AGL ground view")
    if trees is None:
        trees = identify_trees(source, semantics)
    confident = (confidence >= semantics.threshold) & (labels != semantic_model.CLASS_IDS["unknown"])
    derived = original.copy()
    masks = {kind: confident & (labels == index) for kind, index in semantic_model.CLASS_IDS.items() if kind != "unknown"}
    building_labels, building_regions, truncated = _components(masks["building"])
    building_count = int(ndimage.label(masks["building"])[1])
    boundary_estimate = _boundary_edge_count(masks["building"])
    compact_roofs = boundary_estimate * 3 > MAX_RENDER_TRIANGLES * (1 - ROOF_DETAIL_RESERVE_FRACTION)
    roof_fits, fit_samples, work_pixels = {}, 0, 0
    skipped_roofs, roof_rejections = 0, Counter()
    for index, region in enumerate(building_regions, start=1):
        work_pixels += (region[0].stop - region[0].start) * (region[1].stop - region[1].start)
        if work_pixels > MAX_REGION_WORK_PIXELS or fit_samples > MAX_TOTAL_ROOF_SAMPLES - MIN_ROOF_INTERIOR_SAMPLES:
            truncated = True
            skipped_roofs += len(building_regions) - index + 1
            roof_rejections["roof-processing-budget"] += len(building_regions) - index + 1
            break
        occupied = building_labels[region] == index
        fit, samples = (_roof_fit(original, occupied, region, MAX_TOTAL_ROOF_SAMPLES - fit_samples, compact=True)
                        if compact_roofs else _roof_fit(original, occupied, region, MAX_TOTAL_ROOF_SAMPLES - fit_samples))
        fit_samples += samples
        if fit is None:
            skipped_roofs += 1
            roof_rejections["insufficient-interior-support" if not samples else "unsupported-interior-structure"] += 1
            continue
        yy, xx = np.nonzero(occupied)
        px, py = xx + region[1].start, yy + region[0].start
        values = _roof_values(fit, px, py)
        raw = original[py, px]
        extension = max(float(np.ptp(raw)) * 0.25, float(np.max(np.abs(raw))) * np.finfo(np.float32).eps * 8, 1e-5)
        if not np.isfinite(values).all() or values.min() < float(raw.min()) - extension or values.max() > float(raw.max()) + extension:
            skipped_roofs += 1
            roof_rejections["roof-exceeds-source-range"] += 1
            continue
        fit["height_range"] = [float(raw.min()), float(raw.max())]
        if fit["model"] == GRID_MODEL:
            fit["observed_height_range"] = fit["height_range"]
            fit["height_range"] = [min(fit["grid"]["heights"]), max(fit["grid"]["heights"])]
        clipped = np.clip(values, *fit["height_range"])
        fit["source_fit"]["boundary_clamped_pixels"] = int(np.count_nonzero(clipped != values))
        values = clipped
        derived[py, px] = values.astype(np.float32)
        roof_fits[index] = fit

    road_reference = original - source.agl if source.agl is not None else original
    road = _conservative_surface(road_reference, masks["road"], kind="road")
    derived[masks["road"]] = road[masks["road"]]
    for kind, mask in (("ground", masks["ground"]), ("vegetation", masks["vegetation"] | masks["tree"])):
        filtered = _conservative_surface(original, mask, kind=kind)
        derived[mask] = filtered[mask]
    # Water and low-confidence/unknown pixels are intentionally untouched.
    if not np.isfinite(derived).all():
        raise HTTPException(422, "Structured reconstruction produced invalid native heights")
    terrain, buildings, foundation = _architectural_assets(source, semantics, derived, building_labels,
                                                          building_regions, roof_fits, masks, local_ground=local_ground)
    truncated |= foundation["limited"]

    objects, vertices, rejected, outline_work = [], 0, 0, 0
    for kind, mask in masks.items():
        if kind == "building":
            components, regions = building_labels, building_regions
        else:
            components, regions, limited = _components(mask)
            truncated |= limited
        for index, region in enumerate(regions, start=1):
            outline_work += (region[0].stop - region[0].start) * (region[1].stop - region[1].start)
            if len(objects) >= MAX_COMPONENTS or outline_work > MAX_REGION_WORK_PIXELS or vertices >= MAX_OUTLINE_VERTICES:
                truncated = True
                break
            occupied = components[region] == index
            try:
                rings = _contour_rings(occupied)
            except OverflowError:
                truncated = True
                rejected += 1
                continue
            if not rings:
                rejected += 1
                continue
            rings.sort(key=lambda ring: -abs(_polygon_area(ring)))
            polygons = []
            outer_sign = math.copysign(1, _polygon_area(rings[0]))
            for ring_index, ring in enumerate(rings[:9]):
                if ring_index and math.copysign(1, _polygon_area(ring)) == outer_sign:
                    truncated = True
                    continue
                polygon = _simplify(ring, 0.35)
                if len(polygon) > 64:
                    polygon = _simplify(polygon, 0.75)
                polygon += (region[1].start, region[0].start)
                polygon = np.clip(polygon, (0, 0), (source.width - 1, source.height - 1))
                if not _simple_polygon(polygon):
                    rejected += 1
                    if len(polygon) > 64:
                        truncated = True
                    if ring_index == 0:
                        polygons = []
                        break
                    continue
                polygons.append(polygon)
            if not polygons or vertices + sum(len(p) for p in polygons) > MAX_OUTLINE_VERTICES:
                truncated = True
                continue
            if len(rings) > 9:
                truncated = True
            polygon, holes = polygons[0], polygons[1:]
            fit = roof_fits.get(index) if kind == "building" else None
            heights = _polygon_heights(polygon, derived, region, occupied, fit)
            if len(heights) != len(polygon):
                rejected += 1
                continue
            area = _polygon_area(polygon)
            if abs(area) < 1e-6:
                rejected += 1
                continue
            following = np.roll(polygon, -1, axis=0)
            cross = polygon[:, 0] * following[:, 1] - following[:, 0] * polygon[:, 1]
            centroid = [float(np.sum((polygon[:, i] + following[:, i]) * cross) / (6 * area)) for i in (0, 1)]
            coordinates = polygon.tolist()
            identifier = hashlib.sha256(json.dumps([source.revision, semantics.fingerprint, kind, coordinates]).encode()).hexdigest()[:20]
            hole_heights = [_polygon_heights(hole, derived, region, occupied, fit) for hole in holes]
            if any(len(values) != len(hole) for hole, values in zip(holes, hole_heights)):
                holes, hole_heights = [], []
                truncated = True
            objects.append({"id": identifier, "kind": kind, "polygon": coordinates, "vertex_heights": heights,
                            "holes": [hole.tolist() for hole in holes], "hole_vertex_heights": hole_heights,
                            "centroid": centroid, "representation": "outline", "estimated": True,
                            "label": f"Learned semantic {kind} outline; not surveyed geometry", "roof_fit": fit})
            vertices += len(polygon) + sum(len(hole) for hole in holes)

    changed = derived.astype(np.float64) - original
    unknown_count = int(np.count_nonzero(~confident))
    warnings = [
        "Derived visualization fitted to the source, not surveyed geometry or a newly calibrated elevation product.",
        "Learned semantic masks and model probabilities may be wrong; unknown/low-confidence pixels remain raw.",
        "Roof residuals and surface changes describe source fit, NOT ground-truth accuracy.",
        "Supported roofs/walls replace their heightfield footprint using paired ground/building assets; semantic annotations remain outlines.",
        "Foundations are estimated from source-minus-AGL or nearby confident ground/road samples, not surveyed elevations.",
        "Buildings without interior roof support, a complete exact footprint or a plausible local foundation remain height relief.",
    ]
    if truncated:
        warnings.append("Processing/outline complexity was bounded; omitted regions remain raw and/or lack outline overlays.")
    if skipped_roofs:
        warnings.append("Some semantic roofs lacked sufficient interior source support, supported local structure or processing budget and remain raw.")
    if unknown_count == original.size:
        warnings.append("All pixels are unknown/low-confidence; no source geometry was reconstructed.")
    metadata = {
        "version": 1, "algorithm": ALGORITHM_VERSION, "representation": "terrain-and-building-meshes",
        "foundation_policy": "local-agl-plane" if local_ground else "observed-source-ground",
        "source_revision": source.revision, "semantic_revision": semantics.fingerprint,
        "model": semantics.model, "semantic_provenance": semantics.provenance,
        "confidence_threshold": semantics.threshold, "units": source.source["units"],
        "methods": {"building": "Semantic-interior robust plane/hinge or bounded local triangulated grid; richer structure requires held-out SOURCE-fit improvement. No boundary-only roof fallback. Complex footprints are exactly partitioned without split walls.",
                    "foundation": foundation["provenance"],
                    "road": "Same-class local grade despiking and edge-preserving corridor diffusion; no road mesh.",
                    "ground": "Conservative same-class despiking/diffusion retaining broad relief and height edges.",
                    "vegetation": "Other or untyped vegetation; conservative organic height surface, not a tree inventory.",
                    "tree": "Explicit tree evidence is retained separately; canopy identification does not add solid tree proxies.",
                    "water": "Source unchanged", "unknown": "Source unchanged"},
        "road_reference": "source surface minus available AGL" if source.agl is not None else "source surface",
        "counts": {"confident_pixels": int(np.count_nonzero(confident)), "unknown_or_low_confidence_pixels": unknown_count,
                   "class_pixels": {kind: int(np.count_nonzero(mask)) for kind, mask in masks.items()},
                   "building_components": building_count, "fitted_roofs": len(roof_fits), "skipped_roofs": skipped_roofs,
                   "meshed_buildings": len(buildings["objects"]), "unmeshed_buildings": building_count - len(buildings["objects"]),
                   "replaced_terrain_pixels": foundation["replaced_terrain_pixels"],
                   "low_confidence_building_pixels": int(np.count_nonzero((labels == semantic_model.CLASS_IDS["building"]) & ~confident)),
                   "modified_pixels": int(np.count_nonzero(changed)), "outlines": len(objects)},
        "building_count_basis": "Connected confident building-mask regions, including undersized/over-budget regions; low-confidence pixels counted separately, not a surveyed building inventory.",
        "foundation": foundation,
        "roof_support": {"rejections": dict(roof_rejections), "samples": fit_samples, "work_pixels": work_pixels,
                         "limits": {"minimum_interior_pixels": MIN_ROOF_INTERIOR_SAMPLES,
                                    "max_samples_per_roof": MAX_ROOF_SAMPLES, "max_total_samples": MAX_TOTAL_ROOF_SAMPLES,
                                    "max_work_pixels": MAX_REGION_WORK_PIXELS, "max_grid_vertices": MAX_GRID_VERTICES},
                         "provenance": "Only confident semantic-interior height samples; no boundary-only fallback or new footprint inference."},
        "building_geometry_budget": {"estimated_boundary_edges": boundary_estimate,
                                     "estimated_boundary_triangles": boundary_estimate * 3,
                                     "compact_roof_fits": bool(compact_roofs),
                                     "max_render_triangles": MAX_RENDER_TRIANGLES,
                                     "detail_reserve_fraction": ROOF_DETAIL_RESERVE_FRACTION,
                                     "policy": "Reserve exact footprint/wall geometry before finer roof detail; compact fits still require the same held-out SOURCE support. Confidence is unchanged."},
        "trees": trees.summary,
        "source_fit": {"rms_change_native": float(np.sqrt(np.mean(changed * changed))),
                       "max_abs_change_native": float(np.max(np.abs(changed))),
                       "meaning": "Difference from the original input surface, not accuracy against ground truth."},
        "truncated": bool(truncated), "warnings": warnings,
        "original_height_range": [float(original.min()), float(original.max())],
    }
    outlines = {"objects": objects, "representation": "outline-only", "solid_objects": False,
                "source_representation": "structured", "estimated": True, "units": source.source["units"],
                "model": semantics.model, "truncated": bool(truncated), "rejected_polygons": rejected,
                "method": "Verified learned semantic masks; no HSV/height-only semantic fallback.",
                "warnings": warnings}
    return derived, metadata, outlines, terrain, buildings


def _revision(source: SceneSource, plan: semantic_model.SemanticPlan, *, local_ground=False) -> str:
    policy = "|local-agl-plane" if local_ground else ""
    return hashlib.sha256(
        f"{ALGORITHM_VERSION}|{TREE_ALGORITHM_VERSION}|structured|{source.revision}|{plan.fingerprint}{policy}".encode()).hexdigest()[:24]


def _file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(256 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_json(path: Path, value: dict):
    content = json.dumps(value, separators=(",", ":"), allow_nan=False)
    if len(content.encode()) > MAX_JSON_BYTES:
        raise HTTPException(413, "Structured metadata exceeds its bounded cache size")
    partial = path.with_suffix(path.suffix + ".part")
    if path.is_symlink() or partial.is_symlink():
        raise HTTPException(422, "Invalid structured cache file")
    partial.write_text(content)
    os.replace(partial, path)


def _write_array(path: Path, value: np.ndarray):
    partial = path.with_suffix(path.suffix + ".part")
    if path.is_symlink() or partial.is_symlink():
        raise HTTPException(422, "Invalid structured cache file")
    with partial.open("wb") as stream:
        np.save(stream, value, allow_pickle=False)
    os.replace(partial, path)


def _prune_disk(current: Path):
    entries = []
    for scene in CACHE_ROOT.iterdir():
        if not scene.is_dir() or scene.is_symlink():
            continue
        for directory in scene.iterdir():
            if not directory.is_dir() or directory.is_symlink():
                continue
            files = [path for path in directory.iterdir() if path.is_file()]
            entries.append((directory.stat().st_mtime_ns, sum(path.stat().st_size for path in files), directory))
    total, count = sum(size for _, size, _ in entries), len(entries)
    for _, size, directory in sorted(entries):
        if total <= MAX_DISK_BYTES and count <= MAX_DISK_REVISIONS:
            break
        if directory != current:
            shutil.rmtree(directory)
            if not any(directory.parent.iterdir()):
                directory.parent.rmdir()
            total -= size
            count -= 1
    if total > MAX_DISK_BYTES:
        raise HTTPException(413, "Structured surface exceeds the derived-cache budget")


def _save_disk(directory: Path, source: SceneSource, plan: semantic_model.SemanticPlan,
               surface: np.ndarray, metadata: dict, objects: dict, semantics: semantic_model.SemanticResult,
               terrain: np.ndarray, buildings: dict, trees: TreeIdentification):
    directory.mkdir(parents=True, exist_ok=True)
    if directory.is_symlink() or not directory.resolve().is_relative_to(CACHE_ROOT.resolve()):
        raise HTTPException(422, "Invalid structured cache directory")
    tree_packet = {"version": 1, "representation": "tree-crown-candidates",
                   "source_revision": source.revision, "semantic_revision": semantics.fingerprint,
                   "summary": trees.summary, "crowns": trees.crowns, "estimated": True, "instances_verified": False}
    try:
        _write_array(directory / "surface.npy", surface)
        _write_array(directory / "ground.npy", terrain)
        _write_array(directory / "labels.npy", semantics.labels)
        _write_array(directory / "confidence.npy", semantics.confidence)
        _write_array(directory / "canopy.npy", trees.mask)
        _write_json(directory / "objects.json", objects)
        _write_json(directory / "buildings.json", buildings)
        _write_json(directory / "trees.json", tree_packet)
        _write_json(directory / "semantics.json", {
            "version": 1, "source_revision": source.revision, "width": source.width, "height": source.height,
            "labels_file": "labels.npy", "confidence_file": "confidence.npy", "class_mapping_verified": True,
            "class_map": {str(index): kind for kind, index in semantic_model.CLASS_IDS.items()
                          if kind != "tree" or trees.summary["status"] == "available"},
            "confidence_kind": semantics.provenance["confidence_kind"], "confidence_threshold": semantics.threshold,
            "model": semantics.model, "provenance": semantics.provenance,
        })
        _write_json(directory / "reconstruction.json", {
            "algorithm": ALGORITHM_VERSION, "source_revision": source.revision, "semantic_fingerprint": plan.fingerprint,
            "surface_sha256": _file_hash(directory / "surface.npy"), "objects_sha256": _file_hash(directory / "objects.json"),
            "ground_sha256": _file_hash(directory / "ground.npy"), "buildings_sha256": _file_hash(directory / "buildings.json"),
            "canopy_sha256": _file_hash(directory / "canopy.npy"), "trees_sha256": _file_hash(directory / "trees.json"),
            "reconstruction": metadata,
        })
        _prune_disk(directory)
        return tree_packet
    except Exception:
        shutil.rmtree(directory, ignore_errors=True)
        raise


def _load_disk(directory: Path, source: SceneSource, plan: semantic_model.SemanticPlan):
    try:
        metadata_path, surface_path, objects_path = directory / "reconstruction.json", directory / "surface.npy", directory / "objects.json"
        ground_path, buildings_path = directory / "ground.npy", directory / "buildings.json"
        canopy_path, trees_path = directory / "canopy.npy", directory / "trees.json"
        if directory.is_symlink() or not directory.resolve().is_relative_to(CACHE_ROOT.resolve()):
            return None
        for path in (metadata_path, objects_path, buildings_path, trees_path):
            if path.is_symlink() or path.stat().st_size > MAX_JSON_BYTES:
                return None
        for path in (surface_path, ground_path):
            if path.is_symlink() or path.stat().st_size > source.surface.nbytes + 8192:
                return None
        if canopy_path.is_symlink() or canopy_path.stat().st_size > source.surface.size + 8192:
            return None
        record = json.loads(metadata_path.read_text())
        if (record.get("algorithm") != ALGORITHM_VERSION or record.get("source_revision") != source.revision
                or record.get("semantic_fingerprint") != plan.fingerprint
                or record.get("surface_sha256") != _file_hash(surface_path)
                or record.get("objects_sha256") != _file_hash(objects_path)
                or record.get("ground_sha256") != _file_hash(ground_path)
                or record.get("buildings_sha256") != _file_hash(buildings_path)
                or record.get("canopy_sha256") != _file_hash(canopy_path)
                or record.get("trees_sha256") != _file_hash(trees_path)):
            return None
        arrays = []
        for path in (surface_path, ground_path):
            array = np.load(path, mmap_mode="r", allow_pickle=False, max_header_size=4096)
            if array.dtype != np.float32 or array.shape != source.surface.shape or not np.isfinite(array).all():
                return None
            arrays.append(np.array(array, copy=True))
        surface, terrain = arrays
        objects = json.loads(objects_path.read_text())
        buildings = json.loads(buildings_path.read_text())
        canopy = np.load(canopy_path, allow_pickle=False, max_header_size=4096)
        trees = json.loads(trees_path.read_text())
        if (canopy.dtype != np.uint8 or canopy.shape != source.surface.shape or np.any(canopy > 2)
                or trees.get("version") != 1 or trees.get("representation") != "tree-crown-candidates"
                or trees.get("source_revision") != source.revision or trees.get("semantic_revision") != plan.fingerprint
                or trees.get("instances_verified") is not False or trees.get("estimated") is not True
                or trees["summary"] != record["reconstruction"]["trees"]
                or not isinstance(trees.get("crowns"), list) or len(trees["crowns"]) > 512
                or trees["summary"]["counts"]["crown_candidates"] != len(trees["crowns"])
                or trees["summary"]["counts"]["tree_pixels"] != int(np.count_nonzero(canopy == 1))
                or trees["summary"]["counts"]["height_supported_pixels"] != int(np.count_nonzero(canopy == 2))):
            return None
        if not _valid_building_packet(buildings, source):
            return None
        if (record["reconstruction"].get("representation") != "terrain-and-building-meshes"
                or record["reconstruction"]["counts"]["meshed_buildings"] != len(buildings["objects"])
                or record["reconstruction"]["counts"]["replaced_terrain_pixels"] != int(np.count_nonzero(terrain != surface))):
            return None
        return surface, record["reconstruction"], objects, terrain, buildings, canopy, trees
    except (OSError, ValueError, TypeError, KeyError, AttributeError, RecursionError):
        return None


def _valid_building_packet(packet: dict, source: SceneSource) -> bool:
    if (packet.get("version") != 1 or packet.get("representation") != "building-meshes"
            or packet.get("source_revision") != source.revision or not isinstance(packet.get("objects"), list)
            or len(packet["objects"]) > MAX_MESH_BUILDINGS):
        return False
    total, entries, boundaries = 0, 0, 0
    identifiers = set()
    for building in packet["objects"]:
        if (building["kind"] != "building" or building["estimated"] is not True
                or not isinstance(building["id"], str) or building["id"] in identifiers):
            return False
        identifiers.add(building["id"])
        parts = building.get("footprint_parts")
        if parts is not None:
            if (not isinstance(parts, list) or not 1 <= len(parts) <= MAX_BUILDING_PARTS
                    or "polygon" in building or "holes" in building):
                return False
            edges = np.asarray(building["boundary_edges"], dtype=np.float64)
            if (edges.ndim != 3 or edges.shape[1:] != (2, 2) or not 1 <= len(edges) <= MAX_BOUNDARY_EDGES
                    or not np.isfinite(edges).all() or (edges < 0).any()
                    or (edges > (source.width - 1, source.height - 1)).any()
                    or np.any(np.all(edges[:, 0] == edges[:, 1], axis=1))):
                return False
            boundaries += len(edges)
        else:
            parts = [building]
        outer, footprint_coordinates = [], []
        for part in parts:
            rings = [part["polygon"], *part["holes"]]
            if len(rings) > MAX_MESH_RINGS or sum(map(len, rings)) > MAX_BUILDING_VERTICES:
                return False
            for ring in rings:
                points = np.asarray(ring, dtype=np.float64)
                if (points.ndim != 2 or points.shape[1] != 2 or not 3 <= len(points) <= MAX_MESH_RING_VERTICES
                        or not np.isfinite(points).all() or (points < 0).any()
                        or (points > (source.width - 1, source.height - 1)).any()
                        or abs(_polygon_area(points)) < 1e-8):
                    return False
                entries += len(points)
                footprint_coordinates.append(points)
                if "footprint_parts" not in building:
                    boundaries += len(points)
            outer.append(np.asarray(part["polygon"]))
        total += len(np.unique(np.concatenate(footprint_coordinates), axis=0))
        bounds = np.asarray(building["bounds_px"], dtype=np.float64)
        polygon = np.concatenate(outer)
        if bounds.shape != (4,) or not np.array_equal(bounds, [*polygon.min(axis=0), *polygon.max(axis=0)]):
            return False
        fits = [(name, building[name]) for name in ("roof_fit", "foundation_fit")]
        alternate = building["roof_fit"].get("architectural_fit")
        if alternate is not None:
            if (not isinstance(alternate, dict) or alternate.get("architectural_fit") is not None
                    or alternate.get("model") not in ("robust-plane", "continuous-two-plane", "continuous-multi-plane")):
                return False
            fits.append(("architectural_fit", alternate))
        for name, fit in fits:
            if len(fit["origin_px"]) != 2 or len(fit["scale_px"]) != 2 or len(fit["height_range"]) != 2:
                return False
            values = [*fit["origin_px"], *fit["scale_px"], *fit["height_range"]]
            if fit["model"] == GRID_MODEL and name == "roof_fit":
                grid = fit["grid"]
                if (len(grid["x"]) < 2 or len(grid["y"]) < 2
                        or len(grid["x"]) * len(grid["y"]) > MAX_GRID_VERTICES
                        or len(grid["heights"]) != len(grid["x"]) * len(grid["y"])
                        or np.any(np.diff(grid["x"]) <= 0) or np.any(np.diff(grid["y"]) <= 0)
                        or grid["x"][0] > bounds[0] or grid["y"][0] > bounds[1]
                        or grid["x"][-1] < bounds[2] or grid["y"][-1] < bounds[3]
                        or grid["x"][0] < 0 or grid["y"][0] < 0
                        or grid["x"][-1] > source.width - 1 or grid["y"][-1] > source.height - 1
                        or min(grid["heights"]) < fit["height_range"][0]
                        or max(grid["heights"]) > fit["height_range"][1]):
                    return False
                values += [*grid["x"], *grid["y"], *grid["heights"]]
            else:
                coefficients = fit["coefficients"]
                hinges = fit.get("hinges") or ([fit["hinge"]] if fit.get("hinge") is not None else [])
                if (fit["model"] not in ("robust-plane", "continuous-two-plane", "continuous-multi-plane")
                        or len(hinges) > 2 or len(coefficients) != 3 + len(hinges)
                        or (hinges and (name == "foundation_fit" or any(len(hinge) != 3 for hinge in hinges)))):
                    return False
                values += [*coefficients, *[value for hinge in hinges for value in hinge]]
            if (not np.isfinite(values).all() or min(fit["scale_px"]) <= 0
                    or fit["height_range"][0] > fit["height_range"][1]):
                return False
    return total <= MAX_MESH_VERTICES and entries <= MAX_FOOTPRINT_COORDINATES and boundaries <= MAX_BOUNDARY_EDGES


def _derived_source(source: SceneSource, revision: str, surface: np.ndarray, metadata: dict, objects: dict,
                    terrain: np.ndarray, buildings: dict, canopy: np.ndarray, trees: dict) -> SceneSource:
    info = {**source.source, "representation": "structured", "calibrated": False,
            "source_calibrated": source.source["calibrated"],
            "label": "Structured derived visualization — " + source.source["label"],
            "warnings": list(dict.fromkeys(source.source["warnings"] + metadata["warnings"])),
            "reconstruction": metadata}
    surface.setflags(write=False)
    terrain.setflags(write=False)
    canopy.setflags(write=False)
    return SceneSource(source.row.copy(), {**source.metadata, "reconstruction": metadata}, revision, source.signature,
                       surface, source.rgb, info, source.georef.copy(), source.height_path, objects=objects,
                       terrain_surface=terrain, buildings=buildings, canopy_mask=canopy, trees=trees)


@contextmanager
def open_structured(source: SceneSource, *, local_ground=False):
    plan = semantic_model.plan_for(source)
    revision = _revision(source, plan, local_ground=local_ground)
    key = (source.row["id"], revision)
    with _lock:
        if key in _cache:
            _cache.move_to_end(key)
            yield _cache[key]
            return
    if not _preparation_lock.acquire(blocking=False):
        raise HTTPException(503, "Structured preparation is busy; surface view remains available",
                            headers={"Retry-After": "2"})
    try:
        directory = CACHE_ROOT / source.row["id"] / revision
        cached = _load_disk(directory, source, plan)
        if cached is None:
            semantics = semantic_model.predict(source, plan)
            identified = identify_trees(source, semantics)
            surface, metadata, objects, terrain, buildings = reconstruct(source, semantics, trees=identified, local_ground=local_ground)
            trees = _save_disk(directory, source, plan, surface, metadata, objects, semantics, terrain, buildings, identified)
            canopy = identified.mask
        else:
            surface, metadata, objects, terrain, buildings, canopy, trees = cached
        derived = _derived_source(source, revision, surface, metadata, objects, terrain, buildings, canopy, trees)
        with _lock:
            while _cache and (len(_cache) >= MAX_CACHE_SCENES or
                              sum(value.cache_bytes for value in _cache.values()) + derived.cache_bytes > MAX_CACHE_BYTES):
                _cache.popitem(last=False)
            if derived.cache_bytes <= MAX_CACHE_BYTES:
                _cache[key] = derived
    finally:
        _preparation_lock.release()
    # Cached tiles are a normal parallel browser workload, not another expensive
    # model invocation. Serialize cache leases rather than rejecting them as busy.
    with _lock:
        yield derived


def clear_cache():
    with _lock:
        _cache.clear()
