"""Bounded display footprints; original semantic masks remain unchanged."""
import math

import numpy as np
from scipy.spatial import ConvexHull, QhullError

from backend.services.scene_stream import _contour_rings, _polygon_area, _simple_polygon, _simplify

MAX_BOUNDARY_SHIFT_PX = 1.0
MIN_MASK_IOU = 0.98


def inside_ring(points: np.ndarray, ring: np.ndarray) -> np.ndarray:
    inside = np.zeros(len(points), bool)
    boundary = np.zeros(len(points), bool)
    x, y = points.T
    for a, b in zip(ring, np.roll(ring, -1, axis=0)):
        dx, dy = b - a
        cross = (x - a[0]) * dy - (y - a[1]) * dx
        boundary |= ((np.abs(cross) < 1e-8)
                     & (x >= min(a[0], b[0]) - 1e-8) & (x <= max(a[0], b[0]) + 1e-8)
                     & (y >= min(a[1], b[1]) - 1e-8) & (y <= max(a[1], b[1]) + 1e-8))
        if dy:
            inside ^= ((a[1] > y) != (b[1] > y)) & (x < a[0] + (y - a[1]) * dx / dy)
    return inside | boundary


def boundary_distance(points, ring):
    a = ring
    delta = np.roll(ring, -1, axis=0) - a
    squared = np.sum(delta * delta, axis=1)
    difference = points[:, None, :] - a
    fraction = np.clip(np.sum(difference * delta, axis=2) / np.maximum(squared, 1e-12), 0, 1)
    nearest = difference - fraction[..., None] * delta
    return np.sqrt(np.min(np.sum(nearest * nearest, axis=2), axis=1))


def _rectify(ring):
    edges = np.roll(ring, -1, axis=0) - ring
    lengths = np.linalg.norm(edges, axis=1)
    angles = np.arctan2(edges[:, 1], edges[:, 0])
    dominant = np.sum(lengths * np.exp(4j * angles)) / lengths.sum()
    if abs(dominant) < 0.85:
        return ring
    angle = np.angle(dominant) / 4
    snapped = angle + np.rint((angles - angle) / (math.pi / 2)) * (math.pi / 2)
    if np.any(np.abs(np.sin(angles - snapped)) > math.sin(math.radians(8))):
        return ring
    normals = np.column_stack((-np.sin(snapped), np.cos(snapped)))
    midpoint = (ring + np.roll(ring, -1, axis=0)) / 2
    offsets = np.sum(normals * midpoint, axis=1)
    result = []
    for i in range(len(ring)):
        matrix = normals[[i - 1, i]]
        if abs(np.linalg.det(matrix)) < 1e-8:
            return ring
        result.append(np.linalg.solve(matrix, offsets[[i - 1, i]]))
    return np.asarray(result)

def _clip_bounds(ring, low, high):
    for axis, limit, sign in ((0, low[0], 1), (0, high[0], -1), (1, low[1], 1), (1, high[1], -1)):
        result = []
        for a, b in zip(ring, np.roll(ring, -1, axis=0)):
            da, db = sign * (a[axis] - limit), sign * (b[axis] - limit)
            if da >= -1e-9:
                result.append(a)
            if da * db < 0:
                result.append(a + (b - a) * da / (da - db))
        if len(result) < 3:
            return np.empty((0, 2))
        ring = np.asarray(result)
    return ring


def _rectangle_candidates(ring):
    try:
        hull = ring[ConvexHull(ring).vertices]
    except QhullError:
        return []
    delta = np.roll(hull, -1, axis=0) - hull
    angles = np.unique(np.mod(np.arctan2(delta[:, 1], delta[:, 0]), math.pi / 2))
    best = None
    for angle in angles:
        axes = np.array([[math.cos(angle), math.sin(angle)], [-math.sin(angle), math.cos(angle)]])
        rotated = ring @ axes.T
        low, high = rotated.min(axis=0), rotated.max(axis=0)
        area = float(np.prod(high - low))
        if best is None or area < best[0]:
            best = area, low, high, axes
    _, low, high, axes = best
    result = []
    for inset in (0, 0.25, 0.5):
        a, b = low + inset, high - inset
        if np.any(b <= a):
            continue
        rectangle = np.array([[a[0], a[1]], [b[0], a[1]], [b[0], b[1]], [a[0], b[1]]]) @ axes
        result.append(_clip_bounds(rectangle, ring.min(axis=0), ring.max(axis=0)))
    return result


def _rings_intersect(first, second):
    a, b = first[:, None, :], np.roll(first, -1, axis=0)[:, None, :]
    c, d = second[None, :, :], np.roll(second, -1, axis=0)[None, :, :]
    cross = lambda p, q: p[..., 0] * q[..., 1] - p[..., 1] * q[..., 0]
    boxes = np.all(np.maximum(np.minimum(a, b), np.minimum(c, d)) <=
                   np.minimum(np.maximum(a, b), np.maximum(c, d)) + 1e-8, axis=2)
    return bool(np.any(boxes & (cross(b - a, c - a) * cross(b - a, d - a) <= 1e-12)
                       & (cross(d - c, a - c) * cross(d - c, b - c) <= 1e-12)))


def vector_footprint(occupied, region, width, height, *, max_rings=64, max_vertices=256, max_total_vertices=2048):
    """Return one topology-preserving vector footprint, or retain the exact path."""
    try:
        rings = _contour_rings(occupied)
    except OverflowError:
        return None
    if not rings or len(rings) > max_rings:
        return None
    rings.sort(key=lambda ring: -abs(_polygon_area(ring)))
    origin = np.array([region[1].start, region[0].start])
    rings = [np.clip(ring + origin, (0, 0), (width - 1, height - 1)) for ring in rings]
    if any((_polygon_area(ring) > 0) != (index == 0) for index, ring in enumerate(rings)):
        return None
    if any(not _simple_polygon(hole, max_vertices=max_vertices) for hole in rings[1:]):
        return None
    outer = rings[0]
    yy, xx = np.indices(occupied.shape)
    pixels = np.column_stack((xx.ravel() + origin[0], yy.ravel() + origin[1]))
    holes = np.zeros(len(pixels), bool)
    for hole in rings[1:]:
        holes |= inside_ring(pixels, hole)
    original = occupied.ravel()
    attempts = [(rectangle, True) for rectangle in _rectangle_candidates(outer)]
    for epsilon in (0.95, 0.7, 0.45):
        simplified = _simplify(outer, epsilon)
        rectified = _rectify(simplified)
        attempts.extend(((rectified, not np.allclose(rectified, simplified)), (simplified, False)))
    for candidate, rectified in attempts:
        if (not _simple_polygon(candidate, max_vertices=max_vertices)
                or _polygon_area(candidate) <= 0
                or np.any(candidate < outer.min(axis=0) - 1e-7)
                or np.any(candidate > outer.max(axis=0) + 1e-7)
                or any(not inside_ring(hole, candidate).all() for hole in rings[1:])):
            continue
        candidate = np.round(np.clip(candidate, outer.min(axis=0), outer.max(axis=0)), 8)
        if (len(candidate) + sum(map(len, rings[1:])) > max_total_vertices
                or any(_rings_intersect(hole, candidate) for hole in rings[1:])):
            continue
        maximum = max(float(boundary_distance(outer, candidate).max()),
                      float(boundary_distance(candidate, outer).max()))
        if maximum > MAX_BOUNDARY_SHIFT_PX + 1e-7:
            continue
        displayed = inside_ring(pixels, candidate) & ~holes
        union = np.count_nonzero(original | displayed)
        iou = np.count_nonzero(original & displayed) / union if union else 0
        if iou < MIN_MASK_IOU:
            continue
        return [candidate, *rings[1:]], {
            "method": "bounded-vector-footprint",
            "original_vertices": sum(map(len, rings)),
            "display_vertices": len(candidate) + sum(map(len, rings[1:])),
            "max_boundary_shift_px": maximum,
            "minimum_mask_iou": MIN_MASK_IOU,
            "source_mask_iou": float(iou),
            "rectified": bool(rectified),
            "holes": "Original courtyard rings retained",
            "meaning": "Display fit to the predicted mask, not surveyed footprint accuracy",
        }
    return None
