"""Revisioned height/ground/colour tiles, building assets and outline annotations."""
from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import threading
from pathlib import Path

import numpy as np
from fastapi import HTTPException
from PIL import Image
from scipy import ndimage

from backend.services.scene_source import DATA_ROOT, SceneSource, bilinear

SEGMENTS = 64
BORDER = 1
HEIGHT_SAMPLES = 67
COLOR_INTERIOR = 256
CACHE_ROOT = DATA_ROOT / "scene-stream"
MAX_DISK_BYTES = 256 * 1024 * 1024
MAX_DISK_REVISIONS = 8
MAX_OBJECTS = 2048
MAX_VERTICES = 64
EXTRACTION_SIDE = 1024
MAX_CONTOUR_EDGES = 8192
MAX_OBJECT_WORK_PIXELS = 8 * EXTRACTION_SIDE ** 2
MAX_JSON_BYTES = 4 * 1024 * 1024
MAX_COLOR_BYTES = 1024 * 1024
MAX_MESH_RING_VERTICES = 256
MAX_MESH_RINGS = 64
MAX_MESH_VERTICES = 32_768
MAX_MESH_BUILDINGS = 512
_disk_state = {"root": None, "bytes": 0, "revisions": set()}
_tile_cache_lock = threading.RLock()


def tile_bounds(z: int, x: int, y: int) -> tuple:
    n = 1 << z
    return x / n, y / n, (x + 1) / n, (y + 1) / n


def max_level(source: SceneSource) -> int:
    return max(0, math.ceil(math.log2(max(source.width - 1, source.height - 1) / SEGMENTS)))


def validate_tile(source: SceneSource, revision: str, z: int, x: int, y: int):
    if revision != source.revision:
        raise HTTPException(409, "Scene assets changed; reload the stream manifest")
    if z < 0 or z > max_level(source) or x < 0 or y < 0 or x >= 1 << z or y >= 1 << z:
        raise HTTPException(404, "Tile does not exist")


def _ground_surface(source: SceneSource) -> np.ndarray:
    if (source.source.get("representation") not in ("structured", "terrain", "canopy")
            or source.terrain_surface is None or source.buildings is None):
        raise HTTPException(503, "Structured ground/building assets are unavailable; surface view remains available")
    return source.terrain_surface


def _canopy_available(source: SceneSource) -> bool:
    return (source.source.get("representation") in ("structured", "canopy") and source.canopy_mask is not None
            and source.trees is not None and source.trees.get("summary", {}).get("status") == "available")


def height_grid(source: SceneSource, bounds: tuple, *, gutter: bool = True, ground: bool = False,
                agl: bool = False, canopy: bool = False, canopy_lower: bool = False) -> np.ndarray:
    u0, v0, u1, v1 = bounds
    ticks = np.arange(-1, 66) if gutter else np.arange(65)
    xs = (u0 + ticks / SEGMENTS * (u1 - u0)) * (source.width - 1)
    ys = (v0 + ticks / SEGMENTS * (v1 - v0)) * (source.height - 1)
    if agl and source.agl is None:
        raise HTTPException(404, "An original AGL prediction is unavailable for this source")
    if (canopy or canopy_lower) and source.canopy_surface is None:
        raise HTTPException(404, "A canopy upper surface is unavailable for this source")
    if canopy or canopy_lower:
        from backend.services.canopy_view import display_heights
        values = display_heights(source, lower=canopy_lower)
    else:
        values = source.agl if agl else _ground_surface(source) if ground else source.surface
    return bilinear(values, xs, ys).astype("<f4")


def _height_error(source: SceneSource, bounds: tuple, grid: np.ndarray, *, ground: bool = False,
                  canopy: bool = False) -> tuple:
    u0, v0, u1, v1 = bounds
    x0, x1 = u0 * (source.width - 1), u1 * (source.width - 1)
    y0, y1 = v0 * (source.height - 1), v1 * (source.height - 1)
    # Both bilinear surfaces have extrema of their difference at intersections of
    # their grid lines. Include source AND coarse grid lines, not a sampled statistic.
    xs = np.unique(np.concatenate((np.arange(math.ceil(x0), math.floor(x1) + 1), np.linspace(x0, x1, 65))))
    ys = np.unique(np.concatenate((np.arange(math.ceil(y0), math.floor(y1) + 1), np.linspace(y0, y1, 65))))
    gx = (xs - x0) / (x1 - x0) * SEGMENTS
    error, low, high = 0.0, math.inf, -math.inf
    for offset in range(0, len(ys), 64):
        sy = ys[offset:offset + 64]
        if canopy:
            from backend.services.canopy_view import display_heights
            values = display_heights(source)
        else:
            values = _ground_surface(source) if ground else source.surface
        native = bilinear(values, xs, sy)
        coarse = bilinear(grid, gx, (sy - y0) / (y1 - y0) * SEGMENTS)
        error = max(error, float(np.max(np.abs(native - coarse))))
        low, high = min(low, float(native.min())), max(high, float(native.max()))
    # A triangulated grid differs from its bilinear interpolation by at most
    # one quarter of the cell's mixed second difference, for either diagonal.
    saddle = grid[:-1, :-1].astype(np.float64) - grid[1:, :-1] - grid[:-1, 1:] + grid[1:, 1:]
    error += float(np.max(np.abs(saddle))) / 4
    return low, high, error


def manifest(source: SceneSource) -> dict:
    if source.manifest is not None:
        return source.manifest
    level = max_level(source)
    view = source.source.get("representation", "surface")
    structured = view in ("structured", "terrain", "canopy")
    reconstruction = source.source.get("reconstruction")
    original_range = (reconstruction["original_height_range"] if reconstruction
                      else [float(source.surface.min()), float(source.surface.max())])
    prediction_reference = source.source.get("prediction_reference", {})
    prediction_range = prediction_reference.get("height_range", original_range)
    prediction_revision = reconstruction["source_revision"] if reconstruction else source.revision
    terrain = _ground_surface(source) if structured else source.surface
    tiles = []
    by_id = {}
    for z in range(level + 1):
        for y in range(1 << z):
            for x in range(1 << z):
                bounds = tile_bounds(z, x, y)
                grid = height_grid(source, bounds, gutter=False, ground=structured)
                low, high, error = _height_error(source, bounds, grid, ground=structured)
                if structured:
                    composite = height_grid(source, bounds, gutter=False)
                    composite_low, composite_high, composite_error = _height_error(source, bounds, composite)
                    low, high, error = min(low, composite_low), max(high, composite_high), max(error, composite_error)
                    for building in _intersecting_buildings(source, bounds):
                        low = min(low, building["foundation_fit"]["height_range"][0], building["roof_fit"]["height_range"][0])
                        high = max(high, building["foundation_fit"]["height_range"][1], building["roof_fit"]["height_range"][1])
                if source.canopy_surface is not None:
                    u0, v0, u1, v1 = bounds
                    region = np.s_[math.floor(v0 * (source.height - 1)):math.ceil(v1 * (source.height - 1)) + 1,
                                   math.floor(u0 * (source.width - 1)):math.ceil(u1 * (source.width - 1)) + 1]
                    canopy_values = source.canopy_surface[region][source.canopy_mask[region] == 1]
                    if canopy_values.size:
                        high = max(high, float(canopy_values.max()))
                    canopy_grid = height_grid(source, bounds, gutter=False, canopy=True)
                    _, _, canopy_error = _height_error(source, bounds, canopy_grid, canopy=True)
                    error = max(error, canopy_error)
                canopy_bounds = None
                if view == "canopy":
                    from backend.services.canopy_view import canopy_tile_bounds
                    canopy_bounds = canopy_tile_bounds(source, z, x, y)
                    if canopy_bounds["min_height"] is not None:
                        low = min(low, canopy_bounds["min_height"])
                    if canopy_bounds["max_height"] is not None:
                        high = max(high, canopy_bounds["max_height"])
                tile_id = f"{z}/{x}/{y}"
                prefix = f"/api/scenes/{source.row['id']}/stream/{source.revision}/{tile_id}"
                color_size = color_dimensions(source, bounds)
                item = {"id": tile_id, "z": z, "x": x, "y": y, "bounds": list(bounds),
                        "min_height": low, "max_height": high, "error": error,
                        "children": ([f"{z + 1}/{2 * x + dx}/{2 * y + dy}" for dy in (0, 1) for dx in (0, 1)]
                                     if z < level else []),
                        "height_url": prefix + "/height.bin?view=" + source.source.get("representation", "surface"),
                        "color_url": prefix + "/color.jpg?view=" + source.source.get("representation", "surface"),
                        "objects_url": prefix + "/objects.json?view=" + source.source.get("representation", "surface"),
                        "prediction_url": f"/api/scenes/{source.row['id']}/stream/{prediction_revision}/{tile_id}/"
                                          f"{prediction_reference.get('asset', 'height.bin')}?view=surface",
                        "color_size": list(color_size)}
                if structured:
                    item.update(ground_url=prefix + "/ground.bin?view=" + view,
                                meshes_url=prefix + "/meshes.json?view=" + view)
                if _canopy_available(source):
                    item.update(canopy_url=prefix + "/canopy.png?view=" + view,
                                crowns_url=prefix + "/crowns.json?view=" + view)
                if view == "canopy":
                    from backend.services.canopy_view import SAMPLING_SIDE, support_layout
                    item.update(foliage_url=prefix + "/foliage.json?view=canopy", canopy_sampling_side=SAMPLING_SIDE,
                                canopy_color_url=prefix + "/foliage.jpg?view=canopy",
                                canopy_bounds_px=canopy_bounds["bounds_px"],
                                canopy_height_url=prefix + "/canopy-height.bin?view=canopy",
                                canopy_base_url=prefix + "/canopy-base.bin?view=canopy",
                                canopy_shell_url=prefix + "/canopy-shell.json?view=canopy",
                                canopy_support_url=prefix + "/canopy-support.bin?view=canopy",
                                canopy_support=support_layout(source, bounds))
                tiles.append(item)
                by_id[tile_id] = item
    for tile in reversed(tiles):
        tile["error"] = max([tile["error"]] + [by_id[child]["error"] for child in tile["children"]])
    low, high = min(float(source.surface.min()), float(terrain.min())), max(float(source.surface.max()), float(terrain.max()))
    if structured:
        low, high = min(low, tiles[0]["min_height"]), max(high, tiles[0]["max_height"])
    reference_low, reference_high = original_range
    metric_scale = source.source["units"] == "m" and source.source["gsd_m"] is not None
    if metric_scale:
        scale = 100 / ((source.width - 1) * source.source["gsd_m"])
        scale_mode = "metric"
        scale_label = "Metric aspect from the declared ground sampling distance."
    elif source.source["units"] == "m":
        scale = 100 / (source.width - 1)
        scale_mode = "pixel-relative"
        scale_label = "Unknown GSD: one native metre and one source pixel have equal display spacing, not a metric aspect ratio. No height-range amplification."
    else:
        scale = 12 / (reference_high - reference_low) if reference_high - reference_low > 1e-6 else 1.0
        scale_mode = "visual-relative"
        scale_label = "Unitless source: height range is normalized for display, not physical elevation."
    if not math.isfinite(scale) or scale <= 0:
        raise HTTPException(422, "Height/GSD metadata cannot be represented at the scene's world scale")
    source.manifest = {
        "version": 1, "scene_id": source.row["id"], "revision": source.revision,
        "source": source.source,
        "world": {"width": 100, "depth": 100 * (source.height - 1) / (source.width - 1),
                  "height_offset": reference_low, "height_scale": scale,
                  "height_scale_mode": scale_mode, "height_scale_label": scale_label},
        "prediction": {"source_revision": prediction_revision, "height_range": list(prediction_range),
                       "product": prediction_reference.get("product", source.source["product"]), "units": source.source["units"],
                       "meaning": "Original AGL prediction when available, otherwise the supplied source surface; independent of terrain fusion and object geometry."},
        "segments": SEGMENTS, "border": BORDER, "height_samples": HEIGHT_SAMPLES,
        "max_level": level, "height_range": [low, high], "tiles": tiles,
        "error_metric": "Conservative native-height bound: bilinear source/grid residual plus triangulation error; monotone over children.",
        "limits": {"max_source_pixels": 4_194_304, "max_source_side": 4096,
                   "max_objects": MAX_OBJECTS, "max_polygon_vertices": MAX_VERTICES},
    }
    if structured:
        source.manifest["limits"].update(max_mesh_buildings=MAX_MESH_BUILDINGS,
                                          max_mesh_ring_vertices=MAX_MESH_RING_VERTICES,
                                          max_mesh_rings=MAX_MESH_RINGS, max_mesh_vertices=MAX_MESH_VERTICES,
                                          max_mesh_json_bytes=MAX_JSON_BYTES)
    if reconstruction:
        source.manifest["reconstruction"] = reconstruction
    return source.manifest


def color_dimensions(source: SceneSource, bounds: tuple) -> tuple[int, int]:
    u0, v0, u1, v1 = bounds
    return (min(COLOR_INTERIOR, max(2, math.floor((u1 - u0) * (source.width - 1)) + 1)) + 2,
            min(COLOR_INTERIOR, max(2, math.floor((v1 - v0) * (source.height - 1)) + 1)) + 2)


def color_image(source: SceneSource, bounds: tuple, *, canopy: bool = False) -> Image.Image:
    u0, v0, u1, v1 = bounds
    width, height = color_dimensions(source, bounds)
    x0, x1 = u0 * (source.width - 1), u1 * (source.width - 1)
    y0, y1 = v0 * (source.height - 1), v1 * (source.height - 1)
    dx, dy = (x1 - x0) / (width - 3), (y1 - y0) / (height - 3)
    left, top = math.floor(x0 - 4 * dx), math.floor(y0 - 4 * dy)
    right, bottom = math.ceil(x1 + 4 * dx) + 1, math.ceil(y1 + 4 * dy) + 1
    if canopy:
        if not _canopy_available(source):
            raise HTTPException(404, "Tree-specific evidence is unavailable for this source")
        mask = source.canopy_mask[max(0, top):min(source.height, bottom), max(0, left):min(source.width, right)]
        crop = np.stack((mask == 1, mask == 2, np.zeros(mask.shape, bool)), axis=-1).astype(np.uint8) * 255
    else:
        crop = source.rgb[max(0, top):min(source.height, bottom), max(0, left):min(source.width, right)]
    crop = np.pad(crop, ((max(0, -top), max(0, bottom - source.height)),
                         (max(0, -left), max(0, right - source.width)), (0, 0)), mode="edge")
    # Pillow box coordinates are pixel-edge coordinates. Offset +0.5 preserves
    # our pixel-center convention while LANCZOS supplies antialiased overviews.
    box = (x0 - 1.5 * dx + 0.5 - left, y0 - 1.5 * dy + 0.5 - top,
           x1 + 1.5 * dx + 0.5 - left, y1 + 1.5 * dy + 0.5 - top)
    # Evidence channels represent fractional pixel coverage, never sRGB colour
    # or interpolated class IDs. BOX avoids ringing that invents edge evidence.
    return Image.fromarray(crop).resize((width, height),
                                       Image.Resampling.BOX if canopy else Image.Resampling.LANCZOS, box=box)


def _simple_polygon(points: np.ndarray, *, max_vertices: int = MAX_VERTICES) -> bool:
    if len(points) < 3 or len(points) > max_vertices or not np.isfinite(points).all():
        return False
    if len(np.unique(points, axis=0)) != len(points):
        return False
    def cross(a, b, c):
        d, e = b - a, c - a
        return float(d[0] * e[1] - d[1] * e[0])
    for i in range(len(points)):
        a, b = points[i], points[(i + 1) % len(points)]
        for j in range(i + 2, len(points)):
            if (j + 1) % len(points) == i:
                continue
            c, d = points[j], points[(j + 1) % len(points)]
            c1, c2, c3, c4 = cross(a, b, c), cross(a, b, d), cross(c, d, a), cross(c, d, b)
            if c1 * c2 <= 0 and c3 * c4 <= 0 and (
                max(min(a[0], b[0]), min(c[0], d[0])) <= min(max(a[0], b[0]), max(c[0], d[0]))
                and max(min(a[1], b[1]), min(c[1], d[1])) <= min(max(a[1], b[1]), max(c[1], d[1]))
            ):
                return False
    return True


def _polygon_area(points: np.ndarray) -> float:
    other = np.roll(points, -1, axis=0)
    return float(np.sum(points[:, 0] * other[:, 1] - other[:, 0] * points[:, 1]) / 2)


def _contour_rings(mask: np.ndarray, *, max_edges=MAX_CONTOUR_EDGES) -> list[np.ndarray]:
    """Trace bounded pixel-edge rings, preserving irregular outlines and holes."""
    padded = np.pad(mask, 1)
    edges = {}
    sides = (
        (padded[:-2, 1:-1], (0, 0), (1, 0)),
        (padded[1:-1, 2:], (1, 0), (1, 1)),
        (padded[2:, 1:-1], (1, 1), (0, 1)),
        (padded[1:-1, :-2], (0, 1), (0, 0)),
    )
    if sum(np.count_nonzero(mask & ~neighbor) for neighbor, _, _ in sides) > max_edges:
        raise OverflowError("Contour exceeds the extraction work budget")
    for neighbor, a, b in sides:
        for y, x in zip(*np.nonzero(mask & ~neighbor)):
            start, end = (int(x) + a[0], int(y) + a[1]), (int(x) + b[0], int(y) + b[1])
            edges.setdefault(start, []).append(end)
    rings = []
    while edges:
        start = next(iter(edges))
        current, ring = start, [start]
        while current in edges:
            destinations = edges[current]
            end = destinations.pop()
            if not destinations:
                del edges[current]
            if end == start:
                break
            ring.append(end)
            current = end
        if len(ring) >= 3 and end == start:
            points = np.asarray(ring, dtype=np.float64) - 0.5
            previous, following = np.roll(points, 1, axis=0), np.roll(points, -1, axis=0)
            before, after = points - previous, following - points
            bends = before[:, 0] * after[:, 1] != before[:, 1] * after[:, 0]
            rings.append(points[bends])
    return rings


def _outline(mask: np.ndarray) -> np.ndarray:
    rings = _contour_rings(mask)
    return max(rings, key=lambda points: abs(_polygon_area(points))) if rings else np.empty((0, 2))


def _simplify(points: np.ndarray, epsilon: float) -> np.ndarray:
    if len(points) <= 3:
        return points
    closed = np.concatenate((points, points[:1]))
    keep, pending = {0, len(points)}, [(0, len(points))]
    while pending:
        start, end = pending.pop()
        if end - start < 2:
            continue
        delta = closed[end] - closed[start]
        distances = closed[start + 1:end] - closed[start]
        norm = float(np.linalg.norm(delta))
        distance = (np.abs(distances[:, 0] * delta[1] - distances[:, 1] * delta[0]) / norm
                    if norm else np.linalg.norm(distances, axis=1))
        index = int(np.argmax(distance))
        if distance[index] > epsilon:
            split = start + index + 1
            keep.add(split)
            pending.extend(((start, split), (split, end)))
    return closed[sorted(keep)[:-1]]


def extract_objects(source: SceneSource) -> dict:
    if source.objects is not None:
        return source.objects
    if source.source.get("representation") in ("structured", "terrain", "canopy"):
        raise HTTPException(503, "Structured semantic outlines are unavailable; no heuristic objects were substituted")
    factor = min(1.0, EXTRACTION_SIDE / max(source.width, source.height))
    width, height = max(2, round(source.width * factor)), max(2, round(source.height * factor))
    xs, ys = np.linspace(0, source.width - 1, width), np.linspace(0, source.height - 1, height)
    surface = bilinear(source.surface, xs, ys).astype(np.float32)
    rgb = np.asarray(Image.fromarray(source.rgb).resize((width, height), Image.Resampling.BOX), dtype=np.float32)
    agl = bilinear(source.agl, xs, ys).astype(np.float32) if source.agl is not None else None
    kernel_size = min(65, max(5, int(min(width, height) / 16) | 1))
    ground = surface - agl if agl is not None else ndimage.grey_opening(surface, size=(kernel_size, kernel_size))
    relief = np.maximum(0, surface - ground)
    threshold = max(float(np.percentile(relief, 99)) * 0.12, float(np.ptp(surface)) * 0.015, 1e-6)
    raised = relief > threshold
    green = (rgb[:, :, 1] > rgb[:, :, 0] * 1.06 + 5) & (rgb[:, :, 1] > rgb[:, :, 2] * 1.04 + 5)
    objects, rejected, truncated = [], 0, False
    candidates = []
    for kind, mask in (("building", raised & ~green), ("vegetation", raised & green)):
        labels, _ = ndimage.label(mask)
        counts = np.bincount(labels.ravel())
        eligible = np.flatnonzero((counts >= 4) & (counts <= width * height * 0.25))
        eligible = eligible[eligible != 0]
        if not len(eligible):
            continue
        if len(eligible) > MAX_OBJECTS * 2:
            truncated = True
            eligible = eligible[np.argsort(-counts[eligible], kind="stable")[:MAX_OBJECTS * 2]]
        remap = np.zeros(len(counts), dtype=np.int32)
        remap[eligible] = np.arange(1, len(eligible) + 1)
        selected = remap[labels]
        for index, region in enumerate(ndimage.find_objects(selected), start=1):
            candidates.append((int(counts[eligible[index - 1]]), kind, selected, index, region))
    candidates.sort(key=lambda item: (-item[0], item[1], item[4][0].start, item[4][1].start))
    if len(candidates) > MAX_OBJECTS * 2:
        truncated = True
        candidates = candidates[:MAX_OBJECTS * 2]
    sx, sy = (source.width - 1) / (width - 1), (source.height - 1) / (height - 1)
    work_pixels = 0
    for _, kind, labels, index, region in candidates:
        work_pixels += (region[0].stop - region[0].start) * (region[1].stop - region[1].start)
        if work_pixels > MAX_OBJECT_WORK_PIXELS:
            truncated = True
            break
        occupied = labels[region] == index
        try:
            points = _simplify(_outline(occupied), 0.7)
        except OverflowError:
            truncated = True
            rejected += 1
            continue
        if len(points) > MAX_VERTICES:
            points = _simplify(points, 2.0)
        if len(points) > MAX_VERTICES:
            truncated = True
        points += (region[1].start, region[0].start)
        polygon = np.clip(points, (0, 0), (width - 1, height - 1)) * (sx, sy)
        if not _simple_polygon(polygon):
            rejected += 1
            continue
        values = surface[region][occupied]
        bases = ground[region][occupied]
        top, base = float(np.percentile(values, 90)), float(np.median(bases))
        if top <= base or not math.isfinite(top - base):
            rejected += 1
            continue
        area = _polygon_area(polygon)
        if abs(area) <= 1e-8:
            rejected += 1
            continue
        other = np.roll(polygon, -1, axis=0)
        cross = polygon[:, 0] * other[:, 1] - other[:, 0] * polygon[:, 1]
        centroid = [float(np.sum((polygon[:, axis] + other[:, axis]) * cross) / (6 * area)) for axis in (0, 1)]
        coordinates = [[round(float(a), 4), round(float(b), 4)] for a, b in polygon]
        object_id = hashlib.sha256(json.dumps([kind, coordinates], separators=(",", ":")).encode()).hexdigest()[:20]
        objects.append({"id": object_id, "kind": kind, "polygon": coordinates,
                        "base_height": base, "top_height": top, "centroid": centroid,
                        "label": f"Approximate {kind} footprint from height/RGB segmentation", "estimated": True})
        if len(objects) >= MAX_OBJECTS:
            truncated = len(candidates) > len(objects) or truncated
            break
    source.objects = {
        "objects": objects, "units": source.source["units"], "estimated": True, "truncated": truncated,
        "rejected_polygons": rejected, "extraction_size": [width, height],
        "method": "Deterministic elevated-region/RGB contours; outer polygons, not semantic detection.",
        "height_method": "90th-percentile sampled surface; median surface-minus-AGL or morphological ground estimate.",
        "warnings": ["Approximate outer footprints may omit courtyards or merge adjoining objects; not surveyed geometry.",
                     "Regions below four sampling pixels or above 25% of the scene area are excluded as ambiguous."],
    }
    return source.objects


def objects_for_tile(source: SceneSource, z: int, x: int, y: int) -> dict:
    extracted = extract_objects(source)
    count = 1 << z
    objects = []
    for item in extracted["objects"]:
        cx, cy = item["centroid"]
        tx = min(count - 1, math.floor(cx / (source.width - 1) * count))
        ty = min(count - 1, math.floor(cy / (source.height - 1) * count))
        if (tx, ty) == (x, y):
            objects.append(item)
    return {**extracted, "scene_id": source.row["id"], "revision": source.revision,
            "tile_id": f"{z}/{x}/{y}", "objects": objects}


def _intersecting_buildings(source: SceneSource, bounds: tuple):
    _ground_surface(source)
    u0, v0, u1, v1 = bounds
    left, right = u0 * (source.width - 1), u1 * (source.width - 1)
    top, bottom = v0 * (source.height - 1), v1 * (source.height - 1)
    for building in source.buildings["objects"]:
        x0, y0, x1, y1 = building["bounds_px"]
        if x0 <= right and x1 >= left and y0 <= bottom and y1 >= top:
            yield building


def meshes_for_tile(source: SceneSource, z: int, x: int, y: int) -> dict:
    buildings = list(_intersecting_buildings(source, tile_bounds(z, x, y)))
    return {**source.buildings, "version": 1, "representation": "building-meshes",
            "scene_id": source.row["id"], "revision": source.revision,
            "tile_id": f"{z}/{x}/{y}", "objects": buildings}


def crowns_for_tile(source: SceneSource, z: int, x: int, y: int) -> dict:
    if not _canopy_available(source):
        raise HTTPException(404, "Tree-specific evidence is unavailable for this source")
    count = 1 << z
    crowns = []
    for crown in source.trees["crowns"]:
        cx, cy = crown["source_pixel"]
        tx = min(count - 1, math.floor(cx / (source.width - 1) * count))
        ty = min(count - 1, math.floor(cy / (source.height - 1) * count))
        if (tx, ty) == (x, y):
            crowns.append(crown)
    return {key: value for key, value in source.trees.items() if key not in ("summary", "crowns")} | {
        "scene_id": source.row["id"], "revision": source.revision, "tile_id": f"{z}/{x}/{y}", "crowns": crowns,
    }


def _prune_disk(current: Path, protected: Path | None = None) -> tuple:
    directories = [p for scene in CACHE_ROOT.iterdir() if scene.is_dir() and not scene.is_symlink()
                   for p in scene.iterdir() if p.is_dir() and not p.is_symlink()]
    entries = []
    for directory in directories:
        files = [p for p in directory.iterdir() if p.is_file()]
        entries.append((directory.stat().st_mtime_ns, sum(p.stat().st_size for p in files), directory))
    total = sum(size for _, size, _ in entries)
    remaining = len(entries)
    for _, size, directory in sorted(entries):
        if total <= MAX_DISK_BYTES and remaining <= MAX_DISK_REVISIONS:
            break
        if directory != current:
            shutil.rmtree(directory)
            if not any(directory.parent.iterdir()):
                directory.parent.rmdir()
            total -= size
            remaining -= 1
    # One unusually popular revision must not bypass the global disk limit.
    if total > MAX_DISK_BYTES:
        for path in sorted(current.iterdir(), key=lambda p: p.stat().st_mtime_ns):
            if path == protected:
                continue
            size = path.stat().st_size
            path.unlink()
            total -= size
            if total <= MAX_DISK_BYTES:
                break
    return total, {directory for _, _, directory in entries if directory.exists()}


def _track_disk(current: Path, new_bytes: int, protected: Path | None = None):
    root = str(CACHE_ROOT.resolve())
    if _disk_state["root"] != root:
        total, revisions = _prune_disk(current, protected)
        _disk_state.update(root=root, bytes=total, revisions=revisions)
        return
    _disk_state["bytes"] += new_bytes
    _disk_state["revisions"].add(current)
    if _disk_state["bytes"] > MAX_DISK_BYTES or len(_disk_state["revisions"]) > MAX_DISK_REVISIONS:
        total, revisions = _prune_disk(current, protected)
        _disk_state.update(bytes=total, revisions=revisions)


def tile_file(source: SceneSource, revision: str, z: int, x: int, y: int, kind: str) -> Path:
    with _tile_cache_lock:
        return _tile_file(source, revision, z, x, y, kind)


def tile_bytes(source: SceneSource, revision: str, z: int, x: int, y: int, kind: str) -> bytes:
    # Original and structured views have different source locks but share this
    # disk cache. The lease must cover pruning and the final byte read together.
    with _tile_cache_lock:
        return _tile_file(source, revision, z, x, y, kind).read_bytes()


def _tile_file(source: SceneSource, revision: str, z: int, x: int, y: int, kind: str) -> Path:
    validate_tile(source, revision, z, x, y)
    if kind not in ("height.bin", "ground.bin", "agl.bin", "canopy-height.bin", "canopy-base.bin", "canopy-shell.json", "canopy-support.bin",
                    "color.jpg", "foliage.jpg", "objects.json", "meshes.json", "canopy.png", "crowns.json", "foliage.json"):
        raise HTTPException(404, "Unknown tile asset")
    view = source.source.get("representation", "surface")
    if view not in ("surface", "structured", "terrain", "canopy"):
        raise HTTPException(422, "Invalid scene representation")
    if kind in ("ground.bin", "meshes.json"):
        if view not in ("structured", "terrain", "canopy"):
            raise HTTPException(404, "Building replacement assets exist only in structured or ground view")
        _ground_surface(source)
    if kind == "agl.bin" and (view != "surface" or source.agl is None):
        raise HTTPException(404, "Original AGL tiles require an aligned source prediction")
    if kind in ("canopy.png", "crowns.json") and not _canopy_available(source):
        raise HTTPException(404, "Tree-specific evidence is unavailable for this source")
    if kind in ("foliage.json", "foliage.jpg", "canopy-height.bin", "canopy-base.bin", "canopy-shell.json", "canopy-support.bin") and view != "canopy":
        raise HTTPException(404, "Separate foliage geometry exists only in canopy view")
    directory = CACHE_ROOT / source.row["id"] / f"{view}-{revision}"
    directory.mkdir(parents=True, exist_ok=True)
    if not directory.resolve().is_relative_to(CACHE_ROOT.resolve()):
        raise HTTPException(422, "Invalid tile cache directory")
    path = directory / f"{z}-{x}-{y}-{kind}"
    if path.is_symlink():
        raise HTTPException(422, "Invalid tile cache file")
    height_kinds = ("height.bin", "ground.bin", "agl.bin", "canopy-height.bin", "canopy-base.bin")
    size_limit = (HEIGHT_SAMPLES ** 2 * 4 if kind in height_kinds
                  else 4_220_000 if kind == "canopy-support.bin"
                  else MAX_COLOR_BYTES if kind in ("color.jpg", "foliage.jpg", "canopy.png") else MAX_JSON_BYTES)
    if path.is_file() and (path.stat().st_size > size_limit
                           or (kind in height_kinds and path.stat().st_size != size_limit)):
        raise HTTPException(422, "Invalid cached tile asset size")
    new_bytes = 0
    if not path.is_file():
        bounds = tile_bounds(z, x, y)
        partial = path.with_suffix(path.suffix + ".part")
        if partial.is_symlink():
            raise HTTPException(422, "Invalid tile cache file")
        try:
            if kind in height_kinds:
                partial.write_bytes(height_grid(source, bounds, ground=kind == "ground.bin", agl=kind == "agl.bin",
                                                 canopy=kind == "canopy-height.bin", canopy_lower=kind == "canopy-base.bin").tobytes())
            elif kind == "canopy-support.bin":
                from backend.services.canopy_view import support_mask
                partial.write_bytes(support_mask(source, bounds).tobytes())
            elif kind == "color.jpg":
                color_image(source, bounds).save(partial, format="JPEG", quality=88, subsampling=0)
            elif kind == "foliage.jpg":
                from backend.services.canopy_view import canopy_tile_bounds
                canopy_bounds = canopy_tile_bounds(source, z, x, y)["bounds_px"]
                expanded = tuple(value / (source.width - 1 if i % 2 == 0 else source.height - 1)
                                 for i, value in enumerate(canopy_bounds))
                color_image(source, expanded).save(partial, format="JPEG", quality=92, subsampling=0)
            elif kind == "canopy.png":
                color_image(source, bounds, canopy=True).save(partial, format="PNG")
            else:
                if kind == "canopy-shell.json":
                    from backend.services.canopy_view import shell_for_tile
                    packet = shell_for_tile(source, z, x, y)
                elif kind == "foliage.json":
                    from backend.services.canopy_view import foliage_for_tile
                    packet = foliage_for_tile(source, z, x, y)
                else:
                    packet = (meshes_for_tile(source, z, x, y) if kind == "meshes.json"
                              else crowns_for_tile(source, z, x, y) if kind == "crowns.json"
                              else objects_for_tile(source, z, x, y))
                content = json.dumps(packet, separators=(",", ":"), allow_nan=False).encode()
                if len(content) > size_limit:
                    raise HTTPException(413, "Tile metadata exceeds its bounded asset size")
                partial.write_bytes(content)
            if partial.stat().st_size > min(size_limit, MAX_DISK_BYTES):
                raise HTTPException(413, "Tile exceeds its bounded asset size")
            os.replace(partial, path)
            new_bytes = path.stat().st_size
        finally:
            partial.unlink(missing_ok=True)
    if path.stat().st_size > MAX_DISK_BYTES:
        raise HTTPException(413, "Tile asset exceeds the disk-cache budget")
    _track_disk(directory, new_bytes, path)
    return path
