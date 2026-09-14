"""Conservative source-pixel support for connected canopy display envelopes."""
from dataclasses import dataclass
import math
import sys

import numpy as np
from fastapi import HTTPException
from scipy import ndimage
from scipy.spatial import Delaunay, QhullError
from shapely import make_valid
from shapely.geometry import Polygon, box
from backend.services.scene_stream import _contour_rings, _polygon_area

SAMPLING_SIDE = 48
MAX_CLUSTER_SAMPLES = SAMPLING_SIDE ** 2
MAX_CROWNS = 512
CROWN_RADIUS_PX = 32
CROWN_DIRECTIONS = 24
MAX_SOURCE_SAMPLES = MAX_CROWNS * (1 + 2 * CROWN_DIRECTIONS) + MAX_CLUSTER_SAMPLES
MAX_TOP_TRIANGLES = MAX_CROWNS * (3 * CROWN_DIRECTIONS) + MAX_CLUSTER_SAMPLES * 2
SAMPLE_ENCODING = ["x_px", "y_px", "ground_native", "top_native", "r", "g", "b"]


def triangle_pixels(points, shape, *, margin=0.0):
    """Pixels whose *squares*, not just centres, intersect a triangle.

    Separating axes preserve even a one-pixel road/hole crossed by the edge of
    a coarse triangle. Centre-only rasterization would miss those intersections.
    """
    points = np.asarray(points, dtype=np.float64)
    low = np.maximum(0, np.ceil(points.min(axis=0) - 0.5 - margin).astype(int))
    high = np.minimum(np.array(shape[::-1]) - 1, np.floor(points.max(axis=0) + 0.5 + margin).astype(int))
    if np.any(high < low):
        return np.array([], dtype=int), np.array([], dtype=int)
    yy, xx = np.mgrid[low[1]:high[1] + 1, low[0]:high[0] + 1]
    a, b = points[1] - points[0], points[2] - points[0]
    area = a[0] * b[1] - a[1] * b[0]
    if abs(area) < 1e-8:
        return np.array([], dtype=int), np.array([], dtype=int)
    sign = 1 if area > 0 else -1
    inside = np.ones(xx.shape, dtype=bool)
    for a, b in zip(points, np.roll(points, -1, axis=0)):
        dx, dy = b - a
        cross = sign * (dx * (yy - a[1]) - dy * (xx - a[0]))
        inside &= cross >= -(0.5 + margin) * (abs(dx) + abs(dy)) - 1e-8
    return yy[inside], xx[inside]


def _area(points):
    a, b, c = points
    return int((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]))


def _supported(points, mask):
    yy, xx = triangle_pixels(points, mask.shape)
    return bool(len(xx) and mask[yy, xx].all())


def _sample_crown(candidate, candidates, valid, direction_count, agl=None):
    cx, cy = map(int, candidate["source_pixel"])
    radius = CROWN_RADIUS_PX
    x0, y0 = max(0, cx - radius), max(0, cy - radius)
    x1, y1 = min(valid.shape[1], cx + radius + 1), min(valid.shape[0], cy + radius + 1)
    allowed = valid[y0:y1, x0:x1].copy()
    if agl is not None:
        peak = float(agl[cy, cx])
        local_height = agl[y0:y1, x0:x1]
        allowed &= (local_height >= peak * 0.6) & (local_height <= peak + max(0.5, peak * 0.1))
    yy, xx = np.mgrid[y0:y1, x0:x1]
    distance = (xx - cx) ** 2 + (yy - cy) ** 2
    allowed &= distance <= radius ** 2
    # Voronoi competition only removes evidence. The subsequent connected
    # component and triangle-square tests prohibit reaching across any gap.
    for other in candidates:
        ox, oy = other["source_pixel"]
        if other["id"] == candidate["id"] or abs(ox - cx) > radius * 2 or abs(oy - cy) > radius * 2:
            continue
        competing = (xx - ox) ** 2 + (yy - oy) ** 2
        allowed &= (distance < competing) | ((distance == competing) & (candidate["id"] < other["id"]))
    components, _ = ndimage.label(allowed)
    component = components[cy - y0, cx - x0]
    if not component:
        return None
    allowed &= components == component
    center = np.array([cx - x0, cy - y0])
    angles = np.arange(direction_count) * (math.tau / direction_count)
    directions = np.column_stack((np.cos(angles), np.sin(angles)))
    radii = np.full(direction_count, 2, dtype=int)
    # Each ray ends at its first unsupported pixel; a far-side island can
    # never extend the crown through a hole or across a road.
    for i, direction in enumerate(directions):
        for r in range(2, radius + 1):
            point = center + np.rint(direction * r).astype(int)
            if (np.any(point < 0) or point[0] >= allowed.shape[1] or point[1] >= allowed.shape[0]
                    or not allowed[point[1], point[0]]):
                break
            radii[i] = r
    for _ in range(radius * 2):
        outer = center + np.rint(directions * radii[:, None]).astype(int)
        bad = [i for i in range(direction_count)
               if not _supported([center, outer[i], outer[(i + 1) % direction_count]], allowed)]
        if not bad:
            break
        shrinking = {j for i in bad for j in (i, (i + 1) % direction_count)}
        if all(radii[j] <= 2 for j in shrinking):
            return None
        for j in shrinking:
            radii[j] = max(2, radii[j] - 1)
    else:
        return None

    inner = center + np.rint((outer - center) * 0.5).astype(int)
    points, lookup = [], {}

    def vertex(point):
        value = (int(point[0] + x0), int(point[1] + y0))
        if value not in lookup:
            lookup[value] = len(points)
            points.append(value)
        return lookup[value]

    middle = vertex(center)
    outer_ids = [vertex(p) for p in outer]
    triangles = []
    for i in range(direction_count):
        j = (i + 1) % direction_count
        triangles.append([middle, outer_ids[i], outer_ids[j]])

    # Insert native observations into the already supported fan. Splitting
    # *both* incident faces on an edge avoids T-junctions when an integer-pixel
    # inner ring becomes collinear with an irregular neighbouring spoke.
    inner_ids = []
    for point in inner:
        value = (int(point[0] + x0), int(point[1] + y0))
        if value in lookup:
            inner_ids.append(lookup[value])
            continue
        containing = []
        for i, face in enumerate(triangles):
            if all(_area([points[a], points[b], value]) >= 0 for a, b in zip(face, face[1:] + face[:1])):
                containing.append(i)
        if not containing:
            inner_ids.append(None)
            continue
        index = vertex(point)
        inner_ids.append(index)
        inserted = []
        for i, face in enumerate(triangles):
            if i not in containing:
                inserted.append(face)
                continue
            for a, b in zip(face, face[1:] + face[:1]):
                if _area([points[a], points[b], value]) > 0:
                    inserted.append([a, b, index])
        triangles = inserted
    if not triangles:
        return None
    return {
        "id": candidate["id"], "source_pixel": [cx, cy], "points": points, "triangles": triangles,
        "center": middle, "branch_samples": list(dict.fromkeys(i for i in inner_ids[::max(1, direction_count // 3)]
                                                              if i is not None and i != middle))[:3],
        "bounds_px": [min(p[0] for p in points), min(p[1] for p in points),
                      max(p[0] for p in points), max(p[1] for p in points)],
    }


def _crown_proxy(candidate, candidates, valid, agl=None):
    for directions in (CROWN_DIRECTIONS, 12):
        result = _sample_crown(candidate, candidates, valid, directions, agl)
        if result is not None:
            return result
    return None


@dataclass
class CanopyField:
    crowns: list
    unresolved: np.ndarray
    cache_bytes: int
    upper: np.ndarray
    lower: np.ndarray
    patches: list


def canopy_shell_field(source, valid, agl):
    labels, _ = ndimage.label(valid)
    upper = np.zeros_like(source.surface)
    lower = np.zeros_like(source.surface)
    patches = []
    total_vertices = 0
    for index, region in enumerate(ndimage.find_objects(labels), 1):
        mask = labels[region] == index
        padded = np.pad(mask, 1)
        distance = ndimage.distance_transform_edt(padded)[1:-1, 1:-1]
        interior = mask & (distance >= min(3.0, max(1.0, float(distance.max()) * 0.4)))
        local = np.where(mask, agl[region], 0).astype(np.float32)
        weight = ndimage.gaussian_filter(interior.astype(np.float32), 1.5)
        filtered = ndimage.gaussian_filter(np.where(interior, local, 0), 1.5)
        smoothed = np.divide(filtered, weight, out=local.copy(), where=weight > 1e-5)
        nearest = ndimage.distance_transform_edt(~interior, return_distances=False, return_indices=True)
        boundary = mask & ~interior
        smoothed[boundary] = smoothed[tuple(nearest[:, boundary])]
        smoothed = np.clip(smoothed, float(local[mask].min()), float(local[mask].max()))
        upper[region][mask] = smoothed[mask]
        spacing = getattr(source, "source", {}).get("gsd_m") or 1.0
        thickness = np.minimum(smoothed * 0.35, distance * spacing * 1.2)
        lower[region][mask] = upper[region][mask] - thickness[mask]
        try:
            rings = _contour_rings(mask, max_edges=65536)
        except OverflowError as exc:
            raise HTTPException(413, "Canopy outline exceeds the bounded shell extraction budget") from exc
        rings.sort(key=lambda ring: -abs(_polygon_area(ring)))
        if not rings:
            continue
        rings = [ring + (region[1].start, region[0].start) for ring in rings]
        shape = make_valid(Polygon(rings[0], rings[1:])).simplify(1.0, preserve_topology=True)
        shape = shape.intersection(box(0, 0, source.width - 1, source.height - 1))
        pieces = [shape]
        while pieces:
            polygon = pieces.pop()
            if polygon.geom_type in ("MultiPolygon", "GeometryCollection"):
                pieces.extend(polygon.geoms)
                continue
            if polygon.geom_type != "Polygon" or polygon.area <= 1e-8:
                continue
            outer = np.asarray(polygon.exterior.coords)[:-1]
            holes = [np.asarray(ring.coords)[:-1].tolist() for ring in polygon.interiors]
            total_vertices += len(outer) + sum(map(len, holes))
            if total_vertices > 32768 or len(patches) >= 2048:
                raise HTTPException(413, "Canopy shell exceeds the source-boundary budget")
            patches.append({"polygon": outer.tolist(), "holes": holes, "bounds_px": list(polygon.bounds)})
    if valid.any():
        nearest = ndimage.distance_transform_edt(~valid, return_distances=False, return_indices=True)
        outside = ~valid
        upper[outside] = upper[tuple(nearest[:, outside])]
        lower[outside] = lower[tuple(nearest[:, outside])]
    # Extend AGL, not absolute elevations. Borrowing a neighbour's ground height
    # makes clipped/LOD-interpolated canopy sink into or rise far above slopes.
    upper += source.surface
    lower += source.surface
    upper.setflags(write=False)
    lower.setflags(write=False)
    return upper, lower, patches


def prepare_field(source):
    agl = source.canopy_surface - source.surface
    valid = ((source.canopy_mask == 1) & np.isfinite(source.canopy_surface) & np.isfinite(source.surface)
             & (agl >= 2))
    candidates = [c for c in source.trees["crowns"]
                  if valid[c["source_pixel"][1], c["source_pixel"][0]]][:MAX_CROWNS]
    candidates = sorted(candidates, key=lambda c: c["id"])
    residual = valid.copy()
    proxies = []
    for candidate in candidates:
        proxy = _crown_proxy(candidate, candidates, valid, agl)
        if proxy is None:
            continue
        x0, y0, x1, y1 = proxy["bounds_px"]
        local = np.zeros((y1 - y0 + 3, x1 - x0 + 3), bool)
        for face in proxy["triangles"]:
            points = [[proxy["points"][i][0] - x0 + 1, proxy["points"][i][1] - y0 + 1] for i in face]
            yy, xx = triangle_pixels(points, local.shape, margin=-0.5)
            local[yy, xx] = True
        # Keep a one-pixel overlap at the crown boundary. A centre-only cutout
        # would remove whole pixels covered only partly by the exact crown.
        interior = ndimage.binary_erosion(local, structure=np.ones((3, 3), bool))
        yy, xx = np.nonzero(interior)
        residual[yy + y0 - 1, xx + x0 - 1] = False
        proxies.append(proxy)
    residual.setflags(write=False)
    size = residual.nbytes

    def size_of(value):
        if isinstance(value, dict):
            return sys.getsizeof(value) + sum(size_of(k) + size_of(v) for k, v in value.items())
        if isinstance(value, (list, tuple)):
            return sys.getsizeof(value) + sum(size_of(v) for v in value)
        return sys.getsizeof(value)

    upper, lower, patches = canopy_shell_field(source, valid, agl)
    return CanopyField(proxies, residual, size + size_of(proxies) + size_of(patches) + upper.nbytes + lower.nbytes,
                       upper, lower, patches)


def cluster_topology(mask, bounds):
    """An explicitly unresolved, decimated envelope; never a set of tree seeds."""
    x0, y0, x1, y1 = bounds
    step_x = max(1, math.ceil((x1 - x0) / SAMPLING_SIDE))
    step_y = max(1, math.ceil((y1 - y0) / SAMPLING_SIDE))
    points = []
    for top in range(y0, y1, step_y):
        bottom = min(y1, top + step_y)
        for left in range(x0, x1, step_x):
            right = min(x1, left + step_x)
            yy, xx = np.nonzero(mask[top:bottom, left:right])
            if not len(xx):
                continue
            nearest = np.argmin((xx - (right - left - 1) / 2) ** 2 + (yy - (bottom - top - 1) / 2) ** 2)
            points.append((int(left + xx[nearest]), int(top + yy[nearest])))
    if len(points) < 3:
        return [], []
    points = np.asarray(points, dtype=int)
    try:
        faces = Delaunay(points).simplices
    except QhullError:
        return [], []
    triangles = []
    for face in faces:
        triangle = points[face]
        if np.any(np.ptp(triangle, axis=0) > np.array([step_x, step_y]) * 3):
            continue
        if _supported(triangle, mask):
            oriented = list(map(int, face if _area(triangle) > 0 else face[::-1]))
            start = oriented.index(min(oriented))
            triangles.append(oriented[start:] + oriented[:start])
    if not triangles:
        return [], []
    used = sorted({i for face in triangles for i in face})
    lookup = {old: new for new, old in enumerate(used)}
    return points[used].tolist(), [[lookup[i] for i in face] for face in sorted(triangles)]


def triangle_patch_count(faces):
    """Count edge-connected rendered patches, not canopy centres or trees."""
    parents = list(range(len(faces)))
    edges = {}
    count = len(faces)

    def root(index):
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    for index, face in enumerate(faces):
        for a, b in zip(face, face[1:] + face[:1]):
            edge = tuple(sorted((a, b)))
            other = edges.setdefault(edge, index)
            first, second = root(index), root(other)
            if first != second:
                parents[first] = second
                count -= 1
    return count


def observation(source, point):
    x, y = point
    return [int(x), int(y), float(source.surface[y, x]), float(source.canopy_surface[y, x]),
            *map(int, source.rgb[y, x])]
