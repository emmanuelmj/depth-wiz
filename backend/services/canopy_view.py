"""Connected, source-supported canopy envelopes, never terrain displacement."""
from collections import OrderedDict
from contextlib import contextmanager
import hashlib
import math
import threading

import numpy as np
from fastapi import HTTPException

from backend.services.canopy_geometry import (
    CROWN_DIRECTIONS, CROWN_RADIUS_PX, MAX_CLUSTER_SAMPLES, MAX_CROWNS, MAX_SOURCE_SAMPLES,
    MAX_TOP_TRIANGLES, SAMPLE_ENCODING, SAMPLING_SIDE, cluster_topology, observation, prepare_field, triangle_patch_count,
)
from backend.services.ground_view import ground_source
from backend.services.scene_source import SceneSource, ground_reference_info

ALGORITHM_VERSION = "connected-source-canopy-envelopes-v2.6"
MAX_SAMPLES = MAX_CLUSTER_SAMPLES
MAX_CACHE_BYTES = 96 * 1024 * 1024
MAX_CACHE_SCENES = 2
_lock = threading.RLock()
_cache: OrderedDict = OrderedDict()


def _field(source):
    signature = tuple((c["id"], *c["source_pixel"]) for c in source.trees["crowns"])
    if getattr(source, "_canopy_signature", None) != signature:
        previous = getattr(source, "_canopy_field", None)
        source._canopy_field = prepare_field(source)
        source._canopy_signature = signature
        source.cache_bytes += source._canopy_field.cache_bytes - (previous.cache_bytes if previous else 0)
    return source._canopy_field


def canopy_source(original: SceneSource, structured: SceneSource) -> SceneSource:
    reference = ground_reference_info(original)
    if not reference["available"]:
        raise HTTPException(422, reference["reason"])
    if structured.canopy_mask is None or structured.trees is None or structured.trees["summary"]["status"] != "available":
        raise HTTPException(422, "Separate canopy geometry requires explicit tree-class evidence")
    ground = ground_source(original, structured)
    crowns = [
        crown for crown in structured.trees["crowns"]
        if structured.canopy_mask[crown["source_pixel"][1], crown["source_pixel"][0]] == 1
        and original.agl[crown["source_pixel"][1], crown["source_pixel"][0]] >= 2
    ][:MAX_CROWNS]
    trees = {
        **structured.trees, "crowns": crowns,
        "summary": {**structured.trees["summary"],
                    "counts": {**structured.trees["summary"]["counts"], "crown_candidates": len(crowns)}},
    }
    revision = hashlib.sha256(f"{ALGORITHM_VERSION}|{ground.revision}".encode()).hexdigest()[:24]
    warnings = [
        reference["label"],
        "Canopy is connected geometry above separate source-derived ground, not vegetation displaced as terrain.",
        "Crown envelopes use confident tree pixels only; every upper vertex retains its original native height and source pixel.",
        "Within-component, source-clipped crown partitions are display priors, not measured crown boundaries.",
        "Crown undersides, trunks and branches are estimated anatomy, shown only at supported crown candidates.",
        "Unresolved canopy remains a conservatively decimated cluster without invented centres or stems; narrow fragments may be omitted.",
        "Crown meshes have one centre-owned tile at every level, including their complete cross-border geometry.",
        "Original point inspection, transects and raster exports are unchanged. The optical ground image still contains photographed trees and shadows.",
    ]
    methods = {
        **ground.source["reconstruction"]["methods"],
        "tree": "Indexed source-clipped crown envelopes and estimated connected anatomy; unseeded canopy stays an unresolved cluster.",
    }
    metadata = {
        **ground.source["reconstruction"], "algorithm": ALGORITHM_VERSION, "canopy_visible": True,
        "trees": {**trees["summary"], "geometry": "ground-separated-canopy",
                  "geometry_parameters": {
                      "packet_version": 2, "sampling_side": SAMPLING_SIDE,
                      "max_cluster_samples_per_tile": MAX_CLUSTER_SAMPLES,
                      "max_source_samples_per_tile": MAX_SOURCE_SAMPLES,
                      "max_top_triangles_per_tile": MAX_TOP_TRIANGLES,
                      "crown_radius_limit_px": CROWN_RADIUS_PX, "crown_directions": CROWN_DIRECTIONS,
                      "crown_height_support": "Connected AGL band: at least 60% of candidate height, no adjacent rise above 10% or 0.5 m.",
                      "crown_ownership": "source-centre-owned-complete-envelope",
                      "canopy_padding_px": CROWN_RADIUS_PX,
                      "crown_base_agl_fraction": 0.55, "crown_edge_base_agl_fraction": 0.73,
                      "crown_lower_radial_fraction_range": [0.78, 1.0],
                      "crown_lower_fit": "Contraction is accepted only below the native upper envelope.",
                      "branch_height_method": "Endpoint inside the fitted crown envelope; estimated, not measured anatomy.",
                      "cluster_base_agl_fraction": 0.8,
                      "unresolved_count_basis": "Edge-connected rendered envelope patches, not tree instances.",
                      "stem_radius_px": 0.35, "stem_height_fraction": 0.8,
                      "foliage_shape": "indexed-source-clipped-envelope",
                      "optical_texture": "source-projected-with-complete-crown-bounds",
                      "anatomy": "estimated-display-prior",
                  }},
        "methods": methods, "warnings": warnings,
    }
    info = {
        **ground.source, "representation": "canopy", "label": "Ground with source-bound tree canopy and building meshes",
        "reconstruction": metadata, "warnings": list(dict.fromkeys(original.source["warnings"] + warnings)),
    }
    result = SceneSource(
        original.row.copy(), {**original.metadata, "reconstruction": metadata}, revision, original.signature,
        ground.surface, original.rgb, info, original.georef.copy(), original.height_path,
        objects=ground.objects, terrain_surface=ground.terrain_surface, buildings=ground.buildings,
        canopy_mask=structured.canopy_mask, trees=trees, canopy_surface=original.surface,
    )
    # Both attributes reference the same ground allocation.
    if result.surface is result.terrain_surface:
        result.cache_bytes -= result.surface.nbytes
    field = _field(result)
    metadata["trees"]["geometry_counts"] = {
        "estimated_crown_envelopes": len(field.crowns),
        "unresolved_source_pixels": int(np.count_nonzero(field.unresolved)),
        "instances_verified": False,
    }
    return result


def _tile_pixels(source, z, x, y):
    count = 1 << z
    x0, y0 = math.ceil(x / count * (source.width - 1)), math.ceil(y / count * (source.height - 1))
    x1 = source.width if x + 1 == count else math.ceil((x + 1) / count * (source.width - 1))
    y1 = source.height if y + 1 == count else math.ceil((y + 1) / count * (source.height - 1))
    return x0, y0, x1, y1


def canopy_tile_bounds(source: SceneSource, z: int, x: int, y: int) -> dict:
    """Culling bounds include complete centre-owned crowns, not just tile pixels."""
    x0, y0, x1, y1 = _tile_pixels(source, z, x, y)
    count = 1 << z
    bounds = [x / count * (source.width - 1), y / count * (source.height - 1),
              (x + 1) / count * (source.width - 1), (y + 1) / count * (source.height - 1)]
    low, high = math.inf, -math.inf
    for crown in _field(source).crowns:
        cx, cy = crown["source_pixel"]
        if not (x0 <= cx < x1 and y0 <= cy < y1):
            continue
        bounds = [min(bounds[0], crown["bounds_px"][0]), min(bounds[1], crown["bounds_px"][1]),
                  max(bounds[2], crown["bounds_px"][2]), max(bounds[3], crown["bounds_px"][3])]
        for px, py in crown["points"]:
            low = min(low, float(source.surface[py, px]))
            high = max(high, float(source.canopy_surface[py, px]))
    region = np.s_[y0:y1, x0:x1]
    valid = source.canopy_mask[region] == 1
    if valid.any():
        low = min(low, float(source.surface[region][valid].min()))
        high = max(high, float(source.canopy_surface[region][valid].max()))
    return {"bounds_px": bounds, "min_height": low if math.isfinite(low) else None,
            "max_height": high if math.isfinite(high) else None, "padding_px": CROWN_RADIUS_PX}


def foliage_for_tile(source: SceneSource, z: int, x: int, y: int) -> dict:
    if source.source.get("representation") != "canopy" or source.canopy_surface is None or source.canopy_mask is None:
        raise HTTPException(404, "Separate canopy geometry is unavailable in this view")
    field = _field(source)
    x0, y0, x1, y1 = _tile_pixels(source, z, x, y)
    samples, crowns, trunks = [], [], []
    for proxy in field.crowns:
        px, py = proxy["source_pixel"]
        if not (x0 <= px < x1 and y0 <= py < y1):
            continue
        offset = len(samples)
        samples.extend(observation(source, p) for p in proxy["points"])
        crowns.append({
            "id": proxy["id"], "source_pixel": proxy["source_pixel"], "center": offset + proxy["center"],
            "triangles": [[offset + i for i in face] for face in proxy["triangles"]],
            "bounds_px": proxy["bounds_px"], "estimated": True,
        })
        trunks.append({
            "id": proxy["id"], "source_pixel": proxy["source_pixel"],
            "ground_height": float(source.surface[py, px]), "top_height": float(source.canopy_surface[py, px]),
            "radius_px": 0.35, "branch_samples": [offset + i for i in proxy["branch_samples"]],
            "estimated": True,
        })
    points, faces = cluster_topology(field.unresolved, (x0, y0, x1, y1))
    offset = len(samples)
    samples.extend(observation(source, p) for p in points)
    clusters = [[offset + i for i in face] for face in faces]
    if len(samples) > MAX_SOURCE_SAMPLES or sum(len(c["triangles"]) for c in crowns) + len(clusters) > MAX_TOP_TRIANGLES:
        raise HTTPException(413, "Connected canopy tile exceeds its geometry budget")
    return {
        "version": 2, "representation": "ground-separated-canopy", "geometry": "connected-source-envelopes",
        "scene_id": source.row["id"], "revision": source.revision, "tile_id": f"{z}/{x}/{y}",
        "source_revision": source.trees["source_revision"], "semantic_revision": source.trees["semantic_revision"],
        "sample_encoding": SAMPLE_ENCODING, "samples": samples, "crowns": crowns, "trunks": trunks,
        "cluster_triangles": clusters, "unresolved_source_pixels": int(np.count_nonzero(field.unresolved[y0:y1, x0:x1])),
        "display_counts": {
            "source_observations": len(samples), "crown_envelopes": len(crowns), "estimated_stems": len(trunks),
            "estimated_branches": sum(len(trunk["branch_samples"]) for trunk in trunks),
            "unresolved_patches": triangle_patch_count(clusters), "unresolved_top_triangles": len(clusters),
        },
        "ownership": "source-centre-owned-complete-envelope", "bounds": canopy_tile_bounds(source, z, x, y),
        "estimated": True, "instances_verified": False,
    }


@contextmanager
def open_canopy(original: SceneSource):
    reference = ground_reference_info(original)
    if not reference["available"]:
        raise HTTPException(422, reference["reason"])
    from backend.services.reconstruction import open_structured

    with open_structured(original, local_ground=reference["kind"] == "local-plane") as structured:
        key = (original.row["id"], original.revision, structured.revision, ALGORITHM_VERSION)
        with _lock:
            if key in _cache:
                _cache.move_to_end(key)
                result = _cache[key]
            else:
                result = canopy_source(original, structured)
                while _cache and (len(_cache) >= MAX_CACHE_SCENES or
                                  sum(item.cache_bytes for item in _cache.values()) + result.cache_bytes > MAX_CACHE_BYTES):
                    _cache.popitem(last=False)
                if result.cache_bytes <= MAX_CACHE_BYTES:
                    _cache[key] = result
            yield result


def clear_cache():
    with _lock:
        _cache.clear()
