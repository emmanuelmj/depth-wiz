"""Ground-focused viewing without canopy relief or invented terrain topography."""
from collections import OrderedDict
from contextlib import contextmanager
import hashlib
import threading

import numpy as np
from fastapi import HTTPException

from backend.services.scene_source import SceneSource, ground_reference_info

ALGORITHM_VERSION = "source-ground-with-building-meshes-v2"
MAX_CACHE_BYTES = 64 * 1024 * 1024
MAX_CACHE_SCENES = 2
_lock = threading.RLock()
_cache: OrderedDict = OrderedDict()


def ground_source(original: SceneSource, structured: SceneSource) -> SceneSource:
    reference = ground_reference_info(original)
    if not reference["available"]:
        raise HTTPException(422, reference["reason"])
    if original.agl.shape != original.surface.shape:
        raise HTTPException(422, "Ground reference AGL must align with the source raster")
    ground = (original.surface - original.agl).astype(np.float32)
    if not np.isfinite(ground).all():
        raise HTTPException(422, "The supplied surface and AGL do not produce finite ground heights")
    if structured.buildings is None:
        raise HTTPException(503, "Ground-focused view requires the matching building asset packet")
    ground.setflags(write=False)
    revision = hashlib.sha256(
        f"{ALGORITHM_VERSION}|{original.revision}|{structured.revision}".encode()).hexdigest()[:24]
    previous = structured.source["reconstruction"]
    buildings = structured.buildings
    foundation_info = previous["foundation"]
    if reference["kind"] == "local-plane":
        grounded_buildings = []
        for building in buildings["objects"]:
            foundation = {
                **building["foundation_fit"], "coefficients": [0.0, 0.0, 0.0],
                "height_range": [0.0, 0.0], "observed_height_range": [0.0, 0.0],
                "method": "local-agl-zero-plane",
                "label": "Display foundation on the AGL local zero plane, not a surveyed terrain elevation",
            }
            foundation.pop("source_fit", None)
            foundation.pop("minimum_roof_clearance_native", None)
            grounded_buildings.append({**building, "foundation_fit": foundation})
        buildings = {**buildings, "objects": grounded_buildings}
        foundation_info = {
            **foundation_info, "parent_methods": foundation_info["methods"],
            "methods": {"local-agl-zero-plane": len(grounded_buildings)},
            "provenance": "Display walls extend to the declared local AGL zero plane, not a surveyed foundation elevation.",
        }
    outlines = [item for item in structured.objects["objects"] if item["kind"] not in ("tree", "vegetation")]
    change = ground.astype(np.float64) - original.surface
    warnings = [
        reference["label"],
        "Canopy and unsupported object relief are hidden, not converted into terrain bumps. Only supported building meshes remain.",
        "This is an estimated viewing surface, not surveyed bare earth or a new calibrated elevation product.",
        "Point inspection, transects and exports still use the original height raster.",
    ]
    trees = {
        **previous["trees"], "status": "hidden",
        "reason": "Tree canopy is off in ground view. Select 'Ground + buildings + tree canopy' to show separate foliage.",
    }
    metadata = {
        **previous, "algorithm": ALGORITHM_VERSION, "parent_reconstruction": previous["algorithm"],
        "ground_reference": reference, "canopy_visible": False, "trees": trees,
        "foundation": foundation_info,
        "methods": {
            **previous["methods"],
            "foundation": ("Supported walls meet the local AGL zero plane." if reference["kind"] == "local-plane"
                           else previous["methods"]["foundation"]),
            "ground": reference["label"],
            "road": "Follows the same source-ground surface, preserving its grades without above-ground prediction bumps.",
            "vegetation": "Above-ground relief hidden; source ground retained.",
            "tree": "Canopy relief and crown markers hidden; no invented tree solids.",
            "unknown": "Above-ground relief hidden; source ground retained.",
        },
        "counts": {
            **previous["counts"], "hidden_unsupported_buildings": previous["counts"]["unmeshed_buildings"],
            "modified_pixels": int(np.count_nonzero(change)), "outlines": len(outlines),
        },
        "source_fit": {
            "rms_change_native": float(np.sqrt(np.mean(change * change))),
            "max_abs_change_native": float(np.max(np.abs(change))),
            "meaning": "Visual removal of above-ground relief relative to the source, not ground-truth accuracy.",
        },
        "warnings": warnings,
    }
    info = {
        **structured.source, "representation": "terrain", "reconstruction": metadata,
        "label": "Ground-focused visualization: " + reference["label"],
        "warnings": list(dict.fromkeys(original.source["warnings"] + warnings)),
    }
    objects = {
        **structured.objects, "objects": outlines, "source_representation": "terrain",
        "warnings": warnings, "method": "Ground-following non-canopy annotations; no heuristic objects.",
    }
    return SceneSource(
        original.row.copy(), {**original.metadata, "reconstruction": metadata}, revision, original.signature,
        ground, original.rgb, info, original.georef.copy(), original.height_path,
        objects=objects, terrain_surface=ground, buildings=buildings,
    )


@contextmanager
def open_terrain(original: SceneSource):
    reference = ground_reference_info(original)
    if not reference["available"]:
        raise HTTPException(422, reference["reason"])
    from backend.services.reconstruction import open_structured

    with open_structured(original, local_ground=reference["kind"] == "local-plane") as structured:
        key = (original.row["id"], original.revision, structured.revision, ALGORITHM_VERSION)
        with _lock:
            if key in _cache:
                _cache.move_to_end(key)
                derived = _cache[key]
            else:
                derived = ground_source(original, structured)
                while _cache and (len(_cache) >= MAX_CACHE_SCENES or
                                  sum(value.cache_bytes for value in _cache.values()) + derived.cache_bytes > MAX_CACHE_BYTES):
                    _cache.popitem(last=False)
                if derived.cache_bytes <= MAX_CACHE_BYTES:
                    _cache[key] = derived
            yield derived


def clear_cache():
    with _lock:
        _cache.clear()
