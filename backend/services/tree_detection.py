"""Source-bound canopy evidence and conservative treetop candidates, not an inventory."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np
from fastapi import HTTPException
from scipy import ndimage

from backend.services.scene_source import SceneSource, check_dimensions, finite_number
from backend.services.semantic_model import CLASS_IDS, SemanticResult

ALGORITHM_VERSION = "semantic-agl-canopy-peaks-v3"
MINIMUM_AGL_M = 2.0
MINIMUM_SPACING_PX = 8
MIN_COMPONENT_PIXELS = 16
MAX_COMPONENTS = 512
MAX_PEAK_CANDIDATES = 4096
MAX_CROWNS = 512
SMOOTHING_SIGMA_PX = 1.0
PEAK_RING_RADIUS_PX = 4


@dataclass
class TreeIdentification:
    mask: np.ndarray
    summary: dict
    crowns: list[dict]


def _validate(source: SceneSource, semantics: SemanticResult):
    surface, labels, probability = source.surface, semantics.labels, semantics.confidence
    if (surface.ndim != 2 or surface.dtype.kind not in "fiu" or not np.isfinite(surface).all()
            or labels.shape != surface.shape or labels.dtype.kind not in "iu"
            or np.any(labels < 0) or np.any(labels >= len(CLASS_IDS))
            or probability.shape != surface.shape or probability.dtype.kind != "f"
            or not np.isfinite(probability).all() or np.any(probability < 0) or np.any(probability > 1)):
        raise HTTPException(422, "Tree identification requires finite pixel-aligned native heights, labels and probabilities")
    check_dimensions(source.width, source.height)
    if not finite_number(semantics.threshold) or not 0.5 <= semantics.threshold <= 1:
        raise HTTPException(422, "Tree identification requires a verified semantic confidence threshold")
    if source.source.get("units") not in ("m", "relative"):
        raise HTTPException(422, "Tree identification requires explicit native height units")
    gsd = source.source.get("gsd_m")
    if gsd is not None and not finite_number(gsd, positive=True):
        raise HTTPException(422, "Tree identification requires a finite positive GSD or null")
    if source.agl is not None and (
            source.agl.shape != surface.shape or source.agl.dtype.kind not in "fiu"
            or not np.isfinite(source.agl).all() or np.any(source.agl < 0)):
        raise HTTPException(422, "Tree AGL evidence must be a finite nonnegative source-aligned raster")


def _metric_agl(source: SceneSource) -> np.ndarray | None:
    if source.source["units"] != "m":
        return None
    if source.agl is not None:
        return source.agl
    if (source.source.get("product") == "AGL"
            or source.source.get("product") == "rDSM" and source.metadata.get("surface_is_agl") is True):
        if np.any(source.surface < 0):
            raise HTTPException(422, "A declared AGL surface cannot contain negative heights")
        return source.surface
    return None


def _crowns(source: SceneSource, semantics: SemanticResult, mask: np.ndarray, *, metric_agl: bool):
    canopy = mask > 0
    components, count = ndimage.label(canopy)
    if not count:
        return [], {"canopy_components": 0, "unresolved_components": 0}, 0.0, False
    sizes = np.bincount(components.ravel())
    eligible = np.flatnonzero(sizes >= MIN_COMPONENT_PIXELS)
    eligible = eligible[eligible != 0]
    eligible = eligible[np.argsort(-sizes[eligible], kind="stable")]
    truncated = len(eligible) > MAX_COMPONENTS
    allowed = np.zeros(len(sizes), bool)
    allowed[eligible[:MAX_COMPONENTS]] = True

    peak_surface = _metric_agl(source) if metric_agl else source.surface
    values = peak_surface[canopy].astype(np.float32)
    span = float(np.diff(np.quantile(values, [0.02, 0.98]))[0])
    numerical_floor = max(1e-7, float(np.max(np.abs(values))) * np.finfo(np.float32).eps * 16)
    minimum_prominence = max(numerical_floor * 4, 0.15 if metric_agl else span * 0.005)
    # Normalize masked smoothing so neighbouring roof/road heights cannot
    # manufacture an apparent treetop just inside the canopy boundary.
    weights = ndimage.gaussian_filter(canopy.astype(np.float32), SMOOTHING_SIGMA_PX, truncate=3)
    weighted = np.where(canopy, peak_surface, 0).astype(np.float32)
    smoothed = ndimage.gaussian_filter(weighted, SMOOTHING_SIGMA_PX, truncate=3) / np.maximum(weights, 1e-6)
    interior = ndimage.binary_erosion(canopy, iterations=3, border_value=0)
    comparison = np.where(canopy, smoothed, -np.inf)
    maxima = ndimage.maximum_filter(comparison, size=MINIMUM_SPACING_PX * 2 + 1, mode="constant", cval=-np.inf)
    neighbors = np.ones((3, 3), bool)
    neighbors[1, 1] = False
    adjacent = ndimage.maximum_filter(comparison, footprint=neighbors, mode="constant", cval=-np.inf)
    peaks = (interior & allowed[components] & (smoothed == maxima)
             & (smoothed > adjacent + numerical_floor))
    yy, xx = np.nonzero(peaks)
    radius = PEAK_RING_RADIUS_PX
    inside = (xx >= radius) & (xx < source.width - radius) & (yy >= radius) & (yy < source.height - radius)
    yy, xx = yy[inside], xx[inside]
    prominence = np.full(len(xx), np.inf, np.float32)
    supported = np.ones(len(xx), bool)
    for dx, dy in ((radius, 0), (-radius, 0), (0, radius), (0, -radius),
                   (3, 3), (-3, 3), (3, -3), (-3, -3)):
        supported &= components[yy + dy, xx + dx] == components[yy, xx]
        prominence = np.minimum(prominence, smoothed[yy, xx] - smoothed[yy + dy, xx + dx])
    keep = supported & (prominence >= minimum_prominence)
    yy, xx, prominence = yy[keep], xx[keep], prominence[keep]
    # Stable tie-breaking is independent of NumPy's partition/sort heuristics.
    order = np.lexsort((xx, yy, -smoothed[yy, xx], -prominence, mask[yy, xx]))
    truncated |= len(order) > MAX_PEAK_CANDIDATES
    order = order[:MAX_PEAK_CANDIDATES]
    crowns, accepted, represented = [], [], set()
    for index in order:
        x, y = int(xx[index]), int(yy[index])
        if any((x - px) ** 2 + (y - py) ** 2 < MINIMUM_SPACING_PX ** 2 for px, py in accepted):
            continue
        if len(crowns) >= MAX_CROWNS:
            truncated = True
            break
        evidence = ("raised-vegetation" if mask[y, x] == 2 else
                    "tree-class-and-agl" if metric_agl else "tree-class-only")
        identifier = hashlib.sha256(
            f"{ALGORITHM_VERSION}|{source.revision}|{semantics.fingerprint}|{x}|{y}|{evidence}".encode()).hexdigest()[:20]
        crowns.append({
            "id": identifier, "source_pixel": [x, y], "native_height": float(source.surface[y, x]),
            "component_id": int(components[y, x]), "evidence": evidence,
            "model_probability": float(semantics.confidence[y, x]),
            "prominence_native": float(prominence[index]), "estimated": True,
        })
        accepted.append((x, y))
        represented.add(int(components[y, x]))
    return crowns, {"canopy_components": int(count), "unresolved_components": int(count - len(represented))}, minimum_prominence, bool(truncated)


def identify_trees(source: SceneSource, semantics: SemanticResult) -> TreeIdentification:
    _validate(source, semantics)
    mask = np.zeros(source.surface.shape, np.uint8)
    gsd = source.source.get("gsd_m")
    summary = {
        "version": 1, "algorithm": ALGORITHM_VERSION, "status": "unavailable",
        "source_revision": source.revision, "semantic_revision": semantics.fingerprint,
        "confidence_threshold": semantics.threshold, "units": source.source["units"], "gsd_m": gsd,
        "height_evidence": "Unavailable", "minimum_height_m": None,
        "counts": {"tree_pixels": 0, "height_supported_pixels": 0, "rejected_low_height_pixels": 0,
                   "height_semantic_disagreements": 0,
                   "low_confidence_tree_pixels": 0, "canopy_components": 0, "unresolved_components": 0, "crown_candidates": 0},
        "parameters": {"minimum_spacing_px": MINIMUM_SPACING_PX,
                       "minimum_spacing_m": MINIMUM_SPACING_PX * gsd if gsd is not None else None,
                       "spacing_basis": "Fixed source-pixel spacing, not an assumed physical tree spacing",
                       "smoothing_sigma_px": SMOOTHING_SIGMA_PX, "peak_ring_radius_px": PEAK_RING_RADIUS_PX,
                       "minimum_prominence_native": 0.0, "min_component_pixels": MIN_COMPONENT_PIXELS,
                       "max_components": MAX_COMPONENTS, "max_peak_candidates": MAX_PEAK_CANDIDATES, "max_crowns": MAX_CROWNS},
        "estimated": True, "instances_verified": False, "truncated": False,
        "warnings": [
            "Tree-class probabilities are not calibrated classification accuracy; shadows and leaf-off canopy remain difficult.",
            "A connected canopy region or local height maximum is not a verified individual tree or inventory.",
            "Unresolved components lack a supported interior peak; components with peaks can still contain merged or missed trees.",
        ],
    }
    mapping = semantics.provenance.get("class_map")
    if not isinstance(mapping, dict) or "tree" not in mapping.values():
        summary["reason"] = "The semantic mapping does not separate trees from generic vegetation; tree coverage cannot be recovered."
        return TreeIdentification(mask, summary, [])

    agl = _metric_agl(source)
    summary["parameters"]["peak_height_basis"] = "metric-agl" if agl is not None else "native-surface"
    confident = semantics.confidence >= semantics.threshold
    explicit = confident & (semantics.labels == CLASS_IDS["tree"])
    summary["counts"]["low_confidence_tree_pixels"] = int(np.count_nonzero(
        ~confident & (semantics.labels == CLASS_IDS["tree"])))
    if agl is not None:
        raised = agl >= MINIMUM_AGL_M
        mask[explicit & raised] = 1
        raised_vegetation = confident & (semantics.labels == CLASS_IDS["vegetation"]) & raised
        low_vegetation = semantics.provenance.get("inference", {}).get("vegetation_semantics") == "low-vegetation"
        if low_vegetation:
            summary["counts"]["height_semantic_disagreements"] = int(np.count_nonzero(raised_vegetation))
        else:
            mask[raised_vegetation] = 2
        summary["counts"]["rejected_low_height_pixels"] = int(np.count_nonzero(explicit & ~raised))
        summary["minimum_height_m"] = MINIMUM_AGL_M
        summary["height_evidence"] = "Explicit metric AGL supports a 2 m minimum candidate rule; heights remain source estimates."
        summary["warnings"].append(
            "Explicit low-vegetation labels are not promoted to trees by height; disagreement with AGL remains uncertain."
            if low_vegetation else
            "Raised generic vegetation is possible canopy, not confirmed trees. Crops may be tall and real trees may be shorter than 2 m.")
    else:
        mask[explicit] = 1
        summary["height_evidence"] = "No verified metric AGL; only explicit tree-class evidence is shown, without a metre-based height filter."
    crowns, component_counts, prominence, truncated = _crowns(source, semantics, mask, metric_agl=agl is not None)
    summary.update(status="available", truncated=truncated)
    summary["parameters"]["minimum_prominence_native"] = prominence
    summary["counts"].update(
        tree_pixels=int(np.count_nonzero(mask == 1)), height_supported_pixels=int(np.count_nonzero(mask == 2)),
        crown_candidates=len(crowns), **component_counts,
    )
    if truncated:
        summary["warnings"].append("Component/crown work reached its bounded budget. The canopy mask is retained; some centre candidates are omitted.")
    return TreeIdentification(mask, summary, crowns)
