"""Small, supervised canopy diagnostic. Does not train, promote, or install models."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from backend.services.scene_source import SceneSource, check_dimensions
from backend.services.semantic_model import CLASS_IDS, SemanticResult
from backend.services.semantic_unet import CLASS_MAP, predict
from backend.services.tree_detection import identify_trees
from training.semantic_core import GAMUS_CLASSES, file_digest
from training.semantic_evaluate import load_weights


def canopy_metrics(mask: np.ndarray, target: np.ndarray) -> dict:
    if (mask.shape != target.shape or mask.dtype != np.bool_ or target.ndim != 2
            or not np.isin(target, [0, 1, 2, 3, 4, 5, 6, 255]).all()):
        raise ValueError("Canopy metrics require aligned masks and GAMUS class IDs; 0 is valid, 255 is ignored")
    valid, tree = target != 255, target == 6
    return {
        "tp": int(np.count_nonzero(mask & tree)),
        "fp": int(np.count_nonzero(mask & ~tree & valid)),
        "fn": int(np.count_nonzero(~mask & tree)),
        "valid_pixels": int(np.count_nonzero(valid)),
        "false_positive_classes": {name: int(np.count_nonzero(mask & (target == index)))
                                   for index, name in enumerate(GAMUS_CLASSES) if index != 6},
    }


def rates(counts: dict) -> dict:
    tp, fp, fn = (counts[key] for key in ("tp", "fp", "fn"))
    return {**counts, "precision": tp / (tp + fp) if tp + fp else None,
            "recall": tp / (tp + fn) if tp + fn else None,
            "iou": tp / (tp + fp + fn) if tp + fp + fn else None,
            "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None}


def evaluation_rows(manifest_path: Path, split: str):
    metadata = json.loads(manifest_path.read_text())
    if (metadata.get("dataset") != "earthflow/GAMUS" or metadata.get("tree_label") != 6
            or not re.fullmatch(r"[a-f0-9]{40}", metadata.get("revision", ""))
            or not isinstance(metadata.get("rows"), list) or not 1 <= len(metadata["rows"]) <= 10_000):
        raise ValueError("Expected a pinned GAMUS evaluation manifest with tree_label=6")
    root = manifest_path.parent.resolve()
    seen, rows = set(), []
    for row in metadata["rows"]:
        if (not isinstance(row, dict) or not isinstance(row.get("name"), str) or row["name"] in seen
                or row.get("split") not in ("val", "test")):
            raise ValueError("Evaluation tiles need unique names and explicit validation/test splits")
        seen.add(row["name"])
        if row["split"] != split:
            continue
        paths = {}
        for kind in ("rgb", "labels"):
            if not isinstance(row.get(kind), str):
                raise ValueError("Every evaluation tile needs RGB and real CLS labels")
            path = (root / row[kind]).resolve()
            if not path.is_relative_to(root) or not path.is_file() or path.stat().st_size > 32 * 1024 * 1024:
                raise ValueError("Evaluation assets must be bounded files inside their manifest directory")
            paths[kind] = path
        rows.append((row, paths))
    if not rows:
        raise ValueError("The requested evaluation split is empty")
    return metadata, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True,
                        help="Pinned GAMUS JSON: dataset, revision, tree_label=6, rows[{name,split,rgb,labels}]")
    parser.add_argument("--weights", type=Path, required=True, help="Local nine-class U-Net safetensors")
    parser.add_argument("--height-checkpoint", type=Path, help="Optional trusted local height checkpoint; fresh inference, never GT AGL")
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; select CPU explicitly")
    metadata, rows = evaluation_rows(args.manifest, args.split)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    semantic_sha = file_digest(args.weights)
    model = load_weights(args.weights, args.device)
    height_model, height_sha = None, None
    if args.height_checkpoint:
        if not args.height_checkpoint.is_file():
            raise ValueError("Height evaluation requires an existing local checkpoint")
        from backend.ml import load_model, predict_height
        height_sha = file_digest(args.height_checkpoint)
        height_model = load_model(args.height_checkpoint, torch.device(args.device))
    lookup = np.array([CLASS_IDS[CLASS_MAP[str(index)]] for index in range(9)], np.uint8)
    records, totals = [], {}
    for row, paths in rows:
        with Image.open(paths["rgb"]) as image:
            check_dimensions(*image.size)
            rgb = np.array(image.convert("RGB"), dtype=np.uint8)
        with Image.open(paths["labels"]) as image:
            if image.size != (rgb.shape[1], rgb.shape[0]) or image.mode not in ("L", "I", "I;16"):
                raise ValueError("CLS labels must be single-channel and aligned to the original RGB")
            target = np.asarray(image).copy()
        rgb_sha, labels_sha = file_digest(paths["rgb"]), file_digest(paths["labels"])
        raw, probability, _ = predict(model, rgb, args.device)
        # Without height inference this placeholder supplies only raster shape;
        # no height evidence or individual-crown accuracy is claimed.
        height = np.zeros(rgb.shape[:2], np.float32) if height_model is None else predict_height(
            height_model, rgb, batch_size=2, tta=False, amp_dtype=None, device=torch.device(args.device))
        source_revision = hashlib.sha256(rgb_sha.encode() + str(height_sha).encode() + height.tobytes()).hexdigest()[:24]
        source = SceneSource(
            {"id": row["name"]}, {}, source_revision, (), height, rgb,
            {"units": "m" if height_model is not None else "relative", "product": "AGL" if height_model is not None else "unknown",
             "gsd_m": None, "calibrated": False, "label": "Evaluation-only prediction, not ground truth", "warnings": []},
            {}, paths["rgb"], agl=height if height_model is not None else None,
        )
        semantics = SemanticResult(lookup[raw], probability, semantic_sha, 0.65,
                                   {"id": "evaluated-local-unet", "revision": semantic_sha},
                                   {"class_map": CLASS_MAP, "confidence_kind": "softmax_max"})
        identified = identify_trees(source, semantics)
        methods = {
            "merged_vegetation_proxy": np.isin(raw, [2, 5, 7]) & (probability >= 0.65),
            "explicit_tree_class": (raw == 5) & (probability >= 0.65),
            "displayed_tree_evidence": identified.mask == 1,
            "combined_canopy_candidates": identified.mask > 0,
        }
        metrics = {}
        for name, mask in methods.items():
            counts = canopy_metrics(mask, target)
            metrics[name] = rates(counts)
            if name not in totals:
                totals[name] = {key: 0 for key in ("tp", "fp", "fn", "valid_pixels")}
                totals[name]["false_positive_classes"] = {key: 0 for key in counts["false_positive_classes"]}
            for key in ("tp", "fp", "fn", "valid_pixels"):
                totals[name][key] += counts[key]
            for key, value in counts["false_positive_classes"].items():
                totals[name]["false_positive_classes"][key] += value
        records.append({"name": row["name"], "city": row.get("city"), "rgb_sha256": rgb_sha,
                        "labels_sha256": labels_sha, "metrics": metrics, "identification": identified.summary})
        print(row["name"], json.dumps(metrics["combined_canopy_candidates"]), flush=True)
    fingerprint = hashlib.sha256(json.dumps(
        [metadata["revision"], args.split, [(r["name"], r["rgb_sha256"], r["labels_sha256"]) for r in records]],
        sort_keys=True).encode()).hexdigest()
    report = {
        "version": 1, "task": "tree-diagnostic", "promotable": False, "instance_accuracy_evaluated": False,
        "dataset": "earthflow/GAMUS", "dataset_revision": metadata["revision"], "dataset_fingerprint": fingerprint,
        "split": args.split, "tiles": len(records), "semantic_model_sha256": semantic_sha, "height_model_sha256": height_sha,
        "protocol": {"tree_label": 6, "ignore_label": 255, "confidence_threshold": 0.65,
                     "height": "fresh predicted AGL, never labelled AGL" if height_model is not None else "unavailable",
                     "tta": False, "gsd_m": None},
        "metrics": {key: rates(value) for key, value in totals.items()}, "records": records,
        "limitations": [
            "A small diagnostic subset does not establish general or city-held-out accuracy.",
            "Merged vegetation is a comparison proxy, not a pre-existing individual-tree detector.",
            "Possible raised vegetation is not confirmed tree canopy; crops and short trees remain ambiguous.",
            "Semantic tree pixels do not provide individual crown IDs; crown/instance accuracy was not measured.",
            "This report does not satisfy a model-promotion gate or change the deployed models.",
        ],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
