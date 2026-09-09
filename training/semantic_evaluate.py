"""Supervised clean/shadow GAMUS evaluation, never pseudo-label accuracy."""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from safetensors.torch import load_file

from backend.ml.illumination import PROTOCOL_ID, SEVERITIES, apply_shadow
from backend.services.semantic_unet import OpenEarthMapUNet, prepare_image
from training.semantic_core import OEM_TO_GAMUS, PROJECTION_ID, IGNORE, GamusSemantics, SemanticMetrics, file_digest


def load_weights(path: str | Path, device: str = "cpu"):
    path = Path(path)
    if path.suffix != ".safetensors" or not 0 < path.stat().st_size <= 256 * 1024 * 1024:
        raise ValueError("Semantic evaluation requires bounded local safetensors weights")
    model = OpenEarthMapUNet()
    model.load_state_dict(load_file(str(path), device="cpu"), strict=True)
    return model.eval().to(device)


@torch.inference_mode()
def predict_labels(model, rgb: np.ndarray, device: str, confidence_threshold: float = 0.65) -> np.ndarray:
    padded, transform = prepare_image(rgb)
    image = torch.from_numpy(padded).permute(2, 0, 1)[None].to(device=device, dtype=torch.float32) / 255
    logits = model(image).float()
    if logits.ndim != 4 or logits.shape[1] != 9 or not torch.isfinite(logits).all():
        raise RuntimeError("Semantic model returned incompatible or non-finite logits")
    confidence, labels = logits.softmax(dim=1).max(dim=1)
    lookup = torch.tensor(OEM_TO_GAMUS, device=labels.device)
    prediction = lookup[labels]
    prediction[confidence < confidence_threshold] = 7
    prediction = prediction[0].byte().cpu().numpy()
    y, x = transform["top"], transform["left"]
    h, w = transform["resized_height"], transform["resized_width"]
    return cv2.resize(prediction[y:y + h, x:x + w], (rgb.shape[1], rgb.shape[0]),
                      interpolation=cv2.INTER_NEAREST_EXACT)


def scenario_seed(name: str, severity: str, seed: int) -> int:
    return int.from_bytes(hashlib.sha256(f"{PROTOCOL_ID}:{seed}:{name}:{severity}".encode()).digest()[:8], "big")


def evaluate(model, dataset: GamusSemantics, *, model_sha256: str, device: str, seed: int = 17) -> dict:
    start = time.monotonic()
    metrics = {key: SemanticMetrics() for key in ("clean", "shadow", "shadow_region", "untouched_region")}
    severity_metrics = {severity: {key: SemanticMetrics() for key in ("shadow", "shadow_region", "untouched_region")}
                        for severity in SEVERITIES}
    drift, drift_pixels, shadow_pixels = 0, 0, 0
    model.eval()
    previous_threads = torch.get_num_threads()
    try:
        if device == "cpu":
            torch.set_num_threads(min(4, previous_threads))
        for index, row in enumerate(dataset.rows):
            rgb, target = dataset.read(row)
            clean = predict_labels(model, rgb, device)
            metrics["clean"].add(clean, target)
            image = torch.from_numpy(rgb).permute(2, 0, 1).float() / 255
            for severity in SEVERITIES:
                shaded, mask, _ = apply_shadow(image, rng=random.Random(scenario_seed(row["name"], severity, seed)),
                                              severity=severity)
                shadow_rgb = shaded.permute(1, 2, 0).mul(255).round().byte().numpy()
                prediction = predict_labels(model, shadow_rgb, device)
                affected, untouched = (mask.numpy() > 0.05), (mask.numpy() == 0)
                for key, region in (("shadow", None), ("shadow_region", affected), ("untouched_region", untouched)):
                    metrics[key].add(prediction, target, region)
                    severity_metrics[severity][key].add(prediction, target, region)
                valid = target != IGNORE
                drift += int(np.count_nonzero((prediction != clean) & valid & affected))
                drift_pixels += int(np.count_nonzero(valid & affected))
                shadow_pixels += int(np.count_nonzero(valid & affected))
            if (index + 1) % 25 == 0:
                print(f"evaluated {index + 1}/{len(dataset)} labelled tiles", flush=True)
    finally:
        if device == "cpu":
            torch.set_num_threads(previous_threads)
    result = {
        "version": 1, "task": "semantic", "model_sha256": model_sha256,
        "dataset_fingerprint": dataset.fingerprint(), "split": dataset.split,
        "protocol": {"id": PROTOCOL_ID, "seed": seed, "severities": list(SEVERITIES),
                     "taxonomy": PROJECTION_ID, "inference": "RGB255-Lanczos4-longest1024-centerpad",
                     "boundary_tolerance_px": 1, "confidence_threshold": 0.65,
                     "decision": "deployed-raw9-argmax; map to GAMUS; low confidence is abstention, not a correct background guess"},
        "coverage": {"tiles": len(dataset), "valid_pixels": metrics["clean"].result()["pixels"],
                     "synthetic_shadow_pixels": shadow_pixels},
        "metrics": {key: value.result() for key, value in metrics.items()},
        "by_severity": {severity: {key: value.result() for key, value in values.items()}
                        for severity, values in severity_metrics.items()},
        "seconds": round(time.monotonic() - start, 2),
        "limitations": [
            "Accuracy uses the provided GAMUS CLS ground truth, not baseline predictions.",
            "Shadow-region stratification here uses controlled synthetic shadows; real-shadow masks are not supplied.",
            "Published GAMUS splits are used; this is not a city-held-out claim unless cities were explicitly withheld.",
            "Consistency measures prediction drift, not accuracy; constant predictions cannot satisfy the supervised promotion gate.",
        ],
    }
    result["metrics"]["consistency"] = {
        "class_flip_rate": drift / drift_pixels if drift_pixels else None,
        "pixels": drift_pixels,
        "meaning": "Prediction changes under shadow, not ground-truth error.",
    }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--data", required=True, help="Prepared GAMUS directory including *_cls.png and dataset.json")
    parser.add_argument("--out", required=True, help="Report JSON filename")
    parser.add_argument("--split", choices=["val", "test"], default="test")
    parser.add_argument("--cities", default="")
    parser.add_argument("--exclude-cities", default="OMA,JAX", help="Legacy cities excluded by the upstream label-quality update")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; select --device cpu explicitly for local evaluation")
    dataset = GamusSemantics(args.data, args.split, cities=tuple(filter(None, args.cities.split(","))),
                            exclude_cities=tuple(filter(None, args.exclude_cities.split(","))), limit=args.limit)
    model = load_weights(args.weights, args.device)
    report = evaluate(model, dataset, model_sha256=file_digest(args.weights), device=args.device, seed=args.seed)
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"report": str(output), "clean_miou": report["metrics"]["clean"]["miou"],
                      "shadow_miou": report["metrics"]["shadow_region"]["miou"]}))


if __name__ == "__main__":
    main()
