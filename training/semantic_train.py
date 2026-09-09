"""Fine-tune the shared semantic U-Net using real GAMUS CLS masks and shadow pairs."""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from safetensors.torch import save_file

from backend.ml.illumination import PROTOCOL_ID, apply_shadow
from training.semantic_core import PROJECTION_ID, GamusSemantics, SemanticMetrics, consistency_loss, file_digest, gamus_logits, semantic_loss
from training.semantic_evaluate import load_weights, predict_labels


def make_shadow_batch(images: torch.Tensor, probability: float):
    shadow = images.clone()
    masks = torch.zeros_like(images[:, 0])
    indices = []
    for index, image in enumerate(images):
        if random.random() < probability:
            shadow[index], masks[index], _ = apply_shadow(image)
            indices.append(index)
    return shadow, masks, indices


def training_loss(model, images, labels, *, shadow_p=0.5, consistency_weight=0.1, boundary_weight=2.0):
    clean_logits = model(images)
    clean_loss = semantic_loss(clean_logits, labels, boundary_weight)
    shadow, masks, indices = make_shadow_batch(images, shadow_p)
    paired = clean_loss.new_zeros(())
    agreement = clean_loss.new_zeros(())
    loss = clean_loss
    if indices:
        shadow_logits = model(shadow[indices])
        paired = semantic_loss(shadow_logits, labels[indices], boundary_weight)
        agreement = consistency_loss(clean_logits[indices], shadow_logits, labels[indices], masks[indices])
        loss = (clean_loss + paired) * 0.5 + consistency_weight * agreement
    return loss, {"clean_supervised": float(clean_loss.detach()), "shadow_supervised": float(paired.detach()),
                  "consistency": float(agreement.detach()), "shadowed_images": len(indices)}


def save_weights(path: Path, model, metadata: dict):
    temporary = path.with_suffix(".partial")
    save_file({name: tensor.detach().cpu().contiguous() for name, tensor in model.state_dict().items()}, str(temporary),
              metadata={"training_protocol": PROTOCOL_ID, "taxonomy": PROJECTION_ID})
    os.replace(temporary, path)
    metadata = {**metadata, "model_sha256": file_digest(path), "promotion_status": "unapproved"}
    path.with_suffix(".json").write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True)
    parser.add_argument("--initial", default="checkpoints/semantic/openearthmap-unet.safetensors")
    parser.add_argument("--out", required=True, help="A new run directory, never the deployed checkpoint directory")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--crop", type=int, default=512)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--shadow-p", type=float, default=0.5)
    parser.add_argument("--consistency-weight", type=float, default=0.1)
    parser.add_argument("--boundary-weight", type=float, default=2.0)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--max-steps", type=int, default=0)
    parser.add_argument("--budget-min", type=float, default=0)
    parser.add_argument("--val-limit", type=int, default=30)
    parser.add_argument("--holdout-cities", default="", help="Omit these cities from training; validate only on them")
    parser.add_argument("--exclude-cities", default="OMA,JAX")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    args = parser.parse_args()
    if (not 0 <= args.shadow_p <= 1 or args.consistency_weight < 0 or args.boundary_weight < 0
            or not all(math.isfinite(v) for v in (args.lr, args.shadow_p, args.consistency_weight, args.boundary_weight, args.budget_min))
            or args.lr <= 0 or args.epochs < 1 or args.batch_size < 1 or args.workers < 0 or args.max_steps < 0
            or args.budget_min < 0 or args.val_limit < 0):
        raise ValueError("Invalid training probabilities, weights, limits, or learning rate")
    if args.consistency_weight and not args.shadow_p:
        raise ValueError("Shadow consistency requires --shadow-p > 0")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; this command does not silently start a long CPU job")
    if args.device == "cpu" and (args.max_steps < 1 or args.max_steps > 10):
        raise ValueError("CPU training is limited to explicit --max-steps 1..10 smoke runs")
    output = Path(args.out)
    if output.exists() and any(output.iterdir()):
        raise ValueError("Use a new output directory; live checkpoints and previous runs are never overwritten")
    output.mkdir(parents=True, exist_ok=True)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    excluded = tuple(filter(None, args.exclude_cities.split(",")))
    held = tuple(filter(None, args.holdout_cities.split(",")))
    train_data = GamusSemantics(args.data, "train", crop=args.crop, exclude_cities=excluded + held)
    val_data = GamusSemantics(args.data, "val", cities=held, exclude_cities=excluded, limit=args.val_limit)
    loader = DataLoader(train_data, batch_size=args.batch_size, shuffle=True, num_workers=args.workers)
    model = load_weights(args.initial, args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    amp = args.device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    start, step, best = time.monotonic(), 0, -1.0
    metadata = {"version": 1, "task": "semantic", "args": vars(args), "protocol": PROTOCOL_ID,
                "taxonomy": PROJECTION_ID, "initial_sha256": file_digest(args.initial),
                "train_fingerprint": train_data.fingerprint(), "val_fingerprint": val_data.fingerprint(),
                "ground_truth": "GAMUS supplied CLS labels; no pseudo labels", "holdout_cities": list(held),
                "dataset": train_data.metadata}
    (output / "run.json").write_text(json.dumps(metadata, indent=2) + "\n")
    previous_threads = torch.get_num_threads()
    stop = False
    try:
        if args.device == "cpu":
            torch.set_num_threads(min(4, previous_threads))
        with (output / "training.jsonl").open("a") as log:
            for epoch in range(args.epochs):
                model.train()
                for batch in loader:
                    images, labels = batch["image"].to(args.device), batch["labels"].to(args.device)
                    optimizer.zero_grad(set_to_none=True)
                    with torch.autocast(device_type=args.device, dtype=torch.float16, enabled=amp):
                        loss, parts = training_loss(model, images, labels, shadow_p=args.shadow_p,
                                                    consistency_weight=args.consistency_weight, boundary_weight=args.boundary_weight)
                    if not torch.isfinite(loss):
                        raise RuntimeError(f"Non-finite semantic loss at step {step}")
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                    scaler.step(optimizer)
                    scaler.update()
                    step += 1
                    log.write(json.dumps({"step": step, "epoch": epoch, "loss": float(loss.detach()), **parts}) + "\n")
                    log.flush()
                    if (args.max_steps and step >= args.max_steps) or (args.budget_min and time.monotonic() - start >= args.budget_min * 60):
                        stop = True
                        break
                model.eval()
                metric = SemanticMetrics()
                for row in val_data.rows:
                    rgb, target = val_data.read(row)
                    metric.add(predict_labels(model, rgb, args.device), target)
                result = metric.result()
                if result["miou"] is None:
                    raise RuntimeError("Validation has no labelled pixels")
                current = {**metadata, "step": step, "epoch": epoch + 1, "clean_validation": result}
                save_weights(output / "last.safetensors", model, current)
                if result["miou"] > best:
                    best = result["miou"]
                    save_weights(output / "best.safetensors", model, current)
                print(f"epoch={epoch + 1} step={step} clean_val_mIoU={result['miou']:.4f}; checkpoint remains unapproved", flush=True)
                if stop:
                    break
    finally:
        if args.device == "cpu":
            torch.set_num_threads(previous_threads)
    print("Run semantic_evaluate for baseline and candidate, then model_gate. Training loss is not a promotion approval.")


if __name__ == "__main__":
    main()
