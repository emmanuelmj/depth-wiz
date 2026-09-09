from __future__ import annotations

import csv
import hashlib
import json
import random
import re
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

GAMUS_CLASSES = ("others", "ground", "low_vegetation", "building", "water", "road", "tree")
PROJECTION_ID = "openearthmap9-to-gamus7-v1"
# GAMUS ground/low vegetation do not distinguish the corresponding OEM
# subclasses. Sum their probabilities rather than inventing finer labels.
OEM_GROUPS = ((0,), (1, 3), (2, 7), (8,), (6,), (4,), (5,))
OEM_TO_GAMUS = (0, 1, 2, 1, 5, 6, 4, 2, 3)
IGNORE = 255


def file_digest(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def gamus_logits(logits: torch.Tensor) -> torch.Tensor:
    if logits.ndim != 4 or logits.shape[1] != 9:
        raise ValueError("Expected nine reviewed OpenEarthMap logits, not GAMUS label IDs")
    return torch.stack([torch.logsumexp(logits[:, group].float(), dim=1) for group in OEM_GROUPS], dim=1)


class GamusSemantics(Dataset):
    def __init__(self, root: str | Path, split: str, *, crop: int | None = None,
                 cities: tuple[str, ...] = (), exclude_cities: tuple[str, ...] = ("OMA", "JAX"),
                 limit: int = 0):
        self.root = Path(root).resolve()
        self.split = split
        self.crop = crop
        metadata_path = self.root / "dataset.json"
        if not metadata_path.is_file():
            raise ValueError("Semantic labels are not prepared: use prepare_gamus.py --with-classes in a new directory")
        self.metadata = json.loads(metadata_path.read_text())
        expected = {str(i): name for i, name in enumerate(GAMUS_CLASSES)}
        if self.metadata.get("taxonomy") != "GAMUS-7" or self.metadata.get("classes") != expected:
            raise ValueError("Dataset must declare the verified GAMUS class IDs; class 0 is valid 'others'")
        with (self.root / "index.csv").open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        seen = set()
        for row in rows:
            name = row.get("name", "")
            if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,120}", name) or row.get("split") not in ("train", "val", "test"):
                raise ValueError("Invalid prepared scene identity or split")
            if name in seen:
                raise ValueError(f"Scene {name} occurs more than once; training/evaluation leakage is not allowed")
            seen.add(name)
        self.rows = [row for row in rows if row["split"] == split and row["city"] not in exclude_cities
                     and (not cities or row["city"] in cities)]
        if limit:
            self.rows = self.rows[:limit]
        if not self.rows:
            raise ValueError(f"No labelled {split} scenes match the selected cities")
        for row in self.rows:
            for path in self.paths(row):
                if not path.is_file():
                    raise ValueError(f"Missing prepared RGB/CLS asset: {path.name}")
        if crop is not None and (crop < 32 or crop % 16):
            raise ValueError("Semantic crop must be >=32 and divisible by 16")

    def paths(self, row: dict) -> tuple[Path, Path]:
        stem = self.root / row["split"] / row["name"]
        return Path(str(stem) + "_rgb.jpg"), Path(str(stem) + "_cls.png")

    def read(self, row: dict) -> tuple[np.ndarray, np.ndarray]:
        image_path, label_path = self.paths(row)
        rgb = np.asarray(Image.open(image_path).convert("RGB"))
        labels = np.asarray(Image.open(label_path))
        if labels.shape != rgb.shape[:2] or labels.dtype != np.uint8:
            raise ValueError(f"{row['name']}: RGB/CLS must be aligned; labels must be lossless uint8 IDs")
        if np.any((labels > 6) & (labels != IGNORE)):
            raise ValueError(f"{row['name']}: labels contain unknown GAMUS class IDs")
        if not np.any(labels != IGNORE):
            raise ValueError(f"{row['name']}: no supervised pixels")
        return rgb.copy(), labels.copy()

    def fingerprint(self) -> str:
        digest = hashlib.sha256(json.dumps(self.metadata, sort_keys=True).encode())
        for row in self.rows:
            digest.update(f"{row['split']}/{row['name']}".encode())
            for path in self.paths(row):
                digest.update(file_digest(path).encode())
        return digest.hexdigest()

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        rgb, labels = self.read(row)
        image = torch.from_numpy(rgb).permute(2, 0, 1).float() / 255.0
        target = torch.from_numpy(labels.astype(np.int64))
        if self.crop:
            h, w = target.shape
            if min(h, w) < self.crop:
                pad = (0, max(0, self.crop - w), 0, max(0, self.crop - h))
                image = F.pad(image, pad)
                target = F.pad(target, pad, value=IGNORE)
            h, w = target.shape
            y, x = random.randint(0, h - self.crop), random.randint(0, w - self.crop)
            image, target = image[:, y:y + self.crop, x:x + self.crop], target[y:y + self.crop, x:x + self.crop]
            rotation = random.randrange(4)
            image, target = torch.rot90(image, rotation, (-2, -1)), torch.rot90(target, rotation, (-2, -1))
            if random.random() < 0.5:
                image, target = image.flip(-1), target.flip(-1)
        return {"image": image.contiguous(), "labels": target.contiguous(), "name": row["name"], "city": row["city"]}


def boundary_mask(labels: torch.Tensor) -> torch.Tensor:
    valid = labels != IGNORE
    boundary = torch.zeros_like(valid)
    horizontal = valid[..., :, 1:] & valid[..., :, :-1] & (labels[..., :, 1:] != labels[..., :, :-1])
    vertical = valid[..., 1:, :] & valid[..., :-1, :] & (labels[..., 1:, :] != labels[..., :-1, :])
    boundary[..., :, 1:] |= horizontal
    boundary[..., :, :-1] |= horizontal
    boundary[..., 1:, :] |= vertical
    boundary[..., :-1, :] |= vertical
    return boundary


def semantic_loss(logits: torch.Tensor, labels: torch.Tensor, boundary_weight: float = 2.0) -> torch.Tensor:
    valid = labels != IGNORE
    if not valid.any():
        raise ValueError("A supervised batch needs valid semantic pixels")
    loss = F.cross_entropy(gamus_logits(logits), labels, ignore_index=IGNORE, reduction="none")
    weights = valid.float() * (1 + boundary_mask(labels).float() * boundary_weight)
    return (loss * weights).sum() / weights.sum()


def consistency_loss(clean_logits: torch.Tensor, shadow_logits: torch.Tensor,
                     labels: torch.Tensor, shadow_mask: torch.Tensor) -> torch.Tensor:
    valid = (labels != IGNORE) & (shadow_mask > 0.05)
    teacher = gamus_logits(clean_logits).detach().softmax(dim=1)
    loss = F.kl_div(gamus_logits(shadow_logits).log_softmax(dim=1), teacher, reduction="none").sum(dim=1)
    return (loss * valid).sum() / valid.sum().clamp(min=1)


class SemanticMetrics:
    def __init__(self):
        self.confusion = torch.zeros(7, 8, dtype=torch.int64)
        self.boundaries = {name: [0, 0, 0, 0] for name in GAMUS_CLASSES}

    @torch.no_grad()
    def add(self, prediction, target, region=None):
        prediction = torch.as_tensor(prediction, dtype=torch.int64, device="cpu")
        target = torch.as_tensor(target, dtype=torch.int64, device="cpu")
        valid = target != IGNORE
        if region is not None:
            valid &= torch.as_tensor(region, dtype=torch.bool, device="cpu")
        if prediction.shape != target.shape or torch.any((prediction < 0) | (prediction > 7)):
            raise ValueError("Predictions must be aligned GAMUS class IDs, with 7 reserved for abstention")
        if not valid.any():
            return
        self.confusion += torch.bincount((target[valid] * 8 + prediction[valid]), minlength=56).reshape(7, 8)
        p = prediction[None] if prediction.ndim == 2 else prediction
        t = target[None] if target.ndim == 2 else target
        v = valid[None] if valid.ndim == 2 else valid
        neighborhood = F.avg_pool2d(v[:, None].float(), 3, 1, 1)[:, 0] == 1
        pb, tb = boundary_mask(p), boundary_mask(t)
        for index, name in enumerate(GAMUS_CLASSES):
            predicted = pb & (p == index) & neighborhood
            truth = tb & (t == index) & neighborhood
            near_p = F.max_pool2d(predicted[:, None].float(), 3, 1, 1)[:, 0].bool()
            near_t = F.max_pool2d(truth[:, None].float(), 3, 1, 1)[:, 0].bool()
            values = [int((predicted & near_t).sum()), int(predicted.sum()),
                      int((truth & near_p).sum()), int(truth.sum())]
            self.boundaries[name] = [a + b for a, b in zip(self.boundaries[name], values)]

    def result(self):
        counts = self.confusion
        classes = {}
        for i, name in enumerate(GAMUS_CLASSES):
            union = int(counts[i].sum() + counts[:, i].sum() - counts[i, i])
            matched_p, total_p, matched_t, total_t = self.boundaries[name]
            precision = matched_p / total_p if total_p else 0.0
            recall = matched_t / total_t if total_t else 0.0
            boundary_f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
            classes[name] = {
                "iou": int(counts[i, i]) / union if union else None,
                "boundary_f1": boundary_f1 if total_t else None,
                "target_pixels": int(counts[i].sum()),
            }
        ious = [value["iou"] for value in classes.values() if value["iou"] is not None]
        return {"pixels": int(counts.sum()), "abstained_pixels": int(counts[:, 7].sum()),
                "miou": sum(ious) / len(ious) if ious else None, "classes": classes}
