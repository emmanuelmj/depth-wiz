"""Localized cast shadows in RGB space; geometry and labels are never inputs."""
from __future__ import annotations

import math
import random

import torch

PROTOCOL_ID = "cast-shadow-rgb-v1"
SEVERITIES = ("mild", "medium", "strong")
TRANSMISSION = {"mild": (0.5, 0.8), "medium": (0.2, 0.5), "strong": (0.05, 0.2)}


def _linear(rgb: torch.Tensor) -> torch.Tensor:
    return torch.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055).pow(2.4))


def _srgb(rgb: torch.Tensor) -> torch.Tensor:
    return torch.where(rgb <= 0.0031308, rgb * 12.92, 1.055 * rgb.clamp(min=0).pow(1 / 2.4) - 0.055)


def apply_shadow(rgb: torch.Tensor, *, rng: random.Random | None = None,
                 severity: str | None = None) -> tuple[torch.Tensor, torch.Tensor, dict]:
    if rgb.ndim != 3 or rgb.shape[0] != 3 or min(rgb.shape[-2:]) < 2 or not rgb.is_floating_point():
        raise ValueError("Cast shadows require float RGB tensors shaped (3,H,W)")
    if not torch.isfinite(rgb).all() or rgb.min() < 0 or rgb.max() > 1:
        raise ValueError("Cast shadows operate on RGB values in [0,1], before model normalization")
    rng = rng if rng is not None else random
    severity = severity or rng.choices(SEVERITIES, weights=(0.3, 0.45, 0.25), k=1)[0]
    if severity not in TRANSMISSION:
        raise ValueError(f"Unknown shadow severity: {severity}")
    center = [rng.uniform(0.15, 0.85), rng.uniform(0.15, 0.85)]
    half_size = [rng.uniform(0.18, 0.48), rng.uniform(0.07, 0.22)]
    angle = rng.uniform(-math.pi, math.pi)
    taper = rng.uniform(-0.35, 0.35)
    softness = 0.0 if rng.random() < 0.3 else rng.uniform(0.005, 0.04)
    transmission = rng.uniform(*TRANSMISSION[severity])
    tint = [rng.uniform(0.72, 1.0), rng.uniform(0.85, 1.0), 1.0]
    height, width = rgb.shape[-2:]
    yy = (torch.arange(height, dtype=torch.float32, device=rgb.device) + 0.5) / height
    xx = (torch.arange(width, dtype=torch.float32, device=rgb.device) + 0.5) / width
    y, x = torch.meshgrid(yy - center[1], xx - center[0], indexing="ij")
    along = x * math.cos(angle) + y * math.sin(angle)
    across = -x * math.sin(angle) + y * math.cos(angle)
    half_width = half_size[1] * (1 + taper * along / half_size[0])
    distance = torch.maximum(along.abs() - half_size[0], across.abs() - half_width)
    if softness:
        mask = ((softness - distance) / (2 * softness)).clamp(0, 1)
        mask = mask.square() * (3 - 2 * mask)
    else:
        mask = (distance <= 0).float()
    attenuation = torch.tensor(tint, dtype=torch.float32, device=rgb.device)[:, None, None] * transmission
    light = 1 - mask[None] * (1 - attenuation)
    shaded = _srgb(_linear(rgb.float()) * light).clamp(0, 1).to(rgb.dtype)
    # Preserve untouched pixels exactly, avoiding roundoff from colour transfer.
    shaded = torch.where(mask[None] > 0, shaded, rgb)
    return shaded, mask.to(rgb.dtype), {
        "protocol": PROTOCOL_ID, "severity": severity, "shape": "oriented-trapezoid",
        "center_uv": center, "half_size_uv": half_size, "angle_rad": angle,
        "taper": taper, "penumbra_uv": softness, "linear_transmission": transmission, "tint": tint,
    }
