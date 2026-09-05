"""Full-resolution inference: sliding 518x518 windows, Hann-weighted blending, optional dihedral TTA."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .model import normalize
from .model import HeightNet, patch_multiple


def load_model(ckpt_path: str | Path, device: torch.device) -> HeightNet:
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    args = ck.get("args", {})
    model = HeightNet(args.get("model", "vits"), height_scale=args.get("height_scale", 3.0))
    # best.pt stores EMA weights when EMA was enabled; keys match the live model
    state = {k: (v.float() if v.is_floating_point() else v) for k, v in ck["model"].items()}
    model.load_state_dict(state)
    return model.to(device).eval()


def _hann2d(size: int, device: torch.device) -> torch.Tensor:
    w = torch.hann_window(size, periodic=False, device=device).clamp(min=1e-3)
    return w[:, None] * w[None, :]


@torch.no_grad()
def predict_height(
    model: torch.nn.Module,
    rgb_u8: np.ndarray,
    window: int = 0,
    stride: int = 0,
    batch_size: int = 8,
    tta: bool = False,
    amp_dtype: torch.dtype | None = torch.float16,
    device: torch.device | None = None,
) -> np.ndarray:
    """rgb_u8 (H,W,3) -> height metres float32 (H,W). Images smaller than ``window`` are upsampled."""
    device = device or next(model.parameters()).device
    if not window:  # patch-aligned default: 518 for DINOv2-HF (14), 512 for HRCH (16)
        window = 512 if patch_multiple(getattr(model, "name", "vits")) == 16 else 518
    stride = stride or window // 2
    x = normalize(torch.from_numpy(np.ascontiguousarray(rgb_u8)).permute(2, 0, 1)).to(device)[None]
    _, _, H, W = x.shape
    scale = 1.0
    if min(H, W) < window:
        scale = window / min(H, W)
        x = F.interpolate(x, scale_factor=scale, mode="bilinear", align_corners=False, antialias=False)
    _, _, h, w = x.shape

    ys = list(range(0, max(h - window, 0) + 1, stride))
    xs = list(range(0, max(w - window, 0) + 1, stride))
    if ys[-1] + window < h:
        ys.append(h - window)
    if xs[-1] + window < w:
        xs.append(w - window)
    coords = [(y0, x0) for y0 in ys for x0 in xs]

    acc = torch.zeros((h, w), device=device, dtype=torch.float32)
    wsum = torch.zeros_like(acc)
    weight = _hann2d(window, device)
    transforms = [(k, f) for k in range(4) for f in (False, True)] if tta else [(0, False)]

    for i in range(0, len(coords), batch_size):
        chunk = coords[i : i + batch_size]
        patches = torch.cat([x[:, :, y0 : y0 + window, x0 : x0 + window] for y0, x0 in chunk])
        pred_sum = torch.zeros((len(chunk), window, window), device=device)
        for k, flip in transforms:
            p = torch.rot90(patches, k, dims=(-2, -1))
            if flip:
                p = torch.flip(p, dims=(-1,))
            with torch.autocast(device_type=device.type, dtype=amp_dtype or torch.float32, enabled=amp_dtype is not None and device.type == "cuda"):
                out = model(p).float()
            if flip:
                out = torch.flip(out, dims=(-1,))
            pred_sum += torch.rot90(out, -k, dims=(-2, -1))
        pred = pred_sum / len(transforms)
        for j, (y0, x0) in enumerate(chunk):
            acc[y0 : y0 + window, x0 : x0 + window] += pred[j] * weight
            wsum[y0 : y0 + window, x0 : x0 + window] += weight

    height = (acc / wsum.clamp(min=1e-6)).clamp(min=0)
    if scale != 1.0:
        height = F.interpolate(height[None, None], size=(H, W), mode="bilinear", align_corners=False)[0, 0]
    return height.cpu().numpy().astype(np.float32)
