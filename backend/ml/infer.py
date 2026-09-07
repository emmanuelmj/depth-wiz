"""Full-resolution inference: sliding 518x518 windows, Hann-weighted blending, optional dihedral TTA."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .model import normalize
from .model import HeightNet, patch_multiple


def load_model(ckpt_path: str | Path, device: torch.device, *, model_config: dict | None = None) -> HeightNet:
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    args = ck.get("args", {})
    options = {"model_config": model_config} if model_config is not None else {}
    model = HeightNet(args.get("model", "vits"), height_scale=args.get("height_scale", 3.0),
                      seg_classes=int(args.get("seg_classes", 0) or 0), **options)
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


@torch.no_grad()
def predict_height_and_classes(model, rgb_u8: np.ndarray, window: int = 0, stride: int = 0, batch_size: int = 8, tta: bool = False,
                               amp_dtype: torch.dtype | None = torch.float16, device: torch.device | None = None):
    """Like predict_height but also returns (classes uint8 (H,W), confidence float32 (H,W)) from the segmentation head,
    blended over windows with the same Hann weights (softmax probabilities are averaged)."""
    assert getattr(model, "seg_classes", 0) > 0, "checkpoint has no segmentation head"
    device = device or next(model.parameters()).device
    if not window:
        window = 512 if patch_multiple(getattr(model, "name", "vits")) == 16 else 518
    stride = stride or window // 2
    x = normalize(torch.from_numpy(np.ascontiguousarray(rgb_u8)).permute(2, 0, 1)).to(device)[None]
    _, _, H, W = x.shape
    scale = 1.0
    if min(H, W) < window:
        scale = window / min(H, W)
        x = F.interpolate(x, scale_factor=scale, mode="bilinear", align_corners=False)
    _, _, h, w = x.shape
    ys = list(range(0, max(h - window, 0) + 1, stride))
    xs = list(range(0, max(w - window, 0) + 1, stride))
    if ys[-1] + window < h:
        ys.append(h - window)
    if xs[-1] + window < w:
        xs.append(w - window)
    coords = [(y0, x0) for y0 in ys for x0 in xs]
    K = model.seg_classes
    acc = torch.zeros((h, w), device=device)
    probs = torch.zeros((K, h, w), device=device)
    wsum = torch.zeros((h, w), device=device)
    weight = _hann2d(window, device)
    transforms = [(k, f) for k in range(4) for f in (False, True)] if tta else [(0, False)]
    for i in range(0, len(coords), batch_size):
        chunk = coords[i : i + batch_size]
        patches = torch.cat([x[:, :, y0 : y0 + window, x0 : x0 + window] for y0, x0 in chunk])
        hsum = torch.zeros((len(chunk), window, window), device=device)
        psum = torch.zeros((len(chunk), K, window, window), device=device)
        for k, flip in transforms:
            p = torch.rot90(patches, k, dims=(-2, -1))
            if flip:
                p = torch.flip(p, dims=(-1,))
            with torch.autocast(device_type=device.type, dtype=amp_dtype or torch.float32, enabled=amp_dtype is not None and device.type == "cuda"):
                hh, logits = model(p, return_seg=True)
            hh, pr = hh.float(), logits.float().softmax(1)
            if flip:
                hh, pr = torch.flip(hh, dims=(-1,)), torch.flip(pr, dims=(-1,))
            hsum += torch.rot90(hh, -k, dims=(-2, -1))
            psum += torch.rot90(pr, -k, dims=(-2, -1))
        hsum /= len(transforms)
        psum /= len(transforms)
        for j, (y0, x0) in enumerate(chunk):
            acc[y0 : y0 + window, x0 : x0 + window] += hsum[j] * weight
            probs[:, y0 : y0 + window, x0 : x0 + window] += psum[j] * weight
            wsum[y0 : y0 + window, x0 : x0 + window] += weight
    height = (acc / wsum.clamp(min=1e-6)).clamp(min=0)
    probs = probs / wsum.clamp(min=1e-6)
    if scale != 1.0:
        height = F.interpolate(height[None, None], size=(H, W), mode="bilinear", align_corners=False)[0, 0]
        probs = F.interpolate(probs[None], size=(H, W), mode="bilinear", align_corners=False)[0]
    conf, cls = probs.max(0)
    return height.cpu().numpy().astype(np.float32), cls.cpu().numpy().astype(np.uint8), conf.cpu().numpy().astype(np.float32)


def clean_surface(height: np.ndarray, classes: np.ndarray, roof_quantile: float = 70.0, min_building_px: int = 30) -> np.ndarray:
    """Semantic regularisation for the 3D city view (NOT for scoring against LiDAR, which is a first-return surface):
    ground / road / water -> 0, each building component -> flat roof at its upper-quantile height, trees untouched.
    GAMUS class ids: 0 other, 1 ground, 2 low veg, 3 building, 4 water, 5 road, 6 tree."""
    from scipy import ndimage

    out = height.copy()
    out[np.isin(classes, (1, 4, 5))] = 0.0
    out[classes == 2] = np.minimum(out[classes == 2], 1.0)
    labels, n = ndimage.label(classes == 3)
    if n:
        idx = np.arange(1, n + 1)
        sizes = ndimage.sum(np.ones_like(labels), labels, idx)
        roofs = ndimage.labeled_comprehension(height, labels, idx, lambda v: np.percentile(v, roof_quantile), float, 0.0)
        lut = np.zeros(n + 1, np.float32)
        lut[1:] = np.where(sizes >= min_building_px, roofs, 0.0)
        keep = labels > 0
        out[keep] = np.where(lut[labels[keep]] > 0, lut[labels[keep]], out[keep])
    return out.astype(np.float32)
