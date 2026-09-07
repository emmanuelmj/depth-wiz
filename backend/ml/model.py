"""Backbones for single-view metric height regression. Output is height in metres, shape (B, H, W).

  vits / vitb / vitl        Depth Anything V2 (DINOv2 backbone pretrained on egocentric photos) + DPT head, via HF.
  vits-metric / vitb-metric Depth Anything V2 metric-outdoor variants.
  hrch-large / hrch-huge    Meta HighResCanopyHeight: DINOv2 ViT-L/H self-supervised on Maxar *satellite* imagery + DPT
                            head trained on airborne-LiDAR heights. Apache-2.0, ungated. Zero-shot r~0.8 on GAMUS.
  chmv2                     Meta CHMv2 (Mar 2026): DINOv3 ViT-L/16 pretrained on 493M satellite images + DPT head trained
                            on airborne-LiDAR canopy heights, metric output 0-96 m. DINOv3 licence, gated (needs HF_TOKEN).
                            Zero-shot on GAMUS: RMSE 5.0 m, r 0.77, d3 0.67.
"""
from __future__ import annotations

import re

import torch
import torch.nn as nn

from .fp32tail import bins_expectation, run_fp32_tail

# ViT-S is Apache-2.0; Base/Large are CC-BY-NC-4.0 (fine for the hackathon, flag it in the docs).
HF_MODEL_IDS = {
    "vits": "depth-anything/Depth-Anything-V2-Small-hf",
    "vitb": "depth-anything/Depth-Anything-V2-Base-hf",
    "vitl": "depth-anything/Depth-Anything-V2-Large-hf",
    "vits-metric": "depth-anything/Depth-Anything-V2-Metric-Outdoor-Small-hf",
    "vitb-metric": "depth-anything/Depth-Anything-V2-Metric-Outdoor-Base-hf",
}

_BLOCK_RE = re.compile(r"(?:^|\.)(?:blocks|layer)\.(\d+)\.")


CHMV2_ID = "facebook/dinov3-vitl16-chmv2-dpt-head"
# CHMv2 and HRCH were both trained on Maxar imagery with these stats; the data pipeline emits ImageNet-normalised tensors
MAXAR_MEAN = torch.tensor([0.420, 0.411, 0.296]).view(1, 3, 1, 1)
MAXAR_STD = torch.tensor([0.213, 0.156, 0.143]).view(1, 3, 1, 1)
IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def patch_multiple(name: str) -> int:
    """Input sizes must be a multiple of this (14 for DINOv2-HF DA-V2, 16 for HRCH / CHMv2)."""
    return 16 if name.startswith(("hrch", "chmv2")) else 14


class SegHead(nn.Module):
    """Light land-cover head on the DPT fused features (shared with the height head): 3x3 conv + GN + GELU + 1x1."""

    def __init__(self, in_ch: int, n_classes: int, hidden: int = 128):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(in_ch, hidden, 3, padding=1, bias=False), nn.GroupNorm(16, hidden), nn.GELU(),
                                 nn.Conv2d(hidden, n_classes, 1))

    def forward(self, fused: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
        return nn.functional.interpolate(self.net(fused), size=size, mode="bilinear", align_corners=False)


class HeightNet(nn.Module):
    """Output: height in metres (B,H,W); with seg_classes > 0 also land-cover logits (B,K,H,W) via forward(x, return_seg=True)."""

    def __init__(self, name: str = "vits", height_scale: float = 3.0, grad_checkpointing: bool = False,
                 seg_classes: int = 0, model_config: dict | None = None):
        super().__init__()
        if model_config is not None and (
                name != "chmv2" or model_config.get("model_type") != "chmv2" or model_config.get("auto_map")):
            raise ValueError("Explicit local model configuration is supported only for the built-in CHMv2 architecture")
        self.name = name
        self.seg_classes = seg_classes
        self.is_hrch = name.startswith("hrch")
        self.is_chmv2 = name == "chmv2"
        if self.is_hrch:
            from .hrch import HRCHHeightNet

            self.net = HRCHHeightNet(name, pretrained=True, grad_checkpointing=grad_checkpointing)
            self.height_scale = nn.Parameter(torch.tensor(1.0), requires_grad=False)
        elif self.is_chmv2:
            from transformers import CHMv2Config, CHMv2ForDepthEstimation

            # A full trained checkpoint can supply all weights without fetching
            # another pretrained model. The caller must load its state strictly.
            self.net = (CHMv2ForDepthEstimation(CHMv2Config.from_dict(model_config)) if model_config is not None
                        else CHMv2ForDepthEstimation.from_pretrained(CHMV2_ID))
            # DINOv3 randomly rescales/shifts RoPE coordinates in train mode (up to 2x); that perturbs metric output by
            # metres per forward. Our GSD jitter in the data pipeline is the controlled equivalent, so switch it off.
            for k in ("pos_embed_rescale", "pos_embed_shift", "pos_embed_jitter"):
                setattr(self.net.config.backbone_config, k, None)
                setattr(self.net.backbone.config, k, None)
            self.height_scale = nn.Parameter(torch.tensor(1.0), requires_grad=False)
            self.register_buffer("in_scale", IMAGENET_STD / MAXAR_STD, persistent=False)
            self.register_buffer("in_shift", (IMAGENET_MEAN - MAXAR_MEAN) / MAXAR_STD, persistent=False)
            if grad_checkpointing:
                self.net.gradient_checkpointing_enable()
        else:
            from transformers import AutoModelForDepthEstimation

            self.net = AutoModelForDepthEstimation.from_pretrained(HF_MODEL_IDS.get(name, name))
            # pretrained head emits relative inverse depth; from nadir that is monotonic with height, so a fixed
            # multiplier (~2.9 = least-squares fit to GAMUS) puts the initial output in the right ballpark
            self.height_scale = nn.Parameter(torch.tensor(float(height_scale)), requires_grad=False)
            if grad_checkpointing:
                try:
                    self.net.gradient_checkpointing_enable()
                except (ValueError, AttributeError) as e:
                    print(f"gradient checkpointing unavailable: {e}")

        if seg_classes > 0:
            if self.is_hrch:
                fused_ch = self.net.decode_head.fusion_blocks[0].project.conv.out_channels
            elif self.is_chmv2:
                fused_ch = self.net.config.fusion_hidden_size
            else:
                fused_ch = self.net.config.fusion_hidden_size
            self.seg_head = SegHead(fused_ch, seg_classes)

    def forward(self, x: torch.Tensor, return_seg: bool = False):
        """Returns height (B,H,W), or (height, seg_logits (B,K,H,W)) when return_seg (requires seg_classes > 0)."""
        if self.is_hrch:
            height, fused = self.net(x, return_fused=True)
        elif self.is_chmv2:
            height, fused = self._forward_chmv2(x)
        else:
            height, fused = self._forward_dav2(x)
        if not return_seg:
            return height
        assert self.seg_classes > 0, "model was built without a segmentation head"
        return height, self.seg_head(fused, x.shape[-2:])

    def _forward_dav2(self, x: torch.Tensor):
        """DepthAnythingForDepthEstimation.forward, split to expose the fused DPT features."""
        net = self.net
        ps = net.config.patch_size
        ph, pw = x.shape[-2] // ps, x.shape[-1] // ps
        feats = list(net.backbone(x).feature_maps)
        fused = net.neck(feats, ph, pw)
        out = net.head(fused, ph, pw)
        if out.shape[-2:] != x.shape[-2:]:
            out = nn.functional.interpolate(out[:, None], size=x.shape[-2:], mode="bilinear", align_corners=False)[:, 0]
        return out * self.height_scale, fused[-1]

    def _chmv2_tail(self, fused: torch.Tensor) -> torch.Tensor:
        """CHMv2UpsampleConvHead + CHMv2FeaturesToDepth (mixlog bins) in fp32 for one sample. Matches HF's
        _create_outputs_with_mixlog_norm: relu, +1e-8 shift (the per-sample min of a relu output is >= 0, so HF's
        clamped shift is exactly 1e-8), normalise, expectation over bins, clamp, x8."""
        net = self.net
        with torch.autocast(device_type=fused.device.type, enabled=False):
            logits = net.head.conv_depth(fused.float())
            f2d = net.features_to_depth
            bins = f2d._create_mixlog_bins(logits.shape[1], logits.device).clamp_min(f2d._mixlog_eps)
            return bins_expectation(logits, bins, eps=f2d._mixlog_eps_shift).clamp_min(f2d._mixlog_eps) * 8.0

    def _forward_chmv2(self, x: torch.Tensor) -> torch.Tensor:
        """CHMv2ForDepthEstimation.forward with the bin-logit convs + bin normalisation forced to fp32: on real
        imagery those logits reach ~1e7 (fp16 max is 65504), while the DINOv3 backbone stays below ~2e3."""
        x = x * self.in_scale + self.in_shift
        net = self.net
        ps = net.config.patch_size
        ph, pw = x.shape[-2] // ps, x.shape[-1] // ps
        bb = net.backbone(x)
        feats = list(zip(bb.feature_maps, bb.cls_tokens))
        fused = net.head.forward_features(feats, ph, pw)
        depth = run_fp32_tail(self._chmv2_tail, self.training, fused)
        if depth.shape[-2:] != x.shape[-2:]:
            depth = nn.functional.interpolate(depth[:, None], size=x.shape[-2:], mode="bilinear", align_corners=False)[:, 0]
        return depth, fused

    @property
    def num_blocks(self) -> int:
        if self.is_hrch:
            return len(self.net.backbone.blocks)
        return self.net.config.backbone_config.num_hidden_layers

    def freeze_blocks(self, n: int) -> int:
        """Freeze embeddings + the first n transformer blocks of the backbone (they barely move under LLRD anyway;
        no backward through them saves ~n/depth of the backbone's backward + activation memory). Returns frozen params."""
        frozen = 0
        for name, p in self.named_parameters():
            if not name.startswith("net.backbone."):
                continue
            m = _BLOCK_RE.search(name)
            if (m is None and n > 0) or (m is not None and int(m.group(1)) < n):
                p.requires_grad_(False)
                frozen += p.numel()
        return frozen

    def param_groups(self, lr: float, head_lr_mult: float = 10.0, weight_decay: float = 0.01, llrd: float = 1.0):
        """Backbone vs head LR split, plus optional layer-wise LR decay (block i gets lr * llrd**(depth - 1 - i);
        embeddings get lr * llrd**depth). No weight decay on norms / biases / embeddings. Covers every trainable
        parameter of this module (DPT head, bins/scale, segmentation head, ...)."""
        depth = self.num_blocks
        groups: dict[tuple, dict] = {}
        for n, p in self.named_parameters():
            if not p.requires_grad:
                continue
            if n.startswith("net.backbone."):
                m = _BLOCK_RE.search(n)
                group_lr = lr * (llrd ** (depth - 1 - int(m.group(1))) if m else llrd**depth)
            else:
                group_lr = lr * head_lr_mult
            no_decay = p.ndim <= 1 or any(k in n for k in ("pos_embed", "cls_token", "position_embeddings", "mask_token"))
            key = (round(group_lr, 12), 0.0 if no_decay else weight_decay)
            groups.setdefault(key, {"params": [], "lr": group_lr, "weight_decay": key[1]})["params"].append(p)
        return sorted(groups.values(), key=lambda g: g["lr"])


def normalize(rgb_u8: torch.Tensor) -> torch.Tensor:
    """uint8 (3,H,W) -> ImageNet-normalised float (3,H,W); mirrors training/dataset.py."""
    return (rgb_u8.float() / 255.0 - IMAGENET_MEAN[0]) / IMAGENET_STD[0]
