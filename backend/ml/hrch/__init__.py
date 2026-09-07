"""Meta HighResCanopyHeight (Tolan et al. 2024): DINOv2 ViT-L self-supervised on Maxar satellite imagery + DPT head.

Apache-2.0 code and weights, downloaded from Meta's public S3 bucket (no gate). The only public ViT-L checkpoint is
dynamically int8-quantized; we dequantize it back to fp32 for fine-tuning.
"""
from __future__ import annotations

import os
import urllib.request
from pathlib import Path

import torch
import torch.nn as nn
import torch.utils.checkpoint as cp

from ..fp32tail import bins_expectation, run_fp32_tail

from .backbone import SSLVisionTransformer
from .dpt_head import DPTHead

S3 = "https://dataforgood-fb-data.s3.amazonaws.com/forests/v1/models/saved_checkpoints/"
CHECKPOINTS = {
    "hrch-large": ("compressed_SSLlarge.pth", dict(embed_dim=1024, depth=24, num_heads=16, out_indices=(4, 11, 17, 23)),
                   dict(in_channels=(1024, 1024, 1024, 1024), embed_dims=1024, post_process_channels=[128, 256, 512, 1024])),
    "hrch-huge": ("SSLhuge_satellite.pth", dict(embed_dim=1280, depth=32, num_heads=20, out_indices=(9, 16, 22, 29)),
                  dict(in_channels=(1280, 1280, 1280, 1280), embed_dims=1280, post_process_channels=[160, 320, 640, 1280])),
}
# Maxar colour statistics the model was trained with (inputs in [0,1]); the dataset pipeline uses ImageNet stats.
MAXAR_MEAN = torch.tensor([0.420, 0.411, 0.296]).view(1, 3, 1, 1)
MAXAR_STD = torch.tensor([0.213, 0.156, 0.143]).view(1, 3, 1, 1)
IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def dequantize_state_dict(sd: dict) -> dict:
    out = {}
    for k, v in sd.items():
        if k.endswith("._packed_params._packed_params"):
            prefix = k[: -len("._packed_params._packed_params")]
            w, b = v
            out[prefix + ".weight"] = w.dequantize().float()
            if b is not None:
                out[prefix + ".bias"] = b.detach().float()
        elif k.endswith("._packed_params.dtype") or k.endswith(".scale") or k.endswith(".zero_point"):
            continue
        else:
            out[k] = v
    return out


def download_checkpoint(name: str, cache_dir: str | None = None) -> Path:
    fname = CHECKPOINTS[name][0]
    cache = Path(cache_dir or os.environ.get("HRCH_CACHE", Path.home() / ".cache" / "hrch"))
    cache.mkdir(parents=True, exist_ok=True)
    dst = cache / fname
    if not dst.exists():
        tmp = dst.with_suffix(".part")
        print(f"downloading {S3}{fname} -> {dst}", flush=True)
        urllib.request.urlretrieve(S3 + fname, tmp)
        os.replace(tmp, dst)
    return dst


class HRCHHeightNet(nn.Module):
    """Input: ImageNet-normalised RGB (B,3,H,W), H and W multiples of 16. Output: height in metres (B,H,W)."""

    def __init__(self, name: str = "hrch-large", pretrained: bool = True, grad_checkpointing: bool = False, cache_dir: str | None = None):
        super().__init__()
        _, vit_kw, head_kw = CHECKPOINTS[name]
        self.name = name
        self.backbone = SSLVisionTransformer(**vit_kw)
        self.decode_head = DPTHead(classify=True, n_bins=256, **head_kw)
        self.grad_checkpointing = grad_checkpointing
        # the released model is trained to output height/10 (bins span 0.001..10)
        self.register_buffer("out_scale", torch.tensor(10.0), persistent=False)
        self.register_buffer("in_scale", (IMAGENET_STD / MAXAR_STD), persistent=False)
        self.register_buffer("in_shift", (IMAGENET_MEAN - MAXAR_MEAN) / MAXAR_STD, persistent=False)
        if pretrained:
            ck = torch.load(download_checkpoint(name, cache_dir), map_location="cpu", weights_only=False)
            sd = ck["state_dict"] if "state_dict" in ck else ck
            sd = dequantize_state_dict(sd)
            missing, unexpected = self.load_state_dict(sd, strict=False)
            missing = [m for m in missing if not m.endswith("mask_token")]
            assert not missing and not unexpected, (missing[:5], unexpected[:5])
        # released weights froze patch embed / pos embed / cls token; we fine-tune everything
        self.backbone.frozen_stages = -1
        for p in self.backbone.parameters():
            p.requires_grad = True
        if grad_checkpointing:
            self._enable_checkpointing()

    def _enable_checkpointing(self) -> None:
        for blk in self.backbone.blocks:
            fwd = blk.forward

            def ckpt_forward(x, _fwd=fwd, _blk=blk):
                if _blk.training and torch.is_grad_enabled():
                    return cp.checkpoint(_fwd, x, use_reentrant=False)
                return _fwd(x)

            blk.forward = ckpt_forward

    def _tail(self, fused: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        """Last fusion block + DPTHead tail (projection conv, bin-logit convs, bin expectation) in fp32, one sample.
        Measured fp32 maxima over 192 GAMUS crops: backbone 39, fusion_blocks.3 1.8e5, project 1.1e5, logits 2e7."""
        h = self.decode_head
        with torch.autocast(device_type=fused.device.type, enabled=False):
            fused = h.fusion_blocks[-1](fused.float(), skip.float())
            out = h.project(fused)
            logits = h.conv_depth(out)
            bins = torch.linspace(h.min_depth, h.max_depth, h.n_bins, device=fused.device, dtype=torch.float32)
            return bins_expectation(logits, bins, eps=0.1)

    def forward(self, x: torch.Tensor, return_fused: bool = False):
        x = x * self.in_scale + self.in_shift  # ImageNet-normalised -> Maxar-normalised (exact per-channel affine)
        feats = self.backbone(x)
        h = self.decode_head
        # DPTHead.forward split so everything from the last fusion block on runs in fp32 (values far past fp16's 65504
        # -> inf -> inf/inf = NaN under autocast). The backbone and the first three fusion blocks stay in fp16.
        x = h.reassemble_blocks(list(feats))
        x = [h.convs[i](f) for i, f in enumerate(x)]
        fused = h.fusion_blocks[0](x[-1])
        for i in range(1, len(h.fusion_blocks) - 1):
            fused = h.fusion_blocks[i](fused, x[-(i + 1)])
        height = run_fp32_tail(self._tail, self.training, fused, x[0]) * self.out_scale
        return (height, fused) if return_fused else height
