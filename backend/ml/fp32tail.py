"""Memory-lean fp32 execution of a model's final layers (the "tail").

The Meta DPT heads end with 256-bin logits at full resolution: 256 x 512 x 512 x fp32 = 256 MB *per sample*, and the
values reach ~1e7, so this part cannot run in fp16. Doing it batched in fp32 spikes memory by several GB (the T4 has
15.5 GB), so we run one sample at a time and, during training, under activation checkpointing so nothing but the fused
feature map is kept for backward (the recompute is ~5 % of the model's FLOPs).
"""
from __future__ import annotations

from typing import Callable

import torch
import torch.utils.checkpoint as cp


def run_fp32_tail(fn: Callable[[torch.Tensor], torch.Tensor], fused: torch.Tensor, training: bool) -> torch.Tensor:
    """fn maps a (1, C, h, w) feature map to a (1, H, W) fp32 output; fused is (B, C, h, w)."""
    use_ckpt = training and torch.is_grad_enabled() and fused.requires_grad
    outs = []
    for b in range(fused.shape[0]):
        f = fused[b : b + 1]
        outs.append(cp.checkpoint(fn, f, use_reentrant=False) if use_ckpt else fn(f))
    return torch.cat(outs, dim=0)


def bins_expectation(logits: torch.Tensor, bins: torch.Tensor, eps: float) -> torch.Tensor:
    """softmax-free bin expectation used by both heads: sum_k (relu(l_k)+eps) * bin_k / sum_k (relu(l_k)+eps).

    clamp_min saves its *input* for backward (relu would save its output), which makes the in-place add_ legal and
    avoids one full-size copy. Returns (B, H, W).
    """
    l = logits.clamp_min(0).add_(eps)
    return torch.einsum("bkhw,k->bhw", l, bins) / l.sum(dim=1)
