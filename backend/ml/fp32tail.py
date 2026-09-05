"""Memory-lean fp32 execution of a model's final layers (the "tail").

The Meta DPT heads end with 256-bin logits at full resolution: 256 x 512 x 512 x fp32 = 256 MB *per sample*, and the
values reach ~1e7 (the last fusion block already hits ~2e5 on some tiles), so this part cannot run in fp16. Doing it batched in fp32 spikes memory by several GB (the T4 has
15.5 GB), so we run one sample at a time and, during training, under activation checkpointing so nothing but the fused
feature map is kept for backward (the recompute is ~5 % of the model's FLOPs).
"""
from __future__ import annotations

from typing import Callable

import torch
import torch.utils.checkpoint as cp


def run_fp32_tail(fn: Callable[..., torch.Tensor], training: bool, *tensors: torch.Tensor) -> torch.Tensor:
    """fn maps per-sample (1, C_i, h_i, w_i) feature maps to a (1, H, W) fp32 output; tensors are (B, C_i, h_i, w_i)."""
    use_ckpt = training and torch.is_grad_enabled() and any(t.requires_grad for t in tensors)
    outs = []
    for b in range(tensors[0].shape[0]):
        parts = [t[b : b + 1] for t in tensors]
        outs.append(cp.checkpoint(fn, *parts, use_reentrant=False) if use_ckpt else fn(*parts))
    return torch.cat(outs, dim=0)


def bins_expectation(logits: torch.Tensor, bins: torch.Tensor, eps: float) -> torch.Tensor:
    """softmax-free bin expectation used by both heads: sum_k (relu(l_k)+eps) * bin_k / sum_k (relu(l_k)+eps).

    clamp_min saves its *input* for backward (relu would save its output), which makes the in-place add_ legal and
    avoids one full-size copy. Returns (B, H, W).
    """
    l = logits.clamp_min(0).add_(eps)
    return torch.einsum("bkhw,k->bhw", l, bins) / l.sum(dim=1)
