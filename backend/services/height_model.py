"""Single-view height model service: loads a fine-tuned DepthWizard checkpoint and predicts above-ground height
(AGL, metres) at native resolution with sliding-window inference.

Checkpoint discovery order:
  1. $DEPTHWIZARD_CKPT (path)
  2. checkpoints/*.pt  (newest first)
  3. $DEPTHWIZARD_CKPT_URL (downloaded once into checkpoints/)
The checkpoint is the `<run>-best.pt` published by the training workflow (fp16 weights + training args).
"""
from __future__ import annotations

import os
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np

CKPT_DIR = Path(os.getenv("DEPTHWIZARD_CKPT_DIR", "checkpoints"))

_lock = threading.Lock()
_model = None
_info: Dict[str, Any] = {"loaded": False}


def torch_status() -> Dict[str, Any]:
    try:
        import torch

        return {"has_pytorch": True, "has_cuda": torch.cuda.is_available(),
                "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"}
    except ImportError:
        return {"has_pytorch": False, "has_cuda": False, "device_name": "CPU"}


def find_checkpoint() -> Optional[Path]:
    env = os.getenv("DEPTHWIZARD_CKPT")
    if env and Path(env).exists():
        return Path(env)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    pts = sorted(CKPT_DIR.glob("*.pt"), key=lambda p: p.stat().st_mtime, reverse=True)
    if pts:
        return pts[0]
    url = os.getenv("DEPTHWIZARD_CKPT_URL")
    if url:
        dst = CKPT_DIR / Path(url.split("?")[0]).name
        if not dst.exists():
            print(f"[height_model] downloading {url} -> {dst}", flush=True)
            tmp = dst.with_suffix(".part")
            urllib.request.urlretrieve(url, tmp)
            os.replace(tmp, dst)
        return dst
    return None


def get_model():
    """Lazily loads the model once (thread-safe). Returns None when torch or a checkpoint is unavailable."""
    global _model, _info
    if _model is not None or _info.get("error"):
        return _model
    with _lock:
        if _model is not None or _info.get("error"):
            return _model
        st = torch_status()
        if not st["has_pytorch"]:
            _info = {"loaded": False, "error": "PyTorch not installed", **st}
            return None
        ckpt = find_checkpoint()
        if ckpt is None:
            _info = {"loaded": False, "error": f"no checkpoint (*.pt) in {CKPT_DIR.resolve()}", **st}
            return None
        try:
            import torch

            from backend.ml import load_model

            device = torch.device("cuda" if st["has_cuda"] else "cpu")
            t0 = time.time()
            _model = load_model(ckpt, device)
            args = torch.load(ckpt, map_location="cpu", weights_only=False).get("args", {})
            _info = {"loaded": True, "checkpoint": str(ckpt), "model": args.get("model", "?"),
                     "run": args.get("run_name") or Path(args.get("out", "")).name or "?",
                     "params_m": round(sum(p.numel() for p in _model.parameters()) / 1e6, 1),
                     "device": str(device), "load_seconds": round(time.time() - t0, 1), **st}
            print(f"[height_model] loaded {_info['model']} ({_info['params_m']}M) from {ckpt} on {device}", flush=True)
        except Exception as e:  # noqa: BLE001
            _info = {"loaded": False, "error": f"{type(e).__name__}: {e}", **st}
            print(f"[height_model] failed to load: {_info['error']}", flush=True)
        return _model


def info() -> Dict[str, Any]:
    return dict(_info)


def predict_agl(rgb_u8: np.ndarray, tta: bool = False) -> Optional[np.ndarray]:
    """(H,W,3) uint8 -> (H,W) float32 height above ground in metres, or None if no model is available."""
    model = get_model()
    if model is None:
        return None
    import torch

    from backend.ml import predict_height

    device = next(model.parameters()).device
    amp = torch.float16 if device.type == "cuda" else None
    if device.type == "cpu":
        torch.set_num_threads(max(1, os.cpu_count() or 1))
    return predict_height(model, rgb_u8, batch_size=8 if device.type == "cuda" else 2, tta=tta, amp_dtype=amp, device=device)
