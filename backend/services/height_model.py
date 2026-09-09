"""Single-view height model service: loads a fine-tuned DepthWizard checkpoint and predicts above-ground height
(AGL, metres) at native resolution with sliding-window inference.

Checkpoint discovery order:
  1. $DEPTHWIZARD_CKPT (explicit path; a missing file is an error)
  2. checkpoints/*.pt  (newest first)
  3. $DEPTHWIZARD_CKPT_URL (downloaded once into checkpoints/)
The checkpoint is the `<run>-best.pt` published by the training workflow (fp16 weights + training args).
"""
from __future__ import annotations

import os
import hashlib
import json
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np

CKPT_DIR = Path(os.getenv("DEPTHWIZARD_CKPT_DIR", "checkpoints"))

_lock = threading.Lock()
_inference_lock = threading.Lock()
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
    if env:
        checkpoint = Path(env)
        if not checkpoint.is_file():
            raise FileNotFoundError(f"DEPTHWIZARD_CKPT does not point to an existing checkpoint file: {checkpoint}")
        return checkpoint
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
        try:
            ckpt = find_checkpoint()
            if ckpt is None:
                _info = {"loaded": False, "error": f"no checkpoint (*.pt) in {CKPT_DIR.resolve()}", **st}
                return None
            import torch

            from backend.ml import load_model

            approval = None
            if os.getenv("DEPTHWIZARD_REQUIRE_HEIGHT_APPROVAL") == "1":
                from backend.services.model_approval import approved_height_checkpoint
                approval = approved_height_checkpoint(ckpt)
            options = {}
            config_sha256 = None
            config_path = os.getenv("DEPTHWIZARD_MODEL_CONFIG")
            if config_path:
                config_file = Path(config_path)
                if config_file.suffix != ".json" or config_file.stat().st_size > 64 * 1024:
                    raise ValueError("Local model configuration must be a bounded JSON file")
                content = config_file.read_bytes()
                model_config = json.loads(content)
                if not isinstance(model_config, dict):
                    raise ValueError("Local model configuration must be a JSON object")
                options["model_config"] = model_config
                config_sha256 = hashlib.sha256(content).hexdigest()
            device = torch.device("cuda" if st["has_cuda"] else "cpu")
            t0 = time.time()
            before = ckpt.stat()
            model = load_model(ckpt, device, **options)
            args = torch.load(ckpt, map_location="cpu", weights_only=True).get("args", {})
            with ckpt.open("rb") as stream:
                checkpoint_sha256 = hashlib.file_digest(stream, "sha256").hexdigest()
            after = ckpt.stat()
            if (before.st_ino, before.st_size, before.st_mtime_ns, before.st_ctime_ns) != (
                    after.st_ino, after.st_size, after.st_mtime_ns, after.st_ctime_ns):
                raise RuntimeError("Checkpoint changed while loading; no model was published")
            _info = {"loaded": True, "checkpoint": str(ckpt), "model": args.get("model", "?"),
                     "run": args.get("run_name") or Path(args.get("out", "")).name or "?",
                     "checkpoint_sha256": checkpoint_sha256, "seg_classes": getattr(model, "seg_classes", 0),
                     "segmentation_trained": bool(args.get("seg_weight", 0) > 0),
                     "model_config_sha256": config_sha256,
                     "params_m": round(sum(p.numel() for p in model.parameters()) / 1e6, 1),
                     "device": str(device), "load_seconds": round(time.time() - t0, 1), **st}
            if approval is not None:
                _info["evaluation_approval"] = {"model_sha256": approval["model_sha256"],
                                               "dataset_fingerprint": approval["dataset_fingerprint"],
                                               "protocol": approval["protocol"]}
            _model = model
            print(f"[height_model] loaded {_info['model']} ({_info['params_m']}M) from {ckpt} on {device}", flush=True)
        except Exception as e:  # noqa: BLE001
            _info = {"loaded": False, "error": f"{type(e).__name__}: {e}", **st}
            print(f"[height_model] failed to load: {_info['error']}", flush=True)
        return _model


def info() -> Dict[str, Any]:
    return dict(_info)


def predict_agl(rgb_u8: np.ndarray, tta: bool = False) -> Optional[np.ndarray]:
    """(H,W,3) uint8 -> (H,W) float32 height above ground in metres, or None if no model is available."""
    return _predict(rgb_u8, tta=tta, joint=False)


def predict_agl_and_classes(rgb_u8: np.ndarray, tta: bool = False):
    """One shared forward path returns aligned AGL, GAMUS labels and class probability."""
    return _predict(rgb_u8, tta=tta, joint=True)


def _predict(rgb_u8: np.ndarray, *, tta: bool, joint: bool):
    model = get_model()
    if model is None:
        return None
    import torch
    from fastapi import HTTPException
    from backend.ml import predict_height
    from backend.ml.infer import predict_height_and_classes
    from backend.services.scene_source import check_dimensions

    if rgb_u8.ndim != 3 or rgb_u8.shape[2] != 3 or rgb_u8.dtype != np.uint8:
        raise ValueError("Height inference requires a uint8 RGB image")
    check_dimensions(rgb_u8.shape[1], rgb_u8.shape[0])
    if joint and (getattr(model, "seg_classes", 0) != 7 or _info.get("segmentation_trained") is not True):
        raise RuntimeError("The loaded checkpoint does not contain a trained seven-class GAMUS head")
    device = next(model.parameters()).device
    amp = torch.float16 if device.type == "cuda" else None
    if not _inference_lock.acquire(blocking=False):
        raise HTTPException(503, "Height/land-cover inference is busy; retry shortly", headers={"Retry-After": "2"})
    try:
        if device.type == "cpu":
            threads = os.getenv("DEPTHWIZARD_CPU_THREADS")
            if threads is not None and (not threads.isascii() or not threads.isdigit() or not 1 <= int(threads) <= 256):
                raise ValueError("DEPTHWIZARD_CPU_THREADS must be an integer between 1 and 256")
            torch.set_num_threads(int(threads) if threads is not None else max(1, os.cpu_count() or 1))
        predict = predict_height_and_classes if joint else predict_height
        return predict(model, rgb_u8, batch_size=8 if device.type == "cuda" else 2,
                       tta=tta, amp_dtype=amp, device=device)
    finally:
        _inference_lock.release()
