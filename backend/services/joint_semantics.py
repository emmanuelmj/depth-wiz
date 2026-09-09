"""Explicit, content-bound GAMUS head adapter for the loaded height checkpoint."""
from collections import OrderedDict
import hashlib
import os
from pathlib import Path
import threading

import numpy as np
from fastapi import HTTPException

from backend.services import height_model
from backend.services.scene_source import PROJECT_ROOT, SceneSource
from backend.services.semantic_model import (
    MAX_ARRAY_BYTES, SemanticPlan, _array, _fingerprint, _json, _local_file, _signature, _validate_common,
)

CLASS_MAP = {"0": "unknown", "1": "ground", "2": "vegetation", "3": "building",
             "4": "water", "5": "road", "6": "tree"}
ADAPTER_VERSION = "heightnet-gamus7-joint-v1"
_verified = OrderedDict()
_lock = threading.Lock()


def array_digest(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def _sha(value):
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def runtime_plan(*, require_loaded=True):
    configured = os.getenv("DEPTHWIZARD_JOINT_SEMANTIC_CONFIG")
    if not configured:
        raise HTTPException(503, "Joint land-cover inference requires an explicitly reviewed checkpoint-bound configuration")
    path = Path(configured)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    path = path.resolve()
    if not path.is_relative_to(PROJECT_ROOT.resolve()) or not path.is_file():
        raise HTTPException(503, "Joint land-cover configuration must be a project-local JSON file")
    metadata = _json(path)
    _validate_common(metadata)
    if (metadata.get("class_map") != CLASS_MAP or metadata.get("expected_seg_classes") != 7
            or metadata.get("model", {}).get("architecture") != "HeightNetJoint"
            or not _sha(metadata.get("checkpoint_sha256"))
            or metadata["model"]["revision"] != metadata["checkpoint_sha256"]
            or metadata.get("model_config_sha256") is not None and not _sha(metadata["model_config_sha256"])):
        raise HTTPException(503, "Joint head configuration does not match the reviewed seven-class GAMUS adapter")
    if require_loaded:
        if height_model.get_model() is None:
            reason = height_model.info().get("error") or "See /api/engine/status for model availability"
            raise HTTPException(503, f"The configured joint height/land-cover model is unavailable: {reason}")
        current = height_model.info()
        if (current.get("seg_classes") != 7 or current.get("segmentation_trained") is not True
                or current.get("checkpoint_sha256") != metadata["checkpoint_sha256"]
                or current.get("model_config_sha256") != metadata.get("model_config_sha256")):
            raise HTTPException(503, "Loaded weights/configuration do not match the reviewed trained land-cover head")
    return path, {
        **metadata, "confidence_kind": "mapped_softmax_probability",
        "inference": {"provider": "joint", "adapter": ADAPTER_VERSION,
                      "taxonomy": "GAMUS-7", "vegetation_semantics": "low-vegetation",
                      "checkpoint_sha256": metadata["checkpoint_sha256"],
                      "model_config_sha256": metadata.get("model_config_sha256"),
                      "seg_classes": 7, "probability": "Hann-averaged window softmax; not calibrated accuracy"},
    }


def validate_prediction(rgb, height, labels, confidence):
    shape = rgb.shape[:2]
    if (height.shape != shape or height.dtype != np.float32 or not np.isfinite(height).all()
            or np.any(height < 0) or labels.shape != shape or labels.dtype != np.uint8
            or np.any(labels > 6) or confidence.shape != shape or confidence.dtype != np.float32
            or not np.isfinite(confidence).all() or np.any(confidence < 0) or np.any(confidence > 1)):
        raise HTTPException(503, "Joint model returned invalid or misaligned height/land-cover arrays")


def predict_products(rgb, *, tta=False):
    _, metadata = runtime_plan()
    if os.getenv("DEPTHWIZARD_SEMANTIC_ENABLE_INFERENCE") != "1":
        raise HTTPException(503, "Joint land-cover inference is disabled")
    result = height_model.predict_agl_and_classes(rgb, tta=tta)
    if result is None:
        raise HTTPException(503, "Joint height/land-cover inference returned no output")
    height, labels, confidence = result
    validate_prediction(rgb, height, labels, confidence)
    return height, labels, confidence, metadata


def save_products(directory: Path, rgb, height, labels, confidence, metadata, *, tta=False):
    validate_prediction(rgb, height, labels, confidence)
    hashes = {}
    for name, array in (("joint_labels.npy", labels), ("joint_confidence.npy", confidence)):
        path = directory / name
        partial = path.with_suffix(".npy.part")
        if path.is_symlink() or partial.is_symlink():
            raise HTTPException(422, "Invalid joint prediction asset path")
        try:
            with partial.open("wb") as stream:
                np.save(stream, array, allow_pickle=False)
            with partial.open("rb") as stream:
                hashes[name] = hashlib.file_digest(stream, "sha256").hexdigest()
            os.replace(partial, path)
        finally:
            partial.unlink(missing_ok=True)
    return {
        "version": 1, "adapter": ADAPTER_VERSION, "class_map": CLASS_MAP,
        "checkpoint_sha256": metadata["checkpoint_sha256"], "model_config_sha256": metadata.get("model_config_sha256"),
        "rgb_sha256": array_digest(rgb), "agl_sha256": array_digest(height), "tta": bool(tta),
        "labels_file": "joint_labels.npy", "confidence_file": "joint_confidence.npy",
        "labels_sha256": hashes["joint_labels.npy"], "confidence_sha256": hashes["joint_confidence.npy"],
    }


def _verify_assets(paths, expected):
    signature = (_signature(paths), tuple(expected))
    with _lock:
        if signature in _verified:
            _verified.move_to_end(signature)
            return
        for path, digest in zip(paths, expected):
            if not _sha(digest) or path.suffix != ".npy" or path.stat().st_size > MAX_ARRAY_BYTES:
                raise HTTPException(422, "Invalid bounded joint prediction metadata")
            with path.open("rb") as stream:
                actual = hashlib.file_digest(stream, "sha256").hexdigest()
            if actual != digest:
                raise HTTPException(409, "Joint prediction bytes do not match their source-bound metadata")
        if signature[0] != _signature(paths):
            raise HTTPException(409, "Joint prediction files changed during verification")
        _verified[signature] = True
        while len(_verified) > 2:
            _verified.popitem(last=False)


def plan_for(source: SceneSource):
    path, metadata = runtime_plan(require_loaded=False)
    directory = source.height_path.parent
    stored = source.metadata.get("semantic_prediction")
    paths, labels, confidence = [path], None, None
    origin = "local-joint-height-model"
    if stored is not None:
        if (not isinstance(stored, dict) or stored.get("version") != 1 or stored.get("adapter") != ADAPTER_VERSION
                or stored.get("class_map") != CLASS_MAP):
            raise HTTPException(422, "Stored joint predictions use an unsupported taxonomy or encoding")
        same_model = (stored.get("checkpoint_sha256") == metadata["checkpoint_sha256"]
                      and stored.get("model_config_sha256") == metadata.get("model_config_sha256"))
        if same_model:
            if (stored.get("rgb_sha256") != array_digest(source.rgb) or source.agl is None
                    or stored.get("agl_sha256") != array_digest(source.agl)):
                raise HTTPException(409, "Stored joint masks do not match the source RGB/AGL")
            labels = _local_file(directory, stored.get("labels_file"))
            confidence = _local_file(directory, stored.get("confidence_file"))
            _verify_assets([labels, confidence], [stored.get("labels_sha256"), stored.get("confidence_sha256")])
            paths.extend((labels, confidence))
            origin = "joint-upload-predictions"
            metadata["inference"].update(shared_forward=True, tta=stored.get("tta", False))
        else:
            metadata["inference"]["note"] = "Stored masks belong to another model; the explicitly selected joint head is run instead."
    metadata["inference"].setdefault("shared_forward", False)
    fingerprint, signature = _fingerprint(paths, {
        "source_revision": source.revision, "adapter": ADAPTER_VERSION, "metadata": metadata,
    })
    return SemanticPlan(origin, fingerprint, signature, metadata, directory, labels, confidence)


def predict(source: SceneSource, plan: SemanticPlan):
    if plan.origin == "joint-upload-predictions":
        labels = _array(plan.labels_path, source.surface.shape, labels=True)
        confidence = _array(plan.confidence_path, source.surface.shape, labels=False)
        return labels, confidence
    _, labels, confidence, metadata = predict_products(source.rgb)
    if (metadata["checkpoint_sha256"] != plan.metadata["checkpoint_sha256"]
            or metadata.get("model_config_sha256") != plan.metadata.get("model_config_sha256")):
        raise HTTPException(409, "Joint provider changed during inference; reload the scene")
    return labels, confidence
