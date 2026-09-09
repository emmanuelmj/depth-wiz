"""Reviewed local semantic models or source-bound offline predictions.

No downloads, pickle loading, remote code, label guessing, or colour heuristics.
Set DEPTHWIZARD_SEMANTIC_MODEL_DIR to a project-local bundle containing
semantic_config.json, config.json, preprocessor_config.json and safetensors.
Inference additionally requires DEPTHWIZARD_SEMANTIC_ENABLE_INFERENCE=1.
An adjacent semantics.json + labels/confidence .npy bundle needs no model runtime.
"""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
import math
import os
import threading
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from fastapi import HTTPException
from PIL import Image

from backend.services.scene_source import MAX_PIXELS, PROJECT_ROOT, SceneSource, finite_number

CLASS_IDS = {"unknown": 0, "building": 1, "road": 2, "vegetation": 3, "ground": 4, "water": 5, "tree": 6}
ADAPTER_VERSION = "local-semantic-models-v3-tree"
MAX_JSON_BYTES = 64 * 1024
MAX_WEIGHTS_BYTES = 256 * 1024 * 1024
MAX_ARRAY_BYTES = MAX_PIXELS * 4 + 8192
MAX_MODEL_LABELS = 32
MAX_WINDOWS = 32
MAX_WINDOW_PIXELS = 512 * 512
_model_lock = threading.Lock()
_fingerprint_lock = threading.Lock()
_fingerprints: OrderedDict = OrderedDict()
_loaded = None


@dataclass
class SemanticPlan:
    origin: str
    fingerprint: str
    signature: tuple
    metadata: dict
    directory: Path
    labels_path: Path | None = None
    confidence_path: Path | None = None


@dataclass
class SemanticResult:
    labels: np.ndarray
    confidence: np.ndarray
    fingerprint: str
    threshold: float
    model: dict
    provenance: dict


def _reject_constant(value):
    raise ValueError(f"Invalid JSON constant {value}")


def _json(path: Path) -> dict:
    try:
        if path.stat().st_size > MAX_JSON_BYTES:
            raise HTTPException(413, "Semantic metadata is too large")
        result = json.loads(path.read_text(), parse_constant=_reject_constant)
        if not isinstance(result, dict):
            raise ValueError("Expected a JSON object")
        return result
    except HTTPException:
        raise
    except (OSError, ValueError, RecursionError) as exc:
        raise HTTPException(422, "Invalid local semantic metadata") from exc


def _local_file(directory: Path, name: str, *, missing_status=422) -> Path:
    if not isinstance(name, str) or not name or len(name) > 120 or Path(name).name != name or "\\" in name or "\0" in name:
        raise HTTPException(422, "Semantic assets must use local adjacent filenames")
    path = (directory / name).resolve()
    if not path.is_relative_to(directory.resolve()):
        raise HTTPException(422, "Semantic asset escapes its directory")
    if not path.is_file():
        raise HTTPException(missing_status, "Required local semantic asset is missing")
    return path


def _model_metadata(metadata: dict) -> dict:
    model = metadata.get("model")
    if not isinstance(model, dict) or model.get("license_verified") is not True:
        raise HTTPException(503, "Semantic model license has not been explicitly verified")
    if metadata.get("class_mapping_verified") is not True:
        raise HTTPException(503, "Semantic class mapping has not been explicitly verified")
    result = {}
    for key in ("id", "revision", "license", "mapping_source"):
        value = model.get(key)
        if not isinstance(value, str) or not value.strip() or len(value) > 512:
            raise HTTPException(422, f"Semantic model requires explicit {key}")
        result[key] = value
    result["license_verified"] = True
    result["class_mapping_verified"] = True
    result["license_verification"] = "operator-reviewed; not inferred by the server"
    if isinstance(model.get("architecture"), str):
        result["architecture"] = model["architecture"][:120]
    return result


def _class_map(metadata: dict) -> dict[int, int]:
    mapping = metadata.get("class_map")
    if not isinstance(mapping, dict) or not 1 <= len(mapping) <= 256:
        raise HTTPException(422, "An explicit numeric semantic class_map is required")
    result = {}
    for key, value in mapping.items():
        if not isinstance(key, str) or not key.isascii() or not key.isdigit() or len(key) > 3 or int(key) > 255:
            raise HTTPException(422, "Semantic class indices must be integers in [0,255]")
        if not isinstance(value, str) or value not in CLASS_IDS or str(int(key)) != key:
            raise HTTPException(422, "Semantic class_map must explicitly map to " + "/".join(CLASS_IDS))
        result[int(key)] = CLASS_IDS[value]
    return result


def _threshold(metadata: dict) -> float:
    value = metadata.get("confidence_threshold", 0.65)
    if not finite_number(value) or not 0.5 <= value <= 1:
        raise HTTPException(422, "Semantic confidence threshold must be finite and between 0.5 and 1")
    return float(value)


def _validate_common(metadata: dict):
    if type(metadata.get("version")) is not int or metadata["version"] != 1:
        raise HTTPException(422, "Unsupported semantic metadata version")
    _model_metadata(metadata)
    _class_map(metadata)
    _threshold(metadata)


def _signature(paths: list[Path]) -> tuple:
    return tuple((str(path), path.stat().st_size, path.stat().st_mtime_ns, path.stat().st_ctime_ns) for path in paths)


def _fingerprint(paths: list[Path], extra: dict) -> tuple[str, tuple]:
    signature = (_signature(paths), json.dumps(extra, sort_keys=True, separators=(",", ":")))
    with _fingerprint_lock:
        if signature in _fingerprints:
            _fingerprints.move_to_end(signature)
            return _fingerprints[signature], signature
    digest = hashlib.sha256((ADAPTER_VERSION + signature[1]).encode())
    for path in paths:
        digest.update(path.name.encode())
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(256 * 1024), b""):
                digest.update(block)
    if signature[0] != _signature(paths):
        raise HTTPException(409, "Semantic assets changed during preparation")
    value = digest.hexdigest()
    with _fingerprint_lock:
        _fingerprints[signature] = value
        while len(_fingerprints) > 2:
            _fingerprints.popitem(last=False)
    return value, signature


def _check_binding(metadata: dict, source: SceneSource):
    if metadata.get("source_revision") != source.revision:
        raise HTTPException(409, "Semantic masks do not match the current source revision")
    if (metadata.get("width"), metadata.get("height")) != (source.width, source.height):
        raise HTTPException(422, "Semantic mask dimensions do not match the source")


def configured_provider() -> str:
    provider = os.getenv("DEPTHWIZARD_SEMANTIC_PROVIDER", "separate")
    if provider not in ("separate", "joint"):
        raise HTTPException(503, "Semantic provider must be explicitly separate or joint")
    return provider


def plan_for(source: SceneSource) -> SemanticPlan:
    if configured_provider() == "joint":
        from backend.services.joint_semantics import plan_for as joint_plan
        return joint_plan(source)
    adjacent = source.height_path.parent
    sidecar = adjacent / "semantics.json"
    if sidecar.exists():
        sidecar = _local_file(adjacent, "semantics.json")
        metadata = _json(sidecar)
        _validate_common(metadata)
        _check_binding(metadata, source)
        if metadata.get("confidence_kind") not in ("softmax_max", "mapped_softmax_probability"):
            raise HTTPException(422, "Offline semantic confidence must declare its model probability encoding")
        labels = _local_file(adjacent, metadata.get("labels_file"))
        confidence = _local_file(adjacent, metadata.get("confidence_file"))
        for path in (labels, confidence):
            if path.suffix != ".npy" or path.stat().st_size > MAX_ARRAY_BYTES:
                raise HTTPException(413, "Semantic arrays must be bounded native .npy matrices")
        fingerprint, signature = _fingerprint([sidecar, labels, confidence], {"source_revision": source.revision})
        return SemanticPlan("offline-predictions", fingerprint, signature, metadata, adjacent, labels, confidence)

    configured = os.getenv("DEPTHWIZARD_SEMANTIC_MODEL_DIR", "")
    if not configured:
        raise HTTPException(503, "Structured view requires verified semantic masks or a configured local semantic model; surface view remains available")
    directory = Path(configured)
    if not directory.is_absolute():
        directory = PROJECT_ROOT / directory
    directory = directory.resolve()
    if not directory.is_relative_to(PROJECT_ROOT.resolve()) or not directory.is_dir():
        raise HTTPException(503, "Semantic model directory must be an existing project-local bundle")
    config_path = _local_file(directory, "semantic_config.json", missing_status=503)
    metadata = _json(config_path)
    _validate_common(metadata)
    if metadata["model"].get("architecture") == "OpenEarthMapUNet":
        return _unet_plan(directory, config_path, metadata)
    model_config_path = _local_file(directory, "config.json", missing_status=503)
    processor_path = _local_file(directory, "preprocessor_config.json", missing_status=503)
    model_config, processor = _json(model_config_path), _json(processor_path)
    if model_config.get("auto_map") or processor.get("auto_map"):
        raise HTTPException(503, "Remote/custom semantic model code is not supported")
    if (model_config.get("model_type") != "segformer"
            or metadata["model"].get("architecture") != "SegformerForSemanticSegmentation"):
        raise HTTPException(503, "Only reviewed built-in SegFormer semantic checkpoints are currently supported")
    expected_labels = metadata.get("expected_id2label")
    if not isinstance(expected_labels, dict) or not expected_labels or expected_labels != model_config.get("id2label"):
        raise HTTPException(503, "Local checkpoint labels do not match the reviewed expected_id2label mapping")
    mapping = _class_map(metadata)
    if set(mapping) != set(range(len(expected_labels))) or len(mapping) > MAX_MODEL_LABELS:
        raise HTTPException(503, "Reviewed class_map must cover every local model output class")
    if metadata["model"].get("architecture") not in (model_config.get("architectures") or []):
        raise HTTPException(503, "Local checkpoint architecture does not match its reviewed metadata")
    if processor.get("do_resize", True):
        size = processor.get("size")
        if (not isinstance(size, dict) or set(size) != {"height", "width"}
                or not all(isinstance(n, int) and not isinstance(n, bool) and 1 <= n <= 512 for n in size.values())
                or size["height"] * size["width"] > MAX_WINDOW_PIXELS):
            raise HTTPException(503, "Semantic processor must declare bounded fixed-size preprocessing")
    if processor.get("do_pad") or processor.get("auto_map"):
        raise HTTPException(503, "Unverified semantic processor padding/custom code is not supported")
    window, overlap = metadata.get("window_size", 512), metadata.get("overlap", 64)
    if (not isinstance(window, int) or isinstance(window, bool) or not 32 <= window <= 512
            or not isinstance(overlap, int) or isinstance(overlap, bool) or not 0 <= overlap <= window // 4):
        raise HTTPException(422, "Invalid bounded semantic inference window/overlap")
    if metadata.get("device", "cpu") not in ("cpu", "cuda"):
        raise HTTPException(422, "Semantic model device must be explicitly cpu or cuda")
    paths = [config_path, model_config_path, processor_path]
    if (directory / "model.safetensors").is_file():
        weights = [_local_file(directory, "model.safetensors", missing_status=503)]
    else:
        index = _local_file(directory, "model.safetensors.index.json", missing_status=503)
        weight_map = _json(index).get("weight_map")
        if not isinstance(weight_map, dict) or not weight_map or len(weight_map) > 4096:
            raise HTTPException(503, "Invalid local safetensors index")
        values = list(weight_map.values())
        if any(not isinstance(name, str) or not name.endswith(".safetensors") for name in values):
            raise HTTPException(503, "Only bounded local safetensors shards are supported")
        names = sorted(set(values))
        if len(names) > 16:
            raise HTTPException(503, "Only bounded local safetensors shards are supported")
        weights = [_local_file(directory, name, missing_status=503) for name in names]
        paths.append(index)
    if sum(path.stat().st_size for path in weights) > MAX_WEIGHTS_BYTES:
        raise HTTPException(413, "Semantic model exceeds the 256 MiB safe-weight budget")
    paths.extend(weights)
    runtime = {}
    for package in ("torch", "transformers", "safetensors"):
        try:
            runtime[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            runtime[package] = "unavailable"
    fingerprint, signature = _fingerprint(paths, {"runtime": runtime})
    return SemanticPlan("local-transformer", fingerprint, signature, metadata, directory)


def _unet_plan(directory: Path, config_path: Path, metadata: dict) -> SemanticPlan:
    from backend.services.semantic_unet import OUTPUT_LABELS, CLASS_MAP, LEGACY_CLASS_MAP, MODEL_REVISION

    model = metadata["model"]
    baseline = (model.get("id") == "odil111/unet-fine-tuned-on-openearthmap"
                and model.get("revision") == MODEL_REVISION)
    approved_derivative = False
    if model.get("id") == "depthwizard/gamus-shadow-unet":
        from backend.services.model_approval import validate_approval
        try:
            validate_approval(metadata.get("approval"), "semantic", metadata.get("weights_sha256"))
        except (ValueError, AttributeError, TypeError) as error:
            raise HTTPException(503, "Semantic candidate has not passed its content-bound clean/shadow evaluation gate") from error
        approved_derivative = (model.get("parent_id") == "odil111/unet-fine-tuned-on-openearthmap"
                               and model.get("parent_revision") == MODEL_REVISION
                               and model.get("revision") == metadata.get("weights_sha256")
                               and metadata["approval"]["protocol"].get("confidence_threshold") == metadata.get("confidence_threshold")
                               and metadata["approval"]["protocol"].get("taxonomy") == "openearthmap9-to-gamus7-v1")
    if (metadata.get("expected_id2label") != OUTPUT_LABELS or metadata.get("class_map") not in (CLASS_MAP, LEGACY_CLASS_MAP)
            or not (baseline or approved_derivative)):
        raise HTTPException(503, "OpenEarthMap model identity/class mapping does not match the reviewed adapter")
    # Older reviewed bundles merged the known raw tree channel into vegetation.
    # Only this exact adapter can recover it; arbitrary canonical/offline masks cannot.
    if metadata["class_map"] == LEGACY_CLASS_MAP:
        metadata = {**metadata, "class_map": CLASS_MAP.copy()}
    if metadata.get("preprocessing") != "rgb255-lanczos4-longest1024-centerpad":
        raise HTTPException(503, "OpenEarthMap preprocessing differs from the reviewed training setup")
    if metadata.get("device") not in ("cpu", "cuda"):
        raise HTTPException(422, "Semantic model device must be explicitly cpu or cuda")
    weights = _local_file(directory, metadata.get("weights_file"), missing_status=503)
    if weights.suffix != ".safetensors" or weights.stat().st_size > MAX_WEIGHTS_BYTES:
        raise HTTPException(503, "OpenEarthMap requires a bounded tensor-only safetensors checkpoint")
    expected = metadata.get("weights_sha256")
    if not isinstance(expected, str) or len(expected) != 64 or any(c not in "0123456789abcdef" for c in expected):
        raise HTTPException(503, "OpenEarthMap requires the reviewed weight checksum")
    fingerprint, signature = _fingerprint([config_path, weights], {"runtime": importlib.metadata.version("torch")})
    return SemanticPlan("local-openearthmap-unet", fingerprint, signature, metadata, directory)


def _array(path: Path, shape: tuple, *, labels: bool) -> np.ndarray:
    try:
        array = np.load(path, mmap_mode="r", allow_pickle=False, max_header_size=4096)
        if array.shape != shape or array.ndim != 2:
            raise HTTPException(422, "Cached semantic array shape does not match the source")
        if labels:
            if array.dtype.kind not in "ui" or array.dtype.itemsize > 4 or array.min() < 0 or array.max() > 255:
                raise HTTPException(422, "Semantic labels must be numeric class indices in [0,255]")
        elif array.dtype != np.float32 or not np.isfinite(array).all() or array.min() < 0 or array.max() > 1:
            raise HTTPException(422, "Semantic confidence must be a finite float32 probability matrix in [0,1]")
        return array
    except HTTPException:
        raise
    except (OSError, ValueError, TypeError, AttributeError) as exc:
        raise HTTPException(422, "Cannot decode safe semantic arrays; pickle/object arrays are forbidden") from exc


def _result(source: SceneSource, plan: SemanticPlan, labels: np.ndarray, confidence: np.ndarray,
            *, canonical: bool = False) -> SemanticResult:
    if labels.shape != source.surface.shape or confidence.shape != source.surface.shape:
        raise HTTPException(422, "Semantic prediction is not aligned to the source pixels")
    if not np.isfinite(confidence).all() or np.any(confidence < 0) or np.any(confidence > 1):
        raise HTTPException(422, "Semantic prediction returned invalid confidence")
    if canonical:
        if np.any(labels >= len(CLASS_IDS)) or np.any(labels < 0):
            raise HTTPException(422, "Semantic prediction returned unknown canonical class indices")
        mapped = np.asarray(labels, dtype=np.uint8)
    else:
        mapping = _class_map(plan.metadata)
        if any(int(value) not in mapping for value in np.unique(labels)):
            raise HTTPException(422, "Cached semantic labels contain classes absent from the verified mapping")
        lut = np.zeros(256, dtype=np.uint8)
        for key, value in mapping.items():
            lut[key] = value
        mapped = lut[labels]
    return SemanticResult(mapped, np.asarray(confidence, dtype=np.float32), plan.fingerprint,
                          _threshold(plan.metadata), _model_metadata(plan.metadata), {
                              "origin": plan.origin, "source_revision": source.revision,
                              "adapter_version": ADAPTER_VERSION,
                              "confidence_kind": plan.metadata.get("confidence_kind", "mapped_softmax_probability"),
                              "confidence_note": "Model class probabilities are not calibrated classification accuracy.",
                              "class_map": plan.metadata["class_map"],
                              **({"inference": plan.metadata["inference"]} if "inference" in plan.metadata else {}),
                          })


def _starts(size: int, window: int, overlap: int) -> list[int]:
    if size <= window:
        return [0]
    starts = list(range(0, size - window + 1, window - overlap))
    if starts[-1] != size - window:
        starts.append(size - window)
    return starts


def _predict(source: SceneSource, plan: SemanticPlan) -> tuple[np.ndarray, np.ndarray]:
    global _loaded
    if os.getenv("DEPTHWIZARD_SEMANTIC_ENABLE_INFERENCE") != "1":
        raise HTTPException(503, "Local semantic inference is disabled until the model/license/class mapping is approved; provide verified cached masks or explicitly enable it")
    if not _model_lock.acquire(blocking=False):
        raise HTTPException(503, "Semantic inference is busy; retry shortly", headers={"Retry-After": "2"})
    try:
        if plan.origin == "local-openearthmap-unet":
            return _predict_unet(source, plan)
        window, overlap = plan.metadata.get("window_size", 512), plan.metadata.get("overlap", 64)
        xs, ys = _starts(source.width, window, overlap), _starts(source.height, window, overlap)
        if source.surface.size > MAX_PIXELS or len(xs) * len(ys) > MAX_WINDOWS:
            raise HTTPException(413, "Source requires more than 32 bounded semantic inference windows")
        import torch
        from transformers import AutoConfig, AutoImageProcessor, AutoModelForSemanticSegmentation

        device = plan.metadata.get("device", "cpu")
        if device == "cuda" and not torch.cuda.is_available():
            raise HTTPException(503, "The configured semantic CUDA device is unavailable")
        if _loaded is None or _loaded[0] != plan.fingerprint:
            _loaded = None
            config = AutoConfig.from_pretrained(str(plan.directory), local_files_only=True, trust_remote_code=False)
            if (list(config.sr_ratios) != [8, 4, 2, 1] or list(config.strides) != [4, 2, 2, 2]
                    or list(config.num_attention_heads) != [1, 2, 5, 8] or config.num_channels != 3
                    or len(config.hidden_sizes) != 4 or max(config.hidden_sizes) > 1024
                    or len(config.depths) != 4 or min(config.depths) < 1 or sum(config.depths) > 48
                    or max(config.patch_sizes) > 7 or max(config.mlp_ratios) > 8 or config.decoder_hidden_size > 1024):
                raise HTTPException(503, "Semantic architecture exceeds the bounded reviewed SegFormer profile")
            processor = AutoImageProcessor.from_pretrained(str(plan.directory), local_files_only=True,
                                                          trust_remote_code=False, use_fast=False)
            model = AutoModelForSemanticSegmentation.from_pretrained(
                str(plan.directory), config=config, local_files_only=True, trust_remote_code=False,
                use_safetensors=True, torch_dtype=torch.float32)
            if model.__class__.__name__ != plan.metadata["model"]["architecture"]:
                raise HTTPException(503, "Loaded semantic architecture differs from its reviewed configuration")
            model.eval().to(device)
            _loaded = (plan.fingerprint, processor, model)
        _, processor, model = _loaded
        mapping = _class_map(plan.metadata)
        sums = np.zeros((len(CLASS_IDS), source.height, source.width), np.float32)
        weights = np.zeros(source.surface.shape, np.float32)
        previous_threads = torch.get_num_threads()
        try:
            if device == "cpu":
                torch.set_num_threads(min(2, previous_threads))
            with torch.inference_mode():
                for y in ys:
                    for x in xs:
                        image = source.rgb[y:y + window, x:x + window]
                        height, width = image.shape[:2]
                        inputs = processor(images=Image.fromarray(image), return_tensors="pt")
                        pixels = inputs["pixel_values"]
                        if pixels.ndim != 4 or pixels.shape[0] != 1 or pixels.shape[-1] * pixels.shape[-2] > MAX_WINDOW_PIXELS:
                            raise HTTPException(503, "Semantic processor exceeded its reviewed inference dimensions")
                        output = model(**{key: value.to(device) for key, value in inputs.items()})
                        logits = output.logits
                        if logits.ndim != 4 or logits.shape[0] != 1 or logits.shape[1] != len(mapping):
                            raise HTTPException(503, "Semantic model returned an incompatible class raster")
                        logits = torch.nn.functional.interpolate(logits.float(), size=(height, width),
                                                                mode="bilinear", align_corners=False)
                        probabilities = torch.softmax(logits, dim=1)[0].cpu().numpy()
                        if not np.isfinite(probabilities).all():
                            raise HTTPException(503, "Semantic model returned non-finite probabilities")
                        ramp_x = np.minimum(1, np.minimum(np.arange(width) + 1, width - np.arange(width)) / max(1, overlap))
                        ramp_y = np.minimum(1, np.minimum(np.arange(height) + 1, height - np.arange(height)) / max(1, overlap))
                        weight = (ramp_y[:, None] * ramp_x).astype(np.float32)
                        for raw_class, canonical_class in mapping.items():
                            sums[canonical_class, y:y + height, x:x + width] += probabilities[raw_class] * weight
                        weights[y:y + height, x:x + width] += weight
            sums /= weights[None]
            labels = sums.argmax(axis=0).astype(np.uint8)
            confidence = np.take_along_axis(sums, labels[None], axis=0)[0]
            return labels, np.clip(confidence, 0, 1).astype(np.float32)
        finally:
            if device == "cpu":
                torch.set_num_threads(previous_threads)
    except HTTPException:
        raise
    except (ImportError, OSError, ValueError, RuntimeError, AttributeError) as exc:
        raise HTTPException(503, f"Local semantic inference failed ({type(exc).__name__}); no heuristic reconstruction was substituted") from exc
    finally:
        _model_lock.release()


def _predict_unet(source: SceneSource, plan: SemanticPlan) -> tuple[np.ndarray, np.ndarray]:
    global _loaded
    import torch
    from safetensors.torch import load_file
    from backend.services.semantic_unet import OpenEarthMapUNet, predict as unet_predict

    device = plan.metadata["device"]
    if device == "cuda" and not torch.cuda.is_available():
        raise HTTPException(503, "The configured semantic CUDA device is unavailable")
    if _loaded is None or _loaded[0] != plan.fingerprint:
        weights = _local_file(plan.directory, plan.metadata["weights_file"], missing_status=503)
        with weights.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != plan.metadata["weights_sha256"]:
            raise HTTPException(503, "Semantic checkpoint checksum mismatch; no model was executed")
        state = load_file(str(weights), device="cpu")
        model = OpenEarthMapUNet()
        expected = model.state_dict()
        if set(state) != set(expected) or any(state[key].shape != tensor.shape or state[key].dtype != tensor.dtype
                                             for key, tensor in expected.items()):
            raise HTTPException(503, "Semantic checkpoint tensors do not match the reviewed U-Net")
        model.load_state_dict(state, strict=True)
        model.eval().to(device)
        _loaded = (plan.fingerprint, None, model)
    model = _loaded[2]
    previous_threads = torch.get_num_threads()
    try:
        if device == "cpu":
            torch.set_num_threads(min(4, previous_threads))
        labels, confidence, _ = unet_predict(model, source.rgb, device)
        mapping = _class_map(plan.metadata)
        lut = np.zeros(256, np.uint8)
        for raw, canonical in mapping.items():
            lut[raw] = canonical
        return lut[labels], confidence
    finally:
        if device == "cpu":
            torch.set_num_threads(previous_threads)


def predict(source: SceneSource, plan: SemanticPlan) -> SemanticResult:
    if plan.origin in ("local-joint-height-model", "joint-upload-predictions"):
        from backend.services.joint_semantics import predict as joint_predict
        labels, confidence = joint_predict(source, plan)
        return _result(source, plan, labels, confidence)
    if plan.origin == "offline-predictions":
        labels = _array(plan.labels_path, source.surface.shape, labels=True)
        confidence = _array(plan.confidence_path, source.surface.shape, labels=False)
        return _result(source, plan, labels, confidence)
    labels, confidence = _predict(source, plan)
    return _result(source, plan, labels, confidence, canonical=True)


def clear_cache():
    global _loaded
    with _fingerprint_lock:
        _fingerprints.clear()
    with _model_lock:
        _loaded = None
