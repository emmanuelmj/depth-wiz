"""Frozen metric-AGL evaluation using the serving predictor, never rendered or fused heights."""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import platform
import re
import time
from zipfile import BadZipFile, ZipFile

import numpy as np

from training.semantic_core import GAMUS_CLASSES, IGNORE, file_digest

PROJECT = Path(__file__).resolve().parents[1]
CURRENT_CHECKPOINT = "24db1faca8c3cecfb9d3eec08226ed81c4f32b9aa5b75d793fd1fc8ae1cfb93d"
PROTOCOL_ID = "gamus-native-metric-agl-v1"
HEIGHT_BANDS = ((0, 2, "0-2m"), (2, 10, "2-10m"), (10, 20, "10-20m"),
                (20, 50, "20-50m"), (50, None, "50m+"))
HEIGHT_ENCODING = "Original float32 AGL metres; non-finite values invalid; negatives clamped to zero as in baseline training."
RGB_ENCODING = "Original uint8 RGB, without JPEG recompression or spatial resampling."
SOURCE_FILES = ("training/height_evaluate.py", "training/semantic_core.py", "backend/ml/__init__.py",
                "backend/ml/infer.py", "backend/ml/model.py", "backend/ml/fp32tail.py")
METRIC_DEFINITIONS = {
    "id": "metric-agl-pooled-errors-and-tolerances-v1",
    "error": "float64(prediction) minus float64(reference), in metres",
    "mask": "reference_valid AND finite_reference AND GOLD_CLS != 255; GOLD 0 is valid",
    "aggregation": "Pixel-pooled counts and float64 sums, not means of tile metrics",
    "within_1m": "count(abs(error) <= 1.0 m) / pixels",
    "within_3m": "count(abs(error) <= 3.0 m) / pixels",
    "fraction_units": "fractions in [0, 1], not percentages",
    "empty_strata": "null error metrics and fractions; zero counts",
    "gold_class_ids": {"building": 3, "tree": 6},
}
SUMMARY_SCHEMA = "depth-wiz.metric-height-summary"


@dataclass(frozen=True)
class Settings:
    device: str = "cpu"
    threads: int = 4
    window: int = 512
    stride: int = 256
    batch_size: int = 2
    tta: bool = False
    precision: str = "float32"
    head: str = "joint"
    tile_size: int = 1024

    def validate(self):
        if self.device not in ("cpu", "cuda") or self.head not in ("joint", "height"):
            raise ValueError("Select an explicit cpu/cuda device and joint/height predictor")
        if self.precision not in ("float32", "float16") or (self.device == "cpu" and self.precision != "float32"):
            raise ValueError("CPU evaluation requires float32; float16 is CUDA-only")
        if type(self.threads) is not int or not 1 <= self.threads <= 4:
            raise ValueError("The evaluation CPU thread budget must be between 1 and 4")
        if (type(self.window) is not int or self.window < 16 or self.window % 16
                or type(self.stride) is not int or not 1 <= self.stride <= self.window):
            raise ValueError("CHMv2 windows must be multiples of 16; stride must be between 1 and window")
        if type(self.tile_size) is not int or not self.window <= self.tile_size <= 4096:
            raise ValueError("Native tile size must be at least the window size and at most 4096; no resizing is allowed")
        if type(self.batch_size) is not int or not 1 <= self.batch_size <= 8 or type(self.tta) is not bool:
            raise ValueError("Batch size must be between 1 and 8 and TTA must be boolean")

    def protocol(self) -> dict:
        return {
            "id": PROTOCOL_ID, **asdict(self), "product": "AGL", "units": "m",
            "predictor": ("backend.ml.infer.predict_height_and_classes" if self.head == "joint"
                          else "backend.ml.predict_height"),
            "predictor_inputs": ["rgb"], "gold_inputs": "height, valid and GAMUS CLS are used only for scoring",
            "preprocessing": "Shared backend.ml.normalize and HeightNet normalization; native lossless RGB",
            "tiling": "Edge-inclusive full windows; shared Hann blending; no evaluation-side postprocessing",
            "prediction_policy": "Original float32 shared-predictor output; no extra clamp, calibration, fusion or rendering",
            "invalid_prediction_policy": "Fail on wrong shape/dtype, negative or nonfinite output anywhere, including ignored pixels",
            "reference_policy": HEIGHT_ENCODING,
            "scoring_mask": "reference_valid AND finite_reference AND GOLD_CLS != 255; GOLD 0 is valid",
            "gold_classes": {str(i): name for i, name in enumerate(GAMUS_CLASSES)}, "ignore_label": IGNORE,
            "class_selection": "GOLD building=3 and tree=6, never predicted labels/confidence/meshes/positive heights",
            "height_bands": [{"name": name, "minimum_m_inclusive": low, "maximum_m_exclusive": high}
                             for low, high, name in HEIGHT_BANDS],
            "accumulation": "float64 absolute/squared/signed error sums and integer pixel counts; pooled, not tile-macro",
            "calibration": {"fitted": False, "applied": False, "reference_ids": [], "evaluation_references_shared": False},
            "torch_interop_threads": 1, "model_initialization_seed": 0,
        }


@dataclass(frozen=True)
class EvaluationInputs:
    checkpoint: Path
    config: Path
    manifest: Path
    root: Path
    checkpoint_sha256: str
    config_sha256: str
    manifest_sha256: str
    dataset_fingerprint: str
    split: str = "test"


def json_digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def manifest_fingerprint(manifest: dict) -> str:
    # Match the original frozen preparation, including its JSON separators.
    return json_digest({key: value for key, value in manifest.items() if key != "fingerprint"})


def _sha256(value: str) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"[a-f0-9]{64}", value):
        raise ValueError("Expected an explicit lowercase SHA-256 digest")
    return value


def _file_version(path: Path) -> tuple:
    st = path.stat()
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns


def file_identity(path: Path, expected: str | None = None, *, limit: int | None = None) -> dict:
    if expected is not None:
        _sha256(expected)
    if not path.is_file():
        raise FileNotFoundError(f"Missing required evaluation file: {path}")
    before = _file_version(path)
    if before[2] <= 0 or (limit is not None and before[2] > limit):
        raise ValueError(f"Evaluation file must be nonempty and bounded: {path}")
    digest = file_digest(path)
    if _file_version(path) != before:
        raise ValueError(f"Evaluation file changed while hashing: {path}")
    if expected is not None and digest != expected:
        raise ValueError(f"SHA-256 mismatch for {path}: expected {expected}, observed {digest}")
    return {"sha256": digest, "bytes": before[2]}


def _reject_json_constant(value):
    raise ValueError(f"Nonfinite JSON number is not permitted: {value}")


def read_json(path: Path, *, limit: int = 1024 * 1024) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"Missing required JSON file: {path}")
    if not 0 < path.stat().st_size <= limit:
        raise ValueError(f"JSON file must be nonempty and bounded: {path}")
    content = path.read_bytes()
    if len(content) > limit:
        raise ValueError(f"JSON file grew beyond its size limit: {path}")
    value = json.loads(content, parse_constant=_reject_json_constant)
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return value


def write_json(path: Path, value: dict):
    temporary = path.with_suffix(path.suffix + ".part")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
    temporary.replace(path)


def array_digest(value: np.ndarray) -> str:
    digest = hashlib.sha256(json.dumps({"dtype": value.dtype.str, "shape": list(value.shape)},
                                      sort_keys=True).encode() + b"\0")
    digest.update(np.ascontiguousarray(value).tobytes())
    return digest.hexdigest()


def reference_mask(height: np.ndarray, valid: np.ndarray, classes: np.ndarray) -> np.ndarray:
    if (height.ndim != 2 or not height.size or height.dtype != np.float32
            or valid.shape != height.shape or valid.dtype != np.bool_
            or classes.shape != height.shape or classes.dtype != np.uint8):
        raise ValueError("References require aligned float32 height, boolean validity and uint8 GOLD CLS arrays")
    if np.any((classes > 6) & (classes != IGNORE)):
        raise ValueError("Unknown GOLD GAMUS class; only 0-6 and ignore=255 are allowed")
    finite = np.isfinite(height)
    if np.any(finite & (height < 0)):
        raise ValueError("Prepared negative reference heights must already be clamped to zero")
    return valid & finite & (classes != IGNORE)


def validate_prediction(prediction: np.ndarray, shape: tuple):
    if not isinstance(prediction, np.ndarray) or prediction.shape != shape or prediction.dtype != np.float32:
        raise ValueError("Prediction must be an aligned native float32 height array")
    if not np.isfinite(prediction).all() or np.any(prediction < 0):
        raise ValueError("Invalid prediction: nonfinite or negative height; no output pixels may be silently masked")


@dataclass
class HeightMetrics:
    pixels: int = 0
    sum_absolute_error_m: float = 0.0
    sum_squared_error_m2: float = 0.0
    sum_signed_error_m: float = 0.0
    within_1m_pixels: int = 0
    within_3m_pixels: int = 0

    def add(self, prediction: np.ndarray, target: np.ndarray, valid: np.ndarray):
        if (prediction.ndim != 2 or prediction.shape != target.shape or valid.shape != target.shape
                or valid.dtype != np.bool_):
            raise ValueError("Metrics require aligned prediction, target and boolean validity")
        # Cast before subtraction, not after a lossy float32 difference.
        error = prediction[valid].astype(np.float64) - target[valid].astype(np.float64)
        if not np.isfinite(error).all():
            raise ValueError("Nonfinite values cannot be counted as valid height errors")
        self.pixels += int(error.size)
        absolute = np.abs(error)
        self.sum_absolute_error_m += float(absolute.sum(dtype=np.float64))
        self.sum_squared_error_m2 += float(np.square(error).sum(dtype=np.float64))
        self.sum_signed_error_m += float(error.sum(dtype=np.float64))
        self.within_1m_pixels += int(np.count_nonzero(absolute <= 1.0))
        self.within_3m_pixels += int(np.count_nonzero(absolute <= 3.0))

    def merge(self, other: HeightMetrics):
        self.pixels += other.pixels
        self.sum_absolute_error_m += other.sum_absolute_error_m
        self.sum_squared_error_m2 += other.sum_squared_error_m2
        self.sum_signed_error_m += other.sum_signed_error_m
        self.within_1m_pixels += other.within_1m_pixels
        self.within_3m_pixels += other.within_3m_pixels

    def result(self) -> dict:
        return {**asdict(self),
                "mae_m": self.sum_absolute_error_m / self.pixels if self.pixels else None,
                "rmse_m": math.sqrt(self.sum_squared_error_m2 / self.pixels) if self.pixels else None,
                "bias_m": self.sum_signed_error_m / self.pixels if self.pixels else None,
                "within_1m": self.within_1m_pixels / self.pixels if self.pixels else None,
                "within_3m": self.within_3m_pixels / self.pixels if self.pixels else None}


def score_tile(prediction: np.ndarray, height: np.ndarray, valid: np.ndarray, classes: np.ndarray) -> dict:
    mask = reference_mask(height, valid, classes)
    validate_prediction(prediction, height.shape)
    regions = {"all": mask}
    regions.update({f"class/{name}": mask & (classes == index) for index, name in enumerate(GAMUS_CLASSES)})
    regions.update({f"height/{name}": mask & (height >= low) & ((height < high) if high is not None else True)
                    for low, high, name in HEIGHT_BANDS})
    scores = {}
    for name, region in regions.items():
        metric = HeightMetrics()
        metric.add(prediction, height, region)
        scores[name] = metric
    return scores


def merge_scores(total: dict, scores: dict):
    for key, metric in scores.items():
        total.setdefault(key, HeightMetrics()).merge(metric)


def report_scores(scores: dict) -> dict:
    return {"overall": scores["all"].result(),
            "per_class": {name: scores[f"class/{name}"].result() for name in GAMUS_CLASSES},
            "height_bands": {name: scores[f"height/{name}"].result() for _, _, name in HEIGHT_BANDS}}


def tile_path(root: Path, row: dict) -> Path:
    relative = row.get("file")
    if not isinstance(relative, str) or Path(relative).is_absolute() or Path(relative).suffix != ".npz":
        raise ValueError("Each reference must name a relative prepared NPZ file")
    path = (root / relative).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError("Prepared reference path escapes the dataset root")
    return path


def read_tile(root: Path, row: dict, tile_size: int) -> tuple:
    path = tile_path(root, row)
    before = _file_version(path)
    file_identity(path, row["sha256"], limit=128 * 1024 * 1024)
    expected = {"rgb.npy": 3, "height.npy": 4, "valid.npy": 1, "classes.npy": 1}
    try:
        with ZipFile(path) as archive:
            members = archive.infolist()
            if (len(members) != len(expected) or {item.filename for item in members} != set(expected)
                    or any(item.file_size > tile_size ** 2 * expected[item.filename] + 4096 for item in members)):
                raise ValueError(f"Unexpected or oversized prepared NPZ arrays: {row['name']}")
        with np.load(path, allow_pickle=False, max_header_size=4096) as archive:
            rgb, height, valid, classes = (archive[key] for key in ("rgb", "height", "valid", "classes"))
    except BadZipFile as error:
        raise ValueError(f"Corrupt prepared NPZ: {row['name']}") from error
    if _file_version(path) != before:
        raise ValueError(f"Reference changed while reading: {row['name']}")
    if rgb.dtype != np.uint8 or rgb.shape != (tile_size, tile_size, 3) or height.shape != rgb.shape[:2]:
        raise ValueError(f"Expected native uint8 RGB and aligned, unresampled height: {row['name']}")
    mask = reference_mask(height, valid, classes)
    if int(valid.sum()) != row["valid_pixels"]:
        raise ValueError(f"Prepared validity count differs from the frozen manifest: {row['name']}")
    counts = {"total_pixels": int(height.size), "reference_valid_pixels": int(valid.sum()),
              "reference_invalid_pixels": int((~valid).sum()),
              "nonfinite_reference_pixels": int((~np.isfinite(height)).sum()),
              "ignored_label_pixels": int((classes == IGNORE).sum()), "scored_pixels": int(mask.sum()),
              "source_negative_heights_clamped": row["negative_heights_clamped"]}
    return rgb, height, valid, classes, counts


def prepare_inputs(inputs: EvaluationInputs, settings: Settings) -> tuple:
    identities = {
        "checkpoint": file_identity(inputs.checkpoint, inputs.checkpoint_sha256),
        "config": file_identity(inputs.config, inputs.config_sha256, limit=64 * 1024),
        "manifest": file_identity(inputs.manifest, inputs.manifest_sha256, limit=1024 * 1024),
    }
    config = read_json(inputs.config, limit=64 * 1024)
    if (config.get("model_type") != "chmv2" or config.get("auto_map") or config.get("patch_size") != 16
            or not isinstance(config.get("backbone_config"), dict)
            or config["backbone_config"].get("model_type") != "dinov3_vit"):
        raise ValueError("An explicit built-in CHMv2/DINOv3 local architecture configuration is required")
    manifest = read_json(inputs.manifest)
    fingerprint = manifest_fingerprint(manifest)
    if fingerprint != _sha256(inputs.dataset_fingerprint) or manifest.get("fingerprint") != fingerprint:
        raise ValueError("Frozen dataset fingerprint mismatch")
    rows = manifest.get("rows")
    cities = manifest.get("cities")
    if (manifest.get("dataset") != "earthflow/GAMUS" or inputs.split not in ("val", "test")
            or manifest.get("split") != inputs.split
            or not isinstance(manifest.get("revision"), str)
            or not re.fullmatch(r"[a-f0-9]{40}", manifest["revision"])
            or not isinstance(rows, list) or not 1 <= len(rows) <= 10_000
            or not isinstance(cities, list) or not cities
            or any(not isinstance(city, str) or not re.fullmatch(r"[A-Z]+", city) for city in cities)
            or len(set(cities)) != len(cities)
            or type(manifest.get("seed")) is not int or manifest["seed"] < 0
            or type(manifest.get("per_city")) is not int or manifest["per_city"] < 1
            or manifest.get("classes") != {str(i): name for i, name in enumerate(GAMUS_CLASSES)}
            or manifest.get("height_encoding") != HEIGHT_ENCODING or manifest.get("rgb_encoding") != RGB_ENCODING):
        raise ValueError("Expected a pinned, single-split prepared GAMUS manifest with the recorded encoding and taxonomy")
    seen_names, seen_paths, verified = set(), set(), []
    for row in rows:
        if (not isinstance(row, dict) or not isinstance(row.get("name"), str)
                or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,120}", row["name"])
                or row["name"] in seen_names or row.get("city") not in cities
                or not row["name"].startswith(row["city"] + "_")
                or row.get("split") != inputs.split or row.get("revision") != manifest["revision"]):
            raise ValueError("Rows need unique safe tile names, matching cities and the exact frozen split/revision")
        if (type(row.get("valid_pixels")) is not int or not 0 <= row["valid_pixels"] <= settings.tile_size ** 2
                or type(row.get("negative_heights_clamped")) is not int
                or not 0 <= row["negative_heights_clamped"] <= row["valid_pixels"]):
            raise ValueError(f"Invalid recorded reference counts: {row['name']}")
        path = tile_path(inputs.root, row)
        if path in seen_paths:
            raise ValueError("Duplicate prepared reference file in the frozen selection")
        seen_names.add(row["name"])
        seen_paths.add(path)
        rgb, _, _, _, counts = read_tile(inputs.root, row, settings.tile_size)
        verified.append({"name": row["name"], "city": row["city"], "npz_sha256": row["sha256"],
                         "rgb_array_sha256": array_digest(rgb), "shape": list(rgb.shape[:2]), "counts": counts})
    if Counter(row["city"] for row in rows) != Counter({city: manifest["per_city"] for city in cities}):
        raise ValueError("The complete frozen per-city selection is required; no filtering or resampling is supported")
    if not sum(tile["counts"]["scored_pixels"] for tile in verified):
        raise ValueError("The evaluation has no valid reference pixels")
    if any(name in manifest.get("excluded_seen_ids", []) for name in seen_names):
        raise ValueError("Frozen evaluation includes a previously excluded diagnostic tile")
    for key, path in (("config", inputs.config), ("manifest", inputs.manifest)):
        if file_identity(path)["sha256"] != identities[key]["sha256"]:
            raise ValueError(f"{key} changed during evaluation preflight")
    return config, manifest, verified, identities


def source_identity() -> dict:
    files = {name: file_identity(PROJECT / name)["sha256"] for name in SOURCE_FILES}
    return {"sha256": json_digest(files), "files": files}


def runtime_identity() -> dict:
    return {"python": platform.python_version(), "numpy": np.__version__, "torch": version("torch"),
            "transformers": version("transformers"), "platform": platform.platform(), "machine": platform.machine()}


def build_predictor(checkpoint: Path, config: dict, settings: Settings):
    import torch
    from backend.ml import load_model, predict_height
    from backend.ml.infer import predict_height_and_classes

    if settings.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; no automatic device substitution is permitted")
    torch.set_num_threads(settings.threads)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    torch.manual_seed(0)
    device = torch.device(settings.device)
    before = _file_version(checkpoint)
    # Read metadata through mmap without constructing another model or retaining another weight copy.
    stored = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
    args, epoch = stored.get("args", {}), stored.get("epoch")
    del stored
    if not isinstance(args, dict) or args.get("model") != "chmv2":
        raise ValueError("The explicit local configuration requires a CHMv2 checkpoint")
    trained_head = (args.get("seg_classes") == 7 and isinstance(args.get("seg_weight"), (int, float))
                    and math.isfinite(args["seg_weight"]) and args["seg_weight"] > 0)
    if settings.head == "joint" and not trained_head:
        raise ValueError("Serving-compatible joint inference requires a trained seven-class GAMUS head")
    model = load_model(checkpoint, device, model_config=config)
    if _file_version(checkpoint) != before:
        raise ValueError("Checkpoint changed while loading; no predictions were accepted")
    if settings.head == "joint" and getattr(model, "seg_classes", 0) != 7:
        raise ValueError("The loaded model does not expose the expected GAMUS joint head")
    metadata = {"architecture": model.name, "parameters": sum(p.numel() for p in model.parameters()),
                "seg_classes": model.seg_classes, "segmentation_trained": trained_head,
                "checkpoint_run": args.get("run_name") or Path(args.get("out", "")).name or None,
                "epoch": epoch, "strict_state_dict_load": True, "model_mode": "eval",
                "device": str(device), "parameter_dtype": str(next(model.parameters()).dtype),
                "torch_threads": torch.get_num_threads(), "torch_interop_threads": torch.get_num_interop_threads(),
                "architecture_config_origin": "explicit local configuration; original training config not established"}
    predict = predict_height_and_classes if settings.head == "joint" else predict_height
    amp = torch.float16 if settings.precision == "float16" else None

    def predict_rgb(rgb: np.ndarray) -> np.ndarray:
        output = predict(model, rgb, window=settings.window, stride=settings.stride, batch_size=settings.batch_size,
                         tta=settings.tta, amp_dtype=amp, device=device)
        return output[0] if settings.head == "joint" else output

    return predict_rgb, metadata


def prediction_binding(evaluation_id: str, tile: dict) -> dict:
    return {"evaluation_id": evaluation_id, "name": tile["name"], "npz_sha256": tile["npz_sha256"],
            "rgb_array_sha256": tile["rgb_array_sha256"], "shape": tile["shape"]}


def save_prediction(directory: Path, prediction: np.ndarray, binding: dict, seconds: float, model: dict) -> dict:
    path = directory / (binding["name"] + ".npy")
    temporary = path.with_suffix(".npy.part")
    with temporary.open("wb") as stream:
        np.save(stream, prediction, allow_pickle=False)
    temporary.replace(path)
    record = {"binding": binding, "prediction_sha256": file_identity(path)["sha256"],
              "prediction_array_sha256": array_digest(prediction), "inference_seconds": seconds, "model": model}
    write_json(path.with_suffix(".json"), record)
    return record


def load_prediction(directory: Path, binding: dict) -> tuple:
    path = directory / (binding["name"] + ".npy")
    if not path.resolve().is_relative_to(directory.resolve()):
        raise ValueError("Cached prediction path escapes its output directory")
    record = read_json(path.with_suffix(".json"))
    if record.get("binding") != binding:
        raise ValueError(f"Cached prediction identity mismatch: {binding['name']}")
    before = _file_version(path)
    file_identity(path, record.get("prediction_sha256", ""), limit=math.prod(binding["shape"]) * 4 + 4096)
    prediction = np.load(path, allow_pickle=False, max_header_size=4096)
    if _file_version(path) != before:
        raise ValueError(f"Cached prediction changed while reading: {binding['name']}")
    validate_prediction(prediction, tuple(binding["shape"]))
    if array_digest(prediction) != record.get("prediction_array_sha256"):
        raise ValueError(f"Cached prediction array hash mismatch: {binding['name']}")
    seconds = record.get("inference_seconds")
    if (type(seconds) not in (int, float) or not math.isfinite(seconds) or seconds < 0
            or not isinstance(record.get("model"), dict)):
        raise ValueError("Cached prediction needs valid timing and model provenance")
    return prediction, record


def rescore_source(output: Path, identity: dict, expected_sha256: str) -> dict:
    _sha256(expected_sha256)
    path = output / "report.json"
    before = _file_version(path)
    file_identity(path, expected_sha256, limit=32 * 1024 * 1024)
    report = read_json(path, limit=32 * 1024 * 1024)
    if _file_version(path) != before:
        raise ValueError("Source report changed while reading")
    original = report.get("identity")
    saved = read_json(output / "identity.json")
    if (not isinstance(original, dict) or report.get("status") != "complete" or report.get("failures") != []
            or saved.get("identity") != original or saved.get("evaluation_id") != report.get("evaluation_id")
            or json_digest(original) != report["evaluation_id"]):
        raise ValueError("Rescoring requires a complete source report bound to the original prediction identity")
    if ({key: value for key, value in original.items() if key != "source"}
            != {key: value for key, value in identity.items() if key != "source"}):
        raise ValueError("Rescoring requires unchanged model/config/data/runtime/protocol identities")
    old_files, current_files = original["source"]["files"], identity["source"]["files"]
    if (set(old_files) != set(current_files) or original["source"]["sha256"] != json_digest(old_files)
            or any(old_files[name] != current_files[name] for name in current_files
                   if name != "training/height_evaluate.py")):
        raise ValueError("Rescoring may change evaluation code only, never shared predictor or dependency source")
    records = report.get("records")
    if (not isinstance(records, list) or len(records) != len(identity["tiles"])
            or [row["name"] for row in records] != [tile["name"] for tile in identity["tiles"]]):
        raise ValueError("Rescoring requires every original tile in its frozen order")
    return report


def assert_preserved_scores(previous: dict, current: dict, label: str):
    for group in ("overall", "per_class", "height_bands"):
        old = {"all": previous[group]} if group == "overall" else previous[group]
        new = {"all": current[group]} if group == "overall" else current[group]
        if set(old) != set(new):
            raise ValueError(f"Rescoring changed existing strata: {label}/{group}")
        for stratum, metrics in old.items():
            if any(new[stratum].get(key) != value for key, value in metrics.items()):
                raise ValueError(f"Rescoring changed existing metrics: {label}/{group}/{stratum}")


def portable_path(path: Path) -> str:
    path = path.resolve()
    return str(path.relative_to(PROJECT)) if path.is_relative_to(PROJECT) else str(path)


def write_summary(report: dict, report_path: Path, destination: Path) -> dict:
    protocol = report["identity"]["protocol"]
    predictions = [{"name": row["name"], "npz_sha256": row["source"]["npz_sha256"],
                    "rgb_array_sha256": row["source"]["rgb_array_sha256"],
                    "prediction_sha256": row["prediction_sha256"],
                    "prediction_array_sha256": row["prediction_array_sha256"]} for row in report["records"]]
    summary = {
        "schema": SUMMARY_SCHEMA, "schema_version": 1, "task": report["task"], "status": report["status"],
        "run": report["run"], "promotable": False, "product": report["product"], "units": report["units"],
        "evaluation_id": report["evaluation_id"], "prediction_evaluation_id": report["prediction_evaluation_id"],
        "checkpoint_sha256": report["checkpoint_sha256"], "model_config_sha256": report["model_config_sha256"],
        "model": report["model"], "dataset": report["identity"]["dataset"]["dataset"],
        "dataset_revision": report["dataset_revision"], "dataset_fingerprint": report["dataset_fingerprint"],
        "dataset_manifest_sha256": report["identity"]["files"]["manifest"]["sha256"],
        "split": report["split"], "coverage": report["coverage"], "tile_ids": [row["name"] for row in report["records"]],
        "overall": report["overall"], "per_class": {name: report["per_class"][name] for name in ("building", "tree")},
        "per_city": {city: {"overall": scores["overall"],
                            "per_class": {name: scores["per_class"][name] for name in ("building", "tree")}}
                     for city, scores in report["per_city"].items()},
        "prediction_protocol": protocol, "prediction_protocol_sha256": json_digest(protocol),
        "metric_definitions": METRIC_DEFINITIONS, "metric_definitions_sha256": json_digest(METRIC_DEFINITIONS),
        "comparison_policy": {
            "required_equal_fields": ["dataset_fingerprint", "prediction_protocol_sha256", "metric_definitions_sha256"],
            "missing_identity_means_comparability_unestablished": True,
            "different_protocols_must_not_be_ranked_together": True,
        },
        "source_report": {"path": portable_path(report_path), **file_identity(report_path)},
        "prediction_source_report": report.get("prediction_source_report"),
        "prediction_set_sha256": json_digest(predictions), "scoring_source": report["identity"]["source"],
        "runtime": report["identity"]["runtime"], "timing": report["timing"], "limitations": report["limitations"],
    }
    summary["content_sha256"] = json_digest(summary)
    destination.parent.mkdir(parents=True, exist_ok=True)
    write_json(destination, summary)
    return summary


def run_evaluation(inputs: EvaluationInputs, output: Path, *, settings: Settings = Settings(), mode: str = "run",
                   source_report_sha256: str | None = None, summary_path: Path | None = None) -> dict:
    started = time.perf_counter()
    started_at = datetime.now(timezone.utc).isoformat()
    settings.validate()
    if mode not in ("run", "resume", "replay", "rescore"):
        raise ValueError("Mode must be run, resume, replay or rescore")
    if mode == "rescore" and source_report_sha256 is None:
        raise ValueError("Rescoring requires --source-report-sha256 for the original complete report.json")
    if mode != "rescore" and source_report_sha256 is not None:
        raise ValueError("--source-report-sha256 is only valid with --mode rescore")
    if summary_path is not None:
        if summary_path.suffix != ".json" or summary_path.resolve() in {
                inputs.checkpoint.resolve(), inputs.config.resolve(), inputs.manifest.resolve(), output.resolve() / "report.json",
                output.resolve() / "rescore-report.json", output.resolve() / "replay-report.json",
                output.resolve() / "identity.json"} or summary_path.resolve().is_relative_to(output.resolve() / "predictions"):
            raise ValueError("Summary destination must be a separate JSON file, never an input or full report")
        if summary_path.exists() and read_json(summary_path).get("schema") != SUMMARY_SCHEMA:
            raise ValueError("Refusing to replace an unrelated existing JSON file with an evaluation summary")
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[key] = str(settings.threads)
    for key in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"):
        os.environ[key] = "1"
    versions = {name: _file_version(path) for name, path in (
        ("checkpoint", inputs.checkpoint), ("config", inputs.config), ("manifest", inputs.manifest))}
    config, manifest, tiles, identities = prepare_inputs(inputs, settings)
    identity = {"schema_version": 1, "files": identities, "dataset": manifest, "tiles": tiles,
                "protocol": settings.protocol(), "source": source_identity(), "runtime": runtime_identity()}
    evaluation_id = json_digest(identity)
    prediction_evaluation_id = evaluation_id
    original = None
    output = output.resolve()
    binding_path = output / "identity.json"
    if mode == "run":
        if output.exists() and any(output.iterdir()):
            raise ValueError("Output directory is not empty; use an explicit content-bound resume or a new directory")
        output.mkdir(parents=True, exist_ok=True)
        write_json(binding_path, {"evaluation_id": evaluation_id, "identity": identity})
    elif mode == "rescore":
        original = rescore_source(output, identity, source_report_sha256)
        prediction_evaluation_id = original["evaluation_id"]
    else:
        saved_identity = read_json(binding_path)
        if saved_identity.get("identity") != identity or saved_identity.get("evaluation_id") != evaluation_id:
            raise ValueError("Saved evaluation identity mismatch; model/config/data/code/runtime/settings must all match")
    predictions = output / "predictions"
    predictions.mkdir(exist_ok=True)
    predictor, model_info = None, None
    load_seconds, new_prediction_seconds, reused = 0.0, 0.0, 0
    totals, cities, records = {}, {}, []
    for index, (row, tile) in enumerate(zip(manifest["rows"], tiles)):
        rgb, height, valid, classes, counts = read_tile(inputs.root, row, settings.tile_size)
        if array_digest(rgb) != tile["rgb_array_sha256"] or counts != tile["counts"]:
            raise ValueError(f"Reference arrays changed after preflight: {row['name']}")
        binding = prediction_binding(prediction_evaluation_id, tile)
        path = predictions / (row["name"] + ".npy")
        cached = path.exists() or path.with_suffix(".json").exists()
        if cached:
            prediction, saved = load_prediction(predictions, binding)
            reused += 1
        else:
            if mode in ("replay", "rescore"):
                raise FileNotFoundError(f"{mode.capitalize()} requires every bound prediction: {path}")
            if predictor is None:
                load_start = time.perf_counter()
                predictor, loaded_info = build_predictor(inputs.checkpoint, config, settings)
                load_seconds += time.perf_counter() - load_start
                if model_info is not None and model_info != loaded_info:
                    raise ValueError("Loaded model provenance differs from cached predictions")
                model_info = loaded_info
                print(f"Loaded {model_info['architecture']} once in {load_seconds:.3f}s", flush=True)
            inference_start = time.perf_counter()
            prediction = predictor(rgb)
            seconds = time.perf_counter() - inference_start
            validate_prediction(prediction, height.shape)
            new_prediction_seconds += seconds
            saved = save_prediction(predictions, prediction, binding, seconds, model_info)
        if model_info is None:
            model_info = saved["model"]
        elif saved["model"] != model_info:
            raise ValueError(f"Inconsistent cached model provenance: {row['name']}")
        scores = score_tile(prediction, height, valid, classes)
        merge_scores(totals, scores)
        merge_scores(cities.setdefault(row["city"], {}), scores)
        records.append({"name": row["name"], "city": row["city"], "split": inputs.split,
                        "source": tile, "prediction": str(path.relative_to(output)),
                        "prediction_sha256": saved["prediction_sha256"],
                        "prediction_array_sha256": saved["prediction_array_sha256"],
                        "inference_seconds": saved["inference_seconds"], "reused": cached,
                        "status": "ok", "invalid_prediction_pixels": 0, **report_scores(scores)})
        if original is not None:
            previous = original["records"][index]
            for key in ("name", "city", "split", "source", "prediction", "prediction_sha256",
                        "prediction_array_sha256", "inference_seconds", "status", "invalid_prediction_pixels"):
                if previous[key] != records[-1][key]:
                    raise ValueError(f"Source report prediction provenance mismatch: {row['name']}/{key}")
            if saved["model"] != original["model"]:
                raise ValueError(f"Source report model provenance mismatch: {row['name']}")
            assert_preserved_scores(previous, records[-1], row["name"])
        print(f"{index + 1}/{len(tiles)} {row['name']}: {'replayed' if cached else 'predicted'}; "
              f"{saved['inference_seconds']:.3f}s; scored {scores['all'].pixels} pixels", flush=True)
    for name, path in (("checkpoint", inputs.checkpoint), ("config", inputs.config), ("manifest", inputs.manifest)):
        if _file_version(path) != versions[name]:
            raise ValueError(f"{name} changed during evaluation; no complete report was published")
    if source_identity() != identity["source"]:
        raise ValueError("Evaluation/inference source changed during the run; no complete report was published")
    report = {
        "schema_version": 1, "task": "metric-height-evaluation", "status": "complete", "promotable": False,
        "evaluation_id": evaluation_id, "run": "CHMv2-in3" if inputs.checkpoint_sha256 == CURRENT_CHECKPOINT else None,
        "prediction_evaluation_id": prediction_evaluation_id,
        "checkpoint_sha256": identities["checkpoint"]["sha256"], "model_config_sha256": identities["config"]["sha256"],
        "dataset_fingerprint": manifest["fingerprint"], "dataset_revision": manifest["revision"], "split": inputs.split,
        "product": "AGL", "units": "m", "identity": identity, "model": model_info,
        "metric_definitions": METRIC_DEFINITIONS,
        "paths": {"checkpoint": str(inputs.checkpoint.resolve()), "config": str(inputs.config.resolve()),
                  "manifest": str(inputs.manifest.resolve()), "root": str(inputs.root.resolve()), "output": str(output)},
        "coverage": {"expected_tiles": len(tiles), "completed_tiles": len(records),
                     "completion_percent": 100 * len(records) / len(tiles),
                     "definition": "All frozen manifest tiles have valid content-bound predictions and scored references",
                     "pixels": totals["all"].pixels, "tiles_per_city": dict(Counter(row["city"] for row in records))},
        **report_scores(totals), "per_city": {city: report_scores(scores) for city, scores in cities.items()},
        "records": records, "failures": [],
        "timing": {"mode": mode, "started_at_utc": started_at, "completed_at_utc": datetime.now(timezone.utc).isoformat(),
                   "wall_seconds": time.perf_counter() - started, "model_load_seconds": load_seconds,
                   "inference_seconds_this_invocation": new_prediction_seconds,
                   "inference_seconds_all_predictions": sum(row["inference_seconds"] for row in records),
                   "tiles_inferred_this_invocation": len(records) - reused, "tiles_reused": reused},
        "limitations": [
            "This fixed official-test subset is not an unseen-city or whole-GAMUS accuracy claim.",
            "Unknown foundation-model pretraining overlap has not been independently audited.",
            "The explicit local configuration loads weights strictly; the original training configuration was not embedded.",
            "Only metric AGL is evaluated: no absolute DSM, SRTM calibration, terrain fusion or rendered geometry is scored.",
            "References retain the frozen preparation policy: nonfinite truth invalid and negative truth clamped to zero.",
            "No calibration was fitted or applied and no calibration references were shared with evaluation.",
            "No model/setting selection was performed using these scores; this report does not automatically approve deployment.",
            "Pixel-pooled errors are descriptive; spatially correlated pixels are not independent uncertainty samples.",
        ],
    }
    if original is not None:
        assert_preserved_scores(original, report, "pooled")
        for city in cities:
            assert_preserved_scores(original["per_city"][city], report["per_city"][city], city)
        original_path = output / "report.json"
        original_file = file_identity(original_path, source_report_sha256)
        report["prediction_source_report"] = {
            "path": portable_path(original_path), **original_file, "evaluation_id": original["evaluation_id"],
            "source_fingerprint": original["identity"]["source"]["sha256"], "timing": original["timing"],
        }
    report_path = output / ({"replay": "replay-report.json", "rescore": "rescore-report.json"}.get(mode, "report.json"))
    write_json(report_path, report)
    if summary_path is not None:
        write_summary(report, report_path, summary_path)
    print(json.dumps({"report": str(report_path), "evaluation_id": evaluation_id, "overall": report["overall"],
                      "building": report["per_class"]["building"], "tree": report["per_class"]["tree"],
                      "timing": report["timing"]}, allow_nan=False), flush=True)
    return report


def main(argv: list[str] | None = None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "config", "manifest", "root"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    for name in ("checkpoint-sha256", "config-sha256", "manifest-sha256", "dataset-fingerprint"):
        parser.add_argument(f"--{name}", required=True, help="Expected frozen identity, checked before inference")
    parser.add_argument("--out", required=True, type=Path, help="Evaluation-only directory, never a live scene catalogue")
    parser.add_argument("--split", choices=("val", "test"), default="test", help="All manifest rows must use this split")
    parser.add_argument("--mode", choices=("run", "resume", "replay", "rescore"), default="run",
                        help="Replay requires identical code; rescore permits evaluation-only code changes, never inference")
    parser.add_argument("--source-report-sha256", help="Required for rescore: expected SHA-256 of --out/report.json")
    parser.add_argument("--summary", type=Path, help="Optional compact, content-bound model report JSON for UI/API use")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--precision", choices=("float32", "float16"), default="float32")
    parser.add_argument("--head", choices=("joint", "height"), default="joint")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--window", type=int, default=512)
    parser.add_argument("--stride", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--tile-size", type=int, default=1024, help="Expected native square tile side; never resamples")
    parser.add_argument("--tta", action=argparse.BooleanOptionalAction, default=False)
    args = parser.parse_args(argv)
    inputs = EvaluationInputs(**{key: getattr(args, key) for key in EvaluationInputs.__dataclass_fields__})
    settings = Settings(**{key: getattr(args, key) for key in Settings.__dataclass_fields__})
    run_evaluation(inputs, args.out, settings=settings, mode=args.mode,
                   source_report_sha256=args.source_report_sha256, summary_path=args.summary)


if __name__ == "__main__":
    main()
