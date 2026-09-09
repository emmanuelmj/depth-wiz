"""Content-bound evaluation approval for explicitly promoted model artifacts."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import re

_HASH = re.compile(r"^[a-f0-9]{64}$")


def validate_approval(approval: dict, task: str, model_sha256: str) -> dict:
    protocol = approval.get("protocol") if isinstance(approval, dict) else None
    if (not isinstance(approval, dict) or approval.get("version") != 1 or approval.get("approved") is not True
            or approval.get("task") != task or approval.get("model_sha256") != model_sha256
            or approval.get("reasons") != [] or approval.get("split") != "test"
            or not isinstance(protocol, dict) or protocol.get("id") != "cast-shadow-rgb-v1"
            or protocol.get("severities") != ["mild", "medium", "strong"]):
        raise ValueError("Model lacks a matching approved held-out clean/shadow evaluation")
    for key in ("model_sha256", "dataset_fingerprint", "baseline_report_sha256", "candidate_report_sha256"):
        if not isinstance(approval.get(key), str) or not _HASH.fullmatch(approval[key]):
            raise ValueError(f"Model approval has no valid {key}")
    if task == "height" and approval.get("units") != "m":
        raise ValueError("Height approval must declare metre-valued evaluation")
    coverage = approval.get("coverage")
    policy = approval.get("policy")
    if not isinstance(coverage, dict) or not isinstance(policy, dict):
        raise ValueError("Model approval must retain its evaluation coverage and gate policy")
    for value in (coverage.get("tiles"), coverage.get("valid_pixels")):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 1:
            raise ValueError("Model approval has no supervised evaluation coverage")
    return approval


def approved_height_checkpoint(path: Path) -> dict:
    sidecar = path.with_suffix(path.suffix + ".approval.json")
    if not sidecar.is_file():
        raise ValueError("Height checkpoint needs its .approval.json sidecar before deployment")
    if sidecar.stat().st_size > 64 * 1024:
        raise ValueError("Height approval metadata is too large")
    approval = json.loads(sidecar.read_text())
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return validate_approval(approval, "height", digest.hexdigest())
