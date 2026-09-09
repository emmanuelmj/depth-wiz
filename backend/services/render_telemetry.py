"""Small, bounded rendering diagnostics. No request/client identity is recorded."""
from __future__ import annotations

import json
import math
import re
import threading
import uuid
from collections import deque
from pathlib import Path

from fastapi import HTTPException

from backend.services.scene_source import DATA_ROOT

LOG_ROOT = DATA_ROOT / "render-telemetry"
MAX_BODY_BYTES = 16 * 1024
MAX_LOG_BYTES = 4 * 1024 * 1024
MAX_RECORDS = 500
_lock = threading.Lock()
_private_key = re.compile(r"ipaddress|clientip|remoteaddr|useragent|fingerprint|url|email|cookie|token|username|userid|referrer|authorization|filepath|pathname|password|secret|account|deviceid")
_private_value = re.compile(r"\b[a-z][a-z0-9+.-]*://|www\.|(?:\d{1,3}\.){3}\d{1,3}|\b[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}\b|/(?:home|users|workspaces|var|mnt|volumes)/|[a-z]:[\\/]|Mozilla/\d|AppleWebKit/\d", re.I)
_payload_keys = set("""
    backend adapter renderer threerevision quality dpr timestampqueries features limits
    event scope message reason sceneid scenestatus revision source sourcesize
    layer canvas width height activity frames fps frameintervalms cpusubmitms gpums
    gpusampleframe drawcalls triangles rendererallocatedbytes stream error type kind
    profile configuration warmupframes measuredframes elapsedms durationms metrics
    streamstart streamend note version cache tiles lod bytes framems gpums cpums
    render renderms sample samples benchmark timestamp timings frame gpu cpu
    statisticswindowms gpusamplestotal
    drawcount drawcounts drawcallcount streambytes cachebytes lodcounts
""".split())


def session_identifier(value) -> str:
    try:
        if not isinstance(value, str) or len(value) > 36:
            raise ValueError()
        return str(uuid.UUID(value))
    except (ValueError, AttributeError) as exc:
        raise HTTPException(422, "session_id must be a UUID") from exc


def _validate_payload(value, depth: int = 0, budget: list | None = None):
    if budget is None:
        budget = [256]
    budget[0] -= 1
    if budget[0] < 0 or depth > 5:
        raise HTTPException(422, "Telemetry payload is too complex")
    if value is None or isinstance(value, bool):
        return
    if isinstance(value, (float, int)):
        if abs(value) > 1e18 or not math.isfinite(value):
            raise HTTPException(422, "Telemetry numbers must be finite and bounded")
        return
    if isinstance(value, str):
        if len(value) > 512 or _private_value.search(value):
            raise HTTPException(422, "Telemetry strings must be short rendering labels, not addresses or URLs")
        # Adapter labels are supported, but network-address/fingerprint strings are not.
        if value.count(":") >= 2 and re.fullmatch(r"[0-9a-fA-F:]+", value):
            raise HTTPException(422, "Network addresses are not rendering telemetry")
        return
    if isinstance(value, list):
        if len(value) > 64:
            raise HTTPException(422, "Telemetry arrays are limited to 64 entries")
        for child in value:
            _validate_payload(child, depth + 1, budget)
        return
    if isinstance(value, dict):
        if len(value) > 64:
            raise HTTPException(422, "Telemetry objects are limited to 64 fields")
        for key, child in value.items():
            normalized = re.sub(r"[^a-z0-9]", "", key.lower()) if isinstance(key, str) else ""
            if (not normalized or len(key) > 64 or _private_key.search(normalized)
                    or normalized in ("ip", "address", "user", "name", "location", "latitude", "longitude")
                    or depth == 0 and normalized not in _payload_keys):
                raise HTTPException(422, "Only anonymous rendering telemetry fields are accepted")
            _validate_payload(child, depth + 1, budget)
        return
    raise HTTPException(422, "Unsupported telemetry value type")


def validate_record(record: dict) -> dict:
    if not isinstance(record, dict) or set(record) != {"session_id", "type", "timestamp", "payload"}:
        raise HTTPException(422, "Expected session_id, type, timestamp and payload")
    session_id = session_identifier(record["session_id"])
    if record["type"] not in ("session", "sample", "event", "benchmark"):
        raise HTTPException(422, "Invalid telemetry record type")
    timestamp = record["timestamp"]
    if isinstance(timestamp, bool) or not isinstance(timestamp, (float, int)) or not 0 <= timestamp <= 1e15 or not math.isfinite(timestamp):
        raise HTTPException(422, "timestamp must be a finite nonnegative number")
    if not isinstance(record["payload"], dict):
        raise HTTPException(422, "payload must be an object")
    _validate_payload(record["payload"])
    return {**record, "session_id": session_id}


def append_record(record: dict) -> dict:
    record = validate_record(record)
    line = json.dumps(record, separators=(",", ":"), allow_nan=False).encode() + b"\n"
    if len(line) > MAX_BODY_BYTES:
        raise HTTPException(413, "Telemetry record is too large")
    with _lock:
        LOG_ROOT.mkdir(parents=True, exist_ok=True)
        path, old = LOG_ROOT / "records.ndjson", LOG_ROOT / "previous.ndjson"
        if path.exists() and path.stat().st_size + len(line) > MAX_LOG_BYTES:
            path.replace(old)
        with path.open("ab") as stream:
            stream.write(line)
    return {"session_id": record["session_id"], "status": "stored"}


def session_records(session_id: str, limit: int = 100) -> dict:
    session_id = session_identifier(session_id)
    if not 1 <= limit <= MAX_RECORDS:
        raise HTTPException(422, f"limit must be between 1 and {MAX_RECORDS}")
    records: deque = deque(maxlen=limit)
    with _lock:
        for name in ("previous.ndjson", "records.ndjson"):
            path = LOG_ROOT / name
            if not path.is_file():
                continue
            with path.open("rb") as stream:
                # Disk retention is bounded even after a prior interrupted/external oversized write.
                if path.stat().st_size > MAX_LOG_BYTES:
                    stream.seek(-MAX_LOG_BYTES, 2)
                    stream.readline(MAX_BODY_BYTES + 1)
                for line in iter(lambda: stream.readline(MAX_BODY_BYTES + 1), b""):
                    if len(line) > MAX_BODY_BYTES:
                        continue
                    try:
                        item = json.loads(line)
                    except ValueError:
                        continue
                    if isinstance(item, dict) and item.get("session_id") == session_id:
                        records.append(item)
    return {"session_id": session_id, "records": list(records)}
