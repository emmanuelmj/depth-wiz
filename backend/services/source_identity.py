"""Recover documented image metadata only from exact, reviewed RGB identities."""
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path

import numpy as np

CATALOGUE = Path(__file__).resolve().parents[1] / "static" / "source_catalogue.json"


@lru_cache(maxsize=1)
def _catalogue():
    content = CATALOGUE.read_bytes()
    if len(content) > 64 * 1024:
        raise ValueError("Source identity catalogue exceeds its size limit")
    data = json.loads(content)
    if not isinstance(data, dict) or data.get("version") != 1 or not isinstance(data.get("images"), list):
        raise ValueError("Invalid source identity catalogue")
    result = {}
    for entry in data["images"]:
        if not isinstance(entry, dict):
            raise ValueError("Invalid reviewed source identity")
        sha, gsd = entry.get("rgb_sha256"), entry.get("gsd_m")
        if (not isinstance(sha, str) or len(sha) != 64 or any(c not in "0123456789abcdef" for c in sha)
                or not isinstance(gsd, (float, int)) or isinstance(gsd, bool) or not math.isfinite(gsd) or gsd <= 0
                or not all(isinstance(entry.get(key), int) and entry[key] >= 2 for key in ("width", "height"))
                or not all(isinstance(entry.get(key), str) and entry[key] for key in ("id", "reference", "gsd_source"))
                or sha in result):
            raise ValueError("Invalid or duplicate reviewed source identity")
        result[sha] = entry
    return result


def identify_hash(sha, width, height):
    if not isinstance(sha, str):
        return None
    entry = _catalogue().get(sha)
    return dict(entry) if entry and (entry["width"], entry["height"]) == (width, height) else None


def identify_rgb(rgb):
    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[-1] != 3:
        raise ValueError("Source identification requires decoded uint8 RGB")
    sha = hashlib.sha256(np.ascontiguousarray(rgb).tobytes()).hexdigest()
    return identify_hash(sha, rgb.shape[1], rgb.shape[0])
