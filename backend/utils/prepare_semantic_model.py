"""Explicitly install the pinned semantic weights; never downloads during requests."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import urllib.request

ROOT = Path(__file__).resolve().parents[2]
DIRECTORY = ROOT / "checkpoints" / "semantic"
SOURCE_HASH = "bdee2361b15a46d6098cd63f830f1cab793fabf3d3c6f213ec5a019afe217187"
SOURCE_BYTES = 93_343_718
WEIGHTS_URL = (
    "https://huggingface.co/odil111/unet-fine-tuned-on-openearthmap/resolve/"
    "8a27bd0d493177a96df1254570150cef9dfeaa9d/"
    "unet_sem_seg_2024-05-07--05-45-34/unet_sem_seg_checkpoint_epoch40.pt"
)


def checksum(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(256 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def prepare(check_only: bool = False) -> None:
    metadata_path = DIRECTORY / "semantic_config.json"
    metadata = json.loads(metadata_path.read_text())
    target = DIRECTORY / "openearthmap-unet.safetensors"
    if target.is_file() and checksum(target) == metadata["weights_sha256"]:
        print("Pinned semantic safetensors are present and match the reviewed configuration.")
        return
    if check_only:
        raise RuntimeError("Pinned semantic weights are missing or their checksum differs")

    source = DIRECTORY / "openearthmap-unet.pt"
    if not source.exists():
        partial = source.with_suffix(".download")
        count = 0
        try:
            with urllib.request.urlopen(WEIGHTS_URL, timeout=60) as response, partial.open("wb") as output:
                while block := response.read(256 * 1024):
                    count += len(block)
                    if count > SOURCE_BYTES:
                        raise RuntimeError("Semantic download exceeds the pinned artifact size")
                    output.write(block)
            if count != SOURCE_BYTES or checksum(partial) != SOURCE_HASH:
                raise RuntimeError("Semantic download failed its pinned size/checksum verification")
            os.replace(partial, source)
        finally:
            partial.unlink(missing_ok=True)
    if source.stat().st_size != SOURCE_BYTES or checksum(source) != SOURCE_HASH:
        raise RuntimeError("Local semantic source checkpoint does not match the pinned artifact")

    import torch
    from safetensors.torch import save_file
    from backend.services.semantic_unet import OpenEarthMapUNet

    release = tuple(int(part) for part in torch.__version__.split("+")[0].split(".")[:2])
    if release < (2, 6):
        raise RuntimeError("Restricted checkpoint conversion requires patched PyTorch >= 2.6")
    checkpoint = torch.load(source, map_location="cpu", weights_only=True)
    state = checkpoint["model_state_dict"]
    model = OpenEarthMapUNet()
    model.load_state_dict(state, strict=True)
    partial = target.with_suffix(".partial")
    try:
        save_file({key: value.contiguous() for key, value in state.items()}, str(partial),
                  metadata={"source_sha256": SOURCE_HASH, "declared_weight_license": "MIT"})
        os.replace(partial, target)
    finally:
        partial.unlink(missing_ok=True)
    metadata["weights_sha256"] = checksum(target)
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n")
    print("Verified weights converted to safetensors. Runtime inference uses no pickle or remote code.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Verify installed artifacts without downloading or converting")
    prepare(parser.parse_args().check)
