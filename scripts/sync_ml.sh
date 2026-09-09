#!/usr/bin/env bash
# Vendors the DepthWizard training code (model wrappers + sliding-window inference) into backend/ml as a package.
# Usage: scripts/sync_ml.sh [/path/to/depthwizard/training] [--illumination-only]
set -euo pipefail
SRC="${1:-../depthwizard/training}"
DST="$(dirname "$0")/../backend/ml"
mkdir -p "$DST/hrch"
if [[ "${2:-}" == "--illumination-only" ]]; then
  cp "$SRC/illumination.py" "$DST/"
  echo "synced shared RGB illumination augmentation"
  exit 0
fi
cp "$SRC/model.py" "$SRC/infer.py" "$SRC/fp32tail.py" "$DST/"
cp "$SRC/illumination.py" "$DST/"
cp "$SRC/hrch/__init__.py" "$SRC/hrch/backbone.py" "$SRC/hrch/dpt_head.py" "$SRC/hrch/LICENSE" "$DST/hrch/"
# flat script imports -> package-relative imports
sed -i 's/^from fp32tail import /from .fp32tail import /; s/^            from hrch import /            from .hrch import /' "$DST/model.py"
sed -i 's/^from fp32tail import /from ..fp32tail import /' "$DST/hrch/__init__.py"
sed -i 's/^from dataset import normalize$/from .model import normalize/; s/^from model import /from .model import /' "$DST/infer.py"
cat >> "$DST/model.py" <<'PY'


def normalize(rgb_u8: torch.Tensor) -> torch.Tensor:
    """uint8 (3,H,W) -> ImageNet-normalised float (3,H,W); mirrors training/dataset.py."""
    return (rgb_u8.float() / 255.0 - IMAGENET_MEAN[0]) / IMAGENET_STD[0]
PY
cat > "$DST/__init__.py" <<'PY'
"""Vendored from the DepthWizard training repo (depthwizard/training) by scripts/sync_ml.sh - do not edit here."""
from .infer import load_model, predict_height
from .model import HeightNet, normalize, patch_multiple

__all__ = ["HeightNet", "load_model", "normalize", "patch_multiple", "predict_height"]
PY
echo "synced $(ls "$DST" | wc -l) entries into $DST"
