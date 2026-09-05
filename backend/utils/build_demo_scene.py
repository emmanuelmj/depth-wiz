#!/usr/bin/env python
"""Regenerates the bundled demo scene (GAMUS tile DC_03_26) with the real pipeline so the shipped optical/height
assets and stats.json come from the model, not from placeholder textures.

    python backend/utils/build_demo_scene.py [path/to/DC_03_26_rgb.jpg|.png|.h5]

Then re-run `python backend/db/init_db.py` to refresh the scene record.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from backend.services.inference import run_depth_inference  # noqa: E402

demo_dir = Path(__file__).resolve().parents[1] / "static" / "demo_data" / "dc-03-26"
src = Path(sys.argv[1]) if len(sys.argv) > 1 else demo_dir / "optical.png"
res = run_depth_inference(src, demo_dir)
print(f"engine: {res['engine_used']}")
print(f"product: {res['elevation_stats']['product']}  range {res['elevation_stats']['min_m']}..{res['elevation_stats']['max_m']} m  "
      f"max AGL {res['elevation_stats']['max_building_agl_m']} m  ({res['timing_s']['total']} s)")
