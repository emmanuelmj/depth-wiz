import json
import sqlite3
from pathlib import Path

DB_PATH = Path(__file__).resolve().parent.parent.parent / "depth.db"

def init_database(db_path=DB_PATH):
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()

    cur.executescript("""
    CREATE TABLE IF NOT EXISTS scenes (
        id TEXT PRIMARY KEY,
        name TEXT NOT NULL,
        landscape_type TEXT NOT NULL,
        file_format TEXT NOT NULL,
        is_georeferenced INTEGER DEFAULT 0,
        crs TEXT,
        bbox_min_x REAL,
        bbox_min_y REAL,
        bbox_max_x REAL,
        bbox_max_y REAL,
        optical_path TEXT NOT NULL,
        dsm_path TEXT NOT NULL,
        height_texture TEXT,
        min_elevation_m REAL,
        max_elevation_m REAL,
        created_at DATETIME DEFAULT CURRENT_TIMESTAMP
    );

    CREATE TABLE IF NOT EXISTS ground_truths (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        scene_id TEXT NOT NULL,
        gt_source TEXT NOT NULL,
        gt_dsm_path TEXT NOT NULL,
        vertical_datum TEXT,
        resolution_m REAL,
        FOREIGN KEY(scene_id) REFERENCES scenes(id)
    );

    CREATE TABLE IF NOT EXISTS benchmark_metrics (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        scene_id TEXT NOT NULL,
        landscape_type TEXT NOT NULL,
        rmse_m REAL NOT NULL,
        mae_m REAL NOT NULL,
        pearson_r REAL NOT NULL,
        dynamic_range TEXT,
        evaluated_at DATETIME DEFAULT CURRENT_TIMESTAMP,
        FOREIGN KEY(scene_id) REFERENCES scenes(id)
    );

    CREATE TABLE IF NOT EXISTS point_inspections (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        scene_id TEXT NOT NULL,
        label TEXT,
        pixel_x INTEGER NOT NULL,
        pixel_y INTEGER NOT NULL,
        lat REAL,
        lon REAL,
        elevation_z_m REAL NOT NULL,
        height_agl_m REAL NOT NULL,
        created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
        FOREIGN KEY(scene_id) REFERENCES scenes(id)
    );

    CREATE TABLE IF NOT EXISTS transect_profiles (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        scene_id TEXT NOT NULL,
        start_x INTEGER NOT NULL,
        start_y INTEGER NOT NULL,
        end_x INTEGER NOT NULL,
        end_y INTEGER NOT NULL,
        profile_json TEXT NOT NULL,
        created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
        FOREIGN KEY(scene_id) REFERENCES scenes(id)
    );
    """)

    # Clean legacy demo scenes and benchmark metrics
    cur.execute("DELETE FROM benchmark_metrics WHERE scene_id != 'dc-03-26'")
    cur.execute("DELETE FROM scenes WHERE id != 'dc-03-26'")
    cur.execute("DELETE FROM benchmark_metrics WHERE scene_id = 'dc-03-26'")

    # Seed the demo scene: GAMUS tile DC_03_26 (Washington DC, 0.33 m aerial RGB). GAMUS tiles carry no
    # georeferencing, so this is an rDSM scene (heights relative to local ground). The elevation range is read from
    # the pipeline's stats.json when the demo bundle has been generated (see backend/utils/build_demo_scene.py).
    demo_dir = Path(__file__).resolve().parents[1] / "static" / "demo_data" / "dc-03-26"
    min_m, max_m = 0.0, 42.6
    try:
        stats = json.loads((demo_dir / "stats.json").read_text())["elevation_stats"]
        min_m, max_m = stats["min_m"], stats["max_m"]
    except Exception:  # noqa: BLE001
        pass
    dsm_name = "rdsm_relative.tif" if (demo_dir / "rdsm_relative.tif").exists() else "dsm_metric.tif"
    default_scene = (
        "dc-03-26",
        "Urban Core (GAMUS tile DC_03_26, Washington DC)",
        "urban",
        "png",
        0,
        None,
        None, None, None, None,
        "/static/demo_data/dc-03-26/optical.png",
        f"/static/demo_data/dc-03-26/{dsm_name}",
        "/static/demo_data/dc-03-26/disp_16bit.png",
        min_m, max_m
    )

    cur.execute("""
    INSERT OR REPLACE INTO scenes 
    (id, name, landscape_type, file_format, is_georeferenced, crs,
     bbox_min_x, bbox_min_y, bbox_max_x, bbox_max_y,
     optical_path, dsm_path, height_texture, min_elevation_m, max_elevation_m)
    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, default_scene)

    # Benchmark numbers are no longer seeded here: /api/benchmarks reads the measured evaluation JSON files in
    # backend/static/benchmarks/ (produced by the training workflow on the held-out GAMUS test split).

    conn.commit()
    conn.close()
    print(f"DepthWizard SQLite database initialized successfully at: {db_path}")

if __name__ == "__main__":
    init_database()
