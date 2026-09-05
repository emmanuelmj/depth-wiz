import os
import math
import json
import uuid
import numpy as np
from pathlib import Path
from typing import Optional, List, Dict, Any
from fastapi import APIRouter, HTTPException, UploadFile, File, Query, status
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from backend.db import queries

router = APIRouter(prefix="/api", tags=["DepthWizard APIs"])

# Pydantic Request Models
class TransectPoint(BaseModel):
    x: int
    y: int

class TransectRequest(BaseModel):
    start_pixel: TransectPoint
    end_pixel: TransectPoint
    samples: int = Field(default=100, ge=10, le=500)


@router.get("/health")
def health_check():
    return {
        "status": "ok",
        "service": "DepthWizard Geospatial Engine",
        "version": "1.0.0",
        "target": "ISRO PS-26175"
    }


@router.get("/scenes")
def list_scenes():
    scenes = queries.get_all_scenes()
    result = []
    for s in scenes:
        result.append({
            "id": s["id"],
            "name": s["name"],
            "landscape_type": s["landscape_type"],
            "is_georeferenced": bool(s["is_georeferenced"]),
            "thumbnail_url": s["optical_path"] or "/static/demo_data/dc-03-26/optical.png",
            "min_elevation_m": s["min_elevation_m"],
            "max_elevation_m": s["max_elevation_m"]
        })
    return result


@router.get("/scenes/{scene_id}")
def get_scene(scene_id: str):
    s = queries.get_scene_by_id(scene_id)
    if not s:
        raise HTTPException(status_code=404, detail=f"Scene '{scene_id}' not found")

    min_m = s["min_elevation_m"] if s["min_elevation_m"] is not None else 0.0
    max_m = s["max_elevation_m"] if s["max_elevation_m"] is not None else 100.0
    has_bounds = s["bbox_min_x"] is not None and s["bbox_max_x"] is not None
    # per-scene stats.json (written by the pipeline) carries the measured values; older/demo scenes fall back to the DB
    stats_path = _resolve_local_disk_path(s["height_texture"] or "")
    extra: Dict[str, Any] = {}
    if stats_path and (stats_path.parent / "stats.json").exists():
        try:
            extra = json.loads((stats_path.parent / "stats.json").read_text())
        except Exception:  # noqa: BLE001
            extra = {}
    stats = extra.get("elevation_stats") or {"min_m": min_m, "max_m": max_m, "mean_m": round((min_m + max_m) / 2.0, 1),
                                             "ground_base_m": min_m, "product": "rDSM", "calibrated": False}

    return {
        "id": s["id"],
        "name": s["name"],
        "landscape_type": s["landscape_type"],
        "is_georeferenced": bool(s["is_georeferenced"]),
        "crs": s["crs"],
        "gsd_m": extra.get("gsd_m"),
        "product": stats.get("product"),
        "calibrated": stats.get("calibrated"),
        "engine_used": extra.get("engine_used"),
        "bounds": ({"min_lon": s["bbox_min_x"], "min_lat": s["bbox_min_y"],
                    "max_lon": s["bbox_max_x"], "max_lat": s["bbox_max_y"]} if has_bounds else None),
        "elevation_stats": stats,
        "assets": {
            "optical_texture_url": s["optical_path"],
            "height_map_url": s["height_texture"] or s["optical_path"],
            "geotiff_download_url": s["dsm_path"]
        }
    }


from PIL import Image
from backend.services.inference import (
    run_depth_inference,
    get_engine_status,
    set_active_strategy
)

@router.get("/engine/status")
def engine_status():
    """Active compute strategy, devices, and the loaded height model (loads it on first call)."""
    from backend.services import height_model
    height_model.get_model()
    return {**get_engine_status(), "height_model": height_model.info()}


@router.post("/engine/strategy")
def change_engine_strategy(mode: str = Query(..., description="auto, cuda, cpu, or remote")):
    """Dynamically switch inference strategy at runtime."""
    try:
        active = set_active_strategy(mode)
        return {"message": f"Strategy switched to '{active}'", "status": get_engine_status()}
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@router.post("/upload", status_code=status.HTTP_201_CREATED)
async def upload_tile(file: UploadFile = File(...), strategy: Optional[str] = Query(None),
                      tta: bool = Query(False, description="8x dihedral test-time augmentation (slower, slightly better)")):
    filename = file.filename
    ext = Path(filename).suffix.lower()
    if ext not in [".png", ".jpg", ".jpeg", ".tif", ".tiff", ".h5"]:
        raise HTTPException(status_code=400, detail="Unsupported format. Use .png, .jpg, .tif, or .h5")

    scene_id = f"upload-{uuid.uuid4().hex[:8]}"
    upload_dir = Path("data/uploads") / scene_id
    upload_dir.mkdir(parents=True, exist_ok=True)
    saved_path = upload_dir / f"raw_input{ext}"

    content = await file.read()
    with open(saved_path, "wb") as f:
        f.write(content)

    # 1. Height estimation (model) + terrain (Copernicus GLO-30 when georeferenced) + exports
    try:
        infer_res = run_depth_inference(saved_path, upload_dir, strategy=strategy, tta=tta)
    except Exception as e:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=f"inference failed: {type(e).__name__}: {e}")
    stats = infer_res["elevation_stats"]
    is_georeferenced = bool(infer_res["georeferenced"])
    bounds = infer_res.get("bounds_wgs84")  # (west, south, east, north) or None

    optical_url = f"/data/uploads/{scene_id}/optical.png"
    height_url = f"/data/uploads/{scene_id}/disp_16bit.png"
    dsm_url = f"/data/uploads/{scene_id}/{infer_res['dsm_file']}"

    # 2. Register into SQLite DB (bbox only when we actually know it)
    queries.insert_scene({
        "id": scene_id,
        "name": f"Satellite Tile ({filename})",
        "landscape_type": "custom",
        "file_format": ext.replace(".", ""),
        "is_georeferenced": 1 if is_georeferenced else 0,
        "crs": infer_res.get("crs"),
        "bbox_min_x": bounds[0] if bounds else None,
        "bbox_min_y": bounds[1] if bounds else None,
        "bbox_max_x": bounds[2] if bounds else None,
        "bbox_max_y": bounds[3] if bounds else None,
        "optical_path": optical_url,
        "dsm_path": dsm_url,
        "height_texture": height_url,
        "min_elevation_m": stats["min_m"],
        "max_elevation_m": stats["max_m"]
    })

    return {
        "id": scene_id,
        "scene_id": scene_id,
        "name": f"Satellite Tile ({filename})",
        "landscape_type": "custom",
        "is_georeferenced": is_georeferenced,
        "crs": infer_res.get("crs"),
        "gsd_m": infer_res.get("gsd_m"),
        "product": stats["product"],            # "DSM" (absolute, metres) or "rDSM" (relative = height above local ground)
        "calibrated": stats["calibrated"],      # False when the heuristic fallback produced the heights
        "engine_used": infer_res["engine_used"],
        "model": infer_res.get("model"),
        "timing_s": infer_res.get("timing_s"),
        "bounds": ({"min_lon": bounds[0], "min_lat": bounds[1], "max_lon": bounds[2], "max_lat": bounds[3]} if bounds else None),
        "elevation_stats": stats,
        "assets": {
            "optical_texture_url": optical_url,
            "height_map_url": height_url,
            "agl_map_url": f"/data/uploads/{scene_id}/agl_cm.png",
            "geotiff_download_url": dsm_url,
            "stats_url": f"/data/uploads/{scene_id}/stats.json"
        }
    }


def _scene_rasters(scene: Dict[str, Any]):
    """Loads the true-metre rasters for a scene when available: (surface_m, agl_m, gsd_m). surface is the
    rendered surface (DSM or rDSM) decoded from disp_16bit + stored min/max; agl from agl_cm.png (uint16 cm)."""
    from PIL import Image
    disp_path = _resolve_local_disk_path(scene.get("height_texture", ""))
    if not disp_path or not disp_path.exists():
        return None, None, None
    min_elev = scene["min_elevation_m"] if scene["min_elevation_m"] is not None else 0.0
    max_elev = scene["max_elevation_m"] if scene["max_elevation_m"] is not None else min_elev + 1.0
    disp = np.asarray(Image.open(disp_path)).astype(np.float32)
    surface = min_elev + disp / (65535.0 if disp.max() > 255 else 255.0) * (max_elev - min_elev)
    agl_path = disp_path.parent / "agl_cm.png"
    agl = np.asarray(Image.open(agl_path)).astype(np.float32) / 100.0 if agl_path.exists() else None
    gsd = None
    stats_path = disp_path.parent / "stats.json"
    if stats_path.exists():
        try:
            gsd = json.loads(stats_path.read_text()).get("gsd_m")
        except Exception:  # noqa: BLE001
            gsd = None
    return surface, agl, gsd


def _resolve_local_disk_path(url_path: str) -> Optional[Path]:
    """Helper to map a served URL path to the physical file on disk."""
    clean = url_path.lstrip("/")
    candidates = [
        Path(clean),
        Path("backend") / clean,
        Path(clean.replace("static/", "backend/static/"))
    ]
    for c in candidates:
        if c.exists():
            return c
    return None


@router.get("/inspect/{scene_id}")
def inspect_point(scene_id: str, x: int = Query(..., ge=0), y: int = Query(..., ge=0)):
    scene = queries.get_scene_by_id(scene_id)
    if not scene:
        raise HTTPException(status_code=404, detail=f"Scene '{scene_id}' not found")

    surface, agl, gsd = _scene_rasters(scene)
    if surface is None:
        raise HTTPException(status_code=404, detail="scene rasters not found on disk")
    H, W = surface.shape
    px, py = min(W - 1, x), min(H - 1, y)
    gsd = gsd or 0.5

    surface_m = float(surface[py, px])
    agl_m = float(agl[py, px]) if agl is not None else None
    ground_m = surface_m - agl_m if agl_m is not None else None
    # slope from the 3x3 neighbourhood of the rendered surface, in degrees
    y0, y1, x0, x1 = max(0, py - 1), min(H - 1, py + 1), max(0, px - 1), min(W - 1, px + 1)
    dzdx = (float(surface[py, x1]) - float(surface[py, x0])) / max(1, x1 - x0) / gsd
    dzdy = (float(surface[y1, px]) - float(surface[y0, px])) / max(1, y1 - y0) / gsd
    slope_deg = math.degrees(math.atan(math.hypot(dzdx, dzdy)))

    coords = None
    if scene.get("is_georeferenced") and scene.get("bbox_min_x") is not None:
        min_lon, max_lon = scene["bbox_min_x"], scene["bbox_max_x"]
        min_lat, max_lat = scene["bbox_min_y"], scene["bbox_max_y"]
        coords = {"latitude": round(max_lat - (py / H) * (max_lat - min_lat), 6),
                  "longitude": round(min_lon + (px / W) * (max_lon - min_lon), 6)}

    queries.save_point_inspection(scene_id=scene_id, label=f"Inspection ({x}, {y})", x=x, y=y,
                                  lat=coords["latitude"] if coords else None, lon=coords["longitude"] if coords else None,
                                  elev=round(surface_m, 2), h_agl=round(agl_m, 2) if agl_m is not None else None)

    absolute = bool(scene.get("is_georeferenced"))
    return {
        "pixel": {"x": px, "y": py},
        "coordinates": coords,
        "metrics": {
            # for rDSM scenes "elevation" is relative to local ground (no DTM available), flagged by `absolute`
            "absolute": absolute,
            "surface_elevation_m": round(surface_m, 2),
            "absolute_elevation_m": round(surface_m, 2),
            "estimated_ground_level_m": round(ground_m, 2) if ground_m is not None else None,
            "height_above_ground_m": round(agl_m, 2) if agl_m is not None else None,
            "slope_degrees": round(slope_deg, 1),
            "gsd_m": gsd,
            "unit": "meters"
        }
    }


@router.post("/transect/{scene_id}")
def generate_transect(scene_id: str, body: TransectRequest):
    scene = queries.get_scene_by_id(scene_id)
    if not scene:
        raise HTTPException(status_code=404, detail=f"Scene '{scene_id}' not found")
    surface, agl, gsd = _scene_rasters(scene)
    if surface is None:
        raise HTTPException(status_code=404, detail="scene rasters not found on disk")
    H, W = surface.shape
    gsd = gsd or 0.5

    x0, y0 = body.start_pixel.x, body.start_pixel.y
    x1, y1 = body.end_pixel.x, body.end_pixel.y
    n = body.samples
    xs = np.clip(np.round(np.linspace(x0, x1, n)).astype(int), 0, W - 1)
    ys = np.clip(np.round(np.linspace(y0, y1, n)).astype(int), 0, H - 1)
    total_m = float(math.hypot(x1 - x0, y1 - y0) * gsd)
    dists = np.linspace(0.0, total_m, n)

    profile = []
    for i in range(n):
        d = round(float(dists[i]), 2)
        e = round(float(surface[ys[i], xs[i]]), 2)
        p = {"distance_m": d, "dist_m": d, "elevation_m": e}
        if agl is not None:
            p["height_above_ground_m"] = round(float(agl[ys[i], xs[i]]), 2)
            p["ground_m"] = round(e - p["height_above_ground_m"], 2)
        profile.append(p)
    elevations = [p["elevation_m"] for p in profile]
    return {
        "scene_id": scene_id,
        "absolute": bool(scene.get("is_georeferenced")),
        "gsd_m": gsd,
        "distance_total_m": round(total_m, 2),
        "min_elevation_m": min(elevations),
        "max_elevation_m": max(elevations),
        "profile": profile
    }


@router.get("/benchmarks")
def get_benchmarks():
    """Measured accuracy of the deployed models on the held-out GAMUS test split (native resolution, sliding-window
    inference, no TTA), straight from the training workflow's evaluation JSON in backend/static/benchmarks/.
    Metrics: RMSE / MAE (m), Pearson r, and the fraction of pixels within 1 m / 3 m of the LiDAR-derived truth."""
    bench_dir = Path(__file__).resolve().parents[1] / "static" / "benchmarks"
    runs = []
    for p in sorted(bench_dir.glob("*.json")):
        try:
            d = json.loads(p.read_text())
        except Exception:  # noqa: BLE001
            continue
        o = d.get("overall", {})
        runs.append({
            "run": p.stem.replace("-eval", "").replace("-test-plain", "").replace("-test-tta", " (TTA)"),
            "split": d.get("split", "test"),
            "tiles": o.get("tiles"),
            "tta": d.get("tta", False),
            "rmse_m": round(o.get("rmse", 0), 3), "mae_m": round(o.get("mae", 0), 3),
            "pearson_r": round(o.get("pearson_r", 0), 3),
            "within_1m": round(o.get("delta1m", 0), 3), "within_3m": round(o.get("delta3m", 0), 3),
            "stratified_results": [
                {"landscape_type": {"DC": "Washington DC - dense urban / high-rise", "NYC": "New York - very dense urban",
                                    "PHL": "Philadelphia - suburban / low-rise"}.get(c, c),
                 "scene_name": c, "tiles": m.get("tiles"), "rmse_m": round(m["rmse"], 3), "mae_m": round(m["mae"], 3),
                 "pearson_r": round(m["pearson_r"], 3), "within_3m": round(m.get("delta3m", 0), 3)}
                for c, m in sorted(d.get("per_city", {}).items())
            ],
        })
    runs.sort(key=lambda r: r["rmse_m"])
    best = runs[0] if runs else None
    return {
        "validation_dataset": "GAMUS test split (Xiong et al. 2023): 0.33 m aerial RGB vs LiDAR-derived height above ground",
        "note": "Measured, not tuned on: held-out tiles never seen in training. Native-resolution sliding-window inference.",
        "summary_metrics": ({"best_run": best["run"], "overall_rmse_m": best["rmse_m"], "overall_mae_m": best["mae_m"],
                             "overall_pearson_r": best["pearson_r"], "within_3m": best["within_3m"]} if best else None),
        "runs": runs,
        "stratified_results": best["stratified_results"] if best else [],
    }


@router.get("/export/{scene_id}")
def export_scene(scene_id: str):
    scene = queries.get_scene_by_id(scene_id)
    if not scene:
        raise HTTPException(status_code=404, detail="Scene not found")
    # Return placeholder or generated geotiff if exists
    dsm_path = scene["dsm_path"].lstrip("/")
    if os.path.exists(dsm_path):
        return FileResponse(dsm_path, filename=f"{scene_id}_metric.tif", media_type="image/tiff")
    return {"message": f"Export prepared for {scene_id}", "url": scene["dsm_path"]}

import shutil

try:  # optional: needs opencv + ultralytics
    from backend.services.map_analyzer import analyzer
except Exception as _e:  # noqa: BLE001
    analyzer = None
    print(f"[routes] map analyzer disabled ({type(_e).__name__}: {_e})")


@router.post("/analyze-map")
async def analyze_map(file: UploadFile = File(...)):
    if analyzer is None:
        raise HTTPException(status_code=503, detail="map analyzer unavailable: install opencv-python-headless and ultralytics")
    # Save uploaded file temporarily
    temp_path = f"backend/static/{file.filename}"
    with open(temp_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)
    
    try:
        data = analyzer.analyze_image(temp_path)
        return data
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        # We can leave the file for the frontend to use as texture, or clean it up.
        pass
