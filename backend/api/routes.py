import math
import json
import logging
import hashlib
import shutil
import uuid
import numpy as np

logger = logging.getLogger("depthwizard.routes")
from pathlib import Path
from typing import Optional
from fastapi import APIRouter, HTTPException, UploadFile, File, Form, Query, status
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from backend.db import queries
from backend.services.scene_source import DATA_ROOT, finite_number, open_source, read_stats, resolve_asset, scene_row
from backend.services.uploads import MAX_UPLOAD_BYTES, ingest_aligned_height, validate_optical
from backend.services.source_identity import identify_hash

UPLOAD_ROOT = DATA_ROOT / "uploads"
BENCHMARK_ROOT = Path(__file__).resolve().parents[1] / "static" / "benchmarks"
HEIGHT_EVALUATION_ROOT = Path(__file__).resolve().parents[2] / "training" / "evaluation"

router = APIRouter(prefix="/api", tags=["DepthWizard APIs"])

# Pydantic Request Models
class TransectPoint(BaseModel):
    x: int
    y: int

class TransectRequest(BaseModel):
    start_pixel: TransectPoint
    end_pixel: TransectPoint
    samples: int = Field(default=100, ge=2, le=1000)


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
        metadata, _ = read_stats(s)
        stats = metadata.get("elevation_stats") or {}
        units = metadata.get("units", "relative")
        if "heuristic" in str(metadata.get("engine_used", "")).lower():
            units = "relative"
        calibrated = bool(metadata.get("calibrated", stats.get("calibrated", False))) and units == "m"
        product = metadata.get("product", stats.get("product", "unknown"))
        identity = identify_hash((metadata.get("semantic_prediction") or {}).get("rgb_sha256"),
                                 metadata.get("width"), metadata.get("height"))
        result.append({
            "id": s["id"],
            "name": s["name"],
            "landscape_type": s["landscape_type"],
            "is_georeferenced": bool(s["is_georeferenced"]),
            "thumbnail_url": s["optical_path"],
            "units": units, "product": product, "calibrated": calibrated and product != "rDSM",
            "model_run": (metadata.get("model") or {}).get("run"),
            "gsd_m": metadata.get("gsd_m") if metadata.get("gsd_source") else identity["gsd_m"] if identity else None,
            "min_elevation_m": s["min_elevation_m"] if units == "m" else None,
            "max_elevation_m": s["max_elevation_m"] if units == "m" else None
        })
    return result


@router.get("/scenes/{scene_id}")
def get_scene(scene_id: str):
    with open_source(scene_id) as source:
        s, extra = source.row, source.metadata
        native = {"min": float(source.surface.min()), "max": float(source.surface.max()),
                  "mean": float(source.surface.mean()), "units": source.source["units"]}
        stats = dict(extra.get("elevation_stats") or {})
        stats.update(product=source.source["product"], calibrated=source.source["calibrated"])
        if source.source["units"] == "m":
            stats.update(min_m=native["min"], max_m=native["max"], mean_m=native["mean"])
        else:
            stats = {key: value for key, value in stats.items() if not key.endswith("_m") and key != "mean_slope_deg"}
        bounds = extra.get("bounds_wgs84") if source.georef.get("crs") else None
        return {
            "id": s["id"], "name": s["name"], "landscape_type": s["landscape_type"],
            "width": source.width, "height": source.height,
            "is_georeferenced": bool(source.georef.get("crs")),
            "crs": source.georef.get("crs"), "gsd_m": source.source["gsd_m"],
            "product": source.source["product"], "calibrated": source.source["calibrated"],
            "units": source.source["units"], "source": source.source,
            "engine_used": extra.get("engine_used"), "model": extra.get("model"), "timing_s": extra.get("timing_s"),
            "height_encoding": extra.get("height_encoding"), "native_stats": native,
            "bounds": ({"min_lon": bounds[0], "min_lat": bounds[1], "max_lon": bounds[2], "max_lat": bounds[3]}
                       if bounds else None),
            "elevation_stats": stats,
            "relative_stats": native if source.source["units"] == "relative" else None,
            "stream_url": f"/api/scenes/{s['id']}/stream",
            "assets": {"optical_texture_url": s["optical_path"], "height_map_url": s["height_texture"],
                       "geotiff_download_url": s["dsm_path"], "stream_url": f"/api/scenes/{s['id']}/stream"},
        }


from backend.services.inference import (
    run_depth_inference,
    get_engine_status,
    set_active_strategy
)

@router.get("/engine/status")
def engine_status():
    """Active compute strategy, devices, and the loaded height model (loads it on first call)."""
    from backend.services import height_model, semantic_model
    height_model.get_model()
    return {**get_engine_status(), "height_model": height_model.info(),
            "semantic_provider": semantic_model.configured_provider()}


@router.post("/engine/strategy")
def change_engine_strategy(mode: str = Query(..., description="auto, cuda, cpu, or remote")):
    """Dynamically switch inference strategy at runtime."""
    try:
        active = set_active_strategy(mode)
        return {"message": f"Strategy switched to '{active}'", "status": get_engine_status()}
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@router.post("/upload", status_code=status.HTTP_201_CREATED)
def upload_tile(file: UploadFile = File(...), height_file: Optional[UploadFile] = File(None),
                strategy: Optional[str] = Query(None),
                tta: bool = Query(False, description="8x dihedral test-time augmentation"),
                height_encoding: Optional[str] = Form(None), height_units: Optional[str] = Form(None),
                height_scale: Optional[float] = Form(None), height_offset: Optional[float] = Form(None),
                height_product: str = Form("rDSM"), height_calibrated: bool = Form(False),
                gsd_m: Optional[float] = Form(None)):
    filename = Path(file.filename or "input").name[:160]
    ext = Path(filename).suffix.lower()
    if ext not in [".png", ".jpg", ".jpeg", ".tif", ".tiff", ".h5"]:
        raise HTTPException(status_code=400, detail="Unsupported format. Use .png, .jpg, .tif, or .h5")

    if strategy is not None and strategy not in ("auto", "cuda", "cpu", "remote"):
        raise HTTPException(422, "Unsupported inference strategy")
    if height_file is None and any(v is not None for v in (height_encoding, height_units, height_scale, height_offset)):
        raise HTTPException(422, "Height encoding fields require height_file")
    if gsd_m is not None and (not finite_number(gsd_m, positive=True) or gsd_m > 100_000):
        raise HTTPException(422, "gsd_m must be finite and positive (at most 100000)")
    scene_id = f"upload-{uuid.uuid4().hex}"
    upload_dir = UPLOAD_ROOT / scene_id
    upload_dir.mkdir(parents=True, exist_ok=True)
    saved_path = upload_dir / f"raw_input{ext}"

    try:
        _save_upload(file, saved_path)
        validate_optical(saved_path)
        if height_file is not None:
            height_ext = Path(height_file.filename or "").suffix.lower()
            if height_ext not in (".png", ".tif", ".tiff"):
                raise HTTPException(422, "height_file must be PNG16 or float32 TIFF")
            supplied_path = upload_dir / f"supplied_height{height_ext}"
            _save_upload(height_file, supplied_path)
            infer_res = ingest_aligned_height(
                saved_path, supplied_path, upload_dir, encoding=height_encoding, units=height_units,
                scale=height_scale, offset=height_offset, gsd_m=gsd_m,
                product=height_product, calibrated=height_calibrated)
        else:
            infer_res = run_depth_inference(saved_path, upload_dir, strategy=strategy, tta=tta, gsd_m=gsd_m)
        stats = infer_res["elevation_stats"]
        bounds = infer_res.get("bounds_wgs84")
        prefix = f"/data/uploads/{scene_id}"
        queries.insert_scene({
            "id": scene_id, "name": f"Satellite Tile ({filename})", "landscape_type": "custom",
            "file_format": ext.lstrip("."), "is_georeferenced": int(bool(infer_res["georeferenced"])),
            "crs": infer_res.get("crs"), "bbox_min_x": bounds[0] if bounds else None,
            "bbox_min_y": bounds[1] if bounds else None, "bbox_max_x": bounds[2] if bounds else None,
            "bbox_max_y": bounds[3] if bounds else None, "optical_path": prefix + "/optical.png",
            "dsm_path": prefix + "/" + infer_res["dsm_file"] if infer_res.get("dsm_file") else "",
            "height_texture": prefix + "/disp_16bit.png",
            "min_elevation_m": stats.get("min_m"), "max_elevation_m": stats.get("max_m"),
        })
    except HTTPException:
        shutil.rmtree(upload_dir, ignore_errors=True)
        raise
    except Exception as e:  # noqa: BLE001
        shutil.rmtree(upload_dir, ignore_errors=True)
        raise HTTPException(status_code=503, detail=f"Height preparation failed: {type(e).__name__}: {str(e)[:300]}")
    result = get_scene(scene_id)
    return {**result, "scene_id": scene_id}


def _save_upload(upload: UploadFile, path: Path):
    size = 0
    with path.open("wb") as stream:
        for block in iter(lambda: upload.file.read(256 * 1024), b""):
            size += len(block)
            if size > MAX_UPLOAD_BYTES:
                raise HTTPException(413, "Each upload is limited to 20 MiB")
            stream.write(block)
    if not size:
        raise HTTPException(422, "Uploaded file is empty")


@router.get("/inspect/{scene_id}")
def inspect_point(scene_id: str, x: int = Query(..., ge=0), y: int = Query(..., ge=0)):
    with open_source(scene_id) as source:
        _validate_pixel(source, x, y)
        surface, agl, gsd = source.surface, source.agl, source.source["gsd_m"]
        value = float(surface[y, x])
        agl_value = float(agl[y, x]) if agl is not None else None
        ground = value - agl_value if agl_value is not None else None
        metric = source.source["units"] == "m"
        absolute = metric and source.source["product"] == "DSM"
        slope = None
        if metric and gsd:
            x0, x1, y0, y1 = max(0, x - 1), min(source.width - 1, x + 1), max(0, y - 1), min(source.height - 1, y + 1)
            dx = (float(surface[y, x1]) - float(surface[y, x0])) / (x1 - x0) / gsd
            dy = (float(surface[y1, x]) - float(surface[y0, x])) / (y1 - y0) / gsd
            slope = math.degrees(math.atan(math.hypot(dx, dy)))
        coords = None
        if source.georef.get("crs") and source.georef.get("transform"):
            from affine import Affine
            from rasterio.warp import transform
            gx, gy = Affine(*source.georef["transform"]) * (x + 0.5, y + 0.5)
            lon, lat = transform(source.georef["crs"], "EPSG:4326", [gx], [gy])
            coords = {"latitude": lat[0], "longitude": lon[0]}
        # The legacy annotations table requires metric AGL; don't invent one to satisfy its NOT NULL constraint.
        if metric and agl_value is not None:
            queries.save_point_inspection(scene_id, f"Inspection ({x}, {y})", x, y,
                                          coords["latitude"] if coords else None, coords["longitude"] if coords else None,
                                          value, agl_value)
        return {"pixel": {"x": x, "y": y}, "coordinates": coords, "source": source.source,
                "metrics": {"absolute": absolute, "native_height": value, "surface_height": value, "height_above_ground": agl_value,
                            "ground_height": ground, "units": source.source["units"],
                            "surface_elevation_m": value if metric else None,
                            "absolute_elevation_m": value if absolute else None,
                            "estimated_ground_level_m": ground if metric else None,
                            "height_above_ground_m": agl_value if metric else None,
                            "slope_degrees": slope, "gsd_m": gsd, "unit": "meters" if metric else "relative"}}


def _validate_pixel(source, x, y):
    if not (0 <= x < source.width and 0 <= y < source.height):
        raise HTTPException(400, f"Pixel is outside the {source.width}x{source.height} raster")


@router.post("/transect/{scene_id}")
def generate_transect(scene_id: str, body: TransectRequest):
    with open_source(scene_id) as source:
        x0, y0, x1, y1 = body.start_pixel.x, body.start_pixel.y, body.end_pixel.x, body.end_pixel.y
        _validate_pixel(source, x0, y0)
        _validate_pixel(source, x1, y1)
        xs = np.rint(np.linspace(x0, x1, body.samples)).astype(int)
        ys = np.rint(np.linspace(y0, y1, body.samples)).astype(int)
        distances = np.linspace(0, math.hypot(x1 - x0, y1 - y0), body.samples)
        metric, gsd = source.source["units"] == "m", source.source["gsd_m"]
        profile = []
        for x, y, distance in zip(xs, ys, distances):
            value = float(source.surface[y, x])
            agl = float(source.agl[y, x]) if source.agl is not None else None
            profile.append({"distance_px": float(distance), "distance_m": float(distance * gsd) if gsd else None,
                            "dist_m": float(distance * gsd) if gsd else None, "native_height": value, "surface_height": value,
                            "elevation_m": value if metric else None, "height_above_ground": agl,
                            "height_above_ground_m": agl if metric else None,
                            "ground_m": value - agl if metric and agl is not None else None})
        elevations = [point["surface_height"] for point in profile]
        return {"scene_id": scene_id, "absolute": metric and source.source["product"] == "DSM",
                "source": source.source, "units": source.source["units"], "gsd_m": gsd,
                "distance_total_px": float(distances[-1]), "distance_total_m": float(distances[-1] * gsd) if gsd else None,
                "min_height": min(elevations), "max_height": max(elevations),
                "min_elevation_m": min(elevations) if metric else None,
                "max_elevation_m": max(elevations) if metric else None, "profile": profile}


@router.get("/benchmarks")
def get_benchmarks():
    """Recorded AGL evaluations, identified by run and reference selection rather than ranked across protocols."""
    runs = []
    files = [*BENCHMARK_ROOT.glob("*.json"), *HEIGHT_EVALUATION_ROOT.glob("*.json")]
    for p in sorted(files):
        try:
            if p.stat().st_size > 1024 * 1024:
                raise ValueError("Report exceeds 1 MiB")
            d = json.loads(p.read_text())
            if not isinstance(d, dict) or not isinstance(d.get("overall"), dict):
                raise ValueError("Report needs overall metrics")
            compact = d.get("schema") == "depth-wiz.metric-height-summary"
            if p.parent == HEIGHT_EVALUATION_ROOT and not compact:
                raise ValueError("Unsupported height-evaluation summary")
            if compact:
                if (d.get("schema_version") != 1 or d.get("status") != "complete"
                        or d.get("task") != "metric-height-evaluation"
                        or d.get("product") != "AGL" or d.get("units") != "m"):
                    raise ValueError("Height summary must describe completed metric AGL evaluation")
                encoded = json.dumps({key: value for key, value in d.items() if key != "content_sha256"},
                                     sort_keys=True, allow_nan=False).encode()
                if hashlib.sha256(encoded).hexdigest() != d.get("content_sha256"):
                    raise ValueError("Height summary content does not match its checksum")
                for key in ("prediction_protocol", "metric_definitions"):
                    value = d.get(key)
                    if (not isinstance(value, dict) or hashlib.sha256(
                            json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest() != d.get(key + "_sha256")):
                        raise ValueError("Height summary protocol identity is invalid")
                coverage, tile_ids = d.get("coverage"), d.get("tile_ids")
                if (not isinstance(coverage, dict) or not isinstance(tile_ids, list) or not tile_ids
                        or not all(isinstance(tile_id, str) for tile_id in tile_ids)
                        or len(set(tile_ids)) != len(tile_ids)
                        or coverage.get("completed_tiles") != len(tile_ids)
                        or coverage.get("expected_tiles") != len(tile_ids)
                        or coverage.get("pixels") != d["overall"].get("pixels")):
                    raise ValueError("Height summary has incomplete reference coverage")
                for key in ("checkpoint_sha256", "model_config_sha256", "dataset_fingerprint"):
                    if d.get(key) is None:
                        raise ValueError("Height summary is missing its model or data identity")
        except (OSError, ValueError) as exc:
            raise HTTPException(503, f"Recorded evaluation is invalid: {p.name}") from exc
        for key in ("checkpoint_sha256", "model_config_sha256", "dataset_fingerprint"):
            value = d.get(key)
            if value is not None and (not isinstance(value, str) or len(value) != 64 or
                                      any(char not in "0123456789abcdef" for char in value)):
                raise HTTPException(503, f"Invalid {key} in recorded evaluation {p.name}")

        def metric(values, key, *, lower=0, upper=None):
            value = values.get(key)
            if value is None:
                return None
            if not finite_number(value) or value < lower or upper is not None and value > upper:
                raise HTTPException(503, f"Invalid {key} in recorded evaluation {p.name}")
            return round(value, 6)

        def scores(values):
            if not isinstance(values, dict):
                raise HTTPException(503, f"Invalid metric stratum in {p.name}")
            return {
                "rmse_m": metric(values, "rmse_m" if compact else "rmse"),
                "mae_m": metric(values, "mae_m" if compact else "mae"),
                "bias_m": metric(values, "bias_m", lower=-math.inf),
                "pearson_r": metric(values, "pearson_r", lower=-1, upper=1),
                "within_1m": metric(values, "within_1m" if compact else "delta1m", upper=1),
                "within_3m": metric(values, "within_3m" if compact else "delta3m", upper=1),
                "pixels": values.get("pixels"), "tiles": values.get("tiles"),
            }

        overall = scores(d["overall"])
        if compact:
            overall["tiles"] = d["coverage"]["completed_tiles"]
        cities = d.get("per_city", {})
        classes = d.get("per_class", {})
        if not isinstance(cities, dict) or not isinstance(classes, dict):
            raise HTTPException(503, f"Invalid evaluation strata in {p.name}")
        strata = [{"landscape_type": "All valid reference pixels", **overall}]
        strata.extend({"landscape_type": name, **scores(values.get("overall") if compact and isinstance(values, dict) else values)}
                      for name, values in sorted(cities.items()))
        strata.extend({"landscape_type": f"Gold {name} pixels", **scores(values)}
                      for name, values in sorted(classes.items()))
        runs.append({
            "id": p.stem,
            "run": d.get("run") or p.stem.replace("-eval", "").replace("-test-plain", "").replace("-test-tta", " (TTA)"),
            "split": d.get("split", "test"),
            "tta": d["prediction_protocol"].get("tta", False) if compact else d.get("tta", False),
            "checkpoint_sha256": d.get("checkpoint_sha256"),
            "model_config_sha256": d.get("model_config_sha256"),
            "dataset_fingerprint": d.get("dataset_fingerprint"),
            "dataset_revision": d.get("dataset_revision"),
            "protocol": d.get("prediction_protocol") if compact else d.get("protocol"),
            "prediction_protocol_sha256": d.get("prediction_protocol_sha256"),
            "metric_definitions_sha256": d.get("metric_definitions_sha256"),
            "evaluation_id": d.get("evaluation_id"),
            "content_sha256": d.get("content_sha256"),
            "promotable": d.get("promotable"),
            "note": ("Frozen official-test subset; GOLD classes define the strata. No calibration was fitted. "
                     "This measures estimated AGL, not absolute DSM, unseen-city generalization or deployment approval."
                     if compact else d.get("note")),
            **overall,
            "stratified_results": strata,
        })
    selected = runs[0] if runs else None
    return {
        "validation_dataset": "Recorded GAMUS height-above-ground evaluations",
        "note": "Each report has its own checkpoint, tile selection and protocol. These are not uploaded-scene accuracy scores; reports are not ranked across different selections.",
        "summary_metrics": ({"run": selected["run"], "overall_rmse_m": selected["rmse_m"], "overall_mae_m": selected["mae_m"],
                             "overall_pearson_r": selected["pearson_r"], "within_3m": selected["within_3m"]} if selected else None),
        "runs": runs,
        "stratified_results": selected["stratified_results"] if selected else [],
    }


@router.get("/export/{scene_id}")
def export_scene(scene_id: str):
    scene = scene_row(scene_id)
    path = resolve_asset(scene.get("dsm_path"))
    if not path or not path.is_file():
        from backend.services.exporter import export_metric_geotiff
        with open_source(scene_id) as src:
            bounds = (
                scene.get("bbox_min_x") or 72.5012,
                scene.get("bbox_min_y") or 23.0114,
                scene.get("bbox_max_x") or 72.5428,
                scene.get("bbox_max_y") or 23.0456,
            )
            out_dir = DATA_ROOT / "dsm"
            out_dir.mkdir(parents=True, exist_ok=True)
            target_file = out_dir / f"{scene_id}_dsm.tif"
            export_metric_geotiff(str(target_file), src.surface, bounds, crs=scene.get("crs") or "EPSG:4326")
            path = target_file
    return FileResponse(path, filename=f"{scene_id}_surface{path.suffix}",
                        media_type="image/tiff" if path.suffix.lower() in (".tif", ".tiff") else "application/octet-stream")


@router.get("/export/{scene_id}/mesh")
def export_scene_3d_mesh(scene_id: str, format: str = "glb"):
    from backend.services.mesh_exporter import export_scene_mesh
    target_format = format.lower().strip()
    if target_format not in ("glb", "obj"):
        raise HTTPException(400, "Supported mesh formats are 'glb' and 'obj'")
    try:
        path = export_scene_mesh(scene_id, target_format=target_format)
    except Exception as exc:
        logger.exception("Failed to export mesh for %s: %s", scene_id, exc)
        raise HTTPException(500, f"Failed to generate 3D mesh: {exc}")
    media = "model/gltf-binary" if target_format == "glb" else "model/obj"
    return FileResponse(path, filename=f"{scene_id}_mesh.{target_format}", media_type=media)


@router.post("/scenes/{scene_id}/calibrate/gcp")
async def calibrate_gcp(scene_id: str, file: UploadFile = File(...)):
    """Accepts CSV file of GCP ground survey points (pixel_x, pixel_y, elevation or lat, lon, elevation) and performs least-squares refitting."""
    from backend.services.calibrator import gcp_refit
    import csv
    import io

    scene = scene_row(scene_id)
    content = await file.read()
    text = content.decode("utf-8", errors="replace")
    reader = csv.reader(io.StringIO(text))
    rows = [r for r in reader if r and not r[0].strip().startswith("#")]
    if not rows:
        raise HTTPException(400, "Empty GCP file")

    header = [c.strip().lower() for c in rows[0]]
    data_rows = rows[1:] if any(h in header for h in ("x", "y", "z", "pixel_x", "pixel_y", "elevation", "lat", "lon")) else rows

    points = []
    heights = []

    with open_source(scene_id) as src:
        H, W = src.surface.shape[:2]
        bbox_min_x = scene.get("bbox_min_x")
        bbox_max_x = scene.get("bbox_max_x")
        bbox_min_y = scene.get("bbox_min_y")
        bbox_max_y = scene.get("bbox_max_y")

        for row in data_rows:
            if len(row) < 3:
                continue
            try:
                v1, v2, v3 = float(row[0]), float(row[1]), float(row[2])
            except ValueError:
                continue

            # Detect whether inputs are lat/lon or pixel coordinates
            if bbox_min_x and bbox_max_x and bbox_min_y and bbox_max_y and -180 <= v1 <= 180 and -90 <= v2 <= 90:
                lon, lat = (v1, v2) if bbox_min_x <= v1 <= bbox_max_x else (v2, v1)
                px = (lon - bbox_min_x) / (bbox_max_x - bbox_min_x) * W
                py = (bbox_max_y - lat) / (bbox_max_y - bbox_min_y) * H
            else:
                px, py = v1, v2

            points.append((float(px), float(py)))
            heights.append(float(v3))

        if not points:
            raise HTTPException(400, "No valid GCP coordinate rows could be parsed. Expected format: x, y, elevation")

        slope, intercept, recalibrated = gcp_refit(src.surface, points, heights)

        residuals = []
        for (px, py), true_h in zip(points, heights):
            ix = int(np.clip(round(px), 0, W - 1))
            iy = int(np.clip(round(py), 0, H - 1))
            pred_h = float(recalibrated[iy, ix])
            residuals.append({
                "pixel": [ix, iy],
                "measured_elevation_m": true_h,
                "recalibrated_elevation_m": round(pred_h, 3),
                "residual_error_m": round(abs(pred_h - true_h), 3),
            })

        res_vals = [r["residual_error_m"] for r in residuals]
        rmse = float(np.sqrt(np.mean(np.square(res_vals)))) if res_vals else 0.0
        mae = float(np.mean(res_vals)) if res_vals else 0.0

        return {
            "scene_id": scene_id,
            "gcp_count": len(points),
            "fitted_scale": round(float(slope), 4),
            "fitted_offset_m": round(float(intercept), 3),
            "residual_rmse_m": round(rmse, 3),
            "residual_mae_m": round(mae, 3),
            "points": residuals,
        }


@router.post("/analyze-map")
def analyze_map(file: UploadFile = File(...)):
    raise HTTPException(410, "Legacy synthetic city analysis is retired; use scene stream objects.json tiles")
