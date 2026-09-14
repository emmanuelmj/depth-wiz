import os
import io
import json
import math
import time
import numpy as np
from PIL import Image, ImageFilter
from pathlib import Path
from typing import Dict, Any, Tuple, Optional

from backend.services.agl import estimate_ground, compute_agl
from backend.services.exporter import export_displacement_png, export_metric_geotiff

# Active Strategy Configuration (overridable via environment variable or API)
DEFAULT_STRATEGY = os.getenv("DEPTH_INFERENCE_MODE", "auto").lower()
REMOTE_GPU_URL = os.getenv("REMOTE_GPU_URL", "")

CURRENT_ACTIVE_STRATEGY = DEFAULT_STRATEGY


def get_engine_status() -> Dict[str, Any]:
    """Returns the current status of available compute backends."""
    has_torch = False
    has_cuda = False
    device_name = "Intel Core / CPU"

    try:
        import torch
        has_torch = True
        has_cuda = torch.cuda.is_available()
        if has_cuda:
            device_name = torch.cuda.get_device_name(0)
    except ImportError:
        pass

    resolved_strategy = resolve_strategy(CURRENT_ACTIVE_STRATEGY, has_cuda)

    return {
        "configured_strategy": CURRENT_ACTIVE_STRATEGY,
        "resolved_strategy": resolved_strategy,
        "has_pytorch": has_torch,
        "has_cuda": has_cuda,
        "device_name": device_name,
        "remote_gpu_url": REMOTE_GPU_URL or None
    }


def set_active_strategy(mode: str) -> str:
    """Dynamically switch strategy at runtime (auto, cuda, cpu, remote)."""
    global CURRENT_ACTIVE_STRATEGY
    valid = ["auto", "cuda", "cpu", "remote"]
    if mode.lower() not in valid:
        raise ValueError(f"Invalid strategy '{mode}'. Choose from: {valid}")
    CURRENT_ACTIVE_STRATEGY = mode.lower()
    return CURRENT_ACTIVE_STRATEGY


def resolve_strategy(requested_mode: str, has_cuda: bool) -> str:
    """Resolves 'auto' to the best physical device available."""
    mode = requested_mode.lower()
    if mode == "auto":
        if has_cuda:
            return "cuda"
        if REMOTE_GPU_URL:
            return "remote"
        return "cpu"
    return mode


def run_depth_inference(image_path: Path, output_dir: Path, strategy: Optional[str] = None,
                        tta: bool = False, gsd_m: Optional[float] = None) -> Dict[str, Any]:
    """
    Single-view height pipeline:
      1. decode input (PNG/JPG/GeoTIFF/GAMUS .h5) -> RGB; read georeferencing if present
      2. AGL (height above ground, metres) from the fine-tuned DepthWizard model (GPU if available, else CPU;
         'remote' strategy proxies to another machine). A missing/failed model is an explicit failure,
         never a synthetic surface masquerading as inference.
      3. georeferenced: coarse DTM (Copernicus GLO-30) resampled to the image grid, DSM = DTM + AGL, GeoTIFF with
         the input CRS. Non-georeferenced: relative DSM (rDSM) = AGL.
      4. exports for the viewer: optical.png, disp_16bit.png (+ true min/max so it decodes to metres), agl_cm.png
    """
    from backend.services import dem as demsvc
    from backend.services import height_model, semantic_model
    from backend.services.scene_source import finite_number
    from backend.services.source_identity import identify_rgb

    output_dir.mkdir(parents=True, exist_ok=True)
    mode = strategy or CURRENT_ACTIVE_STRATEGY
    if mode not in ("auto", "cpu", "cuda", "remote"):
        raise ValueError("Unsupported inference strategy")
    t0 = time.time()

    rgb_arr = demsvc.read_rgb(image_path)
    H, W = rgb_arr.shape[:2]
    Image.fromarray(rgb_arr).save(output_dir / "optical.png")
    georef = demsvc.read_georef(image_path)
    if gsd_m is not None and (not finite_number(gsd_m, positive=True) or gsd_m > 100_000):
        raise ValueError("gsd_m must be finite and positive (at most 100000)")
    measured_gsd = georef.get("gsd_m")
    if measured_gsd and gsd_m is not None and not np.isclose(measured_gsd, gsd_m, rtol=0.02, atol=0):
        raise ValueError("Supplied GSD disagrees with optical raster georeferencing")
    identity = identify_rgb(rgb_arr)
    gsd = measured_gsd or gsd_m or (identity["gsd_m"] if identity else None)

    # --- 1. AGL -------------------------------------------------------------------------------------------
    agl: Optional[np.ndarray] = None
    joint_prediction = None
    joint = semantic_model.configured_provider() == "joint"
    engine_used, model_info = "", height_model.info()
    if mode == "remote" and not REMOTE_GPU_URL:
        raise RuntimeError("Remote inference requested but no remote backend is configured")
    if mode == "remote" and joint:
        raise RuntimeError("The remote endpoint does not provide source-bound joint land-cover predictions")
    if mode == "remote":
        try:
            import json as _json
            import urllib.request

            req = urllib.request.Request(f"{REMOTE_GPU_URL.rstrip('/')}/predict", data=image_path.read_bytes(),
                                         headers={"Content-Type": "application/octet-stream"})
            with urllib.request.urlopen(req, timeout=120) as resp:
                agl = np.array(_json.loads(resp.read().decode())["agl_m"], dtype=np.float32)
            engine_used = f"remote ({REMOTE_GPU_URL})"
        except Exception as e:  # noqa: BLE001
            raise RuntimeError(f"Remote height inference failed: {type(e).__name__}") from e
    if agl is None:
        if joint:
            from backend.services import joint_semantics
            agl, classes, confidence, semantic_metadata = joint_semantics.predict_products(rgb_arr, tta=tta)
        else:
            agl = height_model.predict_agl(rgb_arr, tta=tta)
        model_info = height_model.info()
        if agl is not None:
            engine_used = f"{model_info.get('model')} @ {model_info.get('device')} ({model_info.get('run')})"
    if agl is None:
        raise RuntimeError("Height model unavailable: " + str(model_info.get("error", "no prediction returned")))
    if agl.shape != (H, W) or not np.isfinite(agl).all():
        raise RuntimeError("Height model returned a non-finite or incorrectly aligned raster")
    agl = np.clip(agl, 0.0, None).astype(np.float32)
    if joint:
        joint_prediction = joint_semantics.save_products(
            output_dir, rgb_arr, agl, classes, confidence, semantic_metadata, tta=tta)
    t_model = time.time() - t0

    # --- 2. terrain ---------------------------------------------------------------------------------------
    dtm, dtm_meta = demsvc.fetch_dtm(georef, (H, W)) if georef["georeferenced"] else (None, {"error": "not georeferenced"})
    warnings = []
    if not gsd:
        warnings.append("Ground sampling distance is unknown; no metric slope or horizontal distances are available.")
    if dtm is not None and not gsd:
        raise RuntimeError("Terrain fusion requires a known ground sampling distance")
    if dtm is not None:
        # GLO-30 is a ~30 m *surface* model (TanDEM-X: includes building/canopy mass), so adding full AGL on top
        # would double-count. Frequency fusion instead: GLO-30 supplies everything coarser than ~30 m, our
        # prediction supplies only the sub-30 m structure. The DSM's 30 m mean therefore matches the reference DEM.
        from scipy.ndimage import gaussian_filter

        agl_lp = gaussian_filter(agl, sigma=max(1.0, (30.0 / gsd) / 2.0))
        dsm = (dtm + agl - agl_lp).astype(np.float32)
        terrain = (dsm - agl).astype(np.float32)  # implied bare earth
        dtm_meta["fusion"] = "GLO-30 low-pass (>30 m) + predicted AGL high-pass (<30 m)"
        product, surface = "DSM", dsm
        tif_path = output_dir / "dsm_metric.tif"
        native_file = demsvc.write_geotiff(tif_path, dsm, georef, description="Digital Surface Model (m, EGM2008): Copernicus GLO-30 low-pass + predicted sub-30 m structure")
        demsvc.write_geotiff(output_dir / "dtm_metric.tif", terrain, georef, description="Implied terrain (m, EGM2008) = DSM - predicted AGL")
        demsvc.write_geotiff(output_dir / "agl_metric.tif", agl, georef, description="Predicted height above ground (m)")
    else:
        dsm = None
        product, surface = "rDSM", agl
        tif_path = output_dir / "rdsm_relative.tif"
        native_file = demsvc.write_geotiff(tif_path, agl, georef if georef["georeferenced"] else {}, description="Relative DSM = predicted height above local ground (estimated m, not absolute elevation)")
        warnings.append("No absolute terrain calibration; surface is model-estimated height above local ground.")

    # --- 3. viewer assets ---------------------------------------------------------------------------------
    s_min, s_max = float(np.nanmin(surface)), float(np.nanmax(surface))
    span = s_max - s_min
    export_displacement_png((surface - s_min) / span if span else np.zeros_like(surface), str(output_dir / "disp_16bit.png"))
    Image.fromarray(np.clip(np.round(agl * 100.0), 0, 65534).astype(np.uint16)).save(output_dir / "agl_cm.png")
    slope = demsvc.slope_degrees(surface, gsd) if gsd else None

    stats = {
        "product": product,
        "calibrated": dtm is not None,
        "min_m": round(s_min, 1),
        "max_m": round(s_max, 1),
        "mean_m": round(float(surface.mean()), 1),
        "ground_base_m": round(float(np.nanmin(terrain)), 1) if dtm is not None else 0.0,
        "max_agl_m": round(float(agl.max()), 1),
        "p98_agl_m": round(float(np.percentile(agl, 98)), 1),
        "above_2m_fraction": round(float((agl > 2.0).mean()), 3),
        "mean_slope_deg": round(float(slope.mean()), 2) if slope is not None else None,
        "dtm": dtm_meta,
    }
    result = {
        "engine_used": engine_used,
        "model": {k: model_info.get(k) for k in ("model", "run", "checkpoint", "checkpoint_sha256", "model_config_sha256",
                                                "device", "params_m", "seg_classes")},
        "width": W,
        "height": H,
        "georeferenced": georef["georeferenced"],
        "crs": georef.get("crs"),
        "gsd_m": gsd,
        "gsd_source": ("georeferencing" if measured_gsd else "uploader-declared" if gsd_m is not None
                       else identity["gsd_source"] if identity else None),
        "source_identity": identity,
        "bounds_wgs84": georef.get("bounds_wgs84"),
        "elevation_stats": stats,
        "optical_file": "optical.png",
        "disp_file": "disp_16bit.png",
        "agl_file": "agl_cm.png",
        "dsm_file": Path(native_file).name if native_file else None,
        "agl_native_file": "agl_metric.tif" if dtm is not None else (Path(native_file).name if native_file else None),
        "surface_is_agl": dtm is None,
        "units": "m",
        "product": product,
        "calibrated": dtm is not None,
        "label": ("Model/DEM fused surface estimate (metres, EGM2008)" if dtm is not None
                  else "Model-estimated AGL (metres; no absolute terrain calibration)"),
        "warnings": warnings,
        "height_encoding": {"encoding": "png16-normalized", "scale": span, "offset": s_min, "units": "m"},
        "native_stats": {"min": s_min, "max": s_max, "mean": float(surface.mean()), "units": "m"},
        "timing_s": {"model": round(t_model, 2), "total": round(time.time() - t0, 2)},
    }
    if joint_prediction is not None:
        result["semantic_prediction"] = joint_prediction
    (output_dir / "stats.json").write_text(json.dumps(result, indent=1, default=str))
    return result


def _predict_cpu_feature_engine(rgb_arr: np.ndarray) -> np.ndarray:
    """
    Ultra-fast CPU structural elevation extractor (NumPy + Pillow).
    Produces cohesive natural terrain slopes and solid building plateaus
    without noisy single-pixel needle spikes.
    """
    pil_im = Image.fromarray(rgb_arr).convert("L")

    # 1. Macro undulating topography (gentle regional hills & drainage valleys)
    im_macro = pil_im.filter(ImageFilter.GaussianBlur(radius=20))
    macro_elev = np.array(im_macro, dtype=np.float32) / 255.0

    # 2. Structural plateaus (rooftops, city blocks, ridges) - median filter removes high-frequency gravel/noise
    im_struct = pil_im.filter(ImageFilter.MedianFilter(size=7))
    im_struct = im_struct.filter(ImageFilter.GaussianBlur(radius=3))
    struct_elev = np.array(im_struct, dtype=np.float32) / 255.0

    # 3. Balanced composite: 60% smooth terrain contours + 40% clean structural plateau
    d_rel = macro_elev * 0.55 + struct_elev * 0.45

    # 4. Anti-spiking low-pass filter to guarantee smooth vertex displacement
    d_clipped = np.clip(d_rel, 0.0, 1.0)
    im_final = Image.fromarray((d_clipped * 255.0).astype(np.uint8)).filter(ImageFilter.GaussianBlur(radius=1.8))
    d_clean = np.array(im_final, dtype=np.float32) / 255.0

    return d_clean.astype(np.float32)
