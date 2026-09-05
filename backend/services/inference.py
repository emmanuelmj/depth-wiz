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
                        tta: bool = False) -> Dict[str, Any]:
    """
    Single-view height pipeline:
      1. decode input (PNG/JPG/GeoTIFF/GAMUS .h5) -> RGB; read georeferencing if present
      2. AGL (height above ground, metres) from the fine-tuned DepthWizard model (GPU if available, else CPU;
         'remote' strategy proxies to another machine). Falls back to a heuristic texture engine ONLY so the 3D
         viewer keeps working - that fallback is flagged and carries no accuracy claim.
      3. georeferenced: coarse DTM (Copernicus GLO-30) resampled to the image grid, DSM = DTM + AGL, GeoTIFF with
         the input CRS. Non-georeferenced: relative DSM (rDSM) = AGL.
      4. exports for the viewer: optical.png, disp_16bit.png (+ true min/max so it decodes to metres), agl_cm.png
    """
    from backend.services import dem as demsvc
    from backend.services import height_model

    output_dir.mkdir(parents=True, exist_ok=True)
    mode = strategy or CURRENT_ACTIVE_STRATEGY
    t0 = time.time()

    rgb_arr = demsvc.read_rgb(image_path)
    H, W = rgb_arr.shape[:2]
    Image.fromarray(rgb_arr).save(output_dir / "optical.png")
    georef = demsvc.read_georef(image_path)

    # --- 1. AGL -------------------------------------------------------------------------------------------
    agl: Optional[np.ndarray] = None
    engine_used, model_info = "", height_model.info()
    if mode == "remote" and REMOTE_GPU_URL:
        try:
            import json as _json
            import urllib.request

            req = urllib.request.Request(f"{REMOTE_GPU_URL.rstrip('/')}/predict", data=image_path.read_bytes(),
                                         headers={"Content-Type": "application/octet-stream"})
            with urllib.request.urlopen(req, timeout=120) as resp:
                agl = np.array(_json.loads(resp.read().decode())["agl_m"], dtype=np.float32)
            engine_used = f"remote ({REMOTE_GPU_URL})"
        except Exception as e:  # noqa: BLE001
            print(f"[inference] remote GPU failed ({e}); using local model")
    if agl is None and mode != "heuristic":
        agl = height_model.predict_agl(rgb_arr, tta=tta)
        model_info = height_model.info()
        if agl is not None:
            engine_used = f"{model_info.get('model')} @ {model_info.get('device')} ({model_info.get('run')})"
    calibrated = agl is not None
    if agl is None:
        d_rel = _predict_cpu_feature_engine(rgb_arr)
        pseudo = d_rel * 30.0  # arbitrary relief for visualisation only
        agl = compute_agl(pseudo, estimate_ground(pseudo, footprint_pixels=32))
        engine_used = "heuristic-fallback (NO ML MODEL LOADED: " + str(model_info.get("error", "unknown")) + ")"
    agl = np.clip(np.nan_to_num(agl, nan=0.0), 0.0, None).astype(np.float32)
    t_model = time.time() - t0

    # --- 2. terrain ---------------------------------------------------------------------------------------
    dtm, dtm_meta = demsvc.fetch_dtm(georef, (H, W)) if georef["georeferenced"] else (None, {"error": "not georeferenced"})
    gsd = georef.get("gsd_m") or 0.5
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
        demsvc.write_geotiff(tif_path, dsm, georef, description="Digital Surface Model (m, EGM2008): Copernicus GLO-30 low-pass + predicted sub-30 m structure")
        demsvc.write_geotiff(output_dir / "dtm_metric.tif", terrain, georef, description="Implied terrain (m, EGM2008) = DSM - predicted AGL")
        demsvc.write_geotiff(output_dir / "agl_metric.tif", agl, georef, description="Predicted height above ground (m)")
    else:
        dsm = None
        product, surface = "rDSM", agl
        tif_path = output_dir / "rdsm_relative.tif"
        demsvc.write_geotiff(tif_path, agl, georef if georef["georeferenced"] else {}, description="Relative DSM = predicted height above local ground (m)")

    # --- 3. viewer assets ---------------------------------------------------------------------------------
    s_min, s_max = float(np.nanmin(surface)), float(np.nanmax(surface))
    if s_max - s_min < 1e-3:
        s_max = s_min + 1.0
    export_displacement_png((surface - s_min) / (s_max - s_min), str(output_dir / "disp_16bit.png"))
    Image.fromarray(np.clip(np.round(agl * 100.0), 0, 65534).astype(np.uint16)).save(output_dir / "agl_cm.png")
    slope = demsvc.slope_degrees(surface, gsd)

    stats = {
        "product": product,
        "calibrated": calibrated,
        "min_m": round(s_min, 1),
        "max_m": round(s_max, 1),
        "mean_m": round(float(surface.mean()), 1),
        "ground_base_m": round(float(np.nanmin(terrain)), 1) if dtm is not None else 0.0,
        "max_building_agl_m": round(float(agl.max()), 1),
        "predicted_building_agl_m": round(float(np.percentile(agl, 98)), 1),
        "built_up_fraction": round(float((agl > 2.0).mean()), 3),
        "mean_slope_deg": round(float(slope.mean()), 2),
        "dtm": dtm_meta,
    }
    result = {
        "engine_used": engine_used,
        "model": {k: model_info.get(k) for k in ("model", "run", "checkpoint", "device", "params_m")},
        "width": W,
        "height": H,
        "georeferenced": georef["georeferenced"],
        "crs": georef.get("crs"),
        "gsd_m": round(gsd, 3),
        "bounds_wgs84": georef.get("bounds_wgs84"),
        "elevation_stats": stats,
        "optical_file": "optical.png",
        "disp_file": "disp_16bit.png",
        "agl_file": "agl_cm.png",
        "dsm_file": tif_path.name,
        "timing_s": {"model": round(t_model, 2), "total": round(time.time() - t0, 2)},
    }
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

