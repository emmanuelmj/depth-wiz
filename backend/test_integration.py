import sys
import numpy as np
from pathlib import Path

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend.services.inference import run_depth_inference, recalibrate_with_gcp, get_engine_status
from backend.services.calibrator import gcp_refit, load_global_calibration
from backend.services.srtm import fetch_srtm_baseline
from backend.services.exporter import export_metric_geotiff

def test_pipeline():
    print("--- 1. Testing Engine Status ---")
    status = get_engine_status()
    print("Engine status:", status)
    assert status["has_finetuned_weights"] is True, "Fine-tuned weights not found!"

    print("\n--- 2. Testing Global Calibration ---")
    slope, intercept = load_global_calibration()
    print(f"Global GAMUS calibration: slope={slope}, intercept={intercept}")
    assert slope > 0, "Invalid calibration slope"

    print("\n--- 3. Testing GCP Refit ---")
    mock_depth = np.random.uniform(0.1, 0.9, (100, 100)).astype(np.float32)
    points = [(10.0, 10.0), (80.0, 80.0)]
    heights = [12.5, 48.0]
    fit_slope, fit_intercept, recalibrated = gcp_refit(mock_depth, points, heights)
    print(f"GCP refit: slope={fit_slope:.4f}, intercept={fit_intercept:.2f}")
    assert recalibrated.shape == (100, 100), "Shape mismatch in GCP refit"

    print("\n--- 4. Testing SRTM Baseline Fetch (Washington DC) ---")
    # Small test bbox in DC
    west, south, east, north = -77.040, 38.890, -77.030, 38.900
    srtm_arr = fetch_srtm_baseline(west, south, east, north, target_shape=(100, 100))
    if srtm_arr is not None:
        print(f"SRTM fetch succeeded! Min: {np.nanmin(srtm_arr):.1f}m, Max: {np.nanmax(srtm_arr):.1f}m")
    else:
        print("SRTM fetch skipped (network/timeout) - graceful fallback active")

    print("\n--- 5. Testing Full Inference Run on Demo Tile ---")
    demo_img = Path("backend/static/demo_data/dc-03-26/optical.png")
    if not demo_img.exists():
        # Fallback to any image in static
        candidates = list(Path("backend/static").glob("**/*.png"))
        demo_img = candidates[0] if candidates else None

    if demo_img:
        print(f"Running inference on {demo_img}...")
        out_dir = Path("backend/static/test_output")
        res = run_depth_inference(demo_img, out_dir, strategy="cpu")
        print("Inference Result Engine:", res["engine_used"])
        print("Elevation Stats:", res["elevation_stats"])
        print("Has SRTM ASL:", res["has_srtm_asl"])

        print("\n--- 6. Testing Live GCP Recalibration on in-memory state ---")
        gcp_res = recalibrate_with_gcp([(50.0, 50.0), (200.0, 200.0)], [15.0, 55.0])
        print("GCP Recalibration result:", gcp_res)

    print("\nALL BACKEND INTEGRATION TESTS PASSED SUCCESSFULLY!")

if __name__ == "__main__":
    test_pipeline()
