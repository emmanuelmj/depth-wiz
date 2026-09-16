"""
DepthWizard Unified Runner & Launcher
=====================================
Usage:
    python run.py             # Launches native Edge WebView2 desktop app
    python run.py --browser   # Launches in default web browser
    python run.py --server    # Starts backend headless server only
"""
from __future__ import annotations

import argparse
import os
import sys
import time
import threading
import urllib.request
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

HOST = "127.0.0.1"
DEFAULT_PORT = 8010


def setup_environment(root: Path) -> None:
    """Configure model checkpoints, serving settings, and data directories."""
    serving_cfg = root / "checkpoints" / "serving" / "chmv2-config.json"
    semantic_cfg = root / "checkpoints" / "serving" / "joint-semantic-config.json"
    ckpt_dir = root / "checkpoints"

    os.environ.setdefault("DEPTHWIZARD_CKPT_DIR", str(ckpt_dir))
    if serving_cfg.is_file() and not os.getenv("DEPTHWIZARD_MODEL_CONFIG"):
        os.environ["DEPTHWIZARD_MODEL_CONFIG"] = str(serving_cfg)
    if semantic_cfg.is_file() and not os.getenv("DEPTHWIZARD_JOINT_SEMANTIC_CONFIG"):
        os.environ["DEPTHWIZARD_JOINT_SEMANTIC_CONFIG"] = str(semantic_cfg)
        os.environ.setdefault("DEPTHWIZARD_SEMANTIC_PROVIDER", "joint")
        os.environ.setdefault("DEPTHWIZARD_SEMANTIC_ENABLE_INFERENCE", "1")


def is_server_ready(url: str, timeout: float = 1.0) -> bool:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            return resp.status == 200
    except Exception:
        return False


def start_backend(host: str, port: int) -> None:
    import uvicorn
    from backend.main import app
    uvicorn.run(app, host=host, port=port, log_level="warning")


def main() -> None:
    parser = argparse.ArgumentParser(description="DepthWizard Unified Desktop & Web Runner")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help="Port to bind server (default: 8010)")
    parser.add_argument("--browser", action="store_true", help="Force opening in web browser instead of native window")
    parser.add_argument("--server", action="store_true", help="Run backend API server only without opening UI")
    args = parser.parse_args()

    setup_environment(ROOT_DIR)
    url = f"http://{HOST}:{args.port}/"

    print("=" * 60)
    print("  DepthWizard - ISRO PS-26175 Geospatial Engine")
    print(f"  Target URL: {url}")
    print("=" * 60)

    # Check if server is already running on this port
    if not is_server_ready(url, timeout=0.5):
        print(f"[DepthWizard] Starting local engine on {url} ...")
        t = threading.Thread(target=start_backend, args=(HOST, args.port), daemon=True)
        t.start()

        # Wait for server readiness
        start_t = time.time()
        while time.time() - start_t < 15.0:
            if is_server_ready(url, timeout=0.3):
                break
            time.sleep(0.2)
        else:
            print("[DepthWizard] Warning: Engine initialization timed out. Proceeding anyway...")
    else:
        print(f"[DepthWizard] Local engine already active on port {args.port}.")

    if args.server:
        print(f"[DepthWizard] Server running at {url}. Press Ctrl+C to terminate.")
        try:
            while True:
                time.sleep(1)
        except KeyboardInterrupt:
            print("\n[DepthWizard] Server stopped.")
            sys.exit(0)

    if not args.browser:
        try:
            import webview
            print("[DepthWizard] Launching hardware-accelerated Microsoft Edge WebView2 window...")
            window = webview.create_window(
                title="DepthWizard — ISRO PS-26175 Command Center",
                url=url,
                width=1440,
                height=900,
                min_size=(1024, 700),
                background_color="#0a0e17"
            )
            webview.start(gui="edgechromium", debug=False)
            return
        except Exception as exc:
            print(f"[DepthWizard] Native WebView2 not available ({exc}). Falling back to browser...")

    import webbrowser
    print(f"[DepthWizard] Opening default web browser to {url} ...")
    webbrowser.open(url)
    print("[DepthWizard] Running. Press Ctrl+C to terminate.")
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        print("\n[DepthWizard] Exiting.")
        sys.exit(0)


if __name__ == "__main__":
    main()
