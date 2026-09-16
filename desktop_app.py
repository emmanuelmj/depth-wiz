"""
DepthWizard Native Desktop Application
Runs the unified FastAPI geospatial engine and launches an accelerated native Windows desktop window via Microsoft Edge WebView2.
"""
from __future__ import annotations

import sys
import os
import time
import threading
import urllib.request
from pathlib import Path

# Ensure root is in sys.path
if getattr(sys, "frozen", False):
    ROOT_DIR = Path(sys.executable).resolve().parent
else:
    ROOT_DIR = Path(__file__).resolve().parent

if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

# Auto-configure checkpoints directory relative to executable or script
CKPT_DIR = ROOT_DIR / "checkpoints"
SERVING_CFG = CKPT_DIR / "serving" / "chmv2-config.json"
SEMANTIC_CFG = CKPT_DIR / "serving" / "joint-semantic-config.json"

if CKPT_DIR.is_dir() and not os.getenv("DEPTHWIZARD_CKPT_DIR"):
    os.environ["DEPTHWIZARD_CKPT_DIR"] = str(CKPT_DIR)
if SERVING_CFG.is_file() and not os.getenv("DEPTHWIZARD_MODEL_CONFIG"):
    os.environ["DEPTHWIZARD_MODEL_CONFIG"] = str(SERVING_CFG)
if SEMANTIC_CFG.is_file() and not os.getenv("DEPTHWIZARD_JOINT_SEMANTIC_CONFIG"):
    os.environ["DEPTHWIZARD_JOINT_SEMANTIC_CONFIG"] = str(SEMANTIC_CFG)
    os.environ.setdefault("DEPTHWIZARD_SEMANTIC_PROVIDER", "joint")
    os.environ.setdefault("DEPTHWIZARD_SEMANTIC_ENABLE_INFERENCE", "1")

PORT = 8010
HOST = "127.0.0.1"
URL = f"http://{HOST}:{PORT}/"


def run_server():
    import uvicorn
    from backend.main import app
    uvicorn.run(app, host=HOST, port=PORT, log_level="warning")


def wait_for_server(timeout=15.0):
    start = time.time()
    while time.time() - start < timeout:
        try:
            with urllib.request.urlopen(URL, timeout=1.0) as resp:
                if resp.status == 200:
                    return True
        except Exception:
            time.sleep(0.2)
    return False


def main():
    server_running = False
    try:
        with urllib.request.urlopen(URL, timeout=0.5) as resp:
            if resp.status == 200:
                server_running = True
    except Exception:
        pass

    if not server_running:
        server_thread = threading.Thread(target=run_server, daemon=True)
        server_thread.start()
        if not wait_for_server():
            print("Warning: Server took longer than expected to start.")

    try:
        import webview
        # Create native hardware-accelerated desktop window
        window = webview.create_window(
            title="DepthWizard — ISRO PS-26175 Command Center",
            url=URL,
            width=1440,
            height=900,
            min_size=(1024, 700),
            background_color="#0a0e17"
        )
        webview.start(gui="edgechromium", debug=False)
    except Exception as exc:
        print(f"pywebview GUI fallback ({exc}); opening default browser.")
        import webbrowser
        webbrowser.open(URL)
        print(f"DepthWizard running at {URL}")
        print("Press Ctrl+C to stop.")
        try:
            while True:
                time.sleep(1)
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
