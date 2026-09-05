# 🛰️ DepthWizard — ISRO Problem Statement 26175
### Single-View Height Estimation and 3D Flythrough
**Smart India Hackathon (SIH 2026) · Target: September 10**

---

## ⚡ Quick Start Runbook

### 1. Backend & Database Setup (Python 3.13)
```powershell
# 1. Install backend dependencies
pip install -r backend/requirements.txt

# 2. Initialize the SQLite database & seed presets
python backend/db/init_db.py

# 3. Build the demo scene with the real model (needs a checkpoint in checkpoints/)
python backend/utils/build_demo_scene.py path/to/DC_03_26_RGB.h5   # or any PNG/JPG/GeoTIFF

# 4. Start the FastAPI backend server
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload
```
- Interactive API Swagger Docs: `http://127.0.0.1:8000/docs`
- Health Check: `http://127.0.0.1:8000/api/health`

---

### 2. Frontend 3D Dashboard (Vite + Three.js + Chart.js)
```powershell
# 1. Move to frontend directory & install dependencies
cd frontend
npm install

# 2. Launch Vite dev server
npm run dev
```
- Open in browser: `http://localhost:5173`
- *Note:* The frontend has an automatic mock data fallback in `src/mockData.js`. The 3D viewport, drone flight, and 2D charts work immediately at 60 FPS even if the backend is offline.

---

### 3. Height model (real metres, no Colab needed)
The backend runs a fine-tuned single-view height model through `backend/ml` (vendored from the DepthWizard training
repo, see `scripts/sync_ml.sh`). Put a checkpoint in `checkpoints/` (see `checkpoints/README.md`); it loads lazily on
the first request, on CUDA if available, else CPU (~25 s per 1024² tile with ViT-B on a 32-core CPU, ~1 s on an RTX 3050).

Pipeline per upload (`POST /api/upload`, accepts PNG/JPG/GeoTIFF/GAMUS `.h5`, optional `?tta=true`):
1. **AGL** - height above ground in metres from the model (sliding 518/512 px windows, Hann-blended).
2. **Georeferenced GeoTIFF** → Copernicus GLO-30 is fetched for the footprint (public S3, no key), reprojected onto the
   image grid and fused: GLO-30 supplies everything coarser than 30 m, the model supplies the sub-30 m structure →
   **DSM GeoTIFF in the input CRS** (`dsm_metric.tif`) plus implied terrain (`dtm_metric.tif`) and `agl_metric.tif`.
   **Non-georeferenced** → **rDSM** = AGL (`rdsm_relative.tif`).
3. Viewer assets: `optical.png`, `disp_16bit.png` (decodes to metres with the returned `min_m`/`max_m`), `agl_cm.png`.

`/api/inspect` and `/api/transect` sample those rasters, so elevation / ground / AGL / slope are real values in metres
(`absolute: false` marks rDSM scenes). `/api/benchmarks` serves the measured held-out GAMUS test results from
`backend/static/benchmarks/*.json` (produced by the training workflow) - nothing is hardcoded.

## 📁 Repository Structure
```
depth-wiz/
├── backend/
│   ├── api/routes.py            # FastAPI REST API endpoints
│   ├── db/
│   │   ├── init_db.py           # SQLite schema creation & seed data
│   │   └── queries.py           # Parameterized SQL query helpers
│   ├── ml/                      # Vendored model wrappers + sliding-window inference (scripts/sync_ml.sh)
│   ├── services/
│   │   ├── height_model.py      # Checkpoint discovery + lazy model loading + AGL prediction
│   │   ├── dem.py               # GeoTIFF metadata, Copernicus GLO-30 fetch/reprojection, GeoTIFF export, slope
│   │   ├── inference.py         # Upload pipeline: AGL -> DSM/rDSM -> viewer assets (+ flagged heuristic fallback)
│   │   ├── calibrator.py        # Affine least-squares & RANSAC helpers
│   │   ├── agl.py               # Morphological ground filter (fallback path only)
│   │   └── exporter.py          # 16-bit PNG & GeoTIFF exporters
│   ├── static/demo_data/        # 4 Precomputed demo scene bundles
│   ├── utils/
│   │   └── generate_mock_textures.py
│   ├── main.py                  # FastAPI application entrypoint
│   └── requirements.txt
├── frontend/
│   ├── src/
│   │   ├── 3d/
│   │   │   ├── terrain.js       # Three.js GPU vertex displacement & draping
│   │   │   ├── cameraFlight.js  # Catmull-Rom drone flight spline
│   │   │   └── picking.js       # Raycast UV-to-raster pixel mapper
│   │   ├── chart/profileChart.js# Chart.js 2D transect drawer
│   │   ├── hud/
│   │   │   ├── presets.js       # 4 Preset cards UI
│   │   │   ├── inspector.js     # Floating point inspection HUD badge
│   │   │   └── layers.js        # Optical / Heatmap / Wireframe switcher
│   │   ├── styles/theme.css     # ISRO dark theme (#0B0F19, #00F2FE)
│   │   ├── api.js               # API client with offline fallback
│   │   ├── mockData.js          # Contract-compliant mock data
│   │   └── main.js              # Viewport orchestration & render loop
│   ├── index.html
│   ├── package.json
│   └── vite.config.js
├── notebooks/
│   └── depth_anything_colab.ipynb # Google Colab T4 inference & validation
├── data/
│   └── sample/DC_03_26_RGB.h5   # Sample satellite RGB tile
├── docs/                        # Complete technical architecture & PRD
├── depth.db                     # SQLite database catalog
├── AGENT_PROMPT.md              # Master agent initialization prompt
└── README.md
```

---

## 🎯 Verification & Acceptance Checklist
- [x] SQLite database `depth.db` initialized with 5 tables & seeded presets.
- [x] FastAPI server active with `/api/health`, `/api/scenes`, `/api/benchmarks`.
- [x] Three.js terrain displacement shader rendering at 60 FPS on integrated graphics.
- [x] Cinematic drone camera flight path functioning.
- [x] Point elevation inspection & Chart.js 2D cross-section profile functional.
- [x] Google Colab notebook ready for Dual Run model benchmarking.
