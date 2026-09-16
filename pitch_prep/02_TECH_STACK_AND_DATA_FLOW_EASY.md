# DepthWizard: Tech Stack & Data Flow Made Simple

> **What is this document?**  
> An easy-to-understand breakdown of every piece of technology we used, why we picked it, and the step-by-step journey of how data travels from a single picture into a live 3D world.

---

## 1. The Technology Stack at a Glance

| Layer | Tool / Library | Version | What It Actually Does (In Simple Terms) |
|---|---|---|---|
| **3D Engine** | **Three.js** | `0.185.x` | Takes the 2D height map and physically bends a flat grid into 3D hills and buildings inside your browser. |
| **2D Graphing** | **Chart.js** | `4.4.x` | Draws the interactive elevation graph at the bottom when you draw a cross-section line. |
| **Web Server** | **FastAPI** | `0.115.x` | The modern Python server that receives user clicks, runs the AI pipeline, and sends back data. |
| **AI Runtime** | **PyTorch** | `2.6.x` | The deep learning framework that runs the math inside our Vision Transformer neural network. |
| **The AI Model** | **CHMv2-in3** | `337.2M params` | Meta DINOv3 Vision Transformer that looks at the satellite photo and calculates building & tree heights. |
| **Geodesy / Earth Data** | **AWS Open Data SRTM** | 30m Global | NASA Space Shuttle radar data that tells us the real elevation of the ground above sea level. |
| **GIS Exporter** | **Rasterio & GDAL** | `1.4.x` | Saves the output into standard `.tif` (GeoTIFF) files so government GIS software can open it. |
| **Database** | **SQLite 3** | Built-in | Stores the list of scenes, GPS bounding boxes, and test metrics in a single file (`depth.db`). |

---

## 2. Why Did We Pick These Exact Tools? (The Rationale)

### 1. Why Three.js instead of Google Earth or CesiumJS or Unity?
- **Unity:** Requires downloading huge 50MB+ game engine files, takes 15 seconds to load, and lags on regular laptops.
- **CesiumJS:** Designed for spinning the whole globe; very rigid and hard to customize for sharp building height maps.
- **Three.js (Our Choice):** Pure JavaScript, starts in under 1 second, and uses **GPU vertex shaders**. This means your laptop's graphics card does all the heavy lifting, giving you a smooth 60 frames per second.

### 2. Why FastAPI instead of Flask or Django?
- **Flask:** Synchronous (one task at a time). If someone uploads a 50MB satellite photo, the whole server freezes for everyone until it's done.
- **Django:** Too heavy; full of database boilerplate we don't need.
- **FastAPI (Our Choice):** Async-native. It can stream 3D tiles, download NASA elevation data, and run AI inference at the same time without stuttering.

### 3. Why CHMv2-in3 instead of regular Depth Anything V2?
- **Depth Anything V2:** Trained on regular photos (living rooms, street cars). When it looks straight down from space, it gets confused by shadows and thinks roads are trenches.
- **CHMv2-in3 (Our Choice):** Trained on **493 million satellite images** and calibrated against real airborne lasers (LiDAR). It understands satellite geometry and also classifies 7 land-cover types (ground, buildings, trees, water, roads).

### 4. What is the "2D Hann Window" and why did we need it?
- Satellite photos are huge (often 2000x2000 or 10000x10000 pixels). If you put that into a GPU all at once, the computer crashes with an *Out of Memory* error.
- So we slice the big image into smaller $518 \times 518$ overlapping squares.
- **The Problem:** When you glue squares back together, you get ugly seam lines (like tile cuts in a bathroom).
- **Our Fix:** We use a mathematical bell-curve called a **2D Hann Cosine Window**. It fades the edges of every square smoothly to zero. When overlapping squares are added together, all seam lines vanish completely!

---

## 3. The Step-by-Step Data Flow (From Click to 3D)

Here is the exact journey of a satellite image through DepthWizard:

```
[1. User Uploads Image]
          │
          ▼
[2. FastAPI Server Receives File] ──▶ Extracts GPS Coordinates & Bounding Box
          │
          ▼
[3. Tiling Engine Slices Image] ──▶ Splits into 518x518 overlapping patches
          │
          ▼
[4. CHMv2-in3 AI Runs Forward Pass] ──▶ Predicts relative height for every pixel
          │
          ▼
[5. Hann Blender Stitches Tiles] ──▶ Seamless, artifact-free continuous height map
          │
          ▼
[6. AWS SRTM Service Fetches Ground] ──▶ Gets true sea-level base height (e.g. 50m)
          │
          ▼
[7. Geodetic Formula Combines Both] ──▶ Z_ASL = SRTM Ground + (Scale * AI Height)
          │
          ▼
[8. Files Saved to Disk] ──▶ 16-bit PNG Heightmap + Color Texture + 32-bit GeoTIFF
          │
          ▼
[9. Three.js Renders in Browser] ──▶ GPU pushes 3D vertices up at 60 FPS!
```

---

## 4. The Math Simplified (Only 1 Formula You Need to Know)

If a jury member asks: *"How do you turn computer vision into real metres?"*  
You only need to explain this one simple formula:

$$Z_{\text{ASL}} = Z_{\text{SRTM}} + \left( s \cdot d_{\text{rel}} + b \right)$$

In simple words:
- **$Z_{\text{ASL}}$ (The Final Result):** Absolute height Above Sea Level in real metres.
- **$Z_{\text{SRTM}}$ (The Anchor):** The NASA radar elevation of the ground at this exact GPS coordinate.
- **$d_{\text{rel}}$ (The AI Prediction):** The height offset predicted by our neural network.
- **$s$ and $b$ (The Scale & Shift):** Small tuning numbers calibrated with Ground Control Points (GCPs) so that 1 unit in the AI equals 1 real metre in the physical world.
