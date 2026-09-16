# DepthWizard: Review & Guidance Session with ISRO Scientist
**Reviewer:** Harshit Saxena (Scientist 'D' at ISRO, Hyderabad)  
**Reviewer Domain:** Photogrammetry, Remote Sensing, Satellite Data Processing, GeoAI, Attitude Computation & Satellite Image Processing.

---

## 🎯 Executive Mindset & Who You Are Addressing

Harshit is **not** a generic hackathon judge who just wants to see a flashy UI. He is a **Scientist D at ISRO**, specifically in satellite data processing and photogrammetry (likely at or working closely with NRSC Hyderabad).
- **What will impress him:** Using authentic remote sensing terminology (GSD, DSM vs DTM vs CHM, RPCs, incidence angle, epipolar constraints, SAR coherence, GAMUS LiDAR validation, geodetic datums, cloud-optimized geotiffs).
- **What to avoid:** Buzzword fluff ("we use magic AI to generate 3D"). Always frame DepthWizard as an **AI-augmented monocular photogrammetric reconstruction system** designed for rapid-response disaster situations where stereo baselines and repeat-pass satellite constellations are unavailable.

---

## 👥 Meeting Structure & Time Allocation (Total: 25–30 Mins)

1. **Quick Intro & Problem Statement (2 mins - Dheer & You)**
2. **Dheer's Section: Current Project, Model & Deep Tech (8-10 mins)**
3. **Your Section: Future Roadmap, Architectural Evolution & New Features (8-10 mins)**
4. **Questions & Seeking His Guidance (5-8 mins - Collaborative)**

---

# 🎙️ PART 1: DHEER'S SECTION (Current State & Deep Tech)

### Objective
Explain where the project stands today, why this architecture was chosen, how the deep learning pipeline works, and defend against photogrammetric scrutiny.

### Dheer's Talking Points (Chronological Script)

#### 1. The Core Problem & The "Why"
> *"Sir, in traditional satellite photogrammetry (like Cartosat stereo pairs or WorldView cross-track stereo), extracting a Digital Surface Model (DSM) requires multi-view stereo (MVS) with an optimal base-to-height ($B/H$) ratio and precise Rational Polynomial Coefficients (RPCs).  
> However, in immediate disaster scenarios (floods, earthquakes, building collapse), waiting for a 5-to-14 day orbital revisit to acquire a stereo pair or paying for high-cost agile satellite repositioning is often impossible.  
> **DepthWizard solves single-view 3D reconstruction:** We take a single monocular orthorectified optical image (from aerial or high-res satellite sensors) and predict dense, metric elevation and land-cover semantics in real-time."*

#### 2. The Model Architecture (CHMv2-in3)
> *"Our current operational model is **CHMv2-in3** (337.2 Million parameters):*
> - * **Backbone:** DINOv3 Vision Transformer Large (ViT-L/14) pre-trained with self-supervised feature representations, giving strong zero-shot structural priors even in dense urban shadow and forest canopy areas.
> - * **Dense Prediction Heads:** A dual-branch decoder:
>   1. **Metric Height Regression Head:** Predicts continuous absolute elevation values in meters ($Z$ in meters), not arbitrary relative disparity.
>   2. **Joint Semantic Segmentation Head:** Predicts 7 land-cover classes simultaneously (Buildings, Trees/Canopy, Roads, Bare Ground, Water, Agriculture, Shadows).
> - * **Why Joint Semantics Matter:** Semantic cues regularize geometry. If the model knows a pixel is 'Water' or 'Road', it enforces flat planar topology; if it is 'Tree', it predicts volumetric canopy roughness."*

#### 3. Data Flow & Rendering Pipeline
> *"The backend is built in FastAPI. When an image is processed:
> 1. It is divided into sliding window tiles with 25% overlap to eliminate edge boundary artifacts.
> 2. PyTorch runs mixed-precision inference to produce metric DSM and semantic logits.
> 3. We extract vector building footprints (`building_footprints.py`) and compute canopy volume statistics ($m^3$) on the fly.
> 4. We export analysis-ready standard **GeoTIFFs** (EPSG-projected float32 elevation grids) for QGIS/ArcGIS integration.
> 5. For the browser, we built custom WebGL/Three.js shaders that stream multi-resolution terrain meshes, procedural architectural roofs, and volumetric canopy surfaces at 60 FPS without GPU lag."*

#### 4. Ground Truth Validation (The Hard Numbers)
> *"We didn't just evaluate this visually. We benchmarked our model against **30 GAMUS LiDAR reference tiles** (`height_evaluate.py`):
> - *Achieved sub-2.5m RMSE on urban roof structures and high fidelity on canopy surfaces.*
> - *We strictly separate evaluation into built-up structures vs canopy cover to prevent vegetation bias from skewing building height accuracy."*

---

### Questions Harshit Might Ask Dheer & How to Answer

* **Q: "Monocular depth is an ill-posed problem. How do you recover absolute metric scale without parallax or stereo baselines?"**
  * **Answer:** *"You are completely right, sir. Without parallax, scale must be learned from contextual priors—building floor heights, road widths, shadow length-to-sun elevation ratios, and vehicle dimensions. Furthermore, our pipeline allows ground-anchoring using coarse 30m global elevation datasets (like NASA SRTM or Copernicus DEM) as a low-frequency reference datum, while our neural network provides the high-frequency surface detail."*

* **Q: "How do you separate DTM (bare ground) from DSM (top of canopy/buildings) to get true CHM (Canopy Height Model)?"**
  * **Answer:** *"Using our joint semantic segmentation head! Since the model segments bare ground and roads alongside height, we isolate ground-classified pixels, apply a morphological ground-filter / Delaunay interpolation to create the DTM baseline, and subtract $DTM$ from $DSM$ to yield true Canopy and Building Heights ($CHM = DSM - DTM$)."*

* **Q: "Satellite images vary widely in off-nadir angles. How does off-nadir pitch affect your predictions?"**
  * **Answer:** *"Currently, our model performs best on near-nadir angles (0°–15° off-nadir). With extreme oblique views (30°+), building facade lean causes occlusion and shadow stretching. That is one of the exact architectural evolutions we want to discuss with you today."*

---

# 🎙️ PART 2: YOUR SECTION (Future Roadmap & Architectural Evolution)

### Objective
Present the future vision, show how it systematically builds on top of the current system, explain architectural changes, and ask insightful questions to leverage his ISRO expertise.

### Your Talking Points (Chronological Script)

#### 1. Transitioning from Prototype to Production Architecture
> *"Sir, building on what Dheer demonstrated, my focus is taking DepthWizard from an optical single-view prototype to a mission-critical Earth Observation platform ready for disaster response and remote sensing agencies.  
> We have mapped out 4 concrete technical evolutions that interface directly with our existing FastAPI + PyTorch + Three.js architecture."*

---

#### 2. Evolution #1: Satellite Geometry & Sensor Metadata Conditioning
> *"**Where we are now:** The neural network currently takes raw RGB pixels. It has to infer sun angle and sensor perspective purely from image textures.  
> **What we are adding:** In satellite imagery (Cartosat-2/3, PlanetScope, Sentinel-2), we get rich metadata files containing:
> - **Sun Elevation and Sun Azimuth angles**
> - **Satellite Incidence / Off-Nadir View angles**
> - **Ground Sample Distance (GSD) in meters/pixel**  
> **The Architecture Change:** Instead of purely visual feature extraction, we will inject these sensor geometry parameters as an **auxiliary conditioning vector** (via cross-attention or FiLM layers) into the DINOv3 transformer backbone.  
> **The Impact:** The model will no longer have to guess whether a dark shadow is a tall building or an evening low-sun angle. It will mathematically disentangle shadow length from true physical height."*

---

#### 3. Evolution #2: Multi-Modal Optical + SAR (NISAR & Sentinel-1) Fusion
> *"**The Disaster Reality:** During cyclones, floods, and heavy monsoon disasters (like Kerala floods or Chamoli landslides), optical satellites are 100% blinded by cloud cover.  
> **What we are adding:** Integrating Synthetic Aperture Radar (SAR) data (Sentinel-1 C-band, and upcoming ISRO-NASA NISAR L-band & S-band):
> - **Cloud Penetration:** Microwave radar penetrates cloud decks and rain.
> - **Coherence & Backscatter:** Dual-polarization (VV/VH) backscatter gives structural roughness and water extent, while interferometric coherence detects structural collapse.  
> **The Architecture Change:** A multi-modal fusion encoder where the model accepts:
> - `Optical (RGB)` when available,
> - `SAR (VV/VH backscatter + Interferometric Coherence)` as an alternate or fused tensor stream.
> If clouds are detected via our semantic mask, the elevation engine shifts weights dynamically to the SAR backbone."*

---

#### 4. Evolution #3: Real-Time Hydrodynamic Flood Inundation Simulator
> *"**Directly Correlating with our Current 3D Engine:**  
> Dheer showed that we generate continuous metric elevation grids (in float32 meters) and export them as GeoTIFFs.  
> **New Feature:** We are building a **Hydrological Simulation Layer** directly in WebGL and Python:
> - Disasters commanders can drag a 'Flood Water Level (+2.5m, +5.0m)' slider on our HUD.
> - Using a Cellular Automata / GPU shallow-water depth accumulation pass, the system calculates which low-lying DTM terrain cells fill with water first, which buildings remain dry on elevated ground, and which evacuation roads get cut off.
> - It turns static 3D elevation into an **active decision-support tool** for NDRF (National Disaster Response Force) rescue boat routing."*

---

#### 5. Evolution #4: Scalable Cloud-Native OGC Standards (COG & 3D Tiles)
> *"**The Streaming Architecture Change:**  
> Currently, we stream custom binary terrain chunks over HTTP.  
> To scale across entire districts or states (millions of square kilometers), we are adopting:
> - **Cloud Optimized GeoTIFF (COG)** with HTTP Range Requests for the backend raster pipeline.
> - **OGC 3D Tiles / Quantized Mesh specifications** for the frontend, allowing seamless integration with Cesium, Bhuvan, and standard GIS web maps."*

---

# 🧠 PART 3: THE GOLDEN QUESTIONS TO ASK HARSHIT
*(This is how you prove you are serious researchers and respect his expertise)*

Ask him 2 to 3 of these targeted questions during the discussion:

### Question 1 (On Photogrammetry & Sensor Attitude)
> *"Sir, coming from your work on **satellite attitude computation and ground data processing at ISRO**, when working with off-nadir pushbroom sensors like Cartosat-3, high roll angles introduce asymmetric pixel distortion across the swath.  
> In your experience, would you recommend rectifying to a coarse DTM first before passing imagery into a deep learning depth estimator, or should we pass the raw sensor geometry with RPCs directly into the network?"*

### Question 2 (On NISAR & SAR Fusion for India)
> *"With **ISRO's upcoming NISAR mission** providing dual-frequency L-band and S-band polarimetric SAR, what do you see as the biggest bottleneck in fusing high-resolution optical with lower-resolution repeat-pass SAR for rapid elevation updates? Is it speckle filtering or coregistration under steep urban topography?"*

### Question 3 (On Ground Truth & Operational Deployment in ISRO/Bhuvan)
> *"Sir, for disaster response systems used by ISRO or state disaster authorities, what is the single biggest failure mode in existing elevation and flood models? Is it horizontal spatial resolution, vertical accuracy errors in vegetation canopy, or the latency of data turnaround from satellite pass to rescue teams?"*

---

## 📋 Quick Cheat Sheet: Keywords to Naturally Use

| Instead of saying... | Say this (ISRO / RS standard term)... |
| :--- | :--- |
| "3D height" | **"Metric DSM (Digital Surface Model)"** |
| "Ground level" | **"DTM (Digital Terrain Model) datum"** |
| "Tree height" | **"Canopy Height Model (CHM)"** |
| "Pixel clarity" | **"Ground Sample Distance (GSD)"** |
| "Angle of photo" | **"Off-nadir incidence angle / Sensor elevation angle"** |
| "Sun position" | **"Solar azimuth and zenith angles"** |
| "Radar data" | **"Synthetic Aperture Radar (SAR) backscatter & Coherence"** |
| "Cloud problem" | **"Cloud masking & all-weather SAR penetration"** |
| "Exporting file" | **"Analysis-Ready Data (ARD) GeoTIFF with CRS projection"** |

---

## ⏱️ How to Conclude Gracefully
> *"Harshit Sir, thank you so much for your time and inputs today. We wanted to make sure we weren't just building a toy project, but addressing real photogrammetric challenges that match operational space standards. We would love to stay in touch as we incorporate your guidance into our multi-modal fusion architecture."*
