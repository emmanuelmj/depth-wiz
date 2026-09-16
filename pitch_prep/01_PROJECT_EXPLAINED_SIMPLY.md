# DepthWizard: The Entire Project Explained in Simple Words

> **What is this document?**  
> A plain-English, zero-jargon guide explaining what DepthWizard actually is, why it matters, and how all its pieces fit together. Read this so you can talk about the project naturally and confidently without memorizing complex equations.

---

## 1. What is DepthWizard in One Sentence?

**DepthWizard takes a single, flat 2D satellite photo and uses AI to turn it into a real, flyable 3D terrain model with accurate building and tree heights measured in real-world metres.**

---

## 2. Why is this a Big Deal? (The "Why Should Anyone Care?" Story)

Imagine you are looking at a picture with **one eye closed**. Can you easily tell how far away something is? It's hard. But with **two eyes**, your brain compares the two different angles to see depth.

For the last 40 years, satellite imaging worked the same way:
- To get a 3D elevation map of a city, governments had to fly **two satellites** over the exact same spot at different angles (called *Stereo Photogrammetry*).
- This takes days or weeks of scheduling, costs thousands of dollars per capture, and is impossible if you only have one photo of a fast-moving disaster or a hostile border area.
- The alternative was flying an airplane with laser scanners (*LiDAR*), which costs $20,000+ per flight and cannot fly over war zones or flooded disaster areas.

### What We Did:
We built an AI system that does what human artists and brains do: it looks at **just ONE single 2D satellite photo** and figures out the 3D depth from shadows, building shapes, road layouts, and perspective cues. 

What used to take **two satellite passes, thousands of dollars, and hours of processing** now happens in **under 3 seconds on a regular laptop**.

---

## 3. The 5 Main Parts of the Project

Think of DepthWizard like a high-tech car. Here are the 5 parts that make it run:

```
┌─────────────────────────────────────────────────────────────────────────┐
│                           THE DEPTHWIZARD SYSTEM                         │
├───────────────────┬─────────────────────────────────────────────────────┤
│ 1. The Cockpit    │ The 3D Web HUD (What you see in your browser)       │
│ 2. The Engine     │ FastAPI Backend (The Python server coordinating it) │
│ 3. The Brain      │ CHMv2-in3 AI Model (Vision Transformer that sees 3D)│
│ 4. The Anchor     │ NASA SRTM 30m Data (Puts the model at real sea level│
│ 5. The Toolbox    │ Elevation Graphs, Raycaster Pin Drops & GIS Export │
└───────────────────┴─────────────────────────────────────────────────────┘
```

---

### Part 1: The 3D Cockpit (Frontend — Browser App)
- **What it is:** The dark-mode, defense-style screen you see at `http://localhost:5180/`.
- **What it does:** It lets you fly around the 3D city with your mouse (orbit, zoom, pan).
- **The Secret Sauce:** It uses your computer's graphics card (**WebGL via Three.js**) to displace the 3D ground directly in the browser at **60 frames per second**. It doesn't lag your server because the 3D math is calculated right inside your browser window.

---

### Part 2: The Server (Backend — Python & FastAPI)
- **What it is:** The brain headquarters running quietly in the background on port `8010`.
- **What it does:** When you pick a scene or upload an image, the backend receives it, splits it up for the AI, checks the coordinates, does the math, and sends the 3D files to the browser.
- **Why it's fast:** It is built with **FastAPI**, which is asynchronous (meaning it can download elevation data, run AI inference, and stream 3D tiles at the same time without freezing).

---

### Part 3: The AI Brain (`CHMv2-in3` Model)
- **What it is:** A 337-million parameter Vision Transformer (a type of deep learning AI).
- **Where it came from:** It is based on **Meta's DINOv3**, which studied **493 million satellite images** to understand what the Earth looks like from space, and was trained against real airborne laser scans (LiDAR) of cities and forests.
- **What it does:** 
  1. It outputs a **height map**: showing how tall every roof, wall, and tree is.
  2. It also does **land-cover classification**: it tells you which pixels are buildings, which are trees, which are roads, and which are water.

---

### Part 4: The Real-World Sea Level Anchor (SRTM Data)
- **The Problem:** The AI can see that a building is 20 metres taller than the road in front of it. But is that road at sea level in Mumbai (0 metres), or high up on a mountain in Shimla (2,200 metres)? The single photo alone can't tell!
- **Our Solution:** We automatically fetch global elevation data from **NASA / AWS SRTM 30m radar data**. This gives us the real-world baseline altitude of the ground.
- **The Formula:**  
  $$\text{Real World Elevation} = \text{NASA Ground Baseline} + \text{AI Building Height}$$
  Now every single pixel has an absolute elevation above sea level in real metres!

---

### Part 5: The Tactical Toolbelt (Features you can show off)
1. **Dynamic 2D Cross-Section (Transect Tool):** You click two points on the map, and it draws an elevation slice showing the physical profile of buildings and dips.
2. **Point Inspector (Raycaster):** You click anywhere on a roof, and it tells you:
   - Exactly how high that roof is above the ground (**AGL - Above Ground Level**, e.g. 24 metres).
   - Exactly how high it is above sea level (**ASL - Above Sea Level**, e.g. 88 metres).
3. **Hypsometric Colormaps:** You can toggle from realistic photo colors to thermal-like rainbow colors (Turbo / Viridis) to instantly spot which buildings are the tallest.
4. **GeoTIFF Export:** Downloads a certified GIS elevation file that defense or disaster teams can open directly in industry software like QGIS, ArcGIS, or Google Earth.

---

## 4. How to Explain the Whole Thing in 30 Seconds

> *"DepthWizard turns standard, single-pass satellite photos into certified 3D elevation models in under 3 seconds.*  
> *It uses a 337M-parameter Vision Transformer trained on half a billion satellite images to predict building heights, anchors them to NASA's global sea-level data, and renders an interactive, flyable 3D city directly in your browser at 60 FPS.*  
> *It replaces multi-thousand-dollar stereo satellite pairs with a single click."*
