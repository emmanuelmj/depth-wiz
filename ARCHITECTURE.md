# DepthWizard: current architecture

Implementation snapshot: **12 September 2026**, incorporating the post-`c74e4fc`
source-coverage, frontend and evaluation repairs.
This describes the active `depth-wiz` web application, not the separate
`depthwizard/engine` prototype or a proposed future system.

**Optical image -> estimated AGL and land cover -> persistent source data ->
streamed terrain, buildings and canopy -> interactive viewing and inspection.**

## 1. System overview

The browser handles interaction and rendering. Python handles model inference,
geospatial processing, source measurements and preparation of display assets.
SQLite stores the scene catalogue; numeric rasters and geometry caches are files.

![DepthWizard system architecture](docs/diagrams/system-overview.png)

<details>
<summary>Editable Mermaid source</summary>

```mermaid
graph TD;
    image["Optical image or prepared scene"] --> web["Browser workspace / Vite + JavaScript"];
    web --> api["FastAPI / validate input and load scenes"];
    api -->|Optical only| model["CHMv2-in3 / AGL and land-cover prediction"];
    api -->|Saved or supplied heights| store[("Scene store / SQLite + raster files")];
    model --> store;
    dem["Copernicus GLO-30"] -.->|Optional terrain fusion| store;
    store --> ground["Ground reference"];
    store --> buildings["Fitted buildings"];
    store --> canopy["Estimated canopy"];
    store --> original["Original-data tools / map, inspect, profile, export"];
    ground --> stream["Revisioned tiles / heights, textures and mesh packets"];
    buildings --> stream;
    canopy --> stream;
    stream --> renderer["Three.js / bounded LOD / WebGPU or WebGL2"];

    classDef client fill:aliceblue,stroke:slategray,color:midnightblue;
    classDef backend fill:honeydew,stroke:darkseagreen,color:darkslategray;
    classDef data fill:cornsilk,stroke:darkgoldenrod,color:saddlebrown;
    classDef output fill:lavender,stroke:slateblue,color:midnightblue;
    class image,web client;
    class api,model,ground,buildings,canopy,stream backend;
    class store,dem data;
    class original,renderer output;
```

</details>

Images render without a Mermaid extension. The collapsed source remains
editable; semicolons preserve statement boundaries when copying it.
An export downloads the stored source raster, not a mesh or viewport screenshot.

## 2. Optical-only inference and terrain reference

CHMv2-in3 already estimates **metric AGL**, the height above local ground.
It is not a unitless depth model that must first be fitted to SRTM.

![Joint inference and optional terrain fusion](docs/diagrams/optical-inference.png)

<details>
<summary>Editable Mermaid source</summary>

```mermaid
graph TD;
    rgb["Optical RGB image"] --> decode["Decode RGB, georeference and GSD"];
    decode --> model["CHMv2-in3 / shared backbone and two heads"];
    bundle["Explicit weights + matching configs"] -.-> model;
    model --> agl["Original AGL / float32 metres"];
    model --> labels["GAMUS labels + confidence"];
    agl --> reference{"Terrain available?"};
    reference -->|Yes| fusion["DSM = GLO-30 + AGL - lowpass of AGL"];
    reference -->|No| local["Local surface / rDSM = AGL"];
    glo["Copernicus GLO-30 / approx. 30 m"] --> fusion;
    fusion --> products["Fused DSM + implied ground"];
    products --> saved[("Saved rasters, masks and provenance")];
    local --> saved;
    agl -->|Preserved separately| saved;
    labels --> saved;

    classDef input fill:aliceblue,stroke:slategray,color:midnightblue;
    classDef inference fill:honeydew,stroke:darkseagreen,color:darkslategray;
    classDef data fill:cornsilk,stroke:darkgoldenrod,color:saddlebrown;
    classDef terrain fill:lavender,stroke:slateblue,color:midnightblue;
    class rgb,decode,bundle input;
    class model,agl,labels inference;
    class local,saved data;
    class reference,glo,fusion,products terrain;
```

</details>

The two model outputs share a forward pass for each image window. Saved labels
and confidence are bound to the RGB, AGL, checkpoint and configuration hashes,
so matching uploads do not need a second semantic-model pass during rendering.

**Alternative input:** an optical image plus an aligned height raster goes
through `ingest_aligned_height`, bypassing height prediction. Units, encoding,
dimensions and available georeferencing must agree. Semantic reconstruction
can still need the configured model if compatible cached masks are absent;
that does not replace the supplied heights.

The terrain branch requires a georeferenced image and a usable aligned reference.
**Reference limitation:** resampling GLO-30 onto the image grid does not make
its elevation resolution equal to the optical GSD. This is reference-fused
visualization, not independently established absolute DSM accuracy.

## 3. Source data and display geometry are different products

![Original source data remains separate from display geometry](docs/diagrams/source-display.png)

<details>
<summary>Editable Mermaid source</summary>

```mermaid
graph TD;
    source[("Original RGB and height arrays")];
    source --> map["2D source map"];
    source --> analysis["Inspection, transects and raster export"];
    source --> geometry["Derived ground, building and canopy geometry"];
    semantics["Aligned semantic evidence"] --> geometry;
    geometry --> transforms["Visual scale and architectural roof options"];
    transforms --> render["3D scene / original arrays unchanged"];

    classDef data fill:cornsilk,stroke:darkgoldenrod,color:saddlebrown;
    classDef original fill:aliceblue,stroke:slategray,color:midnightblue;
    classDef display fill:honeydew,stroke:darkseagreen,color:darkslategray;
    class source,semantics data;
    class map,analysis original;
    class geometry,transforms,render display;
```

</details>

There is deliberately **no arrow from display geometry back to original data**.
The source-data path exposes estimates or supplied measurements as recorded;
it does not make those values independent ground truth.

| Contract | Current behavior |
|---|---|
| Ground | Requires aligned metric AGL. AGL-only sources produce a labelled local zero plane, not invented terrain. |
| Buildings | Indexed roof/wall meshes retain source footprints and holes. Native-pixel cutouts and replacement meshes are published together. |
| Canopy | Opt-in, driven by confident tree evidence. Unresolved canopy stays in source data and diagnostics, not fabricated tree solids. |
| Streaming | Quadtree LOD, bounded requests/cache, parent fallback and stitched edges. Native arrays stay separate from seam-adjusted render arrays. |
| Source map | Uses original AGL when available, even when the scene surface is a fused DSM. |
| Display controls | Buildings default to native 1x above fitted foundations; source-supported architectural plane/ridge fits and optional exaggeration are reversible display choices. Neither changes model outputs or exports. |
| Horizontal scale | Known GSD enables metric aspect. Unknown GSD uses labelled pixel-relative spacing, not automatic metric height-range amplification. |

## 4. Where the implementation lives

Paths below are relative to the `depth-wiz` application repository.

| Responsibility | Main files |
|---|---|
| Workspace, upload and interaction | `frontend/src/main.js`, `frontend/src/hud/workspacePanel.js`, `frontend/src/api.js` |
| API and bounded upload ingestion | `backend/api/routes.py`, `backend/api/request_limits.py`, `backend/services/uploads.py` |
| Strict model loading and joint inference | `backend/services/height_model.py`, `backend/services/joint_semantics.py`, `backend/ml/model.py`, `backend/ml/infer.py` |
| RGB, georeference, terrain fusion and exports | `backend/services/inference.py`, `backend/services/dem.py` |
| Catalogue and read-only native sources | `backend/db/queries.py`, `backend/services/scene_source.py` |
| Ground, building and canopy preparation | `backend/services/ground_view.py`, `backend/services/reconstruction.py`, `backend/services/building_roofs.py`, `backend/services/canopy_view.py`, `backend/services/canopy_geometry.py`, `backend/services/tree_detection.py` |
| Revisioned asset delivery | `backend/api/streaming.py`, `backend/services/scene_stream.py` |
| LOD, resources, geometry and shaders | `frontend/src/3d/streaming/StreamingTerrain.js`, `TileStore.js`, `BuildingMeshes.js`, `CanopyMeshes.js`, `materials.js`, `seams.js` in the same directory |
| Source inspection and profiles | `frontend/src/hud/inspector.js`, `frontend/src/chart/profileChart.js`, source routes in `backend/api/routes.py` |
| Local performance records | `frontend/src/telemetry.js`, `backend/api/telemetry.py`, `backend/services/render_telemetry.py` |

## 5. Runtime and deployment boundaries

| Component | Current saved-scene development profile | Standard repository startup |
|---|---|---|
| Vite frontend | Port `5174`, `frontend/reports/transformer-vite.config.js` | Port `5180`, `frontend/vite.config.js` |
| FastAPI backend | Port `8001`, `reports/transformer-frontend/server.py` | Port `8010`, `uvicorn backend.main:app --port 8010` |
| Catalogue and upload assets | `reports/transformer-frontend/scenes.db` and its `data/` directory | `depth.db` and `data/` |

The frontend proxies `/api`, `/data` and `/static` to its matching backend.
The default prepared demo is `dc-03-26`. Saved scenes reuse compatible source
products and caches; missing semantic products can still require preparation.
The ignored development catalogue is not included in a fresh clone.

Model inference runs in **backend PyTorch**, currently on CPU in this Codespace,
with CUDA available on a suitable server. **Browser WebGPU renders the scene;
it does not execute CHMv2 inference.** Training is outside the web request path.

The experimental [CHMv2-in3 model release](https://github.com/emmanuelmj/depth-wiz/releases/tag/model-chmv2-in3-v1)
contains weights, matching configs, licence and checksums. Provision it before
serving; the active profile uses explicit local files, not a model download on
every request. A missing configured checkpoint or invalid source is an explicit
failure, never a brightness-based substitute.

## 6. Not part of the current implemented path

- No separate `/api/predict/{id}` job: `POST /api/upload` prepares the scene
  before returning its ID and metadata.
- No active SRTM affine fit or process-global GCP recalibration. The live
  terrain path uses Copernicus reference fusion; safe scene-bound GCP work is
  deferred.
- No independent absolute DSM accuracy or model-quality approval. The current
  CHMv2-in3 AGL evaluation is complete: 2.308 m MAE / 5.190 m RMSE on 30 frozen
  GAMUS test tiles. Recorded reports remain bound to their named model and
  reference selection, not automatically to every scene.
- No universal fixed-1024 raster resampling, guaranteed FPS, surveyed building
  inventory or recovered hidden tree anatomy.

For exact wire formats, see [API specifications](docs/05_TRD_AND_API_SPECS.md).
For renderer ownership and coordinates, see
[frontend implementation](docs/07_FRONTEND_IMPLEMENTATION.md).
For remaining work and evaluation requirements, see the
[Antigravity handoff](ANTIGRAVITY_HANDOFF.md).

## 7. Explaining the engineering difficulty

> We are not importing an existing 3D model. We start with one overhead image
> that does not directly reveal height, hidden walls or the ground beneath
> trees. A predicted height map still gives only one height per pixel, not
> complete objects. We must separate terrain from roofs and canopy, construct
> source-aligned geometry, and stream it within browser memory limits. Smoothing
> everything can look cleaner while erasing real structure. Our approach keeps
> the original predictions separate from the display geometry so visual
> improvements do not rewrite the measurements.

Difficulty is not an excuse for rendering defects or proof of model accuracy.
Demonstrate the source map beside the reconstruction, disclose estimated
geometry, and support height-accuracy claims with independent reference data.
