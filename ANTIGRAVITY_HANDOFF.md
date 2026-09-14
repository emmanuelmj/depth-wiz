# DepthWizard: Antigravity implementation handoff

> Update, 12 September 2026: the frozen CHMv2-in3 height evaluation is complete,
> not still pending. It measured 2.308 m MAE / 5.190 m RMSE overall, with
> 9.114 m building RMSE and 6.035 m tree RMSE. Canopy coverage, local AGL
> foundations, shape-preserving roof cleanup and frontend workflows have also
> been repaired. Read [current completion status](COMPLETION_STATUS.md) and
> [the measured report](training/evaluation/chmv2-in3-gamus30.json) before using
> the historical backlog below. No model-quality promotion or absolute DSM
> accuracy has been established.

Snapshot: 2026-09-09. This document describes the active application, evidence
available during the handoff, unfinished work, and the constraints under which
that work must be completed. Read it before modifying inference or rendering.

This is not a claim that the reconstruction is flawless, that the current model
has a measured absolute-height accuracy, or that all local reports are included
in a fresh clone.

## 1. Assignment and priorities

Complete a defensible single-view height-estimation application for the
DepthWizard / SIH26175 project. The immediate deficiency is a reproducible,
held-out metric-height evaluation for the currently served checkpoint, not
another decorative rendering feature.

Work in this order:

1. Establish a reproducible serving configuration and a reliable cached demo.
2. Evaluate the frozen current model against actual metric AGL references.
3. Publish the correct model identity, protocol, overall errors, and
   building/tree errors. Do not substitute segmentation IoU for height RMSE.
4. Reconcile calibration requirements with the model's actual output units.
5. Treat absolute DSM as an explicitly reference-fused estimate until an
   independent absolute-elevation evaluation exists.
6. Repair demonstrated rendering defects without changing evaluation inputs.
7. Package and rehearse on the real presentation hardware.

Do not launch, stop, or alter a training job without explicit authorization.
Do not replace the active checkpoint merely because another file is newer.
Do not spend the final preparation window adding fog, bloom, a minimap, random
trees, generic buildings, or unmeasured FPS claims.

### Required completion report

For each completed item, report the changed files, actual behavior, measured
evidence, and remaining limitations. Separate completed work from proposed work.
An HTTP 200, nonzero object count, plausible screenshot, source-fit residual,
or matching checkpoint tensor shape is not a height-accuracy result.

## 2. Repository identity and boundaries

| Location | Role |
|---|---|
| This repository, `emmanuelmj/depth-wiz` | The actual FastAPI + Vite application |
| `frontend/` | The actual browser application |
| `backend/` | Scene catalogue, inference, raster handling, streaming and APIs |
| `backend/ml/` | Tracked vendored height-model runtime |
| `training/` | Semantic preparation/evaluation and promotion tooling for this app |
| Sibling `../depthwizard/` in the original Codespace | Canonical height training/runtime source in `Imperialorg/codespace` |
| Sibling `../depthwizard/engine/` | Earlier renderer prototype, not the active app |
| Sibling `../depth-wiz-main/` | Another checkout, not the active app |
| `reports/`, `frontend/reports/`, `data/` | Local/generated evidence and runtime data, largely ignored by Git |

The original workspace was `/workspaces/codespace`; this app was a nested Git
repository at `/workspaces/codespace/depth-wiz`. Do not accidentally commit,
reset, or push the outer repository while working on the app. The outer
workspace contains unrelated projects, deleted files, archives, and screenshots.

Use `git status` and `git remote -v` before acting. Never discard unrelated
dirty work, force-push, rewrite history, or replace the checkout with a second
prototype to make a demonstration appear successful.

### Git synchronization policy for this handoff

The user authorized pushing `ml-integration` and opening a pull request against
`main`, leaving that pull request unmerged. `main` requires a PR. Do not merge
it or bypass its rules without a separate instruction.

At the beginning of reconciliation, local `ml-integration` had three commits
not on remote `main`, and remote `main` had two commits not in the local branch.
The upstream tip inspected was
`ab2b512f2b9e8add1a8a3f19324375710fec5f3b`.

The local application changes and this handoff must be committed before
claiming they were pushed. Equality of local and remote feature-branch SHA,
not merely a successful authentication call, establishes branch synchronization.

## 3. Read these files first

| File | Why it matters |
|---|---|
| `backend/services/height_model.py` | Checkpoint selection, strict identity, inference lock and runtime metadata |
| `backend/ml/model.py`, `backend/ml/infer.py` | Actual model construction and sliding-window prediction |
| `backend/services/joint_semantics.py` | GAMUS head mapping and source-bound saved-mask reuse |
| `backend/services/inference.py` | Active optical upload and terrain-fusion path |
| `backend/services/scene_source.py` | Native raster decoding, units, georeference and original prediction reference |
| `backend/services/scene_stream.py` | Float32 tile, mesh, canopy and image contracts |
| `backend/services/reconstruction.py` | Source-supported roofs, footprints, foundations and cache revisions |
| `backend/services/building_roofs.py` | Bounded local grid fits |
| `backend/services/ground_view.py` | Source-minus-AGL ground reference, not global terrain smoothing |
| `backend/services/tree_detection.py` | Tree evidence and conservative candidate centres |
| `backend/services/canopy_geometry.py`, `canopy_view.py` | Crown support, ownership, unresolved evidence and texture extents |
| `frontend/src/3d/streaming/StreamingTerrain.js` | Asset ownership, LOD, visibility, budgets, transforms and picking |
| `frontend/src/3d/streaming/buildingGeometry.js` | Indexed source-bound building geometry |
| `frontend/src/3d/streaming/buildingBatches.js` | Material-bounded batches within total tile allocation limits |
| `frontend/src/3d/streaming/buildingCoverage.js` | Native-pixel replacement cutouts, including partitioned footprints |
| `frontend/src/3d/streaming/CanopyMeshes.js`, `canopyGeometry.js` | Actual crown/anatomy meshes and diagnostic-only unresolved volumes |
| `frontend/src/3d/streaming/materials.js` | Independent source-map and rendered-geometry materials |
| `frontend/src/main.js` | Rendering initialization, controls, upload and UI lifecycle |
| `docs/05_TRD_AND_API_SPECS.md`, `docs/07_FRONTEND_IMPLEMENTATION.md` | Current contracts and implementation details |

Historical PRDs and older architecture examples are background, not proof of
implemented behavior. In particular, do not restore an old generic
`relative_depth -> affine SRTM fit -> absolute metres` path without checking
the active checkpoint's actual output product.

## 4. Current state, without inflated claims

| Area | Implemented | Still not established |
|---|---|---|
| Optical inference | Explicit trained checkpoint; native-resolution metric AGL output | Current CHMv2 held-out AGL accuracy in this application |
| Joint semantics | Shared height/land-cover pass; saved hash-bound masks | Universal shadow robustness, India generalization or correct instance inventory |
| Source data | Original numeric arrays retained for inspection, maps and exports | Surveyed truth for arbitrary online images |
| Ground | Aligned surface minus AGL; a labelled local plane for AGL-only inputs | Mountain elevation from an ungeoreferenced photograph alone |
| Buildings | Supported plane/ridge/grid roofs, exact footprints, bounded indexed batches | Perfect outlines, hidden facades, or complete building detection |
| Trees | Source-supported crown envelopes and estimated connected anatomy | Surveyed crown boundaries, species, trunk dimensions or individual-tree counts |
| Unresolved canopy | Retained in original data and diagnostic views | A justified solid tree model for every canopy pixel |
| Viewer | WebGPU-first, WebGL2 compatibility, streamed LOD, bounded allocations | Flawlessness on arbitrary inputs or guaranteed physical-GPU performance |
| Calibration | Explicit product/units and model binding | Independently validated absolute DSM accuracy |

The visible reconstruction is still approximate. The recent work corrected
functional and representation errors; it did not turn a single aerial image
into an authoritative city or forestry survey.

## 5. Model identity: do not confuse the checkpoints

The active development serving profile is CHMv2-in3, not the older ViT-B
baseline and not the upstream GAMUS ViT-S binary.

| Property | Recorded value |
|---|---|
| Runtime architecture name | `chmv2` |
| Run | `chmv2-in3` |
| Parameters | Approximately 337.2 million |
| Trained semantic classes | 7 |
| Checkpoint bytes | 674,481,952 |
| Checkpoint SHA-256 | `24db1faca8c3cecfb9d3eec08226ed81c4f32b9aa5b75d793fd1fc8ae1cfb93d` |
| Local architecture-config SHA-256 | `07d888c4c13d7be3be4ed304aef11807662a7f92ef6fc1f468c1d899563c6bdc` |
| Output | Estimated metric AGL, plus raw GAMUS semantic labels/confidence through the joint path |

The original architecture configuration was not embedded in this checkpoint.
The development runtime used an explicit public `CHMv2Config`-based ViT-L/16
configuration with `key_bias=false` and positional rescale/shift/jitter disabled.
All recorded checkpoint keys/shapes loaded strictly. This establishes runtime
compatibility, not independently established accuracy.

The byte-identical configuration and joint provider metadata are under
`checkpoints/serving/`. The weights themselves are not added by this handoff.
On the original machine, the persistent weight copy was:

```text
reports/transformer-frontend/models/chmv2-in3-best.pt
```

That path is local and ignored. A fresh clone must obtain an authorized copy
and verify its checksum. Do not silently substitute `vits-in2-best.pt`, the
upstream `backend/models/finetuned/pytorch_model.bin`, or base Hugging Face
weights when the requested file is missing.

The verified bundle is now available in the private repository's experimental
[model-chmv2-in3-v1 release](https://github.com/emmanuelmj/depth-wiz/releases/tag/model-chmv2-in3-v1).
Use `gh release download model-chmv2-in3-v1 --repo emmanuelmj/depth-wiz --dir checkpoints/chmv2-in3`,
then verify its SHA256SUMS. `checkpoints/serving/MODEL_CARD.md` contains the
complete bundle setup. The existing paths below remain valid when you supply
the same verified checkpoint there; alternatively use the downloaded bundle
paths from the model card. This resolves weight distribution, not dependency
pinning, demo-data provisioning or the outstanding accuracy evaluation.

### Licensing

CHMv2/DINOv3 terms are not MIT. The joint configuration's licence field is an
identity/provenance record, not a grant of unrestricted redistribution.
Obtain and retain the applicable DINOv3 licence/attribution with delivered
weights. Review upstream binary provenance separately. Public download access
does not establish permission to redistribute arbitrary images or checkpoints.

### Runtime controls

| Variable | Required interpretation |
|---|---|
| `DEPTHWIZARD_CKPT` | Explicit existing checkpoint file; missing means error, not fallback |
| `DEPTHWIZARD_MODEL_CONFIG` | Explicit compatible bounded JSON architecture configuration |
| `DEPTHWIZARD_SEMANTIC_PROVIDER=joint` | Selects the trained shared GAMUS head |
| `DEPTHWIZARD_JOINT_SEMANTIC_CONFIG` | Project-local metadata bound to checkpoint/config hashes |
| `DEPTHWIZARD_SEMANTIC_ENABLE_INFERENCE=1` | Explicit permission to compute new semantic products |
| `DEPTHWIZARD_CPU_THREADS` | Explicit CPU inference budget, integer 1-256 |
| `DEPTH_INFERENCE_MODE` | `auto`, `cpu`, `cuda`, or explicitly configured `remote` |
| `HF_HUB_OFFLINE`, `TRANSFORMERS_OFFLINE` | Avoid accidental remote base/config downloads when a complete local profile is available |

The legacy remote endpoint supplies height only. It cannot satisfy the joint
height/label/confidence contract and must not silently activate in joint mode.

## 6. Reproducible startup

The development environment actually used Python 3.11 with a private virtual
environment, CPU PyTorch 2.14.0, Transformers 5.16.1, Three.js 0.185.1,
Vite 6.4.3 and Playwright 1.62.1. Some older documents name Python 3.13.
Do not assume an old `/tmp/venv` is working; it broke during earlier sessions.

The dependency manifest is still broad. Pinning a supported, reproducible
runtime is a remaining packaging task. Verify CHMv2 classes exist in the
chosen Transformers version; its minimum version cannot be inferred from
the old Depth Anything dependency requirement.

### Linux serving profile

Run from this app's repository root. The startup port selected during upstream
reconciliation is 8010; Vite's normal application port is 5180.

```bash
# Create/use a supported environment; install only if it is not already ready.
python3 -m venv .venv
.venv/bin/python -m pip install -r backend/requirements.txt

# Supply an authorized, verified checkpoint at this persistent path first.
export DEPTHWIZARD_CKPT="$PWD/checkpoints/chmv2-in3-best.pt"
export DEPTHWIZARD_MODEL_CONFIG="$PWD/checkpoints/serving/chmv2-config.json"
export DEPTHWIZARD_JOINT_SEMANTIC_CONFIG="$PWD/checkpoints/serving/joint-semantic-config.json"
export DEPTHWIZARD_SEMANTIC_PROVIDER=joint
export DEPTHWIZARD_SEMANTIC_ENABLE_INFERENCE=1
export DEPTHWIZARD_CPU_THREADS=4
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

# Initialize a NEW catalogue only. Never reinitialize an existing demo DB.
# .venv/bin/python backend/db/init_db.py
.venv/bin/python -m uvicorn backend.main:app --host 127.0.0.1 --port 8010
```

```bash
cd frontend
npm ci
npm run dev -- --host 127.0.0.1
```

### Windows/PowerShell serving profile

```powershell
$env:DEPTHWIZARD_CKPT = (Resolve-Path "checkpoints/chmv2-in3-best.pt").Path
$env:DEPTHWIZARD_MODEL_CONFIG = (Resolve-Path "checkpoints/serving/chmv2-config.json").Path
$env:DEPTHWIZARD_JOINT_SEMANTIC_CONFIG = (Resolve-Path "checkpoints/serving/joint-semantic-config.json").Path
$env:DEPTHWIZARD_SEMANTIC_PROVIDER = "joint"
$env:DEPTHWIZARD_SEMANTIC_ENABLE_INFERENCE = "1"
$env:DEPTHWIZARD_CPU_THREADS = "4"
$env:OMP_NUM_THREADS = "4"
$env:MKL_NUM_THREADS = "4"
$env:OPENBLAS_NUM_THREADS = "1"
$env:HF_HUB_OFFLINE = "1"
$env:TRANSFORMERS_OFFLINE = "1"
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8010
```

Do not copy credentials into either script. A missing model should fail before
the audience supplies an input, not quietly produce a brightness-derived map.

### Original isolated development runner

The development catalogue and saved scenes lived under
`reports/transformer-frontend/`, served on 8001 through its local `server.py`.
An ignored Vite configuration served 5174 and proxied to 8001.

Those local scripts/data are not the normal fresh-clone startup contract.
Do not infer that a successful Codespace session proves a fresh checkout works.
The handoff recipient must either package an explicit demo bundle or provision
the standard catalogue/assets correctly.

## 7. The four products that must remain separate

| Product | Meaning | May visual controls alter it? |
|---|---|---|
| Original AGL prediction | Model estimate of height above local ground in metres | No |
| Terrain/reference surface | Ground inferred from compatible surface/reference information | No source rewriting for presentation |
| Original/fused DSM | A labelled source/reference-fused upper surface | No source rewriting for presentation |
| Display geometry | Fitted building/crown shapes and visual transforms | Yes, but explicitly labelled and excluded from accuracy scoring |

For an aligned surface and AGL:

```text
ground = surface - AGL
```

For an AGL-only image, that expression yields a local zero plane. It does not
recover mountain elevation. Replacing that plane with RGB brightness, a fixed
45 m baseline, or an assumed location is not a terrain-prediction feature.

For the current georeferenced reference-fusion path:

```text
low_AGL = Gaussian low-pass of AGL at approximately the reference scale
fused_DSM = Copernicus_GLO30 + AGL - low_AGL
implied_ground = fused_DSM - AGL
```

GLO-30 is itself a surface model containing vegetation/building mass. The
subtraction avoids simply adding that mass twice, but does not prove that the
implied ground is surveyed bare earth.

### Never apply this calibration blindly

```text
height_metric = a * current_AGL + b, fitted directly to SRTM elevation
```

Current AGL is already an estimated metric product. SRTM elevation is not the
same quantity. A good fit to coarse terrain can destroy building heights and
still look numerically impressive. If a different model emits relative or
inverse depth, first document that model's output convention and select
independent, product-compatible calibration references.

## 8. Active upload/data flow

```text
Optical file
  -> bounded validation and RGB decode
  -> optional genuine georeference/GSD
  -> explicit height checkpoint
  -> one shared height + GAMUS-head inference pass
  -> original AGL + labels + confidence
  -> saved content-bound semantic products
  -> optional coarse-reference fusion for a georeferenced image
  -> catalogue row and persistent original assets
  -> revisioned source/ground/building/canopy stream
```

New joint uploads save `joint_labels.npy`, `joint_confidence.npy` and a
`semantic_prediction` record. The record binds RGB, AGL, mask bytes, checkpoint,
configuration, taxonomy, adapter and TTA. Reconstruction must reuse those
products instead of running a second U-Net or silently selecting another model.

The code intentionally separates fresh optical inference from supplied aligned
height ingestion. A supplied height raster needs declared units/encoding and
alignment checks. It must not be presented as a fresh model result.

### GSD and georeferencing

Optical-only uploads can declare `gsd_m`. It must be finite, positive and
compatible with raster georeferencing when that exists.

GSD alone does not locate an image. A JPEG described on a website as coming
from a 30 cm sensor does not automatically have 0.3 m/pixel after resizing.
Do not insert coordinates or calibration based on its filename or appearance.

Metric inputs with known GSD use metric display aspect. Metric inputs without
GSD use labelled pixel-relative spacing: one native metre and one source pixel
have equal display spacing. This is not an assertion that the real GSD is 1 m.
Do not restore normalization of every metric range to a fixed scene height.

## 9. Rendering/data contracts that must not regress

### Coordinates

```text
u = column / (source.width - 1)
v = row / (source.height - 1)
x = (u - 0.5) * world.width
z = (v - 0.5) * world.depth
y = (nativeHeight - world.height_offset) * world.height_scale * visualRelief
```

Positive Z follows increasing raster rows. Native metres, horizontal pixel
spacing and world units are different quantities.

### Tiles and original prediction maps

Height tiles contain 67x67 little-endian float32 values: 64 intervals,
65 edge-inclusive samples and one-sample gutters. The height sampling UV is:

```text
(1.5 + localUV * 64) / 67
```

Color images have at most 256 interior samples and matching gutters.
They are not an encoding of numeric height.

Every active manifest has an original `prediction` reference and tile
`prediction_url`. Use original AGL whenever available, including when the
visible source surface is an absolute/reference-fused DSM. Only sources
without AGL fall back to their explicitly labelled original surface product.

`agl.bin` and `height.bin` are distinct when the source contains both products.
The 2D source prediction map is a flat, unlit data display. Fitted roofs,
ground filtering, object visibility, lighting and visual exaggeration must
not change its values.

The separate 3D display-height and slope diagnostics follow rendered geometry.
Do not use their `nativeHeight` attributes as evaluation predictions.

### Terrain LOD

Keep the complete-parent fallback and non-overlapping cover. Fine boundary
vertices stitch to the already stitched coarse neighbour. There are no
artificial vertical terrain skirts.

Downloaded heights and rendered seam-adjusted heights remain separate.
Picking uses the actual rendered triangle diagonal. Original inspection and
exports use the unchanged full-resolution source.

### Buildings

Accepted buildings use source-bound footprints and fitted plane/ridge/grid
roofs. A true semantic interior is required; boundary-only fragments are not
promoted to solid buildings.

Complex parents can use:

```text
footprint_parts: [{polygon, holes}, ...]
boundary_edges: [[start, end], ...]
```

Such records omit top-level polygon/holes. Cutout coverage is the union of
parts minus every hole. `boundary_edges` contains real exterior/courtyard
walls, never partition seams. One parent ID remains across parts and tiles.

`interior-supported-grid` roofs use row-major `grid.{x,y,heights,support}` with
TL-to-BR diagonals, not plane coefficients. `height_range` bounds fitted
controls; `observed_height_range` can separately describe the original source.

Indexed geometry is mandatory. Bounds, face IDs, picking, batching and disposal
must respect the index buffer. Each material batch is bounded; combined
allocations must still fit the selected tile budget.

The default building-only display factor is 2x above each fitted foundation.
It does not multiply absolute terrain elevation around world zero. The
architectural-roof option replaces soft grid-roof undulations with a bounded
display plane where safe, retaining existing plane/ridge shapes. Both are
reversible visual approximations, not calibration or new source predictions.

### Canopy

Only confident explicit tree evidence can form supported crown/anatomy
geometry. Never scatter random trees or turn every component into one tree.
Candidate peaks use aligned metric AGL where available, not hillside elevation.

Version-2 canopy packets carry source observations, indexed crown triangles,
estimated trunks/branches, unresolved cluster triangles and explicit bounds.
Crowns have one centre-owned tile at every LOD, including their complete
cross-border geometry. Use `canopy_bounds_px` or the published conservative
radius, not the old half-pixel terrain margin.

Current crown construction uses up to 24 source-sampled directions, falling
back to valid lower-detail sampling for tiny footprints. Connected AGL bands
prevent a crown from reaching through a low valley into a taller neighbour.
These are display assumptions, not supervised instance segmentation.

Unresolved canopy volumes are not drawn as optical sheets. They remain in
the original prediction data and height/slope/wireframe diagnostics. Top-down
imagery must not be stretched down vertical canopy sides. Source-projected
canopy textures cover the full crown bounds, not just the owning tile.

### Resource limits

| Budget | Current intent |
|---|---|
| Quality presets | 16/32/64 visible tiles |
| Tile allocations | 32/64/128 MiB, estimated retained CPU/GPU assets, not total VRAM |
| Building batches | Bounded vertex/triangle counts and total selected tile allocation |
| Canopy backend cache | At most two scenes and 96 MiB |
| Canopy observations | At most 27,392 per tile, including bounded unresolved samples |
| Geometry transport | Bounded JSON; native arrays and image dimensions checked |

The four-megapixel scene exceeded the old 64 MiB canopy-cache admission
threshold. That caused full canopy recomputation on every tile request.
Do not lower the bound blindly without checking maximum supported input size.

## 10. Known visual limitations and required restraint

Ragged source masks, coarse roofs, approximate crowns and absent hidden
facades remain possible. A smooth image-draped surface is not a complete
object reconstruction. A large object count is not evidence of quality.

Do not fix visual complaints by:

| Temptation | Why it is wrong |
|---|---|
| Flattening all original heights | Deletes visible predictions where replacement geometry is missing |
| Restoring the entire canopy heightfield as ground | Makes trees into hills |
| Duplicating aerial imagery on translucent canopy walls | Creates ghosted brown sheets at low angles |
| Increasing height normalization until it looks impressive | Changes apparent proportions without physical evidence |
| Filling uncertain roof holes or courtyards | Invents geometry and breaks source registration |
| Making every canopy patch a tree instance | Invents inventory/anatomy from class coverage |
| Reporting only successful meshes in accuracy metrics | Selects easy pixels and hides failures |

Use one known failing scene and fixed camera/quality settings for an iteration.
Inspect overhead, oblique and low-angle views, not only screenshots where
the optical image conceals missing geometry. Preserve before/after evidence.
Do not repeat an entire multi-city sweep after every material edit.

## 11. Actual evaluation data available

There were 30 prepared official GAMUS test tiles on the original disk:

```text
reports/model-comparison/data/*.npz
reports/model-comparison/data/manifest.json
```

Each archive contains `rgb`, `height`, `valid`, `classes`.

| Array | Contract |
|---|---|
| `rgb` | uint8, 1024x1024x3, original RGB without JPEG recompression/resampling |
| `height` | float32, 1024x1024, AGL metres |
| `valid` | Boolean finite-reference mask |
| `classes` | uint8 GOLD GAMUS labels |

Prepared negative heights were clamped to zero, matching the recorded baseline
policy. Do not silently change that preprocessing while comparing scores.
Record a separate protocol if an alternate validity/negative-height policy
is scientifically justified.

Dataset: `earthflow/GAMUS`.

Pinned revision:
`a3c0e2511f06d909612406f436cf8abb4da805f5`.

Prepared dataset fingerprint:
`2c43a756e67b2d89475d21c7273fb27f6a7db1dd9d03f55aba370ac68a97f269`.

Selection used seed 26175, ten tiles per city, excluding previously examined
demo/diagnostic IDs. This is an official-test subset, not an unseen-city claim.
The complete foundation-model pretraining overlap is not independently audited.

The NPZ files, predictions and large reports are ignored local artifacts.
Do not assume they exist after cloning this PR. Copy them through an approved
data-transfer process or reproduce preparation from the pinned dataset.
Validate hashes before scoring. If files are absent, say so; do not treat
the application's predicted rasters as substitute ground truth.

### Frozen tile identifiers and prepared archive hashes

| Tile | City | NPZ SHA-256 |
|---|---|---|
| DC_35_56 | DC | ff5cd441197e6e0e66d22bd42dd94f99bc6de0110a4d0d0ba40d195a8e27fe92 |
| DC_20_08 | DC | 77daf6bee6fd1fb69ba245030a3e7ee8b071118fd5533662c0ef9c97feb8f67d |
| DC_11_19 | DC | d6773db66b0eb9300757f8099df5400af42cb5c18401ecea4a028b1f967a7e79 |
| DC_39_17 | DC | 175d0081bf0054a69760824d093826a95075bda82da5ea6e0bec3fe73492b697 |
| DC_52_41 | DC | 698bb2780b0bfad129451606e6caac19b85fe6dfbeb7fbeee149d7ae3e7f4ddc |
| DC_40_61 | DC | d0853ab69cc2a7e91569c772376c65d11fe1cc5152cd4acc810dfa6469e0f6d8 |
| DC_52_53 | DC | a78905ad6715bf59f839d997660df092c86cec832dea395ea30beba28d6d5a76 |
| DC_16_18 | DC | ce86605437719cd8438901d50cdfefbb40913e60331e6ce585aa4c148fb5f057 |
| DC_51_48 | DC | 2229a1cca8fe51d045d310eb2326b74042325593da4e16a84a10a6254fcb1e02 |
| DC_31_10 | DC | b05a8885b17815dd2b733dfc905b4c7b213b7d95a1646a0f0ffb8a70c9fd261b |
| NYC_22207 | NYC | e517d0188af69051abd709cbf5f0cede3b0bb970602c351161a1cd0a6ff95cec |
| NYC_06805 | NYC | f8bc31d95a7b706227291745fea7a77ab566d8bb6ac474bbf4be4d6962503e01 |
| NYC_03487 | NYC | 9ba6b926745693f8ad11a471a5ff0f2098a49abed7d34258219c8fcdb67ebdc8 |
| NYC_01833 | NYC | 8df0d822f6a168b3ae3bc456bc9e3fdaf5d4f0698e2068c4d8205cb846a7ea72 |
| NYC_03484 | NYC | 5ab76371865243b52e093c3e5fcf0e627982cca265fec6cd5535b6c602f87c86 |
| NYC_05143 | NYC | ca89a7fdee0345bd9691e41ba8b8ee07edf3d3b9debd60873cbf4e137d50a4c3 |
| NYC_16580 | NYC | de9e7409a311fcc89e6ed31673b2a62e35bd4b11fe36b13f5247e337c48653fb |
| NYC_04570 | NYC | 0be16542e968cd7ae8858cd323ddb81b2aa16403c26846a68c6dae0e21463855 |
| NYC_22340 | NYC | ff7f49ec4d8c23ba417eb389254725744bdfcfaed6c1d30d59bc64ab7dbf9673 |
| NYC_22020 | NYC | cc77bead3903b1f081663fd7a374618a9c680e20824d58be2a7c9607a12652f1 |
| PHL_3675 | PHL | f37db52544121adbff42a7dc7467e4828b7c32967839d0d0b951c266457fea08 |
| PHL_5216 | PHL | 7f5f2f948edcec5afe0652b502c18c02a951030f7812ad047ee3f05ca693d34b |
| PHL_4032 | PHL | 0c3efb8832cd5dcf86ee852a2aa3446e0e9abcb354f68031c9f7492c6903a764 |
| PHL_3996 | PHL | de8cf7a98a8d209634a161a66866b74384b610e377ec98df6394f367547da6cf |
| PHL_5224 | PHL | f94dceaa66b4ea8bb40bda229b39d5dc93f42acf7826c99cd70aabc0e7f367ae |
| PHL_4713 | PHL | 7f59af63b7c651f219207089bf706e345f059ade1a93de9c61cef0bd5d2a551e |
| PHL_5201 | PHL | 5ec09eae6574c25de357bddd3d89e32c994feed5f09ecb6ba52ce72290c3d295 |
| PHL_3506 | PHL | db0581cd0eaaa290110e2316f3007ad805927cc75a9aa9e5b8daa6bf62c55383 |
| PHL_4437 | PHL | 3d608c59f918c71db89dc024077e909e0939d8bb7bde182a598bad4da771f7bf |
| PHL_3696 | PHL | f82fcdbbe52456c5cb95fe66bb782aa7a6c9b22456f2d1bdf6642b86cbcecb1b |

## 12. Which numbers are actually measured

The existing height evaluation belongs to the earlier **ViT-B / vitb-v1**
checkpoint, SHA
`72ee34f129b6ebb73ae539dd296173d13380bc05eb8b3930bd09551f9173d161`.
It is not the current CHMv2-in3 result.

These values were recomputed from the saved predictions and the 30 verified
prepared reference archives:

| Reference-pixel set | Pixels | MAE, m | RMSE, m |
|---|---:|---:|---:|
| All valid pixels | 31,457,280 | 2.1123806812 | 4.5315756106 |
| GOLD building class | 5,115,842 | 3.5636161165 | 6.3668971766 |
| GOLD tree class | 7,814,166 | 4.2377977149 | 5.9705350735 |

Recorded source:
`reports/model-comparison/comparison.json`.

The comparison's published donor calibration was not fitted on these test
labels. The baseline uses its own trained output scale. There was no
per-test-tile reference fit. Do not transfer a donor's calibration coefficients
to CHMv2 or relabel baseline results as current-model results.

### Current CHMv2 semantic diagnostic, not height validation

An existing six-clean-tile / three-controlled-shadow diagnostic is under
`reports/joint-head-evaluation/`. It used the current checkpoint/config hashes
and fixed 0.65 semantic threshold. Its joint inference returned height,
checked it for finiteness, and then discarded it. No AGL MAE/RMSE was scored.

Pooled joint clean IoU was approximately 47.57% for road, 81.99% for tree and
77.71% for building on that small subset. Water IoU was only 7.28%, and
class/city, coverage and low-vegetation regressions remained. The report is
marked `promotable=false`. Do not call these values height accuracy, universal
shadow robustness, or independent deployment approval.

### Honest slide text available before current-model evaluation

> Our earlier GAMUS-trained ViT-B baseline achieved 2.11 m MAE and 4.53 m RMSE
> on 30 official GAMUS test tiles, without fitting calibration to those test references.

Limitation: this is not a CHMv2-in3 result, an unseen-city result, or an
absolute DSM accuracy claim.

Once a real current-model report exists, replace the sentence with its actual
model, product, dataset, sample count and measured errors. Never insert a
plausible 4.2 m or any other placeholder number.

## 13. P0: implement the missing frozen CHMv2 height evaluation

This is the highest-priority new implementation. Existing semantic evaluation
must not be mistaken for an implementation of this task.

### Inputs and model loading

Create a checked-in entry point, for example `training/height_evaluate.py`.
That filename is a proposed deliverable, not a command already guaranteed
to exist. Reuse `backend/ml/infer.py` instead of writing a different inference
path for the evaluation.

The entry point should accept checkpoint, local architecture configuration,
dataset manifest/root, fixed split/selection, device, thread budget, TTA and
output-directory arguments. Validate all requested identities before inference.
Do not accept missing files by substituting another checkpoint.

Only RGB is a predictor input. Reference AGL, GOLD labels, validity, GCPs and
test statistics are for scoring only. Do not feed reference class masks into
prediction, calibration, postprocessing or crop selection.

### Scoring masks

Raw GAMUS labels:

| GOLD ID | Meaning |
|---:|---|
| 0 | Others, valid |
| 1 | Ground |
| 2 | Low vegetation |
| 3 | Building |
| 4 | Water |
| 5 | Road |
| 6 | Tree |
| 255 | Ignore, when present |

Runtime canonical IDs differ: building=1, road=2, vegetation=3, ground=4,
water=5, tree=6, unknown=0. Do not use the runtime building ID on GOLD masks.

For height errors:

```text
valid = reference_valid AND finite_reference AND valid_reference_label
all_pixels = valid
building_pixels = valid AND GOLD_CLS == 3
tree_pixels = valid AND GOLD_CLS == 6
```

Do not restrict errors to predicted building/tree pixels, confidence >=0.65,
accepted meshes, positive-height predictions, or aesthetically good regions.
Those selections hide exactly the errors the evaluation is intended to measure.

### Accumulation

Accumulate float64 sums of absolute and squared error plus pixel count.

```text
MAE = sum(abs(prediction - reference)) / count
RMSE = sqrt(sum((prediction - reference)^2) / count)
```

Pooled RMSE is not the mean of tile RMSEs. Record both pooled metrics and
per-tile metrics, and label a macro average separately if provided.
Also report signed bias, per-city strata and useful reference-height bands.
Empty strata must be null/unavailable, not zero error.

A nonfinite prediction on a valid reference pixel must fail or be explicitly
counted as an invalid-output failure. Do not silently remove it from the mask.

### Artifacts

Write a machine-readable report with:

| Field | Requirement |
|---|---|
| Model/config hashes | Actual loaded bytes |
| Dataset fingerprint/revision | Actual evaluated data |
| Tile IDs and split | Fixed before inference |
| Output product and units | Metric AGL |
| Predictor settings | Windowing, stride, precision, device, TTA, threads |
| Calibration | Explicitly none, or exact frozen calibration provenance |
| Preprocessing/validity | Including negative-height policy |
| Overall/per-class/per-city errors | Counts, MAE, RMSE, bias |
| Per-tile results | Errors, output hash, inference duration and failures |
| Source/code identity | Commit or reproducible code fingerprint |
| Approval status | Not automatically approved |

Save original predictions separately from renderer data. An image of a heatmap
is not sufficient to reproduce a metric.

### Acceptance criteria

1. A perfect synthetic prediction scores zero; known offsets/slopes give
   analytically expected MAE/RMSE/bias.
2. GOLD building/tree masks are used only for scoring.
3. Invalid/ignored pixels and empty strata behave explicitly.
4. Pooled accumulation reproduces a direct whole-array calculation.
5. Re-running from saved predictions reproduces the report.
6. Model/data/configuration changes invalidate report identity.
7. No inference or evaluation writes to the live scene catalogue.
8. The report names CHMv2-in3 only if that exact checkpoint was loaded.

Start with a small fixed smoke subset to expose contract errors, then execute
one frozen full evaluation. Do not repeatedly tune on the final test subset.
If time allows, bootstrap whole tiles, not correlated individual pixels, for
uncertainty intervals. Do not invent confidence intervals from pixel count.

## 14. P1: calibration and leakage controls

Calibration is conditional, not automatically required for a metric model.
First measure raw model bias/error. If a correction is justified, define its
product and reference source before fitting it.

A calibration implementation must retain:

| Item | Required record |
|---|---|
| Input model | Checkpoint/config hashes and output semantics |
| Fit references | Source, units, vertical datum, pixel/coordinate locations |
| Calibration partition | Tile IDs, file hashes and geographic footprints |
| Evaluation partition | Separate fixed IDs/hashes/footprints |
| Fit settings | Model family, robust-fitting settings and rejected points |
| Coefficients | Full precision plus fitted reference count |
| Scope | Global/domain/scene-specific, explicitly named |
| Validation | Independent evaluation, never the fit residual |

Assert zero calibration/evaluation ID overlap and check geography, not just
filenames. Crops of the same parent tile or adjacent overlapping image areas
must not leak between partitions.

Never fit `a,b` on a test tile's reference raster and report the residual on
those same pixels as held-out accuracy. Never calibrate per GOLD class using
labels unavailable to the predictor at inference time.

For GCPs, distinguish ground elevation, rooftop elevation and AGL. They are
not interchangeable. Validate coordinate reference systems, units, vertical
datum, finite values, spatial distribution and rank of the fit.

A one-point offset correction is not two-parameter scale recovery. Identical
sample depths cannot determine a slope. A tiny least-squares residual from two
GCPs is not an independently measured improvement in generalization.

## 15. P1: safe scene-bound GCP integration

Upstream added a live GCP concept using process-global `LATEST_RUN_STATE`.
Do not activate that design in the current multi-scene application.

Implement the replacement as a new, immutable derived scene or revision:

1. Require an explicit scene ID and expected original revision.
2. Load the source associated with that scene, never the last request globally.
3. Validate GCP product, datum, coordinates and image bounds.
4. Fit only to an explicitly designated calibration set.
5. Save coefficients, references, masks and provenance without overwriting
   original AGL, source imagery, original masks or old exports.
6. Publish new derived assets atomically and return a new scene/revision.
7. Recompute compatible derived semantics only when actually required; never
   claim stale products match changed height bytes.
8. Report calibration residuals as residuals. Independent evaluation errors
   must come from separate data.

Concurrent requests for two scenes must not cross-contaminate calibration.
Add a regression that deliberately interleaves uploads and GCP requests.
Stale revisions should fail explicitly rather than modifying a new scene.

The frontend should expose this only after the contract and tests exist.
Until then, document GCP as deferred, not as a working hidden feature.

## 16. P1: absolute DSM and terrain reference

The current development demonstration used Copernicus GLO-30, approximately
30 m, with an EGM2008 vertical reference. Optical NAIP inputs were 0.3-0.6 m.
Reprojection aligned the grid; it did not create matching native resolution,
remove all canopy bias, or establish independent vertical accuracy.

One controlled development case reused identical Boulder RGB pixels with the
recorded NAIP georeference. The AGL arrays were bit-identical before/after;
the implied reference-backed ground had a 223.561279 m range.
That demonstrates product separation, not absolute-height RMSE.

To claim absolute DSM accuracy:

1. Obtain independent absolute elevation/DSM truth with documented datum.
2. Match horizontal CRS, acquisition footprint, epoch and validity.
3. Resolve orthometric versus ellipsoidal heights and geoid conversions.
4. Compare at an appropriate common resolution or aggregate measurements with
   a specified support area.
5. Keep calibration references separate from evaluation references.
6. Quantify ground/reference error separately from local AGL error.

If those conditions are not met for the presentation, omit the absolute DSM
accuracy claim. A labelled reference-fused terrain visualization can remain.
Never fabricate an absolute elevation by adding a constant 45 m.

## 17. P2: semantic quality and geographic generalization

The joint head improves several class metrics on the small diagnostic, but
coverage, water, low vegetation, leaf-off canopy and shadows remain concerns.

Use the existing supervised semantic evaluator/promotion machinery. Preserve
GAMUS CLS masks, including valid class zero. Maintain explicit mappings for
OpenEarthMap's different output taxonomy.

Do not treat high confidence as calibrated correctness. Do not relabel
high-AGL low vegetation as tree when the joint head explicitly predicts
low vegetation. Count disagreements and inspect them against GOLD labels.

Controlled shadow augmentation changes RGB only. Geometry/AGL/CLS transforms
must remain aligned. A synthetic shadow experiment is not a proof of real
shadow invariance or unseen-city performance.

Any India/generalization claim needs a labelled, disjoint evaluation with
appropriate imagery scale. Fine-tune status files or a completed training job
are not substitutes for that evaluation.

## 18. Upstream integration decisions

The inspected upstream commits added SRTM/GCP/model integration and moved the
frontend's normal ports to 5180/8010. They also contained behaviors incompatible
with this application's evidence requirements.

| Upstream behavior | Resolution requirement |
|---|---|
| Ports 5180/8010 | Preserve in the normal startup contract; keep isolated 5174/8001 separate |
| Windows event-loop compatibility | Retain deliberately, without a broad silent catch |
| SRTM/calibration helper code | Keep as reference/legacy utilities, not automatically the active height path |
| Process-global latest image for GCP | Defer activation until scene-bound immutable calibration exists |
| Fine-tuned ViT-S binary | Preserve upstream history/provenance; do not silently serve it instead of CHMv2 |
| Default Washington DC / India coordinates | Do not restore as inference georeferencing |
| Brightness-based feature fallback | Do not activate as a successful model prediction |
| Hard-coded 94.8%, 4.37 m, 3.17 m or GCP 1.86 m values | Do not expose as measured runtime accuracy |
| Permissive checkpoint loading | Do not replace strict state/config/hash binding |

The PR must explain these decisions. A merge that silently takes an entire
upstream file can reintroduce fake coordinates/metrics or break the joint-head
contract. A merge that blindly discards upstream work is also unacceptable.
Retain compatible utility additions and identify deferred features explicitly.

The legacy `srtm.py` is not wired into the active `dem.py` fusion path. Before
using it, repair and cover its southern-hemisphere origin handling, retain
nodata rather than filling unsupported terrain with an arbitrary median/50 m,
and replace broad failure/default behavior with explicit source availability.
Likewise, `load_global_calibration()` defaults are not approval to calibrate
the current model. Its coefficients need model/product/partition binding.

GeoTIFF export now requires explicit bounds instead of silently assuming a
location. The old integration script's missing GCP import and real network/model
side effects were replaced by isolated upload/export regressions.

## 19. P2: deployment packaging

A fresh checkout still needs a real data/model provisioning story.
Do not commit virtual environments, caches, token files, model downloads,
large test rasters, local telemetry, or private Codespace paths as application
dependencies.

Implement a checked-in configuration/runbook for:

| Concern | Required behavior |
|---|---|
| Model provisioning | Explicit source, licence, checksum and destination |
| Demo scene bundle | Registered IDs, original files, metadata and compatible cached labels |
| Catalogue | Separate new initialization from migrations/backups |
| Environment | Supported pinned Python/model/runtime dependency set |
| Ports | One documented standard pair plus explicit overrides |
| Readiness | Distinguish HTTP health, model readiness and demo-scene readiness |
| Offline operation | No hidden Hugging Face/terrain fetch when claiming offline readiness |
| Recovery | Explicit failed upload plus a labelled cached-scene option, not fabricated output |

The demonstration risk is a failed/stalled live inference or unavailable
backend, not an absent rendering effect. The prior missing `/tmp` weight path
caused 503 responses and wrong-model fallback before that fallback was removed.

Measured CPU inference in the five online-image exercise ranged approximately
78-268 seconds for 1280x1280 through 2560x1600 inputs. Those are environment-
specific observations, not a latency SLA.

Pre-open the cached scene, warm the selected model, verify both endpoints,
and keep a prepared recording. A process started in an interactive development
session is not proof it will survive a host/terminal restart.

## 20. Existing validation commands

Use the supported Python executable for the current machine. In the original
Codespace it was:

```text
reports/transformer-frontend/venv/bin/python
```

That is a local convenience, not a dependency path for a fresh clone.

### Backend targeted cases

```bash
PYTHONPATH=tests python -m unittest \
  test_height_model_runtime test_joint_semantics test_scene_streaming \
  test_ground_view test_canopy_view test_tree_detection -q

PYTHONPATH=tests python -m unittest \
  test_reconstruction test_architectural_assets -q

python -m unittest backend.test_integration -q
```

These fixtures are intended to avoid live catalogue writes and real model
execution. `backend.test_integration` now covers original AGL export, absent
georeference, explicit model failure and caller-supplied GeoTIFF bounds.
Do not restore the old global-GCP/network-download integration script.

### Frontend targeted cases

```bash
cd frontend
node --test tests/building-display.test.js tests/building-geometry.test.js \
  tests/building-batches.test.js tests/building-coverage.test.js \
  tests/canopy-meshes.test.js tests/prediction-map.test.js \
  tests/data-materials.test.js tests/picking.test.js
npm run build
```

### Browser cases

```bash
cd frontend
ENGINE_URL=http://127.0.0.1:5180 npm run test:browser
```

The browser harness uses Playwright and generated local fixtures. Some
development-only helpers freeze Vite module updates so a capture does not
switch code midway. They are not production WebSocket behavior.

Existing actual-app scripts include `tests/live.js`, `ground-live.js`,
`canopy-live.js`, `prediction-render-live.js`, `terrain-reference-live.js`,
`building-display-live.js`, and `visual-quality-live.js`.

Some depend on local reports, scene IDs, prepared inputs or earlier artifacts.
Read their required environment variables and file inputs before running them.
Do not pretend every script is fresh-clone self-contained.

Use the smallest matching test. Run one targeted real-scene case after a fix;
reserve the full image sweep for an integration milestone.

## 21. Acceptance matrix for the remaining implementation

| Requirement | Required evidence |
|---|---|
| Correct active model | Loaded checkpoint/config hashes match requested profile |
| No silent inference fallback | Missing/corrupt/mismatched model produces explicit error |
| Original prediction preservation | Source file/array hashes unchanged by display operations |
| AGL/DSM separation | AGL map remains AGL on a georeferenced reference-fused scene |
| Valid ground | Real source-minus-AGL slopes remain; AGL-only plane is labelled |
| Metric display aspect | Genuine GSD honored; unknown GSD never guessed |
| Building height control | Scaling occurs above foundation, not world zero |
| Building partitions | Union coverage, all holes retained, no internal partition walls |
| Mesh resources | Indexed bounds/IDs/picking/disposal and combined tile budget agree |
| Canopy support | No geometry from mask2/low vegetation; no random centres |
| Canopy ownership | Complete centre-owned envelopes and bounds across LOD |
| Canopy uncertainty | Unknown canopy not presented as optical solid/translucent curtains |
| Data materials | Numeric colors unlit and unaffected by exposure |
| Metric evaluation | Frozen raw predictions scored against GOLD references |
| Calibration separation | No shared calibration/evaluation samples or geographic overlaps |
| Absolute DSM claim | Independent datum/resolution-compatible evaluation, otherwise omitted |
| Demo reliability | Fresh startup, warm model, cached scene and failure recovery rehearsed |

## 22. Local evidence inventory

These were local artifacts during development. They are not promises that a
new clone contains them:

| Location | Contents / caution |
|---|---|
| `reports/model-comparison/` | Older ViT-B versus licensed donor comparison; 30 metric reference tiles |
| `reports/joint-head-evaluation/` | Current joint semantic diagnostic; no scored height outputs |
| `reports/transformer-frontend/` | Isolated model, configuration, catalogue and uploaded source assets |
| `reports/render-quality-sweep-20260909/` | Online optical input sources and preparation metadata |
| `frontend/reports/render-quality-sweep-20260909/` | Broad visual baseline and failure inventory |
| `frontend/reports/height-cutting-comparison/` | Counterfactual evidence that global flattening removed predicted building relief |
| `reports/building-support-20260909/final/` | Source-fit/coverage geometry diagnostics, not ground-truth accuracy |
| `frontend/reports/prediction-render-separation/` | Data/geometry separation and terrain-reference demonstrations |
| `frontend/reports/mesh-polish/` | Targeted wall/canopy comparisons |
| `frontend/reports/building-height/` | Reversible 1x/2x display comparisons |

The online scenes were Changchun, Chicago, Portland, Boulder and San Francisco.
They are visual/integration cases without independent reference heights.
Do not report their reconstruction coverage or screenshot quality as RMSE.

Original isolated scene IDs useful only when that catalogue is restored:

| Case | Scene ID |
|---|---|
| Joint GAMUS upload | `upload-7e78a27248db435c81fb3733273705cf` |
| Changchun high resolution | `upload-dc87f6aee90d47b1aaaba5793a7aaf2d` |
| Chicago | `upload-20b332204b4047798f582781d5b62e17` |
| Portland | `upload-31c1a5fa51394758b32e3908ab862ac6` |
| Boulder PNG | `upload-bc95d32af02f4fe29aecab110402d666` |
| San Francisco | `upload-80d3bef17b184c36a8613442593369b2` |
| Georeferenced Boulder | `upload-5aada7fde26546efae5e0804e81db15a` |

## 23. Final instructions to the implementing agent

Start by reporting the actual checkout/model/data readiness and the next
concrete deliverable. Then implement it. Do not answer an implementation
request with another speculative architecture essay.

Keep commits scoped and reviewable. Preserve source/model/evaluation identity.
Never put access tokens in documents, remote URLs, scripts, reports or commits.
Use the operator's configured GitHub authentication, and rotate any exposed
credential rather than copying it from a conversation.

When a task is blocked, identify the precise missing input or failing contract.
Do not claim complete accuracy or flawless rendering. Do not conceal errors
with success-shaped defaults. A working, honest, reproducible metric result
and a reliable demonstration are more valuable than another misleadingly
polished scene.
