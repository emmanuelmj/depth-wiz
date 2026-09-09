# Agent Context: DepthWizard

Read [ANTIGRAVITY_HANDOFF.md](ANTIGRAVITY_HANDOFF.md) first. It is the current
implementation handoff, ordered backlog, evidence inventory and acceptance
contract. Older PRD/pipeline examples are historical where they disagree with it.

## Mission

Build a defensible single-view metric-height application for SIH26175, with
source-aligned 3D viewing, honest uncertainty and reproducible evaluation.
Do not confuse plausible geometry with surveyed accuracy.

## Repository and stack

The active application is this `depth-wiz` repository, not the separate
`depthwizard/engine` prototype or another sibling checkout.

FastAPI, Uvicorn, Pydantic, Rasterio, NumPy, SciPy, h5py, Pillow and SQLite serve
a Vite 6 / vanilla JavaScript / Three.js r185 / Chart.js frontend.
WebGPU is primary with explicitly labelled WebGL2 compatibility.
Do not add a frontend framework merely to replace the existing app.

The development CHMv2 runtime used Python 3.11. Python 3.13 appeared in an older
target plan but is not evidence of a fully reproduced deployment. Verify model
library compatibility before changing the environment.

The presentation target is constrained Windows integrated graphics. Do not
promise 60 FPS, reinterpret software-rendered measurements as GPU performance,
or start training without authorization. Package cached scenes and measure the
actual hardware.

## Data and model invariants

The current CHMv2-in3 profile predicts estimated metric AGL and seven-class
GAMUS semantics in a shared pass. It is not arbitrary normalized relative depth.
Use explicit checkpoint and architecture configuration paths. A missing or
mismatched model must fail, never activate a brightness-based fallback.

```text
ground = aligned_surface - AGL
reference_fused_DSM = GLO30 + AGL - lowpass(AGL)
```

AGL-only inputs have a labelled local ground plane, not recovered mountain
elevation. Do not assign assumed coordinates, a constant absolute datum, or GSD
inferred from a web image's appearance.

Original AGL, source surfaces, display geometry and measured reference truth
remain distinct. Preserve native pixels, units, georeference and provenance in
inspection, maps, transects and exports. The independent source map must still
show original AGL when the 3D scene uses a reference-fused DSM.

Default 2x building height and architectural roof planes are reversible display
choices above fitted foundations. They are not corrected predictions.
Canopy anatomy is estimated; uncertain pixels do not justify random trees.
Do not restore terrain skirts, coarse-only building cutouts, missing replacement
meshes, fabricated facades or translucent unresolved-canopy sheets.

## Immediate remaining work

1. Make checkpoint/data provisioning and the cached demo reproducible.
2. Score the frozen current CHMv2 model on real held-out GAMUS AGL references.
3. Use GOLD building/tree classes for stratification, not predicted classes or
   successfully reconstructed objects.
4. Keep any calibration partition geographically separate from evaluation.
5. Implement scene-bound immutable GCP derivation before exposing live GCP UI.
6. Omit absolute DSM accuracy claims until datum-compatible independent
   reference evaluation exists.
7. Rehearse startup, readiness, offline limits and failure recovery.

The measured 2.11 m MAE / 4.53 m RMSE result belongs to an older ViT-B model on
30 GAMUS test tiles. Current CHMv2 segmentation diagnostics are not height
evaluation and are not a deployment approval. Never relabel these results.

## Implementation rules

Reuse existing modules and helpers. Refresh vendored `backend/ml` through
`scripts/sync_ml.sh` from the canonical training source, not manual edits.
Do not silently alter training jobs, model weights or evaluation data.

Use focused existing tests and one demonstrated failing scene per iteration.
A large screenshot sweep after every small edit wastes preparation time.
Keep large reports, datasets and binaries out of new commits unless their
distribution and storage are explicitly approved.

Preserve upstream history and document deferred legacy features. Push the
requested feature branch through a PR; do not merge protected `main` or touch
the outer workspace repository without authorization.

## Reference documents

| Document | Purpose |
|---|---|
| `ANTIGRAVITY_HANDOFF.md` | Current authoritative implementation assignment |
| `checkpoints/README.md` | Checkpoint identity and provider setup |
| `training/README.md` | Supervised semantic evaluation and promotion |
| `docs/02_ARCHITECTURE.md` | Application module ownership |
| `docs/04_DATABASE_AND_STORAGE.md` | Catalogue and storage |
| `docs/05_TRD_AND_API_SPECS.md` | Source, stream, geometry and API contracts |
| `docs/07_FRONTEND_IMPLEMENTATION.md` | Renderer lifecycle, coordinates and resources |
