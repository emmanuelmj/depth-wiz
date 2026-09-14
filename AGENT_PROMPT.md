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

Native 1x building height and shape-preserving roof cleanup are the defaults; exaggeration is a reversible display
choices above fitted foundations. They are not corrected predictions.
Canopy anatomy is estimated; uncertain pixels do not justify random trees.
Do not restore terrain skirts, coarse-only building cutouts, missing replacement
meshes, fabricated facades or translucent unresolved-canopy sheets.

## Immediate remaining work

1. Make checkpoint/data provisioning and the cached demo reproducible.
2. Address measured current-model errors without tuning against the frozen test set.
3. Preserve the completed GOLD-class AGL evaluation and its original predictions.
4. Keep any calibration partition geographically separate from evaluation.
5. Implement scene-bound immutable GCP derivation before exposing live GCP UI.
6. Omit absolute DSM accuracy claims until datum-compatible independent
   reference evaluation exists.
7. Rehearse startup, readiness, offline limits and failure recovery.

The current CHMv2-in3 model measured 2.308 m MAE / 5.190 m RMSE on 30 frozen
GAMUS test tiles, with 9.114 m building RMSE and 6.035 m tree RMSE. The
content-bound report is `training/evaluation/chmv2-in3-gamus30.json`.
The earlier 2.11 m MAE / 4.53 m RMSE result belongs to ViT-B; different
model-specific inference protocols preclude a controlled architecture ranking.
Neither result establishes absolute DSM accuracy or deployment approval.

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
| `COMPLETION_STATUS.md` | Current measured results, implemented repairs and unmet acceptance gates |
| `checkpoints/README.md` | Checkpoint identity and provider setup |
| `training/README.md` | Supervised semantic evaluation and promotion |
| `ARCHITECTURE.md` | Current diagrams and application module ownership |
| `docs/04_DATABASE_AND_STORAGE.md` | Catalogue and storage |
| `docs/05_TRD_AND_API_SPECS.md` | Source, stream, geometry and API contracts |
| `docs/07_FRONTEND_IMPLEMENTATION.md` | Renderer lifecycle, coordinates and resources |
