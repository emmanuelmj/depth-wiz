# DepthWizard: completion and measured limitations

Updated 12 September 2026, after restoring the Codespace runtime.

**Local engineering acceptance coverage: 74%**, rounded from 12.5 / 17
equally weighted criteria. A pass earns 1 point, partial earns 0.5, and unmet
earns 0. This is a transparent project checklist, **not an official SIH score,
model accuracy percentage, estimate of remaining effort, or probability of
winning**. Predictive quality and target-domain evidence are still blocking
competition-readiness gates regardless of the aggregate.

The frontend and source pipeline received substantive repairs. It would still
be incorrect to call the reconstruction flawless or the project finished.

The subsequent geometry rebuild adds bounded vector building footprints,
source-supported architectural plane/ridge fits and single, closed canopy
shells with tapered estimated undersides. Native 1x building height is now the
default; exaggeration remains optional. These changes improve representation,
not the recorded model accuracy. The earlier 74% figure is not a visual-quality
score or a claim that the remaining work is easy.

The rebuild was inspected on the NYC residential upload, Portland's dense-tree
NAIP image and the reference-backed Boulder scene, each from overhead, opposing
oblique, low and close-up views. NYC's matched comparisons retain the original
2x display setting; the app and other final scene captures use native 1x.
The local comparison gallery is at
`frontend/reports/geometry-rebuild/index.html`. The new vector/shell outlines
allow bounded one-pixel display fitting; the earlier exact pixel-support
coverage figures describe the previous mask representation, not surveyed
geometric completeness of the fitted shells.

## What changed

| Defect | Implemented repair | Remaining limitation |
|---|---|---|
| Most canopy disappeared when no individual crown was constructed | Accepted tree pixels outside complete crown interiors now have a separately rendered, native-pixel-masked upper surface. No random tree centres or stems are added. | An unresolved canopy surface is not a recovered individual tree. Edges and leaf-off shapes remain approximate. |
| Crown and ground photograph appeared duplicated | Canopy-covered ground uses an explicitly neutral display fill by default, with an option to restore the original optical image. | Hidden ground appearance is not observed or reconstructed. |
| All buildings could vanish in the structured view of an AGL-only upload | The structured path now uses the same explicit local-zero foundations as the ground and canopy paths. The reproduced upload retains 95 supported meshes rather than zero. | Ground is a local plane when absolute terrain evidence is absent. |
| Architectural cleanup flattened genuine roof structure | The plane replacement is accepted only within a bounded deviation from the supported grid. All 78 grid roofs in the inspected scene retained their source-supported shapes. | Mask-derived walls can remain rounded or irregular; no surveyed straight footprint is inferred. |
| The known NYC image lost its original scale when uploaded as PNG | An exact decoded-RGB match to the pinned official GAMUS image restores its published 0.33 m/pixel metadata, with provenance. | This applies only to verified pixel identities. Other, resized or altered images keep unknown GSD. No coordinates are guessed. |
| Clicking ground showed a high source value without a clear distinction | The inspector leads with the rendered object and displayed height, then separately labels original AGL/surface and source-ground values. Building hits include the interpolated foundation height. | Predictions can still be wrong; UI distinctions do not correct model errors. |
| Analysis controls were incomplete or misleading | Added saved-scene selection, original-raster download, user-selected two-point transects, an accessible native results dialog, and model/selection-specific benchmark choices. | Dataset results are not per-upload accuracy measurements. |
| Repeated viewer lifecycles could retain input handlers | Picking, navigation and UI listeners are disposed with their owners; source requests cancel and chart resources are released. | Physical-device performance still needs a separate rehearsal. |

For the inspected NYC upload, the previous system left **188,411 of 220,418
accepted tree pixels** outside the crown meshes, about **85.5%**. The new
support partition retains all accepted pixel centres through either complete
crown interiors or the separate canopy surface, including at tile boundaries.
That is **representation coverage of the accepted mask**, not 100% tree
detection, geometric accuracy or visual perfection.

The default view includes canopy. The ground-only option remains explicit.
The optional building display factor remains reversible and labelled; it is not
calibration and is excluded from all source measurements and error metrics.

## Actual current-model height results

Checkpoint: `chmv2-in3`, SHA-256
`24db1faca8c3cecfb9d3eec08226ed81c4f32b9aa5b75d793fd1fc8ae1cfb93d`.

Evaluation: all **30 frozen official GAMUS test tiles**, ten each from DC,
NYC and PHL. Native 1024x1024 RGB, shared joint predictor, 512-pixel windows,
256-pixel stride, CPU float32, no TTA and no fitted calibration.

| Reference pixels | Count | MAE, m | RMSE, m | Bias, m | Within 3 m |
|---|---:|---:|---:|---:|---:|
| All valid | 31,457,280 | 2.308 | 5.190 | -0.736 | 77.52% |
| GOLD building class 3 | 5,115,842 | 4.755 | 9.114 | -2.811 | 63.25% |
| GOLD tree class 6 | 7,814,166 | 4.324 | 6.035 | -0.911 | 49.47% |

Bias is prediction minus reference. The PHL building subset has **11.501 m
RMSE** and **-5.093 m bias**. Pixels with reference height at least 50 m have
**30.575 m RMSE**. Tall-structure underestimation is a real remaining problem.

The recorded earlier ViT-B results on the same 30 reference tiles were
2.112 m MAE / 4.532 m RMSE overall and 6.367 m building RMSE. The current
system's errors are higher. Model-specific window sizes and inference
protocols differ, so this is historical context, not a controlled architecture
ranking. Neither a larger model nor a cleaner renderer establishes better
height accuracy.

GOLD classes are used only to score errors, never to predict heights or filter
away low-confidence failures. Class zero is valid, ignore label 255 is excluded,
and the frozen negative-reference policy is recorded. No rendered, fitted or
terrain-fused values enter scoring. This is not an unseen-city, Indian
satellite-imagery, or absolute DSM evaluation. Foundation pretraining overlap
has not been independently established.

The API now loads the content-bound report directly and rejects corrupted or
incomplete summaries. Missing measurements remain unavailable. It does not
rank reports collected under different reference selections.

## Acceptance checklist

| # | Criterion | Status | Evidence or missing requirement |
|---|---|---|---|
| 1 | Real optical-only inference | Pass | Fresh upload used the exact checkpoint and reproduced original RGB/AGL/mask hashes. |
| 2 | Aligned supplied-height ingestion | Pass | Explicit encoding, units, shape and georeference contracts; no guessed resampling. |
| 3 | Original-source isolation | Pass | Source map, inspection and exports remain independent of display geometry. |
| 4 | Accepted canopy coverage | Pass | Native-pixel support retains canopy outside resolved crown interiors without invented instances. |
| 5 | Supported building mesh integrity | Pass | Local foundations, indexed roofs/walls, holes, source-shape preservation and bounds are exercised. |
| 6 | Reference-backed terrain | Pass | Georeferenced Boulder retains over 223 m of sampled ground relief, with original AGL separate. This is not an accuracy claim. |
| 7 | Honest horizontal scale | Pass | Declared/raster GSD and reviewed exact-RGB metadata are respected; unknown images remain labelled. |
| 8 | Current-checkpoint metric evaluation | Pass | All 30 frozen tiles scored; saved predictions reproduce metrics without inference. |
| 9 | GOLD class breakdown and provenance | Pass | Building/tree strata, pixel counts, model/configuration/data hashes and no test calibration. |
| 10 | Core frontend workflow | Pass | Saved scenes, source inspection, chosen transect, download, mode changes and upload-error recovery. |
| 11 | Responsive and keyboard access | Pass | Desktop and narrow layouts, dismissible drawer, focus handling and results dialog. |
| 12 | Bounded resources and teardown | Pass | Tile allocation, edge stitching, source ownership and retired input handlers. |
| 13 | Consistent low-angle visual fidelity | Partial | Canopy surfaces remain coarse/irregular; occluded geometry and ambiguous masks are not recovered. |
| 14 | Predictive-quality promotion | Unmet | Current model is marked `promotable=false`; significant building errors and unestablished promotion criteria remain. |
| 15 | Independent absolute DSM accuracy | Unmet | Missing independent, datum-compatible absolute reference evaluation. |
| 16 | Target-domain generalization | Unmet | No geographically disjoint Indian/Cartosat-style height evaluation has been established. |
| 17 | Presentation-device and fully offline readiness | Unmet | Cold restart works here, but this is not a fresh air-gapped installation or a physical presentation-GPU rehearsal. |

**12 pass + 1 partial + 4 unmet = 73.53%, rounded to 74%.**
The unmet scientific and deployment gates cannot be closed by hiding geometry,
inventing GSD, fitting calibration to test references, or changing slide claims.
No training was launched and no serving checkpoint was silently replaced.

## Persistent evidence

| Artifact | Purpose |
|---|---|
| [Compact model report](training/evaluation/chmv2-in3-gamus30.json) | Content-bound result consumed by the API, including error sums and tolerance counts |
| [Frozen evaluation specification](training/evaluations/chmv2-in3-gamus30-protocol.json) | Exact tile IDs, archive hashes, preprocessing and predictor settings |
| [Detailed measured summary](training/evaluations/chmv2-in3-gamus30-summary.json) | Original metrics, height bands, timing and historical baseline context |
| [Evaluator instructions](training/README.md#frozen-current-model-metric-agl-evaluation) | Reproduction, prediction-only replay and scoring-only extensions |
| `reports/current-height-evaluation/` | Original prediction arrays and complete run/rescore reports, local and ignored |
| `frontend/reports/completion-workflow/` | Post-restart real-viewer captures, local and ignored |
| `frontend/reports/prediction-render-separation/georeferenced-boulder/` | Reference-backed terrain and independent AGL demonstrations, local and ignored |

The saved-scene development profile runs the frontend on `5174` and backend
on `8001`. Standard repository startup uses `5180` and `8010`. The model release
and serving configs are unchanged. A fresh clone still needs its licensed
weights and real demo/reference assets provisioned.
