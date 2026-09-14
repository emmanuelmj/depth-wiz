# Model training handoff

## Assignment for the next Copilot chat

Own the **model and training repair**, not another rendering-polish pass.
Investigate the training/serving contract, correct proven defects, train a bounded
candidate when feasible, and deliver a reproducible comparison against the
current model. A training script that has not been run is not a trained model.
A lower training loss is not evidence of better reconstruction.

The user authorized **bounded local model training**, with existing weights and
source rasters preserved. Do not use paid compute, provision external compute,
publish a release, or switch production weights without the required evidence
and any additional authorization those actions need.

The main chat is handling reconstruction and terrain. Do not independently
rewrite the frontend, canopy, building-mesh or terrain-fusion implementation.
Coordinate any required changes to the inference API contract instead of
overwriting concurrent work.

Suggested opening prompt:

> Read MODEL_TRAINING_HANDOFF.md and execute the model-training assignment.
> Establish the real failure causes before changing architecture. Preserve the
> existing checkpoint and all evaluation/source data. Use actual training data,
> not the audit's predictions or held-out labels. Run bounded local experiments,
> record progress and results to disk, and promote nothing on training loss or
> screenshots alone. Report an unsuccessful experiment honestly.

## 1. Why this work is necessary

The current app can render technically valid geometry while producing visibly
wrong scenes:

- High-rises become short masses.
- Large flat-looking roofs become folded or bulging surfaces.
- Forest, agricultural and image-padding pixels can become building objects.
- Tree masks and estimated heights are not reliable enough to justify detailed
  physical trees.

Some problems are reconstruction errors, which this assignment must not hide
with height multipliers or cosmetic geometry. The model itself also has
substantial class- and domain-dependent errors.

### Frozen current-model results

These are raw AGL errors, not errors of fitted display geometry.

| Reference pixels | MAE, m | RMSE, m | Bias, m |
| --- | ---: | ---: | ---: |
| All | 2.307926 | 5.189632 | -0.735888 |
| Building, GOLD class 3 | 4.754675 | 9.113916 | -2.810613 |
| Tree, GOLD class 6 | 4.323710 | 6.034809 | -0.911152 |

Important cases and limitations:

- `PHL_5224`: building RMSE **24.795885 m**.
- `PHL_3996`: building RMSE **17.140919 m**.
- `PHL_3675`: building RMSE **12.289557 m**.
- Reference heights at least 50 m: pooled RMSE **30.575243 m**.
- Some simple low-rise PHL cases have building RMSE around 1.3-1.6 m.
  Improvement on those alone is not sufficient.
- In the Chicago diagnostic image, identifiable Marina City towers are about
  179 m tall, while the entire original predicted AGL map peaks at 36.62 m.
  This is a landmark-level failure, not an aligned per-pixel benchmark.
- The Miami diagnostic prediction peaks at 53.46 m and does not faithfully
  reconstruct the high-rise scene.

The aggregate is dominated by many low-height pixels. Do not use overall MAE
alone as the promotion criterion.

The historical ViT-B report uses different model-specific inference windows.
Do not describe comparisons with it as a controlled architecture ranking
without first controlling the protocol.

## 2. Repository and runtime

The current workspace contains two relevant code locations:

| Location, relative to the workspace | Purpose |
| --- | --- |
| `depth-wiz/` | Actual application repository |
| `depthwizard/training/` | Original model, dataset, training and inference code |
| `depthwizard/data/prepare_gamus.py` | Dataset preparation utility |
| `depth-wiz/backend/ml/` | Vendored training/model/inference package |
| `depth-wiz/scripts/sync_ml.sh` | Supported way to update the vendored package |
| `depth-wiz/training/height_evaluate.py` | Reproducible raw-height evaluator |

**Edit the original training package and use `scripts/sync_ml.sh` to vendor
changes. Do not hand-edit `backend/ml/` as a separate implementation.**

The application repository is a nested Git repository. Its worktree contains
extensive uncommitted work from other tasks. Inspect its status first. Do not
reset, revert, amend, stage unrelated work, or modify the outer repository's
unrelated projects.

The last known working interpreter, relative to `depth-wiz/`, is:

```text
reports/transformer-frontend/venv/bin/python
```

That environment has PyTorch, Transformers, NumPy, Pillow, Rasterio and the
existing test dependencies. The previous run was CPU-only. Detect the current
hardware instead of assuming CUDA is present or absent.

The report directories, evaluation arrays and serving weights referenced here
are local workspace artifacts, many of them ignored by Git. They are not
guaranteed to exist in a fresh clone. Check their presence and identities before
starting; do not substitute unrelated weights or silently rebuild a different
evaluation subset.

Start with:

```bash
# From /workspaces/codespace:
cd depth-wiz
git --no-pager status --short

reports/transformer-frontend/venv/bin/python -c \
  "import torch; print(torch.__version__); print('CUDA:', torch.cuda.is_available()); print('threads:', torch.get_num_threads())"

reports/transformer-frontend/venv/bin/python \
  ../depthwizard/training/train.py --help

reports/transformer-frontend/venv/bin/python \
  ../depthwizard/data/prepare_gamus.py --help

reports/transformer-frontend/venv/bin/python \
  training/height_evaluate.py --help
```

Use the actual supported flags reported by these commands. Do not invent a
training invocation from this document. If a required sibling checkout is
missing, report that explicitly instead of editing the vendor copy.

Install or restore dependencies only after a real missing-dependency failure
or an intentional dependency-manifest change.

## 3. Preserve and identify the baseline

Current serving checkpoint:

```text
reports/transformer-frontend/models/chmv2-in3-best.pt
```

SHA-256:

```text
24db1faca8c3cecfb9d3eec08226ed81c4f32b9aa5b75d793fd1fc8ae1cfb93d
```

Architecture configuration:

```text
checkpoints/serving/chmv2-config.json
reports/transformer-frontend/models/chmv2-config.json
```

Expected configuration SHA-256:

```text
07d888c4c13d7be3be4ed304aef11807662a7f92ef6fc1f468c1d899563c6bdc
```

Reviewed joint-head metadata used by the saved-scene server:

```text
reports/transformer-frontend/models/joint-semantic-config.json
```

The model is CHMv2-in3 with a trained seven-class GAMUS semantic head, about
337.2 million parameters. DINOv3 licensing applies; do not call these weights
MIT-licensed. Keep the existing model-release assets, model card, licence and
checksums unchanged.

The original training architecture configuration was not embedded in this
checkpoint. A compatible local configuration was reconstructed and its tensors
load strictly. **Strict tensor compatibility does not prove that every
non-parameter setting or preprocessing choice matches training.**

### Configuration finding that must be resolved

The current local configuration contains:

```json
{
  "model_type": "chmv2",
  "bins_strategy": "chmv2_mixlog",
  "norm_strategy": "chmv2_mixlog",
  "min_depth": 0.001,
  "max_depth": 96.0,
  "number_output_channels": 256
}
```

Trace the implementation and checkpoint arguments to establish whether this is
a hard output ceiling and whether it matches the trained head's interpretation.
If so, it cannot represent arbitrarily tall buildings. Do not merely change
`max_depth` to a larger number on the existing weights: changing bin locations
or normalization can reinterpret every learned output rather than fix it.
Such a change needs an explicitly trained and evaluated candidate.

When inspecting checkpoint metadata, prefer
`torch.load(..., weights_only=True, mmap=True)`. Inspect arguments, keys and
shapes rather than dumping tensors or retaining unnecessary weight copies.

## 4. First establish the inference contract

Trace these components together:

```text
../depthwizard/training/dataset.py
../depthwizard/training/model.py
../depthwizard/training/infer.py
../depthwizard/training/train.py
backend/services/height_model.py
backend/services/joint_semantics.py
scripts/sync_ml.sh
```

Answer with code evidence and small reproducible probes:

1. What pixel values does the training dataset pass into the model? Where are
   ImageNet normalization and any model-internal normalization applied?
2. Are crop size, resize policy, patch alignment and physical pixel spacing
   consistent between training and serving?
3. What are the height target units and transformations? Are any inverse
   transformations, bounds or clipping applied at inference?
4. Which CHMv2/DINOv3 configuration fields affect inference without changing
   tensor shapes? Do the reconstructed settings match the training constructor?
5. Does the height head have enough representational range for tall buildings?
6. Are semantic indices, probability blending and confidence interpretation
   correct?

Do not declare a bug solely because the results are poor. Separate:

- proven implementation/parity bugs;
- architectural limits;
- uncertain configuration provenance;
- ordinary learning/generalization failures.

Serving and the current height evaluator both call
`backend.ml.infer.predict_height_and_classes`. The 30 semantic predictions
generated for the visual audit reproduced the frozen AGL arrays bit-for-bit.
That establishes serving/evaluator agreement, **not** independent agreement with
the original training setup.

Frozen evaluation inference settings:

```text
CPU float32
window = 512
stride = 256
batch_size = 2
TTA = false
torch threads = 4
interop threads = 1
model initialization seed = 0
```

The API's GSD metadata does not by itself prove that the network sees an
appropriate physical footprint. Verify the actual data path before adding
scale-aware preprocessing or conditioning. Never guess GSD from a filename,
an image's advertised sensor resolution, or a convenient landmark size.

## 5. Data separation is mandatory

### Frozen evaluation data: never train on these

```text
reports/model-comparison/data/manifest.json
reports/model-comparison/data/selection.json
reports/model-comparison/data/*.npz
reports/current-height-evaluation/identity.json
reports/current-height-evaluation/report.json
reports/current-height-evaluation/predictions/*.npy
reports/current-height-evaluation/predictions/*.json
```

Dataset: `earthflow/GAMUS`

Pinned revision:

```text
a3c0e2511f06d909612406f436cf8abb4da805f5
```

Frozen subset: 30 official-test tiles, ten each from DC, NYC and PHL, selected
with seed 26175. The manifest excludes previously inspected development tiles,
including NYC_00918.

Prepared NPZ arrays:

| Key | Type and shape | Meaning |
| --- | --- | --- |
| `rgb` | uint8, H x W x 3 | Original RGB |
| `height` | float32, H x W | Reference AGL/nDSM under the recorded metre protocol |
| `valid` | bool, H x W | Reference validity |
| `classes` | uint8, H x W | GOLD semantic labels |

Reference class IDs:

```text
0 others, valid
1 ground
2 low vegetation
3 building
4 water
5 road
6 tree
255 ignore
```

Runtime canonical class IDs differ from these raw training labels. Do not use
runtime building index 1 when scoring GOLD building pixels. Do not substitute
OpenEarthMap indices.

The frozen reference policy already excludes non-finite/invalid values and
clamps negative reference heights to zero. Preserve that policy for comparable
reports. Do not alter it after seeing a candidate's errors.

### Obtain real training and validation data

Use the official training and validation splits, with explicit source manifests
and content hashes. Inspect the preparation utility; use `--with-classes` when
preparing the GAMUS semantic labels.

Do not:

- train on the frozen 30 test tiles or the already-inspected NYC diagnostic;
- use `joint_labels.npy` or `joint_confidence.npy` from application scenes as
  ground truth;
- train against fused DSM, fitted roofs, display canopy or renderer exports;
- tune hyperparameters against the fixed test report;
- quietly use pseudo-labels as independently observed labels.

Record duplicate-image and spatial-overlap checks where metadata permits them.
The current dataset files do not establish exact geographic positions for all
GAMUS tiles, and foundation-pretraining overlap is unknown. State those limits.

### Additional audit images are diagnostics, not supervised height truth

```text
reports/wide-visual-audit-20260912/all-cases.json
reports/wide-visual-audit-20260912/new-inputs/inputs.json
reports/wide-visual-audit-20260912/data/scenes/
frontend/reports/wide-visual-audit-20260912/
```

There are 44 unique input images: 41 US, one China and two India.
The India crops are rural drone orthomosaics from Raichur and Karenkapura,
not an Indian urban or Cartosat benchmark. The additional eight images have no
independent aligned height truth.

Use these images to inspect failure modes and output validity. Their model
predictions are not training targets. Their observed artifacts must not be
turned into numerical accuracy claims without real annotations.

## 6. Repair and train in stages

### A. Fix proven contract defects first

Add focused regressions, correct the original source implementation, synchronize
the vendor package, and establish consistent inference identity. Save fresh
candidate predictions in a separate output directory.

Do not overwrite the baseline report or predictions. A preprocessing correction
changes the inference protocol and must be identified as such, even when the
checkpoint bytes are unchanged.

### B. Choose a height head appropriate for the task

If the existing binning/range is unsuitable, implement a justified alternative,
such as an appropriately parameterized wider-range head or positive unbounded
regression. Choose using training/validation evidence, not arbitrary output
multipliers.

When transferring weights, enumerate compatible parameters and intentional
new/mismatched layers. Do not use a blanket non-strict load to hide an
architecture mismatch.

Embed the full architecture and preprocessing configuration in new checkpoints.
Record height units, transforms, range/support, normalization, semantic taxonomy
and inference settings. Do not leave the next serving session to reconstruct
these from compatible tensor shapes.

### C. Run a bounded local experiment

Before starting, write the run configuration and an explicit time/step budget.
Do not start an unbounded full-backbone CPU training run.

Begin with a small execution probe that establishes:

- data validity and split identity;
- finite outputs and gradients;
- expected trainable parameter count;
- checkpoint save/resume behavior;
- measured throughput and memory use.

Then choose a feasible local experiment. Freezing the encoder or caching
content-bound encoder features may be appropriate for a head-training stage.
Do not reuse cached features after changing normalization, image scaling or
encoder weights without invalidating their identity.

If meaningful training needs unavailable GPU resources, leave a working,
resumable training command and report that exact blocker. Do not obtain paid
compute or describe a setup-only result as a completed training run.

### D. Address class and height-distribution imbalance

Inspect training/validation distributions for low ground, buildings, trees and
tall structures. Consider class/height-stratified sampling and objectives only
after establishing those distributions.

Keep the semantic task supervised with actual labels when changing the shared
encoder. Monitor false building detections, tree omissions and ground bias.
Do not improve aggregate error merely by favoring abundant near-zero pixels.

If adding GSD-aware preprocessing, scaling augmentation or model conditioning,
use documented physical scale. Preserve native-output alignment and save the
preprocessing identity with predictions and checkpoints.

## 7. Evaluation and promotion gates

Select hyperparameters and checkpoints on validation data. Freeze the candidate
and its protocol before running the fixed final test evaluation.

At minimum, report:

- pooled raw-height MAE, RMSE and bias overall, per city, per GOLD class and by
  height band, especially 50 m and above;
- missing, non-finite, negative and saturated output counts;
- raw seven-class segmentation metrics and class-specific omissions/extras;
- confidence/abstention behavior with thresholds chosen on validation data;
- matched-source qualitative results on the separate diagnostic inputs.

Use the existing evaluator rather than creating an incompatible score script.
The current compact evaluation schema has content and provenance checks.
Preserve them. Record the exact model/config/data/code/runtime identity.

**Important hash distinction:** `training.height_evaluate.array_digest` includes
dtype and shape. `backend.services.joint_semantics.array_digest` hashes raw
contiguous array bytes. Use the matching helper for each recorded identity.
Do not compare these digest formats directly.

The visual audit's 77.6% building and 76.9% tree footprint IoU are derived-geometry
coverage metrics, not raw segmentation IoU and not 3D shape accuracy. Compute a
proper raw-head baseline before claiming semantic improvement.

Do not auto-promote a candidate unless it improves the relevant building-height
failure while preserving or improving overall, tree and per-city behavior.
Tall-height failures must improve rather than being hidden by clipping.
If a candidate trades one important class/domain against another, leave
`promotable=false` and present that tradeoff.

No automatic promotion if any of these apply:

- data leakage or unverifiable split/model identity;
- altered reference interpretation chosen to favor the candidate;
- arbitrary test-fitted scaling/calibration;
- important class/city/height-band regressions;
- unverified changes to depth-bin interpretation;
- incompatible or unexplained checkpoint loading;
- failure to preserve output alignment, units or semantic mapping.

Passing model metrics is not proof that the renderer is fixed. Coordinate a
small actual 3D comparison with the reconstruction chat after the model result
is credible. Do not rerun all 44 scenes from six angles just to recompute height
scores.

## 8. Deliverables

Put new experimental outputs under a distinct run directory, for example:

```text
reports/model-retraining/<run-id>/
```

Deliver:

1. A concise diagnosis separating proven bugs, model limitations and unresolved
   uncertainty, with file/line evidence.
2. The source changes and focused existing-runner regressions.
3. Training/validation manifests, run configuration, seeds, budget and actual
   logs. Save progress to disk as work proceeds.
4. A candidate checkpoint if training completed, its full embedded/exported
   configuration, semantic metadata, licence references and SHA-256 hashes.
5. Baseline and candidate predictions/reports under separate identities,
   including class/city/height-band comparisons and failed cases.
6. Exact resume, evaluate and optional serving commands.
7. An explicit `promotable` decision with reasons. If unsuccessful or blocked,
   say so and preserve the useful artifacts.

Model weight files must not be committed to ordinary Git history. Do not replace
the baseline checkpoint, alter the experimental release's frozen assets, push,
merge or publish merely because a candidate exists.

For relevant regression coverage, inspect and reuse:

```text
tests/test_height_model_runtime.py
tests/test_joint_semantics.py
tests/test_height_evaluation.py
training/height_evaluate.py
```

Example targeted application-side regression invocation:

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=tests OMP_NUM_THREADS=2 \
  reports/transformer-frontend/venv/bin/python -B -m unittest \
  test_height_model_runtime test_joint_semantics test_height_evaluation -q
```

## 9. Operational safeguards

- Do not reinitialize an existing application SQLite database.
  `backend/db/init_db.py` deletes non-default scenes. Only initialize a new,
  isolated database.
- Preserve `reports/transformer-frontend/scenes.db`, its data and the current
  serving checkpoint. Do not borrow them as mutable training scratch space.
- Explicit checkpoint paths must fail if missing; do not silently load other
  weights.
- Do not recover credentials from shell history or old logs. Use no paid or
  external compute without authorization.
- Keep long jobs bounded and save checkpoints/progress. Do not leave an
  unproductive background task running for hours without usable artifacts.
- Prefer direct local investigation and existing tools. Delegate only a
  genuinely independent scope, and verify that the agent can deliver the
  required artifacts.
- Preserve every failed experiment and its explanation; do not select only
  attractive examples for the final assessment.
