# Shadow-robust training and model gates

For the current CHMv2 joint height/semantic model repair, follow
[MODEL_TRAINING_HANDOFF.md](../MODEL_TRAINING_HANDOFF.md). It defines the next
training chat's assignment, immutable baselines, data separation and promotion
gates. The separate semantic U-Net path below is not the active joint head.

These commands prepare and evaluate new candidates. They do not change a
running checkpoint or interrupt an existing training job. A model trained
without these changes does not gain shadow robustness just because the code
or renderer was updated.

## Ground truth: GAMUS supplies both tasks

GAMUS contains aligned RGB, AGL heights and **CLS semantic labels**. The older
height-only preparation path indexed CLS files but did not export them.
Prepare a new directory with the canonical exporter:

```bash
# Run from the codespace/training repository root when preparing real data:
python depthwizard/data/prepare_gamus.py \
  --out /path/to/gamus-shadow --with-classes --workers 8
```

This resolves the dataset revision, fetches matched RGB/AGL/CLS triplets, and
writes RGB JPEG, centimetre AGL PNG, lossless class-ID PNG and `dataset.json`.
Existing RGB/height-only caches remain compatible with height training; do
not pretend they contain semantic labels or infer labels from AGL thresholds.

Verified GAMUS IDs are `0=others`, `1=ground`, `2=low vegetation`, `3=building`,
`4=water`, `5=road`, `6=tree`. Zero is a real class, not ignored padding.
Padding/invalid labels use 255. The supplied official train/val/test split is
preserved and duplicate tile IDs across splits are rejected. OMA/JAX are
excluded by default from semantic training/evaluation following the upstream
authors' label-quality warning. Use `--holdout-cities` for an explicit
city-held-out experiment rather than calling the ordinary split one.

## Two separate training paths

The height transformer is trained in `depthwizard/training/` in the training
repository. It now supports explicit localized-shadow options documented
there. Its training does not update this separate semantic U-Net.

The semantic trainer reuses the actual runtime's reviewed U-Net architecture,
weights and RGB preprocessing. It retains the nine OpenEarthMap output
channels. For supervision, probabilities for compatible subclasses are summed
into the seven GAMUS classes:

| GAMUS label | OpenEarthMap output channel(s) |
|---|---|
| Others | 0 |
| Ground | 1, 3 |
| Low vegetation | 2, 7 |
| Building | 8 |
| Water | 6 |
| Road | 4 |
| Tree | 5 |

This is supervised partial-label training, not pseudo-label generation. It
does not invent finer land-cover annotations than GAMUS actually provides.

```bash
# From depth-wiz/, on a GPU when a new run is authorized:
python -m training.semantic_train \
  --data /path/to/gamus-shadow \
  --initial checkpoints/semantic/openearthmap-unet.safetensors \
  --out runs/gamus-shadow-v1 --device cuda \
  --epochs 20 --batch-size 2 --crop 512 \
  --shadow-p 0.5 --consistency-weight 0.1 --boundary-weight 2
```

Spatial crop/rotation/flip stays aligned with CLS labels. Local cast shadows
modify RGB only: direction, extent, trapezoidal shape, hard/soft edges,
linear-light attenuation and colour shift are randomized. Supervised
clean/shadow cross-entropy and boundary weighting remain primary. Paired
consistency uses detached clean predictions and only affected valid pixels;
consistency alone can never approve a constant or wrong model.

Shadow pairs add a second forward for selected images. Lower the batch size
if needed. CPU training is restricted to explicit 1-10-step smoke runs; it
never silently substitutes a long CPU job for missing CUDA. Run directories
must be new. `best.safetensors` is selected on clean validation, and all saved
checkpoints are marked **unapproved**. This trainer starts a fresh optimizer;
`--initial last.safetensors` is a warm start, not an exact optimizer resume.

The shared RGB augmentation is canonical in
`depthwizard/training/illumination.py`. Its app copy is vendored with:

```bash
bash scripts/sync_ml.sh ../depthwizard/training --illumination-only
```

## Evaluate against labels, not against our own predictions

```bash
python -m training.semantic_evaluate \
  --weights checkpoints/semantic/openearthmap-unet.safetensors \
  --data /path/to/gamus-shadow --split test --device cuda \
  --out reports/semantic-baseline.json

python -m training.semantic_evaluate \
  --weights runs/gamus-shadow-v1/best.safetensors \
  --data /path/to/gamus-shadow --split test --device cuda \
  --out reports/semantic-candidate.json
```

Both runs use identical per-tile seeded mild/medium/strong shadows and the
same unchanged CLS labels. Reports include clean, shadowed, affected and
untouched regions, per-class IoU, boundary F1, and class-change consistency.
The deployment's 0.65 raw-class confidence threshold is applied. Abstentions
are scored as missed predictions, not credited as correct background.

Reports bind model bytes, evaluated dataset bytes, splits and evaluation
protocol. Synthetic shadow regions are explicit; no real-shadow annotation
is inferred from darkness. Native test images may contain real shadows, but
real-shadow-specific stratification needs annotated shadow regions. A passing
synthetic stress test is not proof of universal illumination invariance.

## Gate and prepare a candidate bundle

```bash
python -m training.model_gate \
  --baseline reports/semantic-baseline.json \
  --candidate reports/semantic-candidate.json \
  --weights runs/gamus-shadow-v1/best.safetensors \
  --out reports/semantic-approval.json \
  --semantic-bundle checkpoints/gamus-shadow-approved
```

Defaults require:

- Matching supervised test data, model-content hashes and protocol.
- No clean-image, untouched-region, building/road IoU or boundary-F1 regression.
- At least 0.01 absolute IoU gain under synthetic shadows, including buildings
  and roads, without a worse critical class at any severity.
- Sufficient labelled building and road coverage, with missing metrics rejected.

Tolerances are explicit CLI parameters and recorded in approval metadata.
Consistency is diagnostic, not a substitute for supervised accuracy. A
failed gate exits nonzero. A bundle is written only to a new directory, with
the checksum, parent model, exact class mapping and evaluation approval.
Nothing activates it automatically. The runtime rejects a fine-tuned bundle
whose approval, checksum or confidence threshold no longer matches.

Use `--split val` while selecting candidates or tuning augmentation strengths.
Freeze the candidate before the final `--split test` gate; do not repeatedly
tune against the held-out test set. Validation reports intentionally cannot
approve a deployment.

After separate deployment approval, select the bundle through
`DEPTHWIZARD_SEMANTIC_MODEL_DIR`, restart the backend, and regenerate/reload the
scene assets. Never overwrite the live baseline while experimenting.

## Height-model gate

The height evaluator's `shadow_report.json` uses the same versioned envelope.
Compare the baseline and candidate reports with `training.model_gate`, passing
the actual candidate `.pt` bytes. Default height thresholds allow no clean
MAE/RMSE regression and require at least 0.01 m lower affected-region MAE.
No severity may have worse affected-region MAE.

Write the result beside the candidate as `<checkpoint>.pt.approval.json`.
For a deliberately gated deployment, set `DEPTHWIZARD_CKPT` to that candidate
and `DEPTHWIZARD_REQUIRE_HEIGHT_APPROVAL=1`. The backend checks the content
binding before loading it. Existing deployments are unchanged until that
mode is explicitly enabled.

## Frozen current-model metric AGL evaluation

`training.height_evaluate` scores the **original metric AGL** returned by the
shared serving predictor. It does not train, calibrate, render, fuse terrain,
write to the scene catalogue, or change the deployed model. Its default joint
path runs the height and trained GAMUS head in one shared forward; only the
height is scored. GOLD height, validity and class arrays never enter prediction.

The frozen input manifest below contains all 30 previously selected official
GAMUS test tiles: ten each from DC, NYC and PHL, seed 26175. The evaluator
requires every row, checks the manifest fingerprint and each NPZ checksum
before inference, and does not expose a tile filter or sampling option.
References and weights are ignored local assets and must already exist;
missing assets are errors, never substituted predictions or downloads.

From `depth-wiz/`, using the existing CPU inference environment:

```bash
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 \
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
reports/transformer-frontend/venv/bin/python -m training.height_evaluate \
  --checkpoint reports/transformer-frontend/models/chmv2-in3-best.pt \
  --checkpoint-sha256 24db1faca8c3cecfb9d3eec08226ed81c4f32b9aa5b75d793fd1fc8ae1cfb93d \
  --config checkpoints/serving/chmv2-config.json \
  --config-sha256 07d888c4c13d7be3be4ed304aef11807662a7f92ef6fc1f468c1d899563c6bdc \
  --manifest reports/model-comparison/data/manifest.json \
  --manifest-sha256 e438a4a9385e0d874c85f44bff176d3919da5ac02a12df995de4706c9cc480f7 \
  --dataset-fingerprint 2c43a756e67b2d89475d21c7273fb27f6a7db1dd9d03f55aba370ac68a97f269 \
  --root reports/model-comparison/data \
  --split test --device cpu --threads 4 --precision float32 \
  --head joint --tile-size 1024 --window 512 --stride 256 --batch-size 2 --no-tta \
  --out reports/current-height-evaluation
```

The first tile is saved as part of the same full run, without an extra warm-up
or repeated test inference. `report.json` contains float64 pooled absolute,
squared and signed error sums, counts, MAE/RMSE/bias, `within_1m` and
`within_3m` fractions and numerator counts, all seven GOLD classes,
city and tile results, and reference-height bands `[0,2)`, `[2,10)`, `[10,20)`,
`[20,50)` and `[50,+inf)` metres. Empty strata have null metrics, not zero
error. GOLD class 0 is valid, class 255 is ignored, **building is 3** and tree
is 6. The scoring mask is reference-valid AND finite truth AND nonignored
GOLD label. Predictions are never filtered by confidence, predicted class,
positive height or accepted geometry. Invalid prediction shape/dtype,
negative values or nonfinite values anywhere fail the run.

The prepared references already invalidate nonfinite truth and clamp negative
truth to zero; negative finite heights in a prepared archive are rejected,
not silently reprocessed. The recorded preparation counts remain in the report.
No calibration is fitted or applied, and no calibration references are shared
with this evaluation. This is an official-test subset, **not an unseen-city**
result. Foundation-model pretraining overlap remains unknown, and strict
loading of the explicit local architecture config does not recover the
checkpoint's missing original training configuration.

Raw float32 predictions are saved in `predictions/<tile>.npy`, with sidecars
binding the model/config, complete selection, RGB/NPZ bytes, source-file hashes,
library versions and inference settings. Run into a new/empty directory.
For an interrupted run, repeat the same command with `--mode resume`; only
missing predictions are computed, using one model instance. Corrupt or
incomplete prediction/sidecar pairs fail rather than being silently reused or
replaced. Preserve or move those explicitly before resuming.

To reproduce scores without inference, repeat the command with `--mode replay`.
This revalidates all inputs and saved predictions and writes
`replay-report.json`, leaving the original `report.json` and its timings intact.
It recomputes sums from arrays rather than trusting previously reported scores.
Content-identical inputs can move to new paths, but model, data, code, library
or setting changes invalidate resume/replay identity.

### Compact benchmark summary and scoring-only extensions

The UI/API result is
[`training/evaluation/chmv2-in3-gamus30.json`](evaluation/chmv2-in3-gamus30.json).
It is a **model evaluation report, not weights**. It was generated from the
same 30 saved float32 predictions, without loading or running a model.
The original report, prediction arrays and sidecars remain unchanged.

To regenerate the extended metrics and this compact summary, use the full
frozen command above with these additional options:

```bash
--mode rescore \
--source-report-sha256 239bf615b7e44c63e9b0680f660bffb037be0e2ffa250de4b202a096d7299159 \
--summary training/evaluation/chmv2-in3-gamus30.json
```

`rescore` requires the exact original `--out/report.json` bytes and prediction
identity. It permits changes to the evaluation module only: model/config,
dataset, shared predictor/dependency source, library versions and protocol
must still match. Missing or changed predictions fail; inference is never a
fallback. Existing per-tile, per-city and pooled metrics must reproduce exactly
before additional metrics are published. Results go to `rescore-report.json`,
not over the original `report.json`. Strict `replay` still rejects a changed
evaluator fingerprint; `rescore` is the explicit continuation for this extension.

The compact JSON has `schema: "depth-wiz.metric-height-summary"` and
`schema_version: 1`:

| Field | Shape or meaning |
|---|---|
| `overall` | Metrics over all valid GOLD reference pixels |
| `per_class.building`, `per_class.tree` | Metrics over GOLD classes 3 and 6 |
| `per_city.<DC/NYC/PHL>.overall` | City-pooled metrics |
| `per_city.<city>.per_class.<building/tree>` | City/GOLD-class metrics |
| Each metrics object | `pixels`, `mae_m`, `rmse_m`, `bias_m`, float64 error sums, `within_1m_pixels`, `within_3m_pixels`, `within_1m`, `within_3m` |
| `checkpoint_sha256`, `model_config_sha256` | Exact evaluated model/config bytes |
| `dataset_fingerprint`, `dataset_revision`, `dataset_manifest_sha256` | Frozen references and selection |
| `prediction_evaluation_id` | Original inference identity; unchanged during rescoring |
| `evaluation_id`, `scoring_source` | Identity of the current scorer and its source files |
| `source_report`, `prediction_source_report`, `prediction_set_sha256` | Bound extended report, original report and original prediction set |
| `content_sha256` | SHA-256 of UTF-8 `json.dumps(summary_without_content_sha256, sort_keys=True, allow_nan=False)` |

`within_1m` and `within_3m` mean the fraction of scored pixels with absolute
float64 error **at most** 1 m or 3 m, respectively. They are fractions in
`[0, 1]`, not percentages, and use the same GOLD-only scoring masks and pooled
denominators as MAE/RMSE. Empty-stratum fractions are null, not zero.

Do not rank reports together unless `dataset_fingerprint`,
`prediction_protocol_sha256` and `metric_definitions_sha256` all match.
Missing identities do not establish comparability. In particular, the older
ViT-B report uses a different prediction protocol and window/stride; it must
remain a separate historical result, not be relabelled as directly comparable.

These clean AGL reports are marked `promotable=false`: they are not the
clean/shadow promotion-gate report described above and do not approve absolute
DSM accuracy or deployment. The evidence-based completion percentage counts
successfully scored frozen tiles, not scientific accuracy or application readiness.

### Observed CHMv2-in3 result, 2026-09-11

The [frozen protocol](evaluations/chmv2-in3-gamus30-protocol.json) preserves
the exact ordered tile IDs, archive hashes and settings. The
[original measured summary](evaluations/chmv2-in3-gamus30-summary.json) preserves
full-precision metrics, sums, city/height-band errors, source/report hashes,
runtime and separate historical baseline observations. The prepared NPZ manifest in the
command above remains the CLI input; the protocol file is its compact
reproduction specification.

All **30/30 tiles** completed in **1157.385535705 seconds** of evaluator wall
time, including 1141.797935428 seconds of inference and 11.460091498 seconds
of model loading. One model instance ran sliding-window inference once per
tile, with no extra warm-up. Replay used no model inference and reproduced
the saved-array metrics exactly. The following values are rounded; the linked JSON retains
the observed full precision.

| Reference-pixel set | Pixels | MAE, m | RMSE, m | Bias, m |
|---|---:|---:|---:|---:|
| All valid | 31,457,280 | 2.3079260921 | 5.1896319261 | -0.7358876747 |
| GOLD building=3 | 5,115,842 | 4.7546749073 | 9.1139158886 | -2.8106126624 |
| GOLD tree=6 | 7,814,166 | 4.3237103855 | 6.0348085005 | -0.9111517391 |

| Reference-pixel set | `within_1m` fraction | `within_3m` fraction |
|---|---:|---:|
| All valid | 0.6090569496154785 | 0.775160535176595 |
| GOLD building=3 | 0.3418711914871491 | 0.6324798537562341 |
| GOLD tree=6 | 0.18979543050403588 | 0.4946621302900399 |

The earlier ViT-B measurements are historical context only, **not a
like-for-like ranking or promotion comparison**: CHMv2 uses protocol
`gamus-native-metric-agl-v1` and 512/256 windows, whereas ViT-B used
`gamus-height-head-to-head-v1` and 518/259. Neither the old reports nor their
protocol identities have been relabelled. PHL buildings have 11.50 m RMSE and -5.09 m
bias; the reference-height band at least 50 m has 30.58 m RMSE. Negative
bias means underestimation. These measured limitations must not be hidden by
rendering, semantic confidence filters, calibration fitted to test truth, or
an automatic promotion claim.

```bash
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 PYTHONPATH=tests \
reports/transformer-frontend/venv/bin/python -m unittest \
  test_height_evaluation test_height_model_runtime -v
```

## Tree identification diagnostics

The live adapter now preserves raw OpenEarthMap tree channel 5 separately
from rangeland/agriculture. This is information preservation, not retraining.
The current model still misses leaf-off forest and can confuse shadows or
low vegetation. GAMUS tree pixels can measure canopy precision/recall/IoU,
but cannot establish individual crown locations or tree counts.

`training.tree_evaluate` runs the actual canopy policy on a small, explicitly
selected labelled subset. Its manifest declares `dataset: "earthflow/GAMUS"`,
the pinned 40-character `revision`, `tree_label: 6`, and
`rows: [{name, city, split, rgb, labels}]`. RGB and lossless CLS PNG paths
are relative to the manifest directory. Validation and test tile names must
not overlap. Dataset revision used for the initial diagnostic:
`a3c0e2511f06d909612406f436cf8abb4da805f5`.

```bash
python -m training.tree_evaluate \
  --manifest data/tree-evaluation/manifest.json \
  --weights checkpoints/semantic/openearthmap-unet.safetensors \
  --height-checkpoint checkpoints/vitb-v1-best.pt \
  --split val --device cpu --out reports/tree-validation.json
```

Freeze the policy before a separate `--split test` run. The height option
runs fresh predictions from the explicitly selected checkpoint, never
ground-truth AGL. Omitting it evaluates tree-class evidence without a height
gate. Reports bind input/label/model bytes and distinguish explicit tree
evidence from combined canopy candidates. They are marked non-promotable;
neither these commands nor the runtime classifier launches training or
changes checkpoints.

Initial validation selection was `DC_02_26` and `PHL_6150`; diagnostic test
tiles were `DC_03_26`, `NYC_00735`, `PHL_3431`. The displayed DC scene is part
of the official test split and was already inspected visually, so this small
sample must not be described as an independent, city-held-out benchmark.
The supplied metric-AGL rule uses 2 m as a candidate heuristic, not botanical
truth. Crops can be tall and real trees can be shorter. Relative/unknown
heights never enable it. The default scene's legacy metadata was corrected
only after fresh inference reproduced every native float32 height exactly
using the recorded checkpoint and displayed RGB. Its `stats.json` records
the checkpoint, optical and native-raster hashes. Those samples are predicted
AGL in metres, not surveyed terrain; the original rasters stay unchanged
and GSD remains unknown.

The frozen policy produced these **small-subset diagnostics**, with predicted
AGL rather than ground-truth height:

| Test subset, 3 tiles | Canopy precision | Recall | IoU |
|---|---|---|---|
| All vegetation treated as a tree proxy | 52.3% | 40.2% | 29.4% |
| Raw explicit tree class | 69.7% | 30.3% | 26.8% |
| Explicit tree evidence after AGL filtering, green | 76.1% | 29.3% | 26.8% |
| Green plus uncertain raised vegetation, amber | 71.8% | 37.6% | 32.8% |

The two validation tiles gave 63.8% combined-candidate IoU, but the three test
tiles gave only 32.8%. `NYC_00735` leaf-off forest recall was just 1.45%;
this is a substantial remaining model failure, not a rendering defect.
The displayed, differently encoded DC image scored 61.1% combined-candidate
IoU, compared with 50.5% for its raw tree class, and yielded 26 unverified
treetop candidates. Do not generalize that single scene's result or count.
Full per-tile counts and content hashes are written by the diagnostic CLI.

For future authorized training, retain real tree versus low-vegetation
supervision, include leaf-off examples, and inspect per-city tree IoU,
precision/recall, boundary F1 and shadow errors. Existing building/road
promotion criteria do not certify tree quality or a transformer joint head.
Do not tune on test CLS, use CLS to generate runtime detections, or approve
individual-tree counts from semantic masks alone.

## Local regressions

```bash
PYTHONPATH=tests python -m unittest test_semantic_training test_model_gate test_tree_detection test_tree_streaming -v
```

These tests use local synthetic fixtures and tiny gradient steps, not a real
training job. The initial shadow-sensitivity experiment remains a diagnostic,
not a fabricated accuracy score or permission to deploy untested weights.
