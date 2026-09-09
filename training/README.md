# Shadow-robust training and model gates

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
