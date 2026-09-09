# DepthWizard CHMv2-in3

Experimental joint height and land-cover checkpoint, model bundle v1.

This bundle preserves the exact trained checkpoint used by the DepthWizard
development runtime. It does not retrain, quantize, repackage tensor weights,
or replace the currently running model.

## Identity

| Property | Value |
|---|---|
| Release tag | `model-chmv2-in3-v1` |
| Repository | `emmanuelmj/depth-wiz` (private, repository access required) |
| Checkpoint | `chmv2-in3-best.pt` |
| Checkpoint size | 674,481,952 bytes |
| Checkpoint SHA-256 | `24db1faca8c3cecfb9d3eec08226ed81c4f32b9aa5b75d793fd1fc8ae1cfb93d` |
| Architecture configuration SHA-256 | `07d888c4c13d7be3be4ed304aef11807662a7f92ef6fc1f468c1d899563c6bdc` |
| Joint provider configuration SHA-256 | `1870a679805018023c44ae252a673ac39716e84b234ccc79e9c43741f7efd2cc` |
| Architecture | CHMv2 / DINOv3 ViT-L/16 with a trained seven-class shared head |
| Training arguments | `model=chmv2`, `seg_classes=7`, `height_scale=3.0` |
| Compatible app runtime snapshot | `87a4d126f9ff697a9774096ddc72a61d241046bb` |
| Outputs | Estimated metric AGL and aligned GAMUS class probabilities |

The internal `height_scale` argument belongs to model inference. It is not the
viewer's reversible 2x building display factor.

The checkpoint did not embed its original architecture configuration. The
included explicit built-in CHMv2 configuration is the one used in the current
runtime and strictly matches its tensor keys/shapes. That is a compatibility
observation, not proof of height accuracy.

## Bundle contents

| Asset | Purpose |
|---|---|
| `chmv2-in3-best.pt` | Original trained state, arguments and training-selection metadata |
| `chmv2-config.json` | Byte-matched explicit local architecture profile |
| `joint-semantic-config.json` | Checkpoint/configuration-bound seven-class provider profile |
| `DINOv3-LICENSE.md` | Full applicable upstream DINOv3 licence |
| `MODEL_CARD.md` | Identity, usage, provenance and limitations |
| `SHA256SUMS` | SHA-256 digests of the five other assets |

The checkpoint contains training-selection metrics. Do not relabel those as
an independent held-out evaluation of this deployment.

## Download and verify

Authenticate GitHub CLI securely with an account that can access the private
repository. Do not put tokens in remote URLs, scripts or shell history.
Run from the `depth-wiz` application checkout:

```bash
gh release download model-chmv2-in3-v1 \
  --repo emmanuelmj/depth-wiz \
  --dir checkpoints/chmv2-in3

cd checkpoints/chmv2-in3
sha256sum --check SHA256SUMS
cd ../..
```

Use a new destination directory. Do not overwrite an existing serving bundle
without separately reviewing its model/configuration identities.

On PowerShell, after downloading, validate every file:

```powershell
Push-Location checkpoints/chmv2-in3
Get-Content SHA256SUMS | ForEach-Object {
  $expected, $name = $_ -split '\s+', 2
  $actual = (Get-FileHash -Algorithm SHA256 $name).Hash.ToLowerInvariant()
  if ($actual -ne $expected) { throw "Checksum mismatch: $name" }
}
Pop-Location
```

## Select the bundle explicitly

The recorded development runtime used Python 3.11, PyTorch 2.14.0+cpu and
Transformers 5.16.1. A generic older Transformers installation is not proof
of CHMv2 compatibility. Consult the application's dependency/runbook guidance
before starting a fresh environment.

```bash
export DEPTHWIZARD_CKPT="$PWD/checkpoints/chmv2-in3/chmv2-in3-best.pt"
export DEPTHWIZARD_MODEL_CONFIG="$PWD/checkpoints/chmv2-in3/chmv2-config.json"
export DEPTHWIZARD_JOINT_SEMANTIC_CONFIG="$PWD/checkpoints/chmv2-in3/joint-semantic-config.json"
export DEPTHWIZARD_SEMANTIC_PROVIDER=joint
export DEPTHWIZARD_SEMANTIC_ENABLE_INFERENCE=1
export DEPTHWIZARD_CPU_THREADS=4
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

python -m uvicorn backend.main:app --host 127.0.0.1 --port 8010
```

On PowerShell, set the same variables through `$env:NAME`. Resolve model and
configuration paths with `Resolve-Path`, as shown in `ANTIGRAVITY_HANDOFF.md`.
Restart a failed model process after correcting its configuration.

`GET /api/engine/status` warms the model and exposes its identity. Confirm
checkpoint/configuration hashes, trained class count and device before upload.
A missing or mismatched file must fail, not fall back to another architecture.

## Taxonomy

The raw shared head predicts GAMUS labels:

```text
0 others
1 ground
2 low vegetation
3 building
4 water
5 road
6 tree
```

The application maps these to its own canonical class ordering. GOLD GAMUS
class zero is valid ground truth. Neither low vegetation nor a high estimated
height alone establishes a tree instance. Model probabilities are not calibrated
accuracy guarantees.

## Evaluation and intended use

Use for experimental, source-labelled monocular AGL reconstruction and joint
land-cover visualization. Current CHMv2-in3 held-out metric AGL MAE/RMSE is
still outstanding in this application.

A small current-model semantic diagnostic exists, but is not a height
evaluation and did not meet the semantic promotion gate. The previously
reported 2.11 m MAE / 4.53 m RMSE belongs to an older ViT-B checkpoint on
30 GAMUS test tiles, not this checkpoint.

Inputs without georeferencing do not recover absolute terrain elevation.
Coarse-reference DSM fusion is not surveyed truth. Fitted buildings and
canopy anatomy are display approximations; model outputs do not establish a
complete building/tree inventory or hidden geometry.

Training used GAMUS through the DepthWizard training pipeline. Foundation
pretraining overlap, geographic generalization, shadow robustness and
absolute DSM accuracy have not been independently established for this
release. See the handoff for frozen evaluation identifiers and the required
calibration/evaluation separation.

## Attribution and licence

Built using Meta DINOv3 and CHMv2, fine-tuned in the DepthWizard GAMUS pipeline.
The trained derivative is distributed subject to the included
`DINOv3-LICENSE.md` (August 19, 2025), not under an assumed MIT weight licence.
Retain that agreement when redistributing this bundle and acknowledge the
upstream materials in research publications. Dataset and other upstream
component terms remain applicable.

This experimental release is not a model-quality promotion or an endorsement
by Meta, ISRO, the dataset authors, or any surveying authority.
