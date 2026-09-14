# Model checkpoints

Use an explicit persistent checkpoint path for serving. The current development
profile uses CHMv2-in3 with its trained joint GAMUS head; small byte-identical
configuration files are tracked under `serving/`. See the
[handoff](../ANTIGRAVITY_HANDOFF.md#5-model-identity-do-not-confuse-the-checkpoints)
for required hashes, licence conditions, setup and evaluation limitations.

The complete experimental bundle is published as
[model-chmv2-in3-v1](https://github.com/emmanuelmj/depth-wiz/releases/tag/model-chmv2-in3-v1).
It includes the unchanged checkpoint, both configs, DINOv3 licence, model card
and SHA256SUMS. Download with authenticated repository access:

```bash
gh release download model-chmv2-in3-v1 --repo emmanuelmj/depth-wiz --dir checkpoints/chmv2-in3
(cd checkpoints/chmv2-in3 && sha256sum --check SHA256SUMS)
```

The downloaded directory is ignored by Git. See
[the model card](serving/MODEL_CARD.md) for serving that bundle and its explicit
evaluation limitations. The release does not replace a running model or
approve its accuracy.

The original release model card predates the completed frozen AGL evaluation.
Current measured results are recorded separately in
[`training/evaluation/chmv2-in3-gamus30.json`](../training/evaluation/chmv2-in3-gamus30.json).
The release assets and their checksums remain unchanged; the measured building
errors and lack of deployment approval must not be hidden.

```
checkpoints/chmv2-in3-best.pt             # authorized weights, not included
checkpoints/serving/chmv2-config.json     # explicit local architecture
checkpoints/serving/joint-semantic-config.json
```

Generic discovery can select the newest available checkpoint when no explicit
file is configured. Do not rely on that behavior for a hash-bound serving
profile. Training checkpoints contain weights and training arguments and load via
`backend/ml` (vendored from the training repo). Overrides: `DEPTHWIZARD_CKPT=/path/to/file.pt`,
`DEPTHWIZARD_CKPT_DIR=...`, or `DEPTHWIZARD_CKPT_URL=https://...` (downloaded once).

An explicit `DEPTHWIZARD_CKPT` must point to an existing file. A missing path does
not fall back to a different checkpoint or download, which could pair the wrong
architecture with the selected configuration or land-cover head. Use persistent
storage for serving weights rather than `/tmp`, and restart the backend after
correcting a failed model configuration.

`GET /api/engine/status` shows what got loaded and on which device. Without PyTorch or a checkpoint the backend still
serves already prepared scenes, but optical-only uploads fail explicitly; no heuristic height surface is substituted.

The vendored runtime supports checkpoints with the optional shared land-cover
head. The default remains height-only inference plus the separate semantic
provider. Refresh the vendored code
through `scripts/sync_ml.sh`, not manual edits under `backend/ml`.

For a complete CHMv2 checkpoint, `DEPTHWIZARD_MODEL_CONFIG=/path/to/config.json`
explicitly constructs the built-in architecture from a local configuration,
then strictly loads every trained tensor. This avoids a second base-weight
download. The configuration must match the training architecture; matching
tensor shapes alone does not establish accuracy. Without this option the
existing pretrained-model loading path is unchanged.

Runtime metadata includes the checkpoint SHA-256, optional local configuration
SHA-256, and segmentation class count. `DEPTHWIZARD_CPU_THREADS` can explicitly
bound CPU inference threads (1-256) for an isolated evaluation or shared host.

## Explicit trained land-cover provider

Set `DEPTHWIZARD_SEMANTIC_PROVIDER=joint`,
`DEPTHWIZARD_SEMANTIC_ENABLE_INFERENCE=1`, and
`DEPTHWIZARD_JOINT_SEMANTIC_CONFIG` to a reviewed project-local JSON file to use
the trained seven-class head. The configuration uses the existing version-1
semantic model/licence fields, `architecture: "HeightNetJoint"`, exact model
revision/checkpoint SHA-256, optional `model_config_sha256`,
`expected_seg_classes: 7`, and `confidence_threshold` (normally 0.65).
Its raw class map is:

```json
{"0":"unknown","1":"ground","2":"vegetation","3":"building","4":"water","5":"road","6":"tree"}
```

New optical-only uploads produce height, labels and confidence together.
Their bounded NumPy mask files are bound to RGB, AGL, checkpoint and
configuration hashes in `stats.json`; reconstruction reuses them rather than
running another model. Cached masks do not require loading the checkpoint.
Existing scenes without matching saved masks run the explicitly selected head
once, retaining their original heights. Mismatched weights, untrained heads,
invalid probabilities and corrupted saved masks fail explicitly, without
switching to the old U-Net or a heuristic.

The remote height-only endpoint cannot satisfy this contract and is rejected
when joint mode is selected. `separate` retains the existing U-Net/verified
offline-mask path. Model class probabilities are not accuracy guarantees; an
operator-reviewed configuration is not a clean/shadow quality-promotion report.
