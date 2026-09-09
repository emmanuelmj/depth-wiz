# Local semantic model

The object-aware view uses a small OpenEarthMap U-Net, separately from the
height-estimation model. It classifies the input image; it does not supply
metric heights or infer hidden facades.

## Artifact and licensing

- Weights: [`odil111/unet-fine-tuned-on-openearthmap`](https://huggingface.co/odil111/unet-fine-tuned-on-openearthmap).
- Immutable revision: `8a27bd0d493177a96df1254570150cef9dfeaa9d`.
- Source file: `unet_sem_seg_2024-05-07--05-45-34/unet_sem_seg_checkpoint_epoch40.pt`.
- Source SHA-256: `bdee2361b15a46d6098cd63f830f1cab793fabf3d3c6f213ec5a019afe217187`.
- Source size: 93,343,718 bytes, including optimizer state.
- The pinned model card declares **MIT for the weights**. The author's GitHub
  implementation has no declared license; it is not vendored here. Our adapter
  independently implements the standard U-Net architecture.
- Architecture: 3-channel input, double-convolution widths 32/64/128/256/512,
  four transposed-convolution decoder stages, 9 output classes, 7,766,249
  trainable parameters.

Preprocessing and class IDs were checked against the author's published
[`Land-Cover-Classification`](https://github.com/odil-T/Land-Cover-Classification/tree/4280dc485fbc5eb7c6de6c187dd38be675f67281)
training/inference specification. Concatenation order and state shapes were
also verified against the downloaded tensors.

## Install and enable

From the application root, using its Python environment:

```bash
python -m backend.utils.prepare_semantic_model
python -m backend.utils.prepare_semantic_model --check
```

The explicit setup command downloads only the pinned public weight artifact,
checks its size/SHA-256, loads with `weights_only=True` on PyTorch >= 2.6, and
converts tensors to safetensors. The runtime reads only the safetensors artifact
and checks its configured checksum and exact tensor shapes. Neither setup nor
inference uploads any source imagery.

```bash
DEPTHWIZARD_SEMANTIC_MODEL_DIR=checkpoints/semantic \
DEPTHWIZARD_SEMANTIC_ENABLE_INFERENCE=1 \
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

Set `device` in `semantic_config.json` to `cuda` only on a backend machine with
CUDA. The browser GPU used for rendering is independent of the backend device.
Missing/unapproved models produce a visible error, not fabricated geometry.
The raw height surface remains available as an explicitly selected diagnostic.

## Exact input/output interpretation

RGB values are divided by 255, without ImageNet normalization. The longest
dimension is resized to 1024 using OpenCV Lanczos4, preserving aspect ratio;
black center padding fills the remaining dimension. Labels and confidence are
un-padded and mapped back to source pixels with nearest-neighbor sampling.

| Raw class | Meaning | Reconstruction category |
|---|---|---|
| 0 | Background | Unknown |
| 1 | Bareland | Ground |
| 2 | Rangeland | Vegetation |
| 3 | Developed space | Ground, not automatically road |
| 4 | Road | Road |
| 5 | Tree | Tree, retained separately from other vegetation |
| 6 | Water | Water |
| 7 | Agriculture | Vegetation |
| 8 | Building | Building |

The default class-confidence threshold is 0.65. These are model probabilities,
not calibrated accuracy scores. Unknown/low-confidence pixels remain unchanged.
The model can merge nearby buildings or confuse roads/vegetation, especially
outside its training domain. Roof fitting regularizes the existing height
prediction within detected footprints; it does not validate that prediction
against surveyed elevations.

The canonical runtime IDs retain `unknown=0`, `building=1`, `road=2`,
`vegetation=3`, `ground=4`, `water=5` and append `tree=6`. This does not change
the nine-channel checkpoint. The exact reviewed legacy U-Net mapping is
upgraded in memory to preserve its raw tree channel; older arbitrary offline
vegetation-only masks cannot be reverse-split and report tree identification
as unavailable. The adapter version invalidates older derived caches.

Tree identification uses this separate class rather than treating all grass,
rangeland and agriculture as trees. Explicit metric AGL can reject low
tree-labelled pixels and flag raised generic vegetation as *possible* canopy.
Relative heights or a DSM alone do not enable a metre-based filter. Leaf-off
forest, shadows and domain shifts remain model-quality limitations; exposing
a class does not improve the learned weights.
