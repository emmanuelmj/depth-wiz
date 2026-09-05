# Model checkpoints

Drop a DepthWizard checkpoint here (any `*.pt`; the newest is used), e.g.

```
checkpoints/vitb-v1-best.pt      # Depth Anything V2 ViT-B fine-tuned on GAMUS: test RMSE 3.07 m, r 0.88, 85 % within 3 m
checkpoints/chmv2-v1-best.pt     # Meta CHMv2 (DINOv3-SAT ViT-L) fine-tune - needs `transformers` + HF access to the gated base model
```

They are the `<run>-best.pt` assets published by the training workflow (fp16 weights + training args) and load via
`backend/ml` (vendored from the training repo). Overrides: `DEPTHWIZARD_CKPT=/path/to/file.pt`,
`DEPTHWIZARD_CKPT_DIR=...`, or `DEPTHWIZARD_CKPT_URL=https://...` (downloaded once).

`GET /api/engine/status` shows what got loaded and on which device. Without PyTorch or a checkpoint the backend still
serves the 3D viewer from a heuristic texture engine, but every response is flagged `calibrated: false` /
`engine_used: heuristic-fallback` - never present those heights as measurements.
