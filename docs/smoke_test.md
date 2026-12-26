# DenseNet-121 RMPS Encoder — GPU Smoke Test Report

**Date:** 2026-12-06
**Script:** `outputs/models/rmps/nio_densenet121_v1/_gpu_smoke_test.py`
**Config:** `configs/rmps_densenet121.yaml`
**Raw output:** `outputs/models/rmps/nio_densenet121_v1/gpu_smoke_test_report.json`

## Purpose

Verify that the DenseNet-121 RMPS encoder (Phase 3 / Experiment 4) builds, runs a
forward pass, and backpropagates correctly on real GPU hardware, for both Stage A
(frozen backbone) and Stage B (partial fine-tuning of `denseblock4`), before any
real training is started.

This is a **read/inference + one backward pass only** check. No optimizer step was
taken (`optimizer.step()` was never called), no full training loop ran, and no
model checkpoint was written.

## Environment

| Item | Value |
|---|---|
| GPU | NVIDIA GeForce RTX 3050 Laptop GPU |
| VRAM | 4.294 GB |
| PyTorch | 2.6.0+cu124 |
| torchvision | 0.21.0+cpu |
| Batch size | 2 (deliberately small — 4 DenseNet-121 backbones in Stage A on a 4.29 GB laptop GPU) |
| Input shape | `[2, 8, 4, 128, 128]` (batch, seq_len=8, 4 modalities, 128×128) |

## Results

### Stage A — frozen backbone + trainable 1024→64 projection

| Metric | Value |
|---|---|
| Runtime | 9.37 s |
| Peak GPU memory | 182.37 MB |
| Loss value | 0.00535 |
| Projection gradients finite | ✅ true |
| Downstream RMPS gradients finite | ✅ true |
| Frozen DenseNet params checked | 1,448 |
| Frozen params confirmed to have no gradient | ✅ true |
| Trainable params (Stage A) | 533,697 of 28,336,577 total |

### Stage B — + partial fine-tuning of `denseblock4`

| Metric | Value |
|---|---|
| Runtime | 6.97 s |
| Peak GPU memory | 320.84 MB |
| Loss value | 0.00505 |
| Projection gradients finite | ✅ true |
| Downstream RMPS gradients finite | ✅ true |
| `denseblock4` gradients finite | ✅ true |
| Trainable params (Stage B) | 9,174,209 total |

Stage B optimizer groups:

| Group | Learning rate | Params |
|---|---|---|
| `densenet_denseblock4` | 1e-5 | 8,640,512 |
| `projection_and_downstream` | 1e-4 | 533,697 |

## Verdict

**Pass.** Both stages build, run forward + backward cleanly, produce finite
gradients where expected, and correctly freeze/unfreeze the intended DenseNet
parameters. The setup is confirmed working on this GPU within its 4.3 GB VRAM
budget.

## Status / Next steps

- Smoke test: done, passing.
- Actual training run: **not started**. No checkpoint exists for this experiment
  yet (`outputs/models/rmps/nio_densenet121_v1/` only contains the smoke test
  script and this report's JSON).
- Stage B training is still gated behind an explicit override
  (`model.densenet_stage=B`) per the experiment brief — it is not auto-started.
- Recommended next step: kick off real Stage A training via `src/rmps/train.py`
  with `configs/rmps_densenet121.yaml`.
