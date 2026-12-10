# FrameGen Research Batch 01

## Purpose

Run a reproducible CPU-only comparison using the existing autoregressive FrameGen trainer and the fixed MOVi-A sample. This batch is about controlled future-frame prediction experiments, not text-to-video generation.

## Fixed conditions

- Dataset: Kubric MOVi-A export using 256 train, 32 validation, and 32 held-out test clips.
- Resolution: 96 × 96 RGB.
- Model/trainer: buoron/scripts/train_movi_framegen_multiframe.py.
- Optimizer: AdamW, learning rate 0.0001, weight decay 1e-5.
- Loss: per-future-frame L1 plus 0.1 gradient loss, averaged across the rollout.
- Device: CPU.
- Paired random seeds: 20261218 and 20261219.
- Evaluation: validation and held-out test MAE, repeat-last-observed-frame baseline, improvement percentage, PSNR, and per-horizon MAE.

## Twelve-run matrix

Each configuration is run twice with the same two paired seeds.

| Configuration | History | Future frames | Steps | Batch |
|---|---:|---:|---:|---:|
| Baseline | 2 | 3 | 6,000 | 4 |
| Longer horizon | 2 | 5 | 6,000 | 4 |
| Longer history | 4 | 3 | 6,000 | 4 |
| Longer history + horizon | 4 | 5 | 6,000 | 4 |
| Extended training | 2 | 3 | 12,000 | 4 |
| Smaller batch | 2 | 3 | 6,000 | 2 |

## Analysis rules

1. Compare each configuration with the baseline at matching seed.
2. Report both seeds and their mean; also report the seed-to-seed spread.
3. Treat a change as promising only when it improves held-out test performance consistently and does not materially worsen later rollout horizons.
4. Do not select a winner using validation or training loss alone.
5. The 32-clip test set is small and comes from one synthetic dataset family. Results are preliminary and do not establish general video-generation ability.
6. Preserve each run's checkpoint, dataset summary, validation metrics, and test metrics as a separate artifact.

## Explicitly deferred

Text conditioning and object-identity/appearance consistency are not included in this batch. The current FrameGen trainer consumes RGB frame sequences only; it has no text-conditioning interface or segmentation/mask loss. Those experiments need real conditioning inputs, a defined architecture change, and dedicated evaluation before they can be responsibly launched.
