# Phase 4 P4-B5 — Training Duration Ablation Results

Date: 2026-12-11

## Summary

P4-B5 completed successfully. Four CPU jobs compared the unchanged original P4-B scene-to-RGB U-Net and reconstruction loss at 4 versus 12 epochs, using matched seeds 20261230 and 20261231.

- Workflow run: https://github.com/buorojeffery1-a11y/Video-studio-2/actions/runs/48791064737
- Workflow commit: `74afd7809befb3faec3e7bf41e44d20e1a875146`
- All four jobs succeeded; all four completed their requested epochs.
- No source architecture, data split, optimizer, batch-size, or loss changes were made.
- Original P4-B checkpoint was not overwritten.

## Configuration

- Model: original `p4b_layout_to_rgb_unet`, 394,083 parameters.
- Input: 10 per-clip instance-mask channels + normalized depth + depth-valid mask.
- Output: 96×96 RGB.
- Dataset: synthetic Kubric MOVi-A.
- Split: 256 train clips, 32 validation clips, 32 test clips; 768 held-out test frames.
- Optimizer: AdamW, learning rate 0.0001.
- Batch size: 8.
- Loss: L1 + 0.1 image-gradient L1.
- Seeds: 20261230 and 20261231.
- Only variable: requested training duration (4 vs 12 epochs).

## Per-seed test results

| Seed | Epochs | MAE ↓ | PSNR ↑ | SSIM ↑ | Improvement vs constant baseline |
|---|---:|---:|---:|---:|---:|
| 20261230 | 4 | 0.02161883 | 26.0217 dB | 0.864781 | 53.13% |
| 20261230 | 12 | 0.01931007 | 27.0177 dB | 0.877440 | 58.14% |
| 20261231 | 4 | 0.02123080 | 26.4003 dB | 0.864768 | 53.97% |
| 20261231 | 12 | 0.01939671 | 27.1209 dB | 0.878855 | 57.95% |

## Mean results

| Metric | 4 epochs | 12 epochs | Change |
|---|---:|---:|---:|
| MAE ↓ | 0.02142481 | 0.01935339 | 9.67% lower |
| PSNR ↑ | 26.2110 dB | 27.0693 dB | +0.8583 dB |
| SSIM ↑ | 0.864774 | 0.878147 | +0.013373 |
| Improvement vs constant baseline | 53.55% | 58.04% | +4.49 percentage points |

All three image metrics improved for both matched seeds. This is consistent evidence that the longer schedule helped this specific model and synthetic dataset under this configuration. It is still a small two-seed experiment, not proof of broad generalization.

## Training curves and runtime notes

Both 12-epoch jobs completed all 12 epochs. Validation MAE generally improved over the schedule. Seed 20261230 had a temporary validation spike at epoch 8 (validation MAE about 0.03538) before improving again at epoch 10 (about 0.02089). Seed 20261231's validation MAE improved at each recorded validation point, from about 0.02578 to 0.02125.

Reported elapsed training times varied substantially between CPU jobs: 4-epoch runs took about 290 and 857 seconds; 12-epoch runs took about 1,357 and 1,510 seconds. Runtime is therefore noisy and should not be treated as a stable speed benchmark.

## Interpretation and decision

**Result: positive for training duration.** The 12-epoch schedule produced lower held-out MAE, higher PSNR and higher SSIM on both matched seeds. Keep the 12-epoch configuration as the stronger P4-B training candidate for further evaluation.

**Do not declare Phase 4 complete yet.** Previous structural evaluations found weak generated object boundaries and contrast compared with target images. P4-B5 measured general pixel reconstruction quality; it did not prove improved semantic mask adherence, depth ordering, sequence consistency, or real-world image quality.

The previews were saved in the four workflow artifacts but were not part of this numeric comparison. The 12-epoch checkpoints should next receive visual review and the same structural/mask-adherence evaluation used in P4-C3 before deciding whether to advance to P4-D. That follow-up evaluation requires a separate approval.

## Artifacts

- 4 epochs, seed 20261231: `16526163930`
- 4 epochs, seed 20261230: `16526972601`
- 12 epochs, seed 20261230: `16527276514`
- 12 epochs, seed 20261231: `16527591621`

Artifacts expire 2027-01-10.

## Scope limitations

This experiment remains a 96×96 conditional layout/depth-to-RGB synthesis task on synthetic MOVi-A. It does not add text-prompt understanding, arbitrary text-to-image generation, reference-image identity conditioning, video generation, or real-world data validation.
