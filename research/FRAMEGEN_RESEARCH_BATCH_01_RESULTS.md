# FrameGen Research Batch 01 — Results

Date: 2026-12-10

## Execution

All 12 GitHub Actions matrix jobs completed successfully. Workflow run: https://github.com/buorojeffery1-a11y/Video-studio-2/actions/runs/48507259640

Each configuration was run with paired seeds 20261218 and 20261219 on the fixed Kubric MOVi-A export (96×96 RGB, 256 train / 32 validation / 32 test clips). Metrics below are held-out test metrics averaged over the two seeds.

## Results

| Configuration | Mean improvement vs repeat-last-frame | Mean MAE | Mean PSNR |
|---|---:|---:|---:|
| Baseline, history 2 / horizon 3, 6k steps | 14.90% | 0.013281 | 29.24 dB |
| Extended training, history 2 / horizon 3, 12k steps | 20.01% | 0.012483 | 29.75 dB |
| History 4 / horizon 3, 6k steps | 10.68% | 0.012991 | 29.54 dB |
| History 2 / horizon 5, 6k steps | 16.78% | 0.015967 | 27.79 dB |
| History 4 / horizon 5, 6k steps | 10.74% | 0.016014 | 27.86 dB |
| Smaller batch 2, history 2 / horizon 3, 6k steps | 10.86% | 0.013912 | 29.13 dB |

## Seed-level results

| Configuration | Seed 20261218 | Seed 20261219 |
|---|---:|---:|
| Baseline | 11.15% | 18.66% |
| Extended training | 21.76% | 18.26% |
| History 4 / horizon 3 | 10.71% | 10.66% |
| History 2 / horizon 5 | 17.18% | 16.38% |
| History 4 / horizon 5 | 11.30% | 10.17% |
| Smaller batch | 9.71% | 12.01% |

## Interpretation

- The 12k-step setting had the highest mean improvement (20.01%) among this batch. Its paired-seed results are promising but not conclusive: it beat baseline at seed 20261218 but was slightly below baseline at seed 20261219.
- History 4 / horizon 3 was highly consistent across the two seeds, but did not outperform the baseline on relative improvement.
- History 2 / horizon 5 consistently improved over its repeat-last-frame baseline at all five horizons except the first horizon, where the baseline was slightly better. Do not interpret the aggregate score as uniform improvement at every future step.
- Smaller batch underperformed the baseline on average.
- Comparisons across different history/horizon settings are not direct quality rankings because their evaluation sequence counts and prediction tasks differ.

## Limitations

- The test set contains 32 held-out clips from one synthetic MOVi-A dataset family; the evaluation reports aggregate frame sequences from those clips, not independent real-world videos.
- Two seeds per setting are insufficient for strong statistical claims.
- This is autoregressive future RGB-frame prediction, not a text-to-video generator.
- Review Kubric/MOVi-A licensing before redistributing datasets or using the trained checkpoints commercially.

## Next step

Batch 02 repeats all six configurations with new paired seeds 20261220 and 20261221 to test whether the findings reproduce.
