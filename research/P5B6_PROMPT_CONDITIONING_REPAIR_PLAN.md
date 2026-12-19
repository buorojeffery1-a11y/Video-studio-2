# P5-B6 Prompt Conditioning Repair Plan

Status: research plan only. No additional training is authorized or started by this document.

## Evidence from the current inference benchmark

Workflow: https://github.com/buorojeffery1-a11y/Video-studio-2/actions/runs/50446885835

The deterministic seed-17 benchmark rendered four prompts (8 frames, 32x32, 4 fps):

| Prompt | Unknown-token ratio | Mean adjacent-frame absolute difference |
|---|---:|---:|
| An object moves left. | 0.40 | 0.001576 |
| An object moves right. | 0.40 | 0.001600 |
| An object moves up. | 0.40 | 0.001573 |
| An object stays still. | 0.80 | 0.001589 |

All outputs had a unique-frame ratio of 1.0, but adjacent-frame differences were very small. Pairwise whole-video absolute differences ranged from 0.001712 to 0.002403. These pixel statistics are diagnostic only; they do not measure semantic correctness.

The tokenizer is intentionally fitted on training captions only. Unknown words are mapped to ID 1. The benchmark therefore exposed a real limitation: common inference words such as "an", "object", "stays", and "still" are not represented by the fitted vocabulary.

## Proposed repair

1. Keep the current P5-B4 and P5-B6 checkpoints immutable as baselines.
2. Build a deterministic, train-split-only caption augmentation stage. For each eligible training track, derive coarse movement labels from its normalized trajectory (left/right/up/down/diagonal/near-stationary) using documented thresholds.
3. Add a small set of natural-language templates for those labels (for example, "the object moves left" and "a subject travels toward the right"). Pair every generated caption only with the trajectory from which its label was derived.
4. Fit a new tokenizer on the augmented training captions only. Never include validation captions or validation-derived labels in vocabulary fitting or augmentation.
5. Train a separate candidate checkpoint. Do not overwrite either baseline. Preserve the same official validation split and test-split isolation.
6. Evaluate the candidate with the same four direction/stationary prompts plus a broader held-out prompt set. Compare trajectory direction, endpoint displacement, stationary drift, frame diversity, and prompt-to-prompt sensitivity. Pixel difference alone is not a success metric.

## Proposed acceptance gates

These are proposed research gates, not claims that the current model meets them:

- Zero unknown tokens for the controlled direction/stationary evaluation vocabulary.
- Predicted trajectory direction agrees with the requested direction on a predeclared majority of held-out examples.
- Stationary prompts produce materially lower trajectory displacement than moving prompts.
- Opposite-direction prompts produce opposite signed horizontal displacement.
- No validation/test leakage; all augmentation and tokenizer fitting trace back only to training examples.
- Candidate results are reported beside the unchanged baseline, including failures and confidence limitations.

## Safety and reproducibility

- This plan does not start training, download new datasets, or change production inference.
- Any future training run must have an explicit bounded approval, a fixed seed, a maximum optimizer-step budget, a named dataset split, and an artifact/report output.
- No claim of production-quality text-to-video generation is justified by the current 32x32, two-second preview.
