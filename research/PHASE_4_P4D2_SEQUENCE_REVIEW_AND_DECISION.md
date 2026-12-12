# Phase 4 P4-D2 Sequence Review and Decision

## Status

P4-D2 review completed from the P4-D1 inference-only artifact. No training was performed and no checkpoint or model code was changed.

- P4-D1 workflow: https://github.com/buorojeffery1-a11y/Video-studio-2/actions/runs/48958789942
- Frozen checkpoint: P4-C5 SSIM-detail seed 20261231
- Checkpoint SHA-256: `0daa966c3871ea14582eddab12c3442ef9519e11b8f92ea6b803692dbda8a153`
- Four held-out synthetic MOVi-A validation clips; 24 frames each; 96 generated frames total; 96x96 RGB.
- Frames were generated independently from per-frame scene layout and appearance inputs. No temporal state, recurrent module, or previous generated frame was supplied to the generator.

## Per-clip image metrics

| Clip | Objects | Mean MAE (lower) | Mean PSNR dB (higher) | Mean SSIM (higher) |
|---|---:|---:|---:|---:|
| 0 | 3 | 0.00909 | 32.67 | 0.9496 |
| 1 | 9 | 0.01347 | 30.46 | 0.9282 |
| 2 | 4 | 0.01267 | 32.39 | 0.9280 |
| 3 | 3 | 0.00969 | 34.77 | 0.9627 |

Across the four clips, the unweighted clip-average is MAE 0.01123, PSNR 32.57 dB, SSIM 0.9421. These are synthetic held-out-scene reconstruction metrics, not a measure of prompt-following, photorealism, or real-world generalization.

## Temporal diagnostics

| Clip | Generated stable-region frame delta | Target stable-region frame delta | Stable-region delta error | Instance mean-colour delta error |
|---|---:|---:|---:|---:|
| 0 | 0.00168 | 0.00107 | 0.00177 | 0.02453 |
| 1 | 0.00286 | 0.00172 | 0.00256 | 0.01501 |
| 2 | 0.00200 | 0.00155 | 0.00203 | 0.00588 |
| 3 | 0.00101 | 0.00088 | 0.00113 | 0.00613 |

The unweighted mean generated stable-region delta is approximately 0.00189, versus 0.00131 in the target sequences (about 1.45x). This is a diagnostic proxy, not a validated perceptual flicker metric. The stable-region delta error is non-zero in all four clips. Per-instance mean-colour delta error also varies substantially by clip.

The repeated-previous-generated-frame baseline MAE was 0.01232, 0.01795, 0.01474, and 0.01016 for clips 0–3 respectively. The generator's per-clip image MAE is lower than these values, but this comparison is not a temporal-quality score and does not establish that generated motion is correct.

## Interpretation

1. P4-C5 can reconstruct held-out synthetic scene frames with useful pixel-level and structural similarity.
2. The current generator is frame-independent. It has no mechanism to coordinate appearance across time.
3. Stable regions change more than they do in the target sequences in all four tested clips, indicating a measurable temporal-stability gap.
4. The evidence is limited to four fixed synthetic validation clips at 96x96. It does not demonstrate performance on real footage, text prompts, reference photographs, or longer generated videos.
5. P4-D1's numerical outputs are diagnostics. Contact sheets and GIFs are included in the workflow artifact for human visual inspection; this report does not treat the metrics alone as proof of visual smoothness.

## Decision

**Recommend preparing a narrowly scoped P4-D3 temporal-conditioning experiment, but do not start training until the user explicitly approves it.**

A suitable proposal should:
- Preserve the P4-C5 checkpoint as the frozen control.
- Use the same data split and a small, CPU-conscious run.
- Compare a frame-independent control against a temporal-conditioned variant with matched seeds.
- Condition on adjacent-frame scene/layout information (and, if feasible, prior generated-frame context) so the model has a signal from which to learn temporal continuity.
- Evaluate image quality and temporal stability separately, including stable-region change, per-instance colour-change consistency, and sequence visualizations.
- Keep the experiment small and reversible; do not replace P4-C5 unless matched-seed results show a repeatable improvement without a meaningful image-quality regression.

P4-D3 would still be synthetic-data research. It would not add text understanding, arbitrary reference-image conditioning, or guarantee photorealistic video generation. Those remain later goals, not current capabilities.

## Phase gate

- P4-D0 data alignment audit: PASS.
- P4-D1 inference-only sequence baseline: PASS.
- P4-D2 sequence review and experiment recommendation: COMPLETE.
- P4-D3 temporal-conditioning training: NOT STARTED; explicit user approval required.
