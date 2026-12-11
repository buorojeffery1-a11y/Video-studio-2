# Phase 4 P4-B4 — Decoder Upsampling Ablation Results

Date: 2026-12-11

## Scope

Compared the original three-stage stride-2 `Conv2DTranspose` decoder against nearest-neighbour `UpSampling2D` followed by 3×3 `Conv2D` blocks.

The experiment used two matched seeds (20261230 and 20261231), the same MOVi-A clip-disjoint data split, 96×96 resolution, input representation, original P4-B reconstruction loss (L1 + 0.1 image-gradient L1), AdamW settings, batch size 8, and four-epoch budget. Each run evaluated 768 held-out test frames.

No original P4-B source file or checkpoint was changed. No P4-D or Phase 5 work was started.

## Workflow

- Run: [GitHub Actions 48788417027](https://github.com/buorojeffery1-a11y/Video-studio-2/actions/runs/48788417027)
- Implementation commit: [205614ba589a79e2ee7b4939af632bae47fbd964](https://github.com/buorojeffery1-a11y/Video-studio-2/commit/205614ba589a79e2ee7b4939af632bae47fbd964)
- All four jobs completed successfully; each trained four epochs and uploaded a checkpoint, metrics, history, and preview images.
- Artifact IDs: transpose seed 20261230 `16524599880`; transpose seed 20261231 `16525117109`; resize-conv seed 20261230 `16525765336`; resize-conv seed 20261231 `16523889865`.

## Held-out test results

| Metric | Original transpose decoder (mean) | Resize + conv (mean) | Better |
|---|---:|---:|---|
| MAE ↓ | **0.021247** | 0.024095 | Original |
| PSNR ↑ | **26.310 dB** | 25.023 dB | Original |
| SSIM ↑ | **0.865685** | 0.858756 | Original |
| Improvement vs constant-colour baseline | **53.94%** | 47.76% | Original |
| Parameters | 394,083 | 437,939 | Original is smaller |

The resize-convolution model has 43,856 additional parameters (+11.13%) and lower reported test quality on both matched seeds.

### Per-seed test results

| Seed | Decoder | MAE ↓ | PSNR ↑ | SSIM ↑ |
|---|---|---:|---:|---:|
| 20261230 | Original transpose | 0.021370 | 26.141 | 0.865457 |
| 20261230 | Resize + conv | 0.025750 | 24.100 | 0.854713 |
| 20261231 | Original transpose | 0.021124 | 26.480 | 0.865913 |
| 20261231 | Resize + conv | 0.022440 | 25.947 | 0.862798 |

The original decoder wins all three metrics for each seed. This is a consistent negative result for this particular resize-convolution implementation and four-epoch setup.

## Training-curve observations

Training MAE continued to fall for both decoder variants through epoch 4. Validation MAE was recorded at epochs 1 and 3 (zero-indexed epochs 0 and 2 in the CSV). At the later recorded validation point, the original decoder was better for both seeds:

- Seed 20261230: original 0.022920 vs resize-conv 0.026432.
- Seed 20261231: original 0.022845 vs resize-conv 0.024184.

The resize-convolution model's training MAE was not consistently worse; its weaker validation and test results suggest the problem is not simply failure to fit the training set. However, only two validation checkpoints and two seeds are available, so this is not a diagnosis of the cause.

## Interpretation and limitations

1. The proposed resize-convolution replacement did not improve held-out image reconstruction in this controlled comparison.
2. It also increased model size and took longer in these runs (mean reported runtime about 587 seconds vs 516 seconds for the original decoder). Runtime can vary with shared CPU runner conditions.
3. This does not prove transposed convolution is universally better, nor does it establish the source of any visual checkerboard artifact. It only rejects this tested replacement under the current small model, dataset, and training budget.
4. The experiment is synthetic MOVi-A only, at 96×96. It has no text prompts, reference-photo identity conditioning, real-world image evaluation, or video-sequence consistency test.
5. The preview files were uploaded as artifacts, but this report makes no claim of a human visual review.

## Decision

**Keep the original P4-B transpose-convolution checkpoint as the official Phase 4 reference. Do not promote the P4-B4 resize-convolution checkpoints.**

Do not start another training run or P4-D based only on this result. The next step should be a design review of the image-quality bottleneck and evaluation plan, not an automatic architecture change. Any further experiment should be narrowly scoped, use matched seeds, retain the same held-out split, and include both numerical metrics and actual side-by-side preview inspection before a checkpoint is promoted.
