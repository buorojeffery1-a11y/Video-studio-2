# P4-C5: SSIM-Aware Detail Preservation Proposal

## Purpose
Test one low-cost objective change aimed at the remaining softness in P4-C4 outputs. The current appearance-conditioned model has strong gains over the mask/depth-only control, but visual previews still show soft edges and limited local detail.

## Evidence motivating the test
- P4-C4 appearance conditioning substantially improved held-out MOVi-A reconstruction and mask-conditioned colour/boundary proxies.
- Both P4-C4 seeds show similar remaining blur in the visual previews.
- The P4-B reconstruction objective is global RGB L1 plus 0.1 image-gradient L1.
- Earlier experiments found that a resize-convolution decoder replacement and a region-colour/contrast-heavy objective did not provide a reliable overall improvement. Keep the successful P4-C4 architecture and appearance inputs unchanged.

## Hypothesis
Adding a modest structural-similarity term may encourage local structure and contrast to be preserved without changing the network, data, resolution, or appearance conditioning. This is a testable hypothesis, not a guaranteed sharpening method.

## Controlled comparison
Four CPU-only jobs:
- Control: unchanged P4-C4 objective, seeds 20261230 and 20261231.
- Treatment: existing objective plus a small SSIM loss term, same two seeds.

Treatment objective:
`L = L1 + 0.1 * gradient_L1 + 0.15 * (1 - mean_SSIM)`

Use TensorFlow's differentiable image SSIM operation on the existing 96x96 RGB predictions. Keep the original P4-C4 model architecture, 25-channel input construction, train-only category vocabularies, MOVi-A data split (256 train / 32 validation / 32 test), optimizer, learning rate, batch size 8, 12 epochs, and evaluation protocol unchanged.

## Evaluation
- Held-out MAE, PSNR and SSIM.
- Existing P4-C3 appearance-conditioned region-colour, boundary-edge and boundary-contrast proxies.
- Side-by-side previews from both matched seeds.
- Check training/validation curves for instability and compare wall-clock time.

## Decision rule
Do not promote the treatment based on one metric. Require both seeds to show a consistent visual improvement without a material deterioration in MAE/PSNR or instability. If the result is mixed, retain P4-C4 unchanged.

## CPU budget
Four small CPU jobs, max parallelism 2, same 12-epoch schedule as the successful P4-C4 run. No GPU, no larger model, no resolution increase, no broad hyperparameter sweep. Expect approximately the same order of runtime as the prior four-job P4-C4 comparison; actual runtime will vary by runner availability.

## Scope limits
This remains synthetic MOVi-A scene-to-RGB generation at 96x96. It does not add text-prompt understanding, reference-photo conditioning, photorealistic generalization, or temporal consistency. P4-C5 success would only justify a further Phase 4 review; it does not itself complete Phase 4 or authorize Phase 5.
