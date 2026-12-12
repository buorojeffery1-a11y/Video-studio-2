# P4-D3 Temporal-Conditioning Pilot

## Approval and scope
The user approved P4-D3 on 2026-12-12. This is a bounded CPU-only experiment on synthetic MOVi-A. It does not implement text prompts, reference photographs, or production video generation.

## Hypothesis
Supplying the preceding RGB frame alongside the current structured scene and appearance maps may help the generator preserve appearance between adjacent frames.

## Fixed baseline and initialization
- Frozen starting checkpoint: P4-C5 SSIM-detail seed 20261231 from workflow run 48873035385.
- P4-C5 artifact remains unchanged.
- Build the same U-Net with three extra previous-RGB input channels.
- Transfer every compatible P4-C5 layer weight; zero-initialize only the three added input-kernel channels. Abort if any other layer/weight shape differs.
- Fine-tune with AdamW at 5e-5 and the P4-C5 SSIM-aware objective.

## Data and compute
- MOVi-A synthetic 128x128 source resized to 96x96.
- 256 training clips and 32 validation clips; clip-disjoint split retained.
- Two seeds: 20261230 and 20261231; 12 maximum epochs; batch size 8.
- CPU-only GitHub Actions, two jobs maximum in parallel.
- Same four fixed validation clips used in P4-D1 for autoregressive evaluation (24 frames per clip).

## Temporal conditioning protocol
During training, frame t receives the ground-truth RGB frame t-1 as three extra channels; frame zero receives zeros. Frames remain clip-disjoint between train and validation. During evaluation, the model receives its own previously generated RGB frame, not the ground-truth previous frame. This teacher-forcing/autoregressive gap is a known limitation and will be reported explicitly.

## Evaluation
Report per-clip MAE, PSNR, SSIM, stable-region generated frame delta, target frame delta, and delta error. Save contact sheets and GIF previews. Compare autoregressive image metrics and stability with the P4-D1 frozen P4-C5 baseline on the same four clips. Image quality and temporal stability are separate objectives; a temporal gain is not accepted if image quality regresses materially.

## Decision criteria
Treat this as a pilot, not proof. Promote no checkpoint unless both seeds show a repeatable stability improvement without meaningful image-quality regression and visual review supports the result. If results are mixed, retain P4-C5 and document the failure. The four-clip sample is too small for broad generalization claims.

## Limitations
Synthetic data only; 96x96; four evaluation clips; previous-frame teacher forcing in training may cause exposure mismatch at autoregressive inference. No text understanding, reference-image identity control, real-world footage evaluation, or photorealism guarantee.
