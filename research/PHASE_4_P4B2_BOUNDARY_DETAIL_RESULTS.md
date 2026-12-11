# Phase 4 P4-B2 — Boundary-detail controlled experiment

**Status:** Completed  
**Workflow run:** [48772222415](https://github.com/buorojeffery1-a11y/Video-studio-2/actions/runs/48772222415)  
**Code commit:** [e1cda707ab56941c327a8ee19ee1fdb450464fbe](https://github.com/buorojeffery1-a11y/Video-studio-2/commit/e1cda707ab56941c327a8ee19ee1fdb450464fbe)

## Objective

Test whether weighting RGB reconstruction error around instance-mask boundaries improves generated image detail, while keeping the P4-B U-Net architecture, dataset, split, optimizer, resolution, and four-epoch budget fixed. The original P4-B checkpoint was not modified.

## Experimental setup

- Dataset: synthetic Kubric MOVi-A, 128×128 resized to 96×96.
- Clip-disjoint split: 256 training clips, 32 validation clips, 32 official test clips; 24 frames per clip.
- Test set: 768 held-out frames.
- Model: same P4-B U-Net, 394,083 parameters.
- Optimizer: AdamW, learning rate 0.0001; batch size 8; four epochs.
- Two matching seeds per variant: 20261227 and 20261228.
- Baseline loss: L1 RGB reconstruction + 0.1 image-gradient L1.
- Boundary variant: RGB L1 weighted by a 3× mask-boundary emphasis + 0.1 image-gradient L1.
- Boundary maps are derived from input instance masks. Target RGB is not supplied as model input.

The baseline loss definition was checked against the original P4-B trainer's `reconstruction_loss`: it is L1 plus 0.1 times the sum of horizontal and vertical image-gradient L1 terms.

## Results

Means across the two seeds:

| Metric | Original-loss baseline | Boundary-weighted | Interpretation |
|---|---:|---:|---|
| MAE ↓ | 0.0197535 | 0.0197744 | Baseline slightly better |
| PSNR ↑ | 26.9519 dB | 27.0717 dB | Boundary variant slightly better |
| SSIM ↑ | 0.87545 | 0.87730 | Boundary variant slightly better |
| Boundary edge absolute error ↓ | 0.017813 | 0.016854 | Boundary variant better |

### Per-seed test metrics

| Variant | Seed | MAE ↓ | PSNR ↑ | SSIM ↑ | Boundary edge error ↓ |
|---|---:|---:|---:|---:|---:|
| Baseline | 20261227 | 0.0197330 | 26.9340 | 0.87645 | 0.017419 |
| Baseline | 20261228 | 0.0197740 | 26.9698 | 0.87445 | 0.018206 |
| Boundary | 20261227 | 0.0198365 | 27.0544 | 0.87835 | 0.015894 |
| Boundary | 20261228 | 0.0197124 | 27.0891 | 0.87624 | 0.017814 |

The boundary-weighted variant reduced mean boundary-edge error by approximately 5.4% and improved mean PSNR by about 0.12 dB and SSIM by about 0.00185. Mean MAE was approximately 0.000021 higher (about 0.11% worse). The direction of the MAE change differed by seed.

Mean generated boundary edge strength was approximately 0.04251 for the boundary variant versus 0.04146 for baseline; target boundary edge strength was 0.05908. Thus, the weighted model moved closer to the target edge strength but still produced weaker edges than the targets.

## Interpretation and limitations

- This is a modest, mixed result—not a decisive overall win.
- Boundary-edge strength/error is a low-level image statistic, not proof of semantic object-boundary adherence.
- Only two seeds were tested; uncertainty remains.
- Evaluation uses synthetic MOVi-A only. No real-world image generalization is demonstrated.
- The 96×96 output and compact model remain far from a general-purpose photorealistic image generator.
- Visual preview panels were generated in each artifact and should be reviewed alongside the numeric metrics before adopting this variant.

## Decision

**Do not replace the original P4-B checkpoint based on this experiment alone.** Keep the original checkpoint as the reference. Record boundary weighting as a promising optional training variation, pending visual review and stronger repeatability evidence. Do not begin P4-D or Phase 5 solely because these jobs completed; those steps require separate readiness review and user approval.
