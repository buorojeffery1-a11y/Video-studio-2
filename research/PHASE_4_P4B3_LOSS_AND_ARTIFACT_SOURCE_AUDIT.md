# Phase 4 — P4-B3 loss and artifact source audit

Date: 2026-12-11

## Scope

Read-only source audit of:
- `buoron/scripts/train_movi_scene_generator_p4b3.py`
- `buoron/scripts/train_movi_scene_generator_p4b2.py`
- `buoron/scripts/train_movi_scene_generator_p4b.py`
- `research/PHASE_4_P4B3_VISUAL_REVIEW.md`

No training, checkpoint replacement, workflow dispatch, or model-file modification was performed.

## Findings

### 1. No single obvious tensor-shape or target-leakage bug was found in the P4-B3 loss

The target RGB is used as the supervised target only. The additional terms are computed from model predictions, target RGB, and the supplied instance masks. The mask input is not replaced with target-derived information.

The active-instance normalization is somewhat awkward: an intermediate `active = (r >= 0)` value is created and then replaced by a separately computed mask-count indicator. The first assignment is dead code, but the later mask-count calculation is used for the final normalization. This is a cleanup issue, not a demonstrated cause of the visual artifact.

### 2. The P4-B3 objective mixes pixel reconstruction with global region statistics

The improved variant uses:
- 2x boundary-weighted RGB L1;
- 0.1 image-gradient L1;
- 0.25 per-instance mean-colour loss;
- 0.15 object-versus-neighbouring-background mean-contrast loss.

The region-colour term compares one average RGB value per instance. The contrast term compares average object colour with an average nearby-background ring. These terms do not directly preserve the spatial arrangement of texture, small details, or local colour variation inside an object. They can reward matching average colour/contrast even when the object looks unnaturally flat or patterned.

This is a plausible contributor to the observed colour/texture trade-off, but the existing experiment did not log per-term loss magnitudes or gradient contributions, so dominance has not been proven.

### 3. The shared decoder has a checkerboard-risk operation

The original P4-B U-Net decoder uses three stride-2 `Conv2DTranspose` upsampling stages. P4-B3 calls the same `base.make_model()`, so both P4-B3 variants inherit this decoder.

Transposed convolutions can produce uneven overlap and checkerboard-like spatial artifacts. The stronger dotted/checkerboard appearance in one P4-B3 seed is therefore consistent with a known architectural risk. The architecture alone does not prove the cause: the same decoder is present in the baseline, and the loss may have amplified a seed-specific instability.

### 4. The results support rejecting the P4-B3 loss as the current default

The improved objective helped some mask-region and boundary proxies but reduced SSIM in both paired seeds. The visual review also found a greenish shift in one seed and a dotted/checkerboard artifact in the other. These are meaningful quality regressions even though some aggregate metrics improved.

## Recommended correction sequence

1. Keep the original P4-B checkpoint and all P4-B3 artifacts unchanged.
2. Do not promote the P4-B3 region/contrast objective.
3. For the next isolated experiment, retain the original P4-B reconstruction loss and change only decoder upsampling: replace each stride-2 transposed convolution with resize-then-convolution (nearest-neighbour resize followed by a 3x3 Conv2D block). Keep channel counts, skip connections, data, resolution, split, optimizer, epoch budget, and matched seeds fixed.
4. Log the individual loss components and gradient norms in any later loss ablation, rather than inferring which term dominates from the total loss.
5. Compare labelled previews and held-out metrics across at least two matched seeds. Do not start P4-D until visual stability improves.

## Decision

**Source audit complete; no training authorized or started.** The evidence points to two plausible interacting risks: global average-colour/contrast auxiliary losses that do not preserve local texture, and a transposed-convolution decoder that is susceptible to checkerboard artifacts. The next clean test should isolate the decoder upsampling change while reverting to the original P4-B loss. This is a proposed experiment, not a claim that the cause has been proven.
