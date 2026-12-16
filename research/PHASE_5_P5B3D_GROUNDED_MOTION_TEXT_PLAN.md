# P5-B3D — Grounded Motion-Text Data Plan

## Decision from P5-B3C

P5-B3C completed as a read-only diagnostic on the two frozen P5-B3B checkpoints. It evaluated 250 official MOVi-A validation clips per seed, with 8 generated frames at 32×32 resolution. No training, checkpoint modification, promotion, or TFDS test-split access occurred.

The correct-prompt video MAE was 0.025699 (seed 17) and 0.025376 (seed 29), while shuffled-prompt MAE was 0.025725 and 0.025393. The correct-versus-shuffled gap is extremely small. Prompt ablation was much worse (0.051954 and 0.048018), showing dependence on a non-empty prompt representation but not reliable discrimination of the correct prompt.

Mean generated adjacent-frame change was 0.003570 and 0.004004, compared with target motion of 0.019638. The generated change is approximately 18.2% and 20.4% of target change, respectively. This is a warning signal for under-motion, not a perceptual-quality score. Attribute substitutions also showed very small output changes, especially horizontal position. These are sensitivity measurements only, not semantic correctness tests.

## P5-B3D objective

Before changing the architecture or starting another training run, determine whether MOVi-A annotations can provide reliable, frame-grounded natural-language motion descriptions. P5-B3B prompts describe static attributes and coarse positions; they do not describe actions. Training on static prompts cannot establish meaningful action-conditioned video generation.

## Work items (data audit only)

1. Inspect the existing MOVi-A annotation helpers and available per-frame object metadata. Confirm exact fields for object identity, visibility, position/centroid, shape, color, material, and size. Do not assume field names.
2. For objects visible across sampled frames, calculate displacement from their actual tracked positions. Classify only directly supported coarse motion such as left/right/up/down, toward/away only if depth evidence supports it, stationary, and appearance/disappearance where visibility labels support it.
3. Generate deterministic captions from those measured tracks, explicitly linking each motion phrase to the same persistent object ID. Avoid invented actions (walking, running, jumping, interacting) that the metadata cannot prove.
4. Audit coverage: number of clips with valid tracks, objects per clip, motion-direction distribution, stationary fraction, visibility gaps, displacement magnitudes, and duplicate/ambiguous captions.
5. Split by source clip, never by individual frames, so frames from one clip cannot leak between train and validation. Preserve the official validation split for final reporting; use only named train and official validation splits. Never load TFDS test.
6. Create human-review contact sheets with the generated captions and trajectories. Do not treat programmatic statistics as a substitute for visual review.

## Acceptance gates

- Every motion phrase must be traceable to measured per-frame metadata for the same object ID.
- No fabricated action verbs or unsupported causal/interacting descriptions.
- Report caption coverage and class balance, including failure/unknown cases.
- Verify clip-level split isolation and repeatable caption generation.
- Keep existing P5-B3B checkpoints frozen and research-only.
- Do not start training until the data audit and human-review gate are complete and a separate training experiment is explicitly approved.

## Expected next decision

If annotation coverage is sufficient, design a small two-seed pilot using grounded motion captions and a controlled matched-versus-shuffled-versus-ablated evaluation. If coverage is insufficient, identify a suitable properly licensed video-caption dataset or improve the annotation pipeline before training. In either case, compare generated motion magnitude and temporal consistency against held-out targets, while clearly separating pixel metrics from semantic/perceptual evaluation.

## Safeguards

This phase is documentation and planning only. It does not train a model, alter or promote checkpoints, integrate with the product, or access the TFDS test split.