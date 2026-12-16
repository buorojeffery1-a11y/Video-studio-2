# P5-B4 — Text-to-Motion Architecture Redesign (Design Only)

## Status

**Design proposal only. No model code, training run, optimizer, or checkpoint is changed by this document.** The P5-B3E checkpoints remain frozen and research-only. P5-B4 training requires a separate go/no-go review after the data and implementation checks below.

## 1. Evidence motivating the redesign

P5-B3 established that the current small model can use a prompt signal relative to an unknown-token-only control, but correct captions and shuffled captions are often nearly indistinguishable. P5-B3F then compared each original directional caption with a direction-flipped counterfactual on 64 official MOVi-A validation clips for each of seeds 17 and 29.

For the matched-caption checkpoints:

| Seed | Correct-prompt MAE | Direction-flipped MAE | Flipped minus correct |
|---|---:|---:|---:|
| 17 | 0.02384699 | 0.02385061 | 0.00000362 |
| 29 | 0.02441428 | 0.02442446 | 0.00001018 |

The paired bootstrap 95% intervals for the matched-model deltas include zero for both seeds. The correct caption was lower-MAE on 54.7% of seed-17 clips and 48.4% of seed-29 clips. These results do **not** demonstrate reliable direction following.

The shuffled-caption controls show similarly tiny effects. The ablated controls are not evidence of directional understanding. P5-B3F was read-only: no training, optimizer creation, checkpoint modification/promotion, or TFDS test-split access.

## 2. Current baseline and diagnosed bottleneck

The P5-B3B baseline uses:

- A 64-dimensional token embedding.
- A bidirectional GRU text encoder that reduces the token sequence to one clip-level text vector.
- A dense projection reshaped to a small 4×4×128 feature tensor.
- FiLM-style channel modulation from the global text vector.
- A Conv3D / Conv3D-transpose decoder that directly emits an 8-frame, 32×32 RGB clip.
- Pixel MAE plus a weighted adjacent-frame-difference loss.
- Inference conditioned on clip-level prompt token IDs only; it is direct clip decoding, not autoregressive generation.

The key limitation is not merely model size. The text is compressed into one global vector and broadcast through the decoder. There is no explicit alignment between individual text tokens and different moments in the clip, and no explicit motion representation or trajectory objective. The temporal-difference loss encourages frame changes but does not teach which direction an object should move.

The current benchmark is also small and synthetic. Its grounded captions are conservative image-plane descriptions, not broad natural-language action annotations.

## 3. P5-B4 design objective

Build a small, testable **text-to-motion-conditioned video generator** in which:

1. Motion words and phrases remain available as token-level features instead of being collapsed immediately into one vector.
2. The model represents time explicitly, so different moments can attend to relevant parts of the instruction.
3. A motion/trajectory representation is supervised from MOVi object tracks during training.
4. The video decoder uses the predicted motion representation to produce temporally coherent frames.
5. At inference, the user still supplies text only; target frames, segmentation masks, depth maps, and ground-truth trajectories are never inference inputs.

The first P5-B4 pilot remains deliberately small: 8 frames, 32×32 RGB, MOVi-A train and official validation only. Resolution and clip length are not increased in this phase. First prove control, then scale.

## 4. Proposed architecture

### A. Token-preserving text encoder

- Token embedding followed by a bidirectional GRU with return_sequences=True.
- Keep the sequence of contextual token features, plus a pooled summary for global scene context.
- Use explicit padding masks so attention cannot attend to padding tokens.
- Keep vocabulary and tokenization derived from training data only.

### B. Per-frame temporal queries

- Add a learned or sinusoidal temporal-position embedding for each of the 8 output frames.
- Each frame query attends to the contextual text-token sequence using cross-attention.
- This creates a distinct text-conditioned representation for each time step instead of broadcasting one identical global vector to all frames.
- Apply dropout and shape/range assertions; keep the initial number of attention heads and feature width small enough for CPU research runs.

### C. Motion representation and auxiliary trajectory head

- Derive image-plane object centroids and per-frame displacement/velocity from MOVi instance IDs and visible-object masks. Use only tracked objects with sufficient visibility and valid frame-to-frame correspondence.
- For the first controlled pilot, define a deterministic primary tracked object per clip (for example, the eligible object with the greatest valid visible-frame coverage); record the selection rule in every report.
- Predict a normalized per-frame 2D trajectory (x/y) and a visibility/confidence value from the text-conditioned temporal features.
- Train this auxiliary head against trajectories derived from training clips. The trajectory target is supervision only and is not provided to the generator at inference.
- Add a trajectory loss (masked Huber or L1) with a separately reported weight and metric.
- Do not claim full multi-object motion control from this first single-primary-object pilot.

### D. Trajectory-conditioned video decoder

- Convert predicted trajectory features into spatial conditioning maps at each time step.
- Fuse those maps with the per-frame text-conditioned features.
- Decode the 8-frame RGB clip with a compact spatiotemporal convolutional decoder.
- Retain a temporal refinement block so frame-to-frame continuity is learned rather than independently rendering each frame.
- Avoid target-derived appearance maps, segmentation masks, depth maps, or future frames as inference inputs.

### E. Losses and diagnostics

Report each component separately:
- RGB reconstruction MAE.
- Adjacent-frame temporal-difference MAE.
- Masked trajectory coordinate loss.
- Directional/trajectory agreement against held-out tracked-object displacement.
- Prompt counterfactual sensitivity (correct vs direction-flipped).
- Matched vs shuffled vs ablated comparisons.
- Near-static-frame fraction and generated-frame diversity.

Do not rely on RGB MAE alone. A low pixel error can reward a static or average-looking clip and does not prove semantic motion control.

## 5. Data and annotation gate before any training

P5-B4 must not start training until a read-only data audit proves:

- Each selected clip has a stable instance ID and enough visible frames for a valid trajectory.
- Centroid coordinates are normalized consistently and use a documented image coordinate convention (x increases right; y increases down).
- Motion captions are grounded in measured track displacement, not inferred action labels.
- Direction terms are generated from the measured displacement with thresholds and a neutral/ambiguous band.
- Captions with occlusion, ID switches, multiple equally salient moving objects, tiny displacement, or conflicting motion are excluded or marked ambiguous.
- Train and official validation annotation pipelines are deterministic and do not leak validation targets into the training vocabulary or preprocessing fit.
- The report lists eligible/excluded counts and exclusion reasons for both splits.

A read-only P5-B4A data/trajectory audit should be the next implementation task. If the dataset cannot provide reliable caption-to-trajectory pairs, stop and improve annotation before building or training the new model.

## 6. Controlled experiment plan after the audit

Only after the data audit and architecture compile/tests pass should a separate training pilot be proposed.

Recommended comparison:
- **New matched model:** proposed token cross-attention + trajectory-conditioned decoder, trained on grounded motion captions.
- **New shuffled control:** same architecture, data order, optimizer, steps and seeds, but captions are shuffled across clips.
- **New ablated control:** same architecture and budget, with text replaced by the unknown-token input.
- **Old baseline reference:** frozen P5-B3E matched checkpoints, evaluated with the same compatible prompt set where feasible.

Use at least seeds 17 and 29, identical minibatch sequences across conditions, a predeclared training budget, and paired official-validation evaluation. Do not tune on the official validation set repeatedly; use a small training-held-out development subset for iteration if needed, while preserving the official validation set for the final phase report.

### Go/no-go criteria

Proceed beyond the pilot only if:
- Matched captions outperform shuffled and ablated controls on trajectory/direction metrics for both seeds.
- The paired confidence intervals support a positive matched-caption advantage, or the report clearly explains why more data is needed.
- The generated outputs show non-trivial movement without excessive flicker or collapse.
- The model's trajectory predictions and rendered object motion agree.
- No target-derived input is used at inference.
- The run is reproducible and all safeguards pass.

These are research gates, not a claim of production readiness.

## 7. Safeguards

- Use only MOVi-A train and official validation splits in this phase.
- Never load or evaluate the TFDS test split.
- Do not modify, overwrite, or promote P5-B3E checkpoints.
- Store P5-B4 checkpoints in a new, phase-specific artifact namespace.
- Keep the data audit read-only.
- Keep model training disabled until the user approves the separate P5-B4 pilot after reviewing the audit and compile/test results.
- Record dataset counts, seeds, hyperparameters, code commit, checkpoint hashes, and metrics in every report.

## 8. Immediate next task

Implement **P5-B4A: read-only MOVi trajectory/caption data audit**. It should verify the proposed primary-object selection rule, trajectory stability, direction-caption thresholds, ambiguity exclusions, and train/official-validation coverage. It must not train a model or create an optimizer.

Only after P5-B4A passes should the new architecture be implemented and compiled. A separate approval is required before training.
