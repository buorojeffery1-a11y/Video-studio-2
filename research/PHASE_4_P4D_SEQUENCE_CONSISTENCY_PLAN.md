# Phase 4 P4-D — Short Sequence Consistency Plan

## Status
Planning and evaluation design only. P4-C5 is currently queued/running; do not dispatch P4-D CPU workloads until P4-C5 finishes and its results are reviewed.

## Goal
Evaluate whether the current appearance-conditioned scene-to-RGB generator can produce temporally coherent short frame sequences when supplied with a sequence of structured layouts. This is not text-to-video and does not add text prompts or reference photographs.

## Candidate checkpoint
Use the P4-C4 appearance-conditioned checkpoints as the initial sequence-generation candidates. If P4-C5 produces a clearly better model, evaluate that checkpoint as a separate candidate after reviewing its images. Never overwrite P4-C4/P4-C5 artifacts.

## Sequence protocol
- Use held-out MOVi-A clips with clip-level separation preserved.
- Supply each frame's segmentation/instance masks, normalized depth and validated per-instance appearance maps.
- Generate RGB frames independently with the same fixed checkpoint and stable instance metadata.
- Include sequences where objects move and sequences with little motion.
- Save input layout, generated frame and target frame in aligned visual panels.
- Keep all frame indices in temporal order and record object IDs across the sequence.
- Do not feed target RGB frames into the generator at inference.

## Evaluation
1. **Appearance stability:** per-instance colour and feature/statistic changes after accounting for expected visible-region changes.
2. **Temporal flicker:** frame-to-frame changes in generated pixels in regions that should be visually stable, with target-video comparison.
3. **Boundary stability:** changes in generated object edges relative to supplied instance masks.
4. **Motion alignment:** compare generated changes with layout/mask motion; optionally use PairFlow v8 as an auxiliary diagnostic, not as a generator.
5. **Image quality:** MAE, PSNR and SSIM against target frames, reported alongside temporal metrics.
6. **Visual review:** contact sheets and short GIF/video previews, including both moving and mostly static objects.

## Controls
- Compare the generated sequence with the target sequence and a simple repeated-frame baseline.
- Keep checkpoint, resize method, input preparation and evaluation clips fixed across comparisons.
- Report per-clip results, not only a pooled average.
- Separate genuine temporal errors from expected pixel changes caused by object/camera movement.

## Staged execution
### P4-D0 — Read-only sequence-data audit
Verify that the selected held-out clips provide aligned RGB, segmentation, depth and instance appearance metadata across all frames; verify stable instance-ID mapping within each clip. No model training.

### P4-D1 — Inference-only sequence baseline
Run the chosen frozen checkpoint over a small bounded subset of held-out sequences (initially 4 clips, if audit passes). Save generated sequences and compute basic temporal/appearance diagnostics. No training.

### P4-D2 — Review and decision
Inspect visual sequences and metrics. Determine whether the model has enough temporal coherence to justify a small temporal-conditioning experiment. If not, document limitations and stop rather than expanding CPU use.

### P4-D3 — Optional temporal-conditioning experiment
Only after P4-D1/D2 show a meaningful, fixable temporal problem and the user approves a specific design. Keep it CPU-bounded and compare against the frozen per-frame baseline.

## Compute budget
- CPU only.
- Start with data audit and inference-only subset.
- No large model, no resolution increase, no diffusion model.
- Do not overlap substantial P4-D workloads with P4-C5.
- Estimate actual runtime from the small subset before expanding.

## Limitations
MOVi-A is synthetic and 96x96. Success here does not prove real-world video consistency, text-to-video ability, reference-image identity control, or production readiness. P4-D does not implement Phase 5.

## Approval gates
P4-D0 audit may be prepared now. Dispatch P4-D0 only after P4-C5 is no longer consuming runners. Any training experiment requires a separate explicit user approval. Phase 5 remains gated on Phase 4 evidence and review.
