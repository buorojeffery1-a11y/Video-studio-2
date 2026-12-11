# Phase 4 P4-D — Scene and Temporal Consistency Plan

## Goal
Measure whether the appearance-conditioned P4-C4/P4-C5 scene-to-RGB generator produces stable object appearance across consecutive frames. P4-D is not a text-to-image phase and does not add reference-photo conditioning.

## Why an evaluation-first approach
The current generator predicts RGB from each frame's structured instance masks, depth and per-object appearance metadata. The visual previews show plausible object placement, but they do not establish temporal stability. Before adding temporal training or motion modules, measure flicker and identity stability using the existing held-out MOVi-A clips.

## P4-D1 — Read-only temporal baseline
Use the selected P4-C4 checkpoint (or P4-C5 only if its matched comparison is completed and it is selected) on the same 32 official held-out clips, preserving chronological frame order.

For each clip:
- Generate all frames independently with the same fixed checkpoint.
- Track each instance using the dataset's stable per-clip segmentation IDs.
- Measure frame-to-frame RGB change inside each object's mask, separately from the target object's real change.
- Measure temporal error in static/background regions.
- Measure object-region colour drift and boundary/edge-strength drift.
- Compare generated temporal differences against target temporal differences, so real object motion is not incorrectly counted as flicker.
- Save short side-by-side sequences (mask, generated, target) for visual review.

Report per-clip and aggregate metrics, not only one pooled score. Include failure cases and verify ID-to-instance metadata mapping.

## P4-D2 — Controlled temporal-model experiment (only if D1 identifies a clear problem)
Keep the selected spatial generator as the baseline. Propose a compact temporal conditioning or temporal-consistency objective only after inspecting D1. Do not assume optical-flow warping is correct without checking the PairFlow baseline and mask/depth alignment. Any training comparison must use matched seeds, same clip-disjoint split, CPU-only limits and a small number of jobs.

## Acceptance checks
- No severe flicker in static object regions.
- Generated changes follow target changes rather than merely minimizing frame differences.
- Object colour and identity remain stable while the object moves.
- Both aggregate metrics and visual sequences support the conclusion.
- Results reproduce across at least two seeds/checkpoints where training is involved.

## CPU and workflow limits
P4-D1 is evaluation-only and should reuse an existing checkpoint; no training. Run only after P4-C5 finishes, so CPU workloads do not overlap. If P4-C5 is selected, use that checkpoint; otherwise retain P4-C4. Keep the held-out set at 32 clips / 768 frames.

## Boundaries
MOVi-A is synthetic and 96x96. Passing P4-D does not establish real-world video consistency, photorealism, text understanding, or reference-image generation. Phase 5 remains a separate project requiring text and image conditioning data and evaluation.
