# P4-C5 Held-Out Real-Depth Ablation

Manual-only, inference-only comparison on the official MOVi-A validation split.

## Conditions

- `real_depth`: original MOVi-A decoded depth, normalized using each clip's
  recorded depth range.
- `flat_050`: replace channel 10 with 0.50 only where channel 11 marks depth
  as valid; invalid pixels remain zero.
- `flat_018`: same controlled replacement using 0.18.

Every condition keeps the same RGB targets, instance masks, depth-validity
channel, object-aligned appearance metadata, clip ordering, and checkpoint.
The first 256 training clips are used only to rebuild the category vocabularies;
the tested clips come from the disjoint `validation[:N]` split.

## Run

GitHub Actions -> **P4-C5 Held-Out Real-Depth Ablation** -> **Run workflow**.
The default evaluates 32 validation clips (768 frames).

## Safety

- `workflow_dispatch` only; no push trigger.
- Downloads the existing checkpoint artifact from run 48873035385.
- Verifies the expected SHA256 before inference.
- Loads with `compile=False`, `safe_mode=True`.
- Uses prediction only; no fit, optimizer, gradients, checkpoint save, or
  fine-tuning.
- Does not modify adapter defaults or checkpoint weights.

## Interpretation

This tests whether real depth helps reconstruct held-out synthetic MOVi-A
frames with this frozen renderer. It does not test free-form prompt following,
text-to-video generation, or real-world generalization. Report per-clip wins
as well as aggregate MAE; aggregate MAE is the primary score.
