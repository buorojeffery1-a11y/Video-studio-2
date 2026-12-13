# P5-D — Object-Aligned Attribute Conditioning

## Scope and current interpretation

P4-C4 already constructs per-object colour, material, shape and size maps inside the matching segmentation mask. P5-D must not describe that same representation as a new capability. The P5-D contribution at this stage is a controlled data-pipeline adapter that can produce correct, object-swapped, and zero-appearance inputs while holding geometry/depth fixed.

This is structured MOVi-A metadata conditioning, not free-form language understanding or general text-to-video.

## Data path

1. Call the unchanged P4-B `prepare_clip` to obtain the 12 geometry/depth channels and RGB targets.
2. Resize segmentation frames using the same P4-B resize helper.
3. Select the most visible object IDs across the clip, matching P4-C4's deterministic frequency/tie-break rule.
4. Build 13 appearance channels per frame: RGB (3), material one-hot plus unknown, shape one-hot plus unknown, size one-hot plus unknown.
5. Concatenate geometry/depth (12) + appearance (13) = 25 channels, preserving P4-C5's expected input shape.

The training-only category vocabularies must be the exact vocabularies used to train P4-C5. The adapter does not derive or reorder vocabularies itself.

## Experimental controls

- `correct`: each object receives its own metadata.
- `swapped`: metadata rows are permuted among selected object IDs; masks and geometry remain unchanged.
- `zero`: appearance channels are zeroed; this is an out-of-distribution ablation for P4-C5 and not a fair standalone baseline.

The object-swap control is the important binding check. It tests whether descriptors stay attached to their intended segmentation IDs, but an evaluation result alone would establish sensitivity to structured metadata—not natural-language prompt understanding.

## Verification completed

Pure NumPy tests verify the 25-channel layout, preservation of the 12 geometry/depth channels, fixed masks under object swaps, zero-appearance control, and compatibility with the original dataset preparation return signature. No TensorFlow model is loaded, no data is downloaded, and no training is started.

## Remaining design gate

Before model evaluation, run this adapter against actual MOVi-A examples with the exact P4-C5 training vocabularies and compare the correct-mode tensor to P4-C4's original `prepare_with_appearance` output byte-for-byte or within an explicitly justified floating-point tolerance. Only then propose a separate, held-out inference experiment. Any training or fine-tuning needs fresh explicit approval.
