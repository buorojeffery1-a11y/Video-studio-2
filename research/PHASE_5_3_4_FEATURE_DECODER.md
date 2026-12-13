# Phase 5.3.4 — MOVi-C/E feature decoder

## Scope

This phase adds isolated, approximate inverse decoders for the packed uint16
feature arrays audited in Phase 5.3.3. It does not alter the existing 2D
generator, P4-C5 model, checkpoints, training code, or dataset split policy.

## Decoding rules

- **Depth:** linearly maps uint16 values to the individual clip's
  `metadata.depth_range`.
- **Forward/backward flow:** linearly maps uint16 values using the matching
  clip metadata range. The last-axis channel order is preserved
  (`delta_row, delta_column`).
- **Normals:** approximates Kubric's signed packing inverse:
  `raw.astype(float32) * (2 / 65535) - 1`.
- **Object coordinates:** approximates Kubric's [0, 1] packing inverse:
  `raw.astype(float32) / 65535`.

The inverses are approximate because source values are clipped and quantized
when packed. They must not be treated as a substitute for visual validation.

## Validation

The unit tests cover all four decoders, per-clip range validation, uint16
input enforcement, and flow channel-count enforcement. These tests validate
the decoder implementation only. They do not establish physical accuracy,
camera-space geometry, or real-world 3D understanding.

## Safety

This is a CPU-only, manual-dispatch test workflow. No training, fine-tuning,
model loading, optimizer creation, or checkpoint writing occurs.
