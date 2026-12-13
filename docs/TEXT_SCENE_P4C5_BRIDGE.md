# Text scene to P4-C5 conditioning bridge

The adapter converts the procedural scene representation into the expected
P4-C5 input tensor layout. It is a data-format bridge, not learned inference.

## Tensor contract

Output: \`[T, 96, 96, 25]\`, float32, values in [0, 1].

| Channels | Meaning |
|---|---|
| 0–9 | Up to ten instance-mask slots, in prompt order |
| 10 | Synthetic flat normalized depth, fixed at 0.5 |
| 11 | Depth-valid flag, fixed at 1 for the placeholder plane |
| 12–14 | Per-object RGB appearance |
| 15–17 | Material: two known categories plus unknown |
| 18–21 | Shape: three known categories plus unknown |
| 22–24 | Size: two known categories plus unknown |

The prompt parser does not know the MOVi-A training vocabularies. Therefore,
material, shape, and size use their explicit unknown channels. The flat depth
plane is only a placeholder to exercise the tensor interface; it is not
estimated geometry and may be out-of-distribution for the frozen checkpoint.

## Run

\`\`\`bash
python -m pip install "Pillow>=10.0" "numpy>=1.24"
python buoron/scripts/prepare_text_scene_p4c5.py \
  --prompt "A red ball and a blue car moving left to right" \
  --output demo-conditioning.npz \
  --scene-json demo-conditioning.json \
  --frames 24
\`\`\`

## What this does not prove

It does not load the P4-C5 checkpoint, run neural inference, map arbitrary
language to the training vocabulary, or generate realistic imagery. It proves
only that a prompt-created scene can be encoded into the expected tensor shape
with explicit placeholders and tested object alignment. A later inference
experiment must use the frozen checkpoint and report its limitations.
