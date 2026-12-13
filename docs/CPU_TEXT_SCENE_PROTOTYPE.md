# CPU text-to-scene prototype v0

## Purpose

This is the first executable bridge from a text prompt to a structured scene,
a sequence of rendered frames, and an MP4 file. It is a deterministic
procedural baseline designed to run on CPU. It does **not** use a learned
text encoder, diffusion model, or the P4-C5 checkpoint.

## Current supported vocabulary

Objects: ball, sun, moon, car, person, cat, dog, tree, house, cloud, star, bird.

Colours: red, blue, green, yellow, orange, purple, pink, white, black, brown,
gray/grey. The parser assigns simple default colours when none are specified.

Background phrases: blue sky, night sky, sunset, green field, white background,
black background.

Motion phrases: left to right, right to left, moving, moves, rolling, flying.
For this first baseline, motion is a simple linear horizontal trajectory.
The renderer draws simple 2D shapes; it is not photorealistic.

## Run locally

Install the two lightweight runtime dependencies:

\`\`\`bash
python -m pip install "Pillow>=10.0" "imageio-ffmpeg>=0.5"
\`\`\`

Generate a 3-second 128x128 clip at 8 frames per second:

\`\`\`bash
python buoron/scripts/generate_text_scene.py \
  --prompt "A red ball and a blue car moving left to right across a blue sky" \
  --output demo.mp4 --scene-json demo.json --frames 24 --fps 8 --size 128
\`\`\`

The JSON file records the structured scene. The MP4 is encoded locally by a
bundled FFmpeg executable; no paid GPU or remote generation API is used.

## Tests and limitations

The GitHub Actions workflow runs parser, deterministic-rendering, motion,
and MP4-export smoke tests on a CPU runner. The workflow also publishes a
small demo artifact.

This is a procedural proof that the prompt -> scene -> frames -> MP4 software
path works. It is **not** evidence of natural-language understanding beyond
the listed vocabulary, learned image synthesis, realistic object appearance,
complex physics, camera control, or temporal neural consistency.

The next integration step is to replace or augment these primitive shapes
with the learned renderer while preserving the structured scene contract.
