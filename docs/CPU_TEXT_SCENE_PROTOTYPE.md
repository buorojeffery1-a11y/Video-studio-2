# CPU text-to-scene prototype v0.2

## Purpose

This procedural CPU baseline converts a limited English prompt into structured
scene JSON, renders frames, and exports MP4. It is not a learned text-to-video
model and does not use the P4-C5 checkpoint.

## Supported objects and colours

Objects: ball, sun, moon, car, person, cat, dog, tree, house, cloud, star, bird.

Colours: red, blue, green, yellow, orange, purple, pink, white, black, brown,
gray/grey. Simple defaults are assigned when no colour is given.

Background phrases: blue sky, night sky, sunset, green field, white background,
black background. Sunset is given priority if multiple phrases appear.

## Motion paths

The parser supports horizontal, vertical, diagonal, and simple back-and-forth
bounce paths. Motion is deterministic and linearly interpolated over the clip.
This is a trajectory baseline, not learned physics or natural character motion.

Examples:
- "A red ball moving left to right"
- "A blue bird moving top to bottom"
- "A yellow ball moving diagonally down"
- "A red car bouncing horizontally"

## Run locally

\`\`\`bash
python -m pip install "Pillow>=10.0" "imageio-ffmpeg>=0.5"
python buoron/scripts/generate_text_scene.py \
  --prompt "A red ball and a blue car moving left to right across a blue sky" \
  --output demo.mp4 --scene-json demo.json --frames 24 --fps 8 --size 128
\`\`\`

The JSON file records object identity, appearance, initial placement, and motion
type. FFmpeg encodes the frames locally on CPU.

## Limitations and next step

The renderer draws simple 2D primitives. It does not understand arbitrary
language, generate photorealistic imagery, model collisions, or guarantee
neural temporal consistency. The next integration step is to connect this
stable scene/motion contract to the learned renderer and evaluate CPU costs.
