# P5-B4 prompt-to-video inference preview

The controlled P5-B4 checkpoint includes a text encoder, temporal queries,
trajectory prediction and an RGB frame decoder. This script connects those
existing components to a small, repeatable inference path.

## Render a GIF

From the `buoron` directory:

```bash
python scripts/generate_p5b4_video.py \
  --checkpoint /path/to/p5b4-pilot-seed-17.pt \
  --prompt "a small red object moves from left to right" \
  --output artifacts/p5b4-preview.gif
```

## Render an MP4

Install FFmpeg and ensure `ffmpeg` is on PATH, then change the output
extension to `.mp4`. The script uses H.264 with yuv420p for broad playback
compatibility. GIF output needs only the existing Pillow dependency.

The script also writes a JSON sidecar describing prompt, frame count,
resolution, duration and limitations.

## Important limitations

- This is a research inference demo using the bounded 300-step pilot, not a
  production-ready text-to-video model.
- Expect low-resolution, short clips; visual quality and prompt adherence
  have not been independently validated.
- The current model generates from text only; reference-image conditioning,
  audio, longer clips and mobile inference are not included in this path.
- Do not describe a successful render as proof of realistic or general-purpose
  video generation.
