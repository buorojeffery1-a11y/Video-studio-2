# Video Studio — Creator workspace

The first build phase is an offline-first, mobile-friendly story-to-video workspace.

## Included
- `/studio/`: creator interface with story prompt, aspect ratio, mood, scene count and optional reference image selection.
- `public/studio/app.js`: local scene state, canvas preview, procedural camera motion, mood overlays, light particles, captions and scene editor.
- MP4 export through WebCodecs + mp4-muxer (loaded from esm.sh); falls back to browser MediaRecorder WebM when MP4 encoding is unavailable.
- `server.js`: optional Node HTTP proxy for Gemini storyboard JSON and Gemini image-generation calls. The key stays server-side.

## Open the offline studio
Run the existing Next.js app and visit `/studio/`. No API key or additional package installation is needed for offline preview. Use HTTPS and a current Chromium browser for best WebCodecs support. Export can be memory-intensive on older phones; try fewer scenes or shorter durations if needed.

## Enable Gemini later
1. Set `GEMINI_API_KEY` in the server environment (never in public JS).
2. Run `node server.js` on a server environment that supports outbound HTTPS and POST requests.
3. Set `ALLOWED_ORIGIN` to the exact frontend origin.
4. Connect the UI to `/api/storyboard` and `/api/generate-scenes` only after testing provider access and model availability.

The API proxy is not enabled by offline mode. Provider access, model names, quotas and image-generation request compatibility must be verified before switching on live generation.

## Important
The offline demo draws procedural cinematic placeholders, not photorealistic generated images or real AI video footage. Gemini image generation creates still images; realistic moving footage will require a separate video model. Audio mixing and publishing are future phases.
