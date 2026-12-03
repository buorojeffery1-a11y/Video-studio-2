# Video Studio 2

An offline-first, mobile-friendly story-to-video creator, built alongside the existing LTX and Personal AI Video Generator features.

## Creator workspace
- Open `/studio/index.html` in the deployed app.
- Story prompt, 3–5 scene storyboard planning, aspect ratios, visual moods, and optional character reference.
- Canvas preview, scene timeline, caption and camera-motion editing.
- Browser-based MP4 export with WebM fallback when WebCodecs/H.264 is unavailable.
- Offline demo mode uses local procedural scene artwork and makes no AI API calls.

## Gemini backend
The authenticated Supabase Edge Function `ai-storyboard` supports:
- `action: "create"` — Gemini 2.5 Flash returns a structured storyboard with image prompts, captions, and suggested camera motion.
- `action: "generate-images"` — Gemini 3.1 Flash Image creates one image per scene, optionally using a reference image, and stores outputs in the private `video-studio-media` bucket. It returns temporary signed preview URLs.
- `action: "health"` — checks model visibility for the configured Gemini API key.

Secrets remain server-side in Supabase Edge Function secrets. Do not put Gemini or service-role keys in browser code. The image-generation endpoint only runs when explicitly called by an authenticated user; image API usage may incur provider charges.

## Optional Node proxy
`server.js` is a minimal alternative Gemini proxy for a separate Node deployment. The current app's authenticated Gemini integration is implemented through Supabase Edge Functions, which reuse the existing project authentication and private media storage.

## Important limitations
- Offline demo artwork is procedural placeholder art, not photorealistic AI images.
- Gemini image generation creates still images, not moving video footage.
- Realistic motion footage requires a separate video-generation model.
- MP4 export depends on browser support and device memory; some mobile browsers will export WebM instead.
- Audio mixing, real video-model scene generation, and automatic social publishing remain future milestones.
