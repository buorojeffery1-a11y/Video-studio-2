# Video Studio

Next.js and Supabase AI video workspace.

## Video engines

- **LTX-2.5:** existing hosted Hugging Face integration, unchanged.
- **Personal AI Video Generator:** independent asynchronous text-to-video adapter in the Supabase Edge Function `personal-video-generate`. Completed footage is copied to the private `video-studio-media` bucket and tracked in `public.generation_jobs`.

The personal provider adapter uses the existing server-side `AGNES_API_KEY` with `agnes-video-2.5-flash` at 720p. Agnes currently lists this Flash model as a limited-time free promotion. Its shared queue and request-rate limits apply, and pricing or availability may change. The adapter is enabled with `AGNES_VIDEO_ENABLED=true` and never falls back to the paid Agnes video model. A health check does not submit a generation request.

Provider keys must remain in Supabase Edge Function secrets, never browser code, public repositories, or `NEXT_PUBLIC_*` variables.
