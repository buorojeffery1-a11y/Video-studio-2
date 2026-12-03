# Video Studio

Next.js and Supabase AI video workspace.

## Video engines
- LTX-2.5: existing hosted Hugging Face integration, unchanged.
- Personal AI Video Generator: independent asynchronous text-to-video adapter in Supabase Edge Function personal-video-generate. Completed footage is copied to the private video-studio-media bucket and tracked in public.generation_jobs.

The personal provider adapter is deliberately disabled by default. It expects BIGMODEL_API_KEY, optional BIGMODEL_VIDEO_MODEL (default cogvideox-flash), and BIGMODEL_VIDEO_ENABLED=true. Do not enable until the provider account confirms the exact model ID, free quota and billing terms. The current public API reference documents cogvideox-3, while a recent free-tier listing names CogVideoX-Flash; this project does not assume those model IDs are interchangeable. Health checks never submit a generation request.

Provider keys must remain in Supabase Edge Function secrets, never browser code or NEXT_PUBLIC variables.
