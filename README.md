# Video Studio

Video Studio is a Next.js and Supabase AI video workspace.

## Video engines

- LTX-2.5: the existing hosted Hugging Face integration remains unchanged.
- Personal AI Video Generator: a separate asynchronous text-to-video adapter in the Supabase Edge Function personal-video-generate. Completed footage is copied into the private video-studio-media bucket and tracked in public.generation_jobs.
- Auto Edit: the existing editor remains available at /editor.

The personal provider adapter is deliberately disabled by default. It expects BIGMODEL_API_KEY, optional BIGMODEL_VIDEO_MODEL (default cogvideox-flash), and BIGMODEL_VIDEO_ENABLED=true. Do not enable it until the provider account confirms the exact model ID, free quota and billing terms. Health checks never submit a generation request.

Provider keys must remain in Supabase Edge Function secrets, never browser code or NEXT_PUBLIC variables.

## Auto Edit and Social Media

- /editor provides browser-side editing/export to WebM. Large projects may exceed phone browser memory.
- /social saves private post drafts. Actual OAuth and direct publishing for Instagram, Facebook Pages, TikTok and YouTube still require the user's developer apps, credentials, platform approvals and server-side token vault. Scheduled posting needs OAuth connections and a scheduled worker/cron; it is not represented as active yet.
- Never put provider API keys, OAuth client secrets, refresh tokens, or Supabase service-role keys in browser variables or source control.

## Deployment

Build command: npm run build. The Supabase project URL and browser-safe publishable key have public fallbacks in lib/supabase/client.ts. Do not set NEXT_PUBLIC_SUPABASE_PUBLISHABLE_KEY to the site URL; it must be a Supabase publishable key. Keep service-role keys and provider API secrets exclusively server-side.
