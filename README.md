# Video Studio

## Live generation setup

The `/generate` page submits real asynchronous video-generation tasks through the authenticated Supabase Edge Function `video-generate`. API credentials remain server-side in Supabase Edge Function secrets.

Add these secrets in Supabase Dashboard → Edge Functions → Secrets:

- `AGNES_API_KEY` (required for Agnes)
- `AGNES_VIDEO_MODEL` (optional; defaults to `agnes-video-2.5-flash`)
- `BYTEPLUS_API_KEY` (optional)
- `BYTEPLUS_VIDEO_MODEL` (required to enable BytePlus; use the exact model ID enabled in your ModelArk account)
- `BYTEPLUS_VIDEO_ENDPOINT` (optional; defaults to the Singapore ModelArk endpoint)

The generation function supports Agnes create + polling and BytePlus ModelArk create + polling. A provider account must have the selected model activated and quota. Each generation can consume quota or money. Hugging Face video models are not yet wired into the live job worker because the correct Inference Provider/model pairing must be selected and tested first.

## Auto Edit and Social Media

- `/editor` provides browser-side editing/export to WebM. Large projects may exceed phone browser memory.
- `/social` saves private post drafts. Actual OAuth and direct publishing for Instagram, Facebook Pages, TikTok and YouTube still require the user's developer apps, credentials, platform approvals and server-side token vault. Scheduled posting needs the OAuth connections and a scheduled worker/cron; it is not represented as active yet.
- Never put provider API keys, OAuth client secrets, refresh tokens, or Supabase service-role keys in browser variables or source control.

## Netlify

Build command: `npm run build`. Use Netlify's Next.js runtime/plugin support.

The Supabase project URL and browser-safe publishable key have public fallbacks in `lib/supabase/client.ts`. Do not set `NEXT_PUBLIC_SUPABASE_PUBLISHABLE_KEY` to the site URL; it must be a Supabase publishable key. Keep service-role keys and provider API secrets exclusively server-side.
