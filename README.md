

## Auto Edit and Social Media Hub

- `/editor` includes local clip ordering, trim points, caption burn-in, background audio mixing, browser-side WebM rendering, download, and optional private Supabase Storage persistence. Rendering uses the browser's MediaRecorder and Canvas capture APIs; keep the tab open. Long or high-resolution projects may exceed a phone browser's memory limits. The editor does not yet provide speech-to-text captions, true multi-track timeline editing, or cloud rendering.
- `/social` explains the official account connection requirements for Instagram, Facebook Pages, TikTok, and YouTube. The publishing dashboard is not live until platform developer apps, OAuth redirect URLs, review/permissions, and server-side token storage are configured. Never collect social passwords.
- Supabase migration `video_studio_storage_and_social_queue` creates a private `video-studio-media` bucket and owner-scoped `social_accounts` and `social_posts` tables.

### Required platform setup before direct publishing

Create official developer apps and configure OAuth credentials for each service. Keep all client secrets and refresh tokens server-side only; do not add them to `NEXT_PUBLIC_*` variables or commit them to GitHub. Instagram publishing requires a Business or Creator account and Meta permissions; Facebook publishing targets Pages; TikTok direct posting requires Content Posting API approval; YouTube uploads require OAuth and YouTube Data API access. Platform review and account eligibility can limit publishing.


The Social Media Hub also supports saving authenticated per-platform post drafts in social_posts; these are private to the signed-in user. It does not publish until official OAuth credentials and provider publishing integrations are installed.
