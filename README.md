# AI Video Studio

An AI-powered video creation workspace designed to bring generation, creative planning, and editing into one place.

## Current build
- Responsive dashboard and creation workspace
- Text-to-video, image-to-video, and video-restyle mode selection UI
- Prompt entry, aspect-ratio and duration controls
- Dedicated Supabase project for Video Studio (separate from KoraTales)
- Supabase browser client setup and environment template
- User profiles, projects, generation jobs, and media asset tables
- Row Level Security policies for user-owned data
- Private Storage bucket for uploaded media
- Provider status placeholders; no provider is claimed live until connected and tested

## Stack
- Next.js 14 / React 18 / TypeScript
- Tailwind CSS
- Supabase Auth, Postgres, and Storage
- Server-side provider adapters planned for generation APIs

## Supabase setup
1. Copy `.env.example` to `.env.local`.
2. Set `NEXT_PUBLIC_SUPABASE_PUBLISHABLE_KEY` using the publishable key from the Video Studio Supabase project.
3. Install dependencies with `npm install`.
4. Run `npm run dev`.

The Supabase project URL is already set in the example file. Never use a service-role or secret key in browser code.

## Run locally
1. Install Node.js 20 or newer.
2. Run `npm install`.
3. Run `npm run dev`.
4. Open `http://localhost:3000`.

## Security
Never commit API keys, access tokens, service-role keys, or passwords. Provider credentials must be stored in server-side environment variables or a secrets manager.

## Important
The database and private media bucket are provisioned. The frontend environment still needs its publishable key configured on the development/deployment platform. Authentication screens, project persistence UI, video generation, and export are not yet implemented. Each provider endpoint, model, quota, and cost must be verified before enabling live generation.
