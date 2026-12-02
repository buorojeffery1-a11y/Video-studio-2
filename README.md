# AI Video Studio

An AI-powered video creation workspace designed to bring generation, creative planning, and editing into one place.

## Current build
- Responsive dashboard and creation workspace
- Text-to-video, image-to-video, and video-restyle mode selection UI
- Prompt entry, aspect-ratio and duration controls
- Provider status placeholders for Agnes AI, Hugging Face, and BytePlus
- Clear setup states: no provider is claimed to be live until connected and tested

## Stack
- Next.js 14 / React 18 / TypeScript
- Tailwind CSS
- Supabase is planned for authentication, database, and storage
- Server-side provider adapters are planned for generation APIs

## Run locally
1. Install Node.js 20 or newer.
2. Run `npm install`.
3. Run `npm run dev`.
4. Open `http://localhost:3000`.

## Security
Never commit API keys, access tokens, service-role keys, or passwords. Provider credentials must be stored in server-side environment variables or a secrets manager.

## Important
This is the initial frontend foundation. Video generation, authentication, project persistence, and export are not yet implemented. Each provider endpoint, model, quota, and cost must be verified before enabling live generation.
