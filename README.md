# AI Video Studio

An AI-powered video creation workspace designed to bring generation, creative planning, and editing into one place.

## Planned capabilities
- Text-to-video and image-to-video generation through configured providers
- AI-assisted scripts, prompts, and storyboards
- Project library and generation history
- Video assembly and editing workflows
- Provider usage tracking and budget controls

## Initial architecture
- Next.js and TypeScript frontend
- Supabase for authentication, database, and storage
- Server-side provider adapters for Agnes AI, Hugging Face, and BytePlus
- FFmpeg-based processing where a suitable worker environment is available

## Important
Generation features must be connected to verified provider endpoints and tested before being presented as working. API keys must remain server-side and must never be committed to this repository.

This repository is the starting point; planned capabilities are not yet implemented.