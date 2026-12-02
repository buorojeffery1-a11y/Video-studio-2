# AI Video Studio

A responsive AI video creation workspace built with Next.js, React, TypeScript, Tailwind CSS and Supabase.

## Supabase setup

The app uses the dedicated Video Studio Supabase project, not the KoraTales project.

1. Copy `.env.example` to `.env.local` for local development.
2. Set `NEXT_PUBLIC_SUPABASE_URL` to the Video Studio project URL.
3. Set `NEXT_PUBLIC_SUPABASE_PUBLISHABLE_KEY` to the project's publishable key (the `sb_publishable_...` key).
4. In Netlify, add those same two variables under **Site configuration → Environment variables**, then trigger a new deploy.
5. In Supabase Authentication → URL Configuration, set the Site URL to your deployed website URL and add that URL plus its preview URL to Redirect URLs.

Only the publishable key belongs in browser environment variables. Never put a Supabase secret/service-role key in the frontend, GitHub, or a `NEXT_PUBLIC_` variable.

## Authentication

The app includes Supabase email/password sign-up, sign-in, session persistence and sign-out. If email confirmation is enabled in Supabase Auth, new users must confirm their email before signing in.

## Current scope

The dashboard and authentication are being built in stages. Video provider integrations are not active until each provider endpoint and quota has been verified and tested.
