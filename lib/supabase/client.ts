import { createClient, type SupabaseClient } from "@supabase/supabase-js";

let browserClient: SupabaseClient | null = null;

/**
 * Creates one browser-side Supabase client for the Video Studio project.
 * The project URL has a safe public fallback so Netlify does not need that
 * environment variable. Only a publishable (or legacy anon) key is accepted.
 * Never place a service-role/secret key here.
 */
export function getSupabaseBrowserClient(): SupabaseClient {
  const url =
    process.env.NEXT_PUBLIC_SUPABASE_URL ||
    "https://tehaawsgcujzudsfpoop.supabase.co";
  const publishableKey =
    process.env.NEXT_PUBLIC_SUPABASE_PUBLISHABLE_KEY ||
    process.env.NEXT_PUBLIC_SUPABASE_ANON_KEY;

  if (
    !publishableKey ||
    publishableKey === "YOUR_SUPABASE_PUBLISHABLE_KEY" ||
    publishableKey === "YOUR_SUPABASE_ANON_KEY"
  ) {
    throw new Error(
      "Supabase public key is missing. Set NEXT_PUBLIC_SUPABASE_PUBLISHABLE_KEY in your deployment environment."
    );
  }

  if (!browserClient) {
    browserClient = createClient(url, publishableKey);
  }

  return browserClient;
}
