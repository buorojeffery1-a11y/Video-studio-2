import { createClient, type SupabaseClient } from "@supabase/supabase-js";

let browserClient: SupabaseClient | null = null;

// This is a Supabase publishable key, designed to be used by browser clients.
// Access to data is still controlled by the project's Row Level Security policies.
const DEFAULT_SUPABASE_URL = "https://tehaawsgcujzudsfpoop.supabase.co";
const DEFAULT_SUPABASE_PUBLISHABLE_KEY =
  "sb_publishable_pRfZwn4PQFmkhbmtv34uIg_JNw9q9Kh";

export function getSupabaseBrowserClient(): SupabaseClient {
  const url = process.env.NEXT_PUBLIC_SUPABASE_URL || DEFAULT_SUPABASE_URL;
  const configuredKey =
    process.env.NEXT_PUBLIC_SUPABASE_PUBLISHABLE_KEY ||
    process.env.NEXT_PUBLIC_SUPABASE_ANON_KEY;

  // Ignore empty/example build placeholders and fall back to the project's
  // public publishable key. Never use a service-role or secret key in a browser.
  const publishableKey =
    configuredKey &&
    !configuredKey.toLowerCase().includes("placeholder") &&
    !configuredKey.startsWith("YOUR_")
      ? configuredKey
      : DEFAULT_SUPABASE_PUBLISHABLE_KEY;

  if (!browserClient) {
    browserClient = createClient(url, publishableKey);
  }

  return browserClient;
}
