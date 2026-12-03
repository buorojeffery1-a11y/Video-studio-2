import "jsr:@supabase/functions-js/edge-runtime.d.ts";
import { createClient } from "npm:@supabase/supabase-js@2";

const cors = {
  "Access-Control-Allow-Origin": "*",
  "Access-Control-Allow-Headers": "authorization, x-client-info, apikey, content-type",
  "Access-Control-Allow-Methods": "POST, OPTIONS",
};
const reply = (body: unknown, status = 200) => new Response(JSON.stringify(body), {
  status, headers: { ...cors, "Content-Type": "application/json" },
});
function jwtRole(auth: string) {
  try {
    const part = auth.slice(7).split(".")[1].replace(/-/g, "+").replace(/_/g, "/");
    return JSON.parse(atob(part)).role || "";
  } catch { return ""; }
}
Deno.serve(async (req: Request) => {
  if (req.method === "OPTIONS") return new Response("ok", { headers: cors });
  if (req.method !== "POST") return reply({ error: "Use POST." }, 405);
  const auth = req.headers.get("Authorization") || "";
  if (!auth.startsWith("Bearer ")) return reply({ error: "Sign in is required." }, 401);
  const url = Deno.env.get("SUPABASE_URL") || "";
  const anon = Deno.env.get("SUPABASE_ANON_KEY") || "";
  const token = Deno.env.get("HF_TOKEN") || "";
  if (!url || !anon) return reply({ error: "Supabase configuration is incomplete." }, 500);
  const sb = createClient(url, anon, { global: { headers: { Authorization: auth } } });
  if (jwtRole(auth) !== "service_role") {
    const { data: { user }, error } = await sb.auth.getUser();
    if (error || !user) return reply({ error: "Your sign-in session is invalid. Sign in again." }, 401);
  }
  if (!token) return reply({ ok: false, tokenConfigured: false, error: "HF_TOKEN is not configured in Supabase Edge Function secrets." }, 503);
  try {
    const who = await fetch("https://huggingface.co/api/whoami-v2", {
      headers: { Authorization: `Bearer ${token}` }, signal: AbortSignal.timeout(12000),
    });
    if (!who.ok) return reply({
      ok: false, tokenConfigured: true, tokenValid: false,
      error: who.status === 401 ? "HF_TOKEN is not valid. Replace it with a Hugging Face read token." : `Hugging Face account check returned HTTP ${who.status}.`,
    });
    const profile: any = await who.json();
    const spaceResponse = await fetch("https://huggingface.co/api/spaces/Lightricks/LTX-2.5", { signal: AbortSignal.timeout(12000) });
    let space: any = {};
    try { space = await spaceResponse.json(); } catch { /* status is enough */ }
    const modelResponse = await fetch("https://huggingface.co/api/models/Lightricks/LTX-2.5-Diffusers", {
      headers: { Authorization: `Bearer ${token}` }, signal: AbortSignal.timeout(12000),
    });
    return reply({
      ok: true, tokenConfigured: true, tokenValid: true, accountTier: profile?.isPro ? "pro" : "free", spaceReachable: spaceResponse.ok,
      spaceRuntime: space?.runtime?.stage || space?.runtime?.hardware?.current || "status unavailable",
      modelAccess: modelResponse.ok ? "granted" : modelResponse.status === 403 ? "restricted_or_license_not_accepted" : `http_${modelResponse.status}`,
      apiEndpoint: "/run", message: "Hugging Face token validated. The generator can now attempt the hosted LTX-2.5 Space.",
    });
  } catch (e) {
    return reply({ ok: false, tokenConfigured: true, error: e instanceof Error ? e.message : "Hugging Face connection check failed." }, 502);
  }
});