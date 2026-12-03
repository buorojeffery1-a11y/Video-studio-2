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
  const apiKey = Deno.env.get("GEMINI_API_KEY") || "";
  if (!url || !anon) return reply({ error: "Supabase configuration is incomplete." }, 500);
  const sb = createClient(url, anon, { global: { headers: { Authorization: auth } } });
  if (jwtRole(auth) !== "service_role") {
    const { data: { user }, error } = await sb.auth.getUser();
    if (error || !user) return reply({ error: "Your sign-in session is invalid. Sign in again." }, 401);
  }
  if (!apiKey) return reply({ error: "GEMINI_API_KEY is missing from Supabase Edge Function secrets." }, 503);
  try {
    const body = await req.json();
    const action = String(body.action || "create");
    if (action === "health") {
      const response = await fetch("https://generativelanguage.googleapis.com/v1beta/models", {
        headers: { "x-goog-api-key": apiKey }, signal: AbortSignal.timeout(12000),
      });
      const data: any = await response.json().catch(() => ({}));
      if (!response.ok) return reply({ ok: false, error: data?.error?.message || `Gemini model check returned HTTP ${response.status}` });
      const model = (data.models || []).find((m: any) =>
        String(m.name || "").endsWith("gemini-2.5-flash") &&
        (m.supportedGenerationMethods || []).includes("generateContent")
      );
      return reply({ ok: !!model, keyValid: true, model: model?.name || null, message: model ? "Gemini API key is valid and Gemini 2.5 Flash supports content generation." : "Key is valid, but Gemini 2.5 Flash was not listed for this key." });
    }
    if (action !== "create") return reply({ error: "Use action=create or health." }, 400);
    const prompt = String(body.prompt || "").trim().slice(0, 3000);
    if (!prompt) return reply({ error: "Describe the video idea first." }, 400);
    const sceneCount = Math.min(4, Math.max(2, Number(body.sceneCount || 3)));
    const durationSeconds = Math.min(8, Math.max(4, Number(body.durationSeconds || 5)));
    const aspectRatio = ["16:9", "9:16", "1:1", "4:3", "3:4"].includes(body.aspectRatio) ? body.aspectRatio : "16:9";
    const schema = {
      type: "OBJECT",
      properties: {
        title: { type: "STRING" }, overall_style: { type: "STRING" }, continuity_notes: { type: "STRING" },
        scenes: { type: "ARRAY", items: { type: "OBJECT", properties: {
          scene: { type: "INTEGER" }, duration_seconds: { type: "INTEGER" }, prompt: { type: "STRING" },
          voiceover: { type: "STRING" }, caption: { type: "STRING" },
        }, required: ["scene", "duration_seconds", "prompt", "voiceover", "caption"] } },
      },
      required: ["title", "overall_style", "continuity_notes", "scenes"],
    };
    const instruction = [
      "You are a professional short-form film director and AI video prompt engineer.",
      `Create exactly ${sceneCount} connected scenes for a ${aspectRatio} video. Each scene should be ${durationSeconds} seconds.`,
      "The scenes must form one coherent mini-story with a clear opening, development, and ending.",
      "Keep the same characters, clothing, objects, environment, lighting, and visual style consistent across all scenes.",
      "Each scene prompt must be standalone and detailed enough to generate independently. Include camera movement, subject action, composition, lighting, texture, and realistic motion.",
      "Write visual-only prompts: do not ask the video model to speak, narrate, display subtitles, or render text. Voiceover and captions are separate fields for the editor.",
      "Avoid logos, watermarks, on-screen text, sudden character changes, impossible object continuity, and abrupt camera jumps.",
      "Write voiceover as a concise separate narration line and caption as a short subtitle. Return valid JSON matching the supplied schema.",
      "Video idea: " + prompt,
    ].join("\n");
    const response = await fetch("https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent", {
      method: "POST",
      headers: { "Content-Type": "application/json", "x-goog-api-key": apiKey },
      body: JSON.stringify({
        contents: [{ role: "user", parts: [{ text: instruction }] }],
        generationConfig: { responseMimeType: "application/json", responseSchema: schema, temperature: 0.55, maxOutputTokens: 3000 },
      }),
      signal: AbortSignal.timeout(45000),
    });
    const result: any = await response.json().catch(() => ({}));
    if (!response.ok) return reply({ error: result?.error?.message || `Gemini returned HTTP ${response.status}` }, 502);
    const text = result?.candidates?.[0]?.content?.parts?.map((p: any) => p.text || "").join("") || "";
    let storyboard: any;
    try { storyboard = JSON.parse(text); } catch { return reply({ error: "Gemini returned an invalid storyboard. Try again with a simpler idea." }, 502); }
    if (!Array.isArray(storyboard.scenes) || storyboard.scenes.length !== sceneCount) return reply({ error: "Gemini did not return the requested number of scenes. Please try again." }, 502);
    storyboard.scenes = storyboard.scenes.map((scene: any, index: number) => ({
      scene: index + 1, duration_seconds: Math.min(8, Math.max(4, Number(scene.duration_seconds || durationSeconds))),
      prompt: String(scene.prompt || "").slice(0, 3000), voiceover: String(scene.voiceover || "").slice(0, 500),
      caption: String(scene.caption || "").slice(0, 180),
    }));
    return reply({ ok: true, storyboard });
  } catch (error) {
    return reply({ error: error instanceof Error ? error.message : "Storyboard generation failed." }, 500);
  }
});