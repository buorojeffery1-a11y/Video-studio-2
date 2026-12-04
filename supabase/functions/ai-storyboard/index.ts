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
function clampInt(value: unknown, min: number, max: number, fallback: number) {
  const parsed = Number(value);
  return Number.isFinite(parsed) ? Math.min(max, Math.max(min, Math.round(parsed))) : fallback;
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
  const userClient = createClient(url, anon, { global: { headers: { Authorization: auth } } });
  if (jwtRole(auth) !== "service_role") {
    const { data: { user }, error } = await userClient.auth.getUser();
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
      const imageModel = (data.models || []).find((m: any) =>
        String(m.name || "").endsWith(Deno.env.get("GEMINI_IMAGE_MODEL") || "gemini-3.1-flash-image") &&
        (m.supportedGenerationMethods || []).includes("generateContent")
      );
      return reply({
        ok: !!model, keyValid: true, model: model?.name || null,
        imageModel: imageModel?.name || null,
        message: model ? "Gemini text API key is valid." : "Key is valid, but Gemini 2.5 Flash was not listed for this key.",
      });
    }

    if (action === "script") {
      const idea = String(body.prompt || "").trim().slice(0, 3000);
      const previous = String(body.previousScript || "").trim().slice(0, 6000);
      const notes = String(body.revisionNotes || "").trim().slice(0, 1200);
      if (!idea && !previous) return reply({ error: "Describe your video idea first." }, 400);
      const instruction = [
        "You are a collaborative short-film script assistant for a creator. Turn the user's idea into a clear, shootable short-video script.",
        "Keep the creator's core idea. Use a strong opening hook, clear visual actions, logical progression and satisfying ending.",
        "Write narration/dialogue separately from visual directions. Avoid vague filler. Keep it suitable for a short social video.",
        previous ? "Revise this existing script while preserving what works:\n" + previous : "Create a first script draft from this idea: " + idea,
        notes ? "Creator's requested changes: " + notes : "",
        "Return JSON with title, logline, script, characters, and visual_direction. Script should be divided into numbered scenes with concise action and narration/dialogue.",
      ].filter(Boolean).join("\n\n");
      const scriptSchema = { type: "OBJECT", properties: {
        title: { type: "STRING" }, logline: { type: "STRING" }, script: { type: "STRING" },
        characters: { type: "STRING" }, visual_direction: { type: "STRING" },
      }, required: ["title", "logline", "script", "characters", "visual_direction"] };
      const response = await fetch("https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent", {
        method: "POST", headers: { "Content-Type": "application/json", "x-goog-api-key": apiKey },
        body: JSON.stringify({ contents: [{ role: "user", parts: [{ text: instruction }] }], generationConfig: { responseMimeType: "application/json", responseSchema: scriptSchema, temperature: 0.65, maxOutputTokens: 2200 } }),
        signal: AbortSignal.timeout(45000),
      });
      const result: any = await response.json().catch(() => ({}));
      if (!response.ok) return reply({ error: result?.error?.message || `Gemini returned HTTP ${response.status}` }, 502);
      const output = result?.candidates?.[0]?.content?.parts?.map((part: any) => part.text || "").join("") || "";
      let draft: any;
      try { draft = JSON.parse(output); } catch { return reply({ error: "The AI script response was incomplete. Please try again." }, 502); }
      if (!String(draft.script || "").trim()) return reply({ error: "The AI returned an empty script. Please try again." }, 502);
      return reply({ ok: true, draft: {
        title: String(draft.title || "Untitled video").slice(0, 160),
        logline: String(draft.logline || "").slice(0, 500),
        script: String(draft.script || "").slice(0, 6000),
        characters: String(draft.characters || "").slice(0, 1200),
        visual_direction: String(draft.visual_direction || "").slice(0, 1200),
      } });
    }

    if (action === "generate-images") {
      const scenes = Array.isArray(body.scenes) ? body.scenes.slice(0, 5) : [];
      if (!scenes.length) return reply({ error: "Provide at least one storyboard scene." }, 400);
      const aspectRatio = ["9:16", "16:9", "1:1", "4:3", "3:4"].includes(body.aspectRatio) ? body.aspectRatio : "9:16";
      const mood = String(body.mood || "cinematic warm").slice(0, 80);
      const reference = body.reference && typeof body.reference === "object" ? body.reference : null;
      if (reference && (!["image/jpeg", "image/png", "image/webp"].includes(reference.mimeType) ||
        typeof reference.data !== "string" || reference.data.length > 9_000_000)) {
        return reply({ error: "Reference image must be a JPG, PNG or WebP under about 6 MB." }, 400);
      }
      const serviceKey = Deno.env.get("SUPABASE_SERVICE_ROLE_KEY") || "";
      if (!serviceKey) return reply({ error: "Private media storage is not configured on the server." }, 503);
      const storage = createClient(url, serviceKey);
      const bucket = "video-studio-media";
      const imageModel = Deno.env.get("GEMINI_IMAGE_MODEL") || "gemini-3.1-flash-image";
      const output: Array<{ scene: number; path: string; signedUrl: string; mimeType: string }> = [];

      for (let i = 0; i < scenes.length; i++) {
        const scene = scenes[i] || {};
        const visualPrompt = String(scene.imagePrompt || scene.prompt || "").trim().slice(0, 3000);
        if (!visualPrompt) return reply({ error: `Scene ${i + 1} is missing its image prompt.` }, 400);
        const parts: any[] = [{
          text: [
            "Create one photorealistic cinematic film still for a scene in a coherent short film.",
            "Visual mood: " + mood + ".",
            "Maintain the subject identity and visual continuity from the supplied reference image if one is present.",
            "No captions, lettering, logos, watermarks, borders or UI elements.",
            "Scene description: " + visualPrompt,
          ].join("\n"),
        }];
        if (reference?.data) parts.push({ inlineData: { mimeType: reference.mimeType, data: reference.data } });
        const response = await fetch(
          `https://generativelanguage.googleapis.com/v1beta/models/${encodeURIComponent(imageModel)}:generateContent`,
          {
            method: "POST",
            headers: { "Content-Type": "application/json", "x-goog-api-key": apiKey },
            body: JSON.stringify({
              contents: [{ role: "user", parts }],
              generationConfig: {
                responseModalities: ["IMAGE"],
                imageConfig: { aspectRatio, imageSize: "1K" },
              },
            }),
            signal: AbortSignal.timeout(90000),
          },
        );
        const result: any = await response.json().catch(() => ({}));
        if (!response.ok) {
          const message = result?.error?.message || `Gemini image generation returned HTTP ${response.status}`;
          return reply({ error: message, failedScene: i + 1, completedScenes: output.length }, 502);
        }
        const imagePart = result?.candidates?.[0]?.content?.parts?.find((part: any) => part.inlineData?.data);
        if (!imagePart) return reply({ error: `Gemini did not return an image for scene ${i + 1}.`, failedScene: i + 1, completedScenes: output.length }, 502);
        const mimeType = imagePart.inlineData.mimeType || "image/png";
        const extension = mimeType === "image/jpeg" ? "jpg" : mimeType === "image/webp" ? "webp" : "png";
        const bytes = Uint8Array.from(atob(imagePart.inlineData.data), (c) => c.charCodeAt(0));
        const path = `${(await userClient.auth.getUser()).data.user?.id || "owner"}/story-studio/${Date.now()}-${crypto.randomUUID()}-${i + 1}.${extension}`;
        const { error: uploadError } = await storage.storage.from(bucket).upload(path, bytes, {
          contentType: mimeType, upsert: false,
        });
        if (uploadError) return reply({ error: "Generated image could not be saved to private storage: " + uploadError.message }, 500);
        const { data: signed, error: signedError } = await storage.storage.from(bucket).createSignedUrl(path, 3600);
        if (signedError || !signed?.signedUrl) return reply({ error: "Image saved, but a preview link could not be created." }, 500);
        output.push({ scene: i + 1, path, signedUrl: signed.signedUrl, mimeType });
      }
      return reply({ ok: true, images: output, expiresInSeconds: 3600, model: imageModel });
    }

    if (action !== "create") return reply({ error: "Use action=script, create, generate-images or health." }, 400);
    const prompt = String(body.prompt || "").trim().slice(0, 3000);
    if (!prompt) return reply({ error: "Describe the video idea first." }, 400);
    const sceneCount = clampInt(body.sceneCount, 3, 5, 4);
    const durationSeconds = clampInt(body.durationSeconds, 3, 6, 4);
    const aspectRatio = ["16:9", "9:16", "1:1"].includes(body.aspectRatio) ? body.aspectRatio : "9:16";
    const schema = {
      type: "OBJECT",
      properties: {
        title: { type: "STRING" }, overall_style: { type: "STRING" }, continuity_notes: { type: "STRING" },
        scenes: { type: "ARRAY", items: { type: "OBJECT", properties: {
          scene: { type: "INTEGER" }, duration_seconds: { type: "INTEGER" },
          prompt: { type: "STRING" }, voiceover: { type: "STRING" }, imagePrompt: { type: "STRING" }, caption: { type: "STRING" }, suggestedMotion: { type: "STRING" },
        }, required: ["scene", "duration_seconds", "prompt", "voiceover", "imagePrompt", "caption", "suggestedMotion"] } },
      },
      required: ["title", "overall_style", "continuity_notes", "scenes"],
    };
    const instruction = [
      "You are a professional short-form film director and visual storyboard artist.",
      `Create exactly ${sceneCount} connected scenes for a ${aspectRatio} video. Each scene should be ${durationSeconds} seconds.`,
      "Create a coherent mini-story with a strong opening, development, and ending.",
      "Maintain exact character identity, face, hair, clothing, age appearance, props, environment and lighting continuity in every scene.",
      "Vary composition across wide establishing shot, medium action shot and close-up. Describe subject, action, lens feel, camera angle, lighting, atmosphere and realistic details.",
      "The prompt and imagePrompt must both contain a detailed standalone photorealistic visual prompt for that shot. Keep voiceover separate from the image prompt. Do not ask the image model to draw captions, text, logos or watermarks.",
      "Write a concise voiceover line for each scene, as a separate field.",
      "Captions must be short subtitles. suggestedMotion must be exactly one of: Slow Zoom In, Slow Zoom Out, Pan Left, Pan Right.",
      "Return valid JSON matching the supplied schema.",
      "Story: " + prompt,
    ].join("\n");
    const response = await fetch("https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent", {
      method: "POST",
      headers: { "Content-Type": "application/json", "x-goog-api-key": apiKey },
      body: JSON.stringify({
        contents: [{ role: "user", parts: [{ text: instruction }] }],
        generationConfig: { responseMimeType: "application/json", responseSchema: schema, temperature: 0.55, maxOutputTokens: 3500 },
      }),
      signal: AbortSignal.timeout(45000),
    });
    const result: any = await response.json().catch(() => ({}));
    if (!response.ok) return reply({ error: result?.error?.message || `Gemini returned HTTP ${response.status}` }, 502);
    const text = result?.candidates?.[0]?.content?.parts?.map((p: any) => p.text || "").join("") || "";
    let storyboard: any;
    try { storyboard = JSON.parse(text); } catch { return reply({ error: "Gemini returned an invalid storyboard. Try again with a simpler idea." }, 502); }
    if (!Array.isArray(storyboard.scenes) || storyboard.scenes.length !== sceneCount) {
      return reply({ error: "Gemini did not return the requested number of scenes. Please try again." }, 502);
    }
    storyboard.scenes = storyboard.scenes.map((scene: any, index: number) => ({
      scene: index + 1,
      duration_seconds: clampInt(scene.duration_seconds, 3, 6, durationSeconds),
      prompt: String(scene.prompt || scene.imagePrompt || "").slice(0, 3000),
      voiceover: String(scene.voiceover || "").slice(0, 500),
      imagePrompt: String(scene.imagePrompt || scene.prompt || "").slice(0, 3000),
      caption: String(scene.caption || "").slice(0, 180),
      suggestedMotion: ["Slow Zoom In", "Slow Zoom Out", "Pan Left", "Pan Right"].includes(scene.suggestedMotion) ? scene.suggestedMotion : "Slow Zoom In",
    }));
    return reply({ ok: true, storyboard });
  } catch (error) {
    return reply({ error: error instanceof Error ? error.message : "Storyboard generation failed." }, 500);
  }
});