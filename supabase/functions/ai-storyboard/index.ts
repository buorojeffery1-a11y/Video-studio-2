import "jsr:@supabase/functions-js/edge-runtime.d.ts";
import { createClient } from "npm:@supabase/supabase-js@2";

const cors = {
  "Access-Control-Allow-Origin": "*",
  "Access-Control-Allow-Headers": "authorization, x-client-info, apikey, content-type",
  "Access-Control-Allow-Methods": "POST, OPTIONS",
};
const reply = (body: unknown, status = 200) =>
  new Response(JSON.stringify(body), { status, headers: { ...cors, "Content-Type": "application/json" } });
const clampInt = (value: unknown, min: number, max: number, fallback: number) => {
  const n = Number(value);
  return Number.isFinite(n) ? Math.min(max, Math.max(min, Math.round(n))) : fallback;
};
function jwtRole(auth: string) {
  try {
    const part = auth.slice(7).split(".")[1].replace(/-/g, "+").replace(/_/g, "/");
    return JSON.parse(atob(part)).role || "";
  } catch { return ""; }
}
function extractText(data: any): string {
  const content = data?.choices?.[0]?.message?.content;
  if (typeof content === "string") return content.trim();
  if (Array.isArray(content)) return content.map((part: any) => typeof part?.text === "string" ? part.text : "").join("\n").trim();
  return "";
}
function parseJson(text: string): any {
  const cleaned = text.trim().replace(/^\uFEFF/, "").replace(/^```(?:json)?\s*/i, "").replace(/\s*```$/, "");
  try {
    return JSON.parse(cleaned);
  } catch {
    // Models sometimes prepend a sentence before the JSON object.
    const start = cleaned.indexOf("{");
    if (start < 0) throw new Error("The AI returned text instead of a JSON storyboard. Please try approving the script again.");
    let depth = 0;
    let inString = false;
    let escaped = false;
    for (let i = start; i < cleaned.length; i++) {
      const ch = cleaned[i];
      if (inString) {
        if (escaped) escaped = false;
        else if (ch === "\\\\") escaped = true;
        else if (ch === '"' ) inString = false;
        continue;
      }
      if (ch === '"' ) inString = true;
      else if (ch === "{") depth++;
      else if (ch === "}") {
        depth--;
        if (depth === 0) {
          try { return JSON.parse(cleaned.slice(start, i + 1)); }
          catch { throw new Error("The AI storyboard JSON was malformed. Please approve the script again."); }
        }
      }
    }
    throw new Error("The AI storyboard JSON was incomplete. Please approve the script again.");
  }
}
async function freeLlmJson(apiKey: string, system: string, prompt: string, maxTokens = 3000) {
  const baseUrl = (Deno.env.get("FREELLMAPI_BASE_URL") || "https://video-studio-llm2.onrender.com/v1").replace(/\/+$/, "");
  const model = Deno.env.get("FREELLMAPI_MODEL") || "auto";
  const response = await fetch(baseUrl + "/chat/completions", {
    method: "POST",
    headers: { "Authorization": "Bearer " + apiKey, "Content-Type": "application/json" },
    body: JSON.stringify({
      model,
      messages: [
        { role: "system", content: system + "\nReturn only valid JSON. Do not use markdown fences." },
        { role: "user", content: prompt },
      ],
      max_tokens: maxTokens,
    }),
    signal: AbortSignal.timeout(90000),
  });
  const data: any = await response.json().catch(() => ({}));
  if (!response.ok) {
    const message = data?.error?.message || data?.message || "FreeLLMAPI returned HTTP " + response.status;
    console.error("FreeLLMAPI request failed", response.status, message);
    throw new Error(message);
  }
  const text = extractText(data);
  if (!text) throw new Error("FreeLLMAPI returned an empty response.");
  return { value: parseJson(text), model: data?.model || model };
}
 
async function cloudflareRun(model: string, input: Record<string, unknown>) {
  const accountId = Deno.env.get("CLOUDFLARE_ACCOUNT_ID") || "";
  const token = Deno.env.get("CLOUDFLARE_API_TOKEN") || "";
  if (!accountId || !token) throw new Error("Cloudflare credentials are missing from Supabase Edge Function secrets.");
  const response = await fetch("https://api.cloudflare.com/client/v4/accounts/" + encodeURIComponent(accountId) + "/ai/run/" + model, {
    method: "POST",
    headers: { "Authorization": "Bearer " + token, "Content-Type": "application/json" },
    body: JSON.stringify(input),
    signal: AbortSignal.timeout(90000),
  });
  const data: any = await response.json().catch(() => ({}));
  if (!response.ok || data?.success === false) {
    const detail = data?.errors?.[0]?.message || data?.error || "Cloudflare Workers AI returned HTTP " + response.status;
    throw new Error(String(detail).slice(0, 400));
  }
  return data?.result ?? data;
}
async function reserveCloudflareUsage(admin: any, usageType: "storyboard" | "fallback_image", limit: number) {
  const today = new Date().toISOString().slice(0, 10);
  const { count, error: countError } = await admin.from("cloudflare_ai_daily_usage")
    .select("id", { count: "exact", head: true })
    .eq("usage_date", today).eq("usage_type", usageType);
  if (countError) throw new Error("Cloudflare usage protection could not check its daily limit: " + countError.message);
  if ((count || 0) >= limit) return false;
  const { error: insertError } = await admin.from("cloudflare_ai_daily_usage")
    .insert({ usage_date: today, usage_type: usageType });
  if (insertError) throw new Error("Cloudflare usage protection could not record this request: " + insertError.message);
  return true;
}

Deno.serve(async (req: Request) => {
  if (req.method === "OPTIONS") return new Response("ok", { headers: cors });
  if (req.method !== "POST") return reply({ error: "Use POST." }, 405);
  const auth = req.headers.get("Authorization") || "";
  if (!auth.startsWith("Bearer ")) return reply({ error: "Sign in is required." }, 401);

  const url = Deno.env.get("SUPABASE_URL") || "";
  const anon = Deno.env.get("SUPABASE_ANON_KEY") || "";
  const serviceKey = Deno.env.get("SUPABASE_SERVICE_ROLE_KEY") || "";
  if (!url || !anon || !serviceKey) return reply({ error: "Supabase server configuration is incomplete." }, 503);
  const userClient = createClient(url, anon, { global: { headers: { Authorization: auth } } });
  let userId = "";
  if (jwtRole(auth) !== "service_role") {
    const { data: { user }, error } = await userClient.auth.getUser();
    if (error || !user) return reply({ error: "Your sign-in session is invalid. Sign in again." }, 401);
    userId = user.id;
  }
  const admin = createClient(url, serviceKey);

  try {
    const body = await req.json();
    const action = String(body.action || "create");

    if (action === "health") {
      const checks = {
        freellmapi: !!Deno.env.get("FREELLMAPI_API_KEY"),
        cloudinary: !!Deno.env.get("CLOUDINARY_CLOUD_NAME") &&
          !!Deno.env.get("CLOUDINARY_API_KEY") && !!Deno.env.get("CLOUDINARY_API_SECRET"),
        cloudflare: !!Deno.env.get("CLOUDFLARE_ACCOUNT_ID") && !!Deno.env.get("CLOUDFLARE_API_TOKEN"),
        cloudflareUsageProtection: true,
        storage: !!serviceKey,
      };
      return reply({ ok: Object.values(checks).every(Boolean), configured: checks, message: "Configuration check only; no provider generation was started." });
    }

    if (action === "script") {
      const apiKey = Deno.env.get("FREELLMAPI_API_KEY") || "";
      if (!apiKey) return reply({ error: "FREELLMAPI_API_KEY is missing from Supabase Edge Function secrets." }, 503);
      const idea = String(body.prompt || "").trim().slice(0, 3000);
      const previous = String(body.previousScript || "").trim().slice(0, 6000);
      const notes = String(body.revisionNotes || "").trim().slice(0, 1200);
      if (!idea && !previous) return reply({ error: "Describe your video idea first." }, 400);
      const system = "You are a collaborative short-film script assistant. Preserve the creator's core idea. Create a strong hook, clear visual actions, logical progression and satisfying ending. Separate narration/dialogue from visual directions. Keep it suitable for a short social video. Return a JSON object with title, logline, script, characters, visual_direction. The script should have numbered scenes with concise action and narration/dialogue.";
      const prompt = previous
        ? "Revise this script while preserving what works:\n" + previous + "\nCreator's requested changes: " + notes
        : "Create a first script draft from this idea:\n" + idea;
      let draft: any;
      let model = Deno.env.get("FREELLMAPI_MODEL") || "auto";
      try {
        const first = await freeLlmJson(apiKey, system, prompt, 3000);
        draft = first.value;
        model = first.model;
      } catch (firstError) {
        console.warn("Script response was not valid JSON; retrying once with compact output.", String(firstError).slice(0, 240));
        const retrySystem = "You are a short-form video script writer. Output exactly one valid JSON object and nothing else. Required keys: title (string), logline (string), script (string with numbered scenes and narration/dialogue), characters (string), visual_direction (string). No markdown, no introduction, no explanation. Keep the script concise and escape quotation marks correctly.";
        const retryPrompt = previous
          ? "Revise this script while preserving its core idea. Creator changes: " + notes + "\\nScript: " + previous + "\\nReturn the required JSON object."
          : "Write a concise short-form video script from this idea: " + idea + ". Include a strong hook, clear visual actions, narration/dialogue and a satisfying ending. Return the required JSON object.";
        const retry = await freeLlmJson(apiKey, retrySystem, retryPrompt, 5000);
        draft = retry.value;
        model = retry.model;
      }
      if (!String(draft.script || "").trim()) return reply({ error: "FreeLLMAPI returned an empty script. Please try again." }, 502);
      return reply({ ok: true, model, draft: {
        title: String(draft.title || "Untitled video").slice(0, 160),
        logline: String(draft.logline || "").slice(0, 500),
        script: String(draft.script || "").slice(0, 6000),
        characters: String(draft.characters || "").slice(0, 1200),
        visual_direction: String(draft.visual_direction || "").slice(0, 1200),
      }});
    }

    if (action === "create") {
      const accountId = Deno.env.get("CLOUDFLARE_ACCOUNT_ID") || "";
      const token = Deno.env.get("CLOUDFLARE_API_TOKEN") || "";
      if (!accountId || !token) return reply({ error: "Cloudflare credentials are missing from Supabase Edge Function secrets." }, 503);
      const prompt = String(body.prompt || "").trim().slice(0, 6000);
      if (!prompt) return reply({ error: "Approve a script or provide the story first." }, 400);
      const sceneCount = clampInt(body.sceneCount, 3, 5, 4);
      const durationSeconds = clampInt(body.durationSeconds, 3, 6, 4);
      const aspectRatio = ["16:9", "9:16", "1:1"].includes(body.aspectRatio) ? body.aspectRatio : "9:16";
      const allowed = await reserveCloudflareUsage(admin, "storyboard", clampInt(Deno.env.get("CLOUDFLARE_MAX_STORYBOARDS_PER_DAY"), 1, 500, 35));
      if (!allowed) return reply({ error: "Video Studio has reached its daily Cloudflare storyboard safety limit. Please try again after the daily reset." }, 429);
      const system = "You are a professional short-form film director and storyboard artist. Return one JSON object with title, overall_style, continuity_notes, and scenes. Each scene must contain scene (integer), duration_seconds (integer), prompt (detailed standalone shot description), voiceover (separate narration line), imagePrompt (detailed standalone image prompt), caption (short subtitle), and motionPrompt (describe actual visible physical movement from beginning to end: character actions, facial/body movement, object movement, and environmental motion; do not only describe camera movement), suggestedMotion (one of Slow Zoom In, Slow Zoom Out, Pan Left, Pan Right). Maintain exact character identity, face, hair, clothing, props, environment and lighting continuity across scenes. Do not request lettering, logos, watermarks or captions inside images.";
      const userPrompt = "Create exactly " + sceneCount + " connected scenes for a " + aspectRatio + " video. Each scene is " + durationSeconds + " seconds. Build a coherent mini-story with a strong opening, development and ending. Approved script: " + prompt;
      const schema = {
        type: "object",
        properties: {
          title: { type: "string" },
          overall_style: { type: "string" },
          continuity_notes: { type: "string" },
          scenes: { type: "array", minItems: sceneCount, maxItems: sceneCount, items: {
            type: "object",
            properties: {
              scene: { type: "integer" }, duration_seconds: { type: "integer" },
              prompt: { type: "string" }, voiceover: { type: "string" },
              imagePrompt: { type: "string" }, motionPrompt: { type: "string" }, caption: { type: "string" },
              suggestedMotion: { type: "string", enum: ["Slow Zoom In", "Slow Zoom Out", "Pan Left", "Pan Right"] }
            },
            required: ["scene","duration_seconds","prompt","voiceover","imagePrompt","motionPrompt","caption","suggestedMotion"]
          }}
        },
        required: ["title","overall_style","continuity_notes","scenes"]
      };
      try {
        const result: any = await cloudflareRun("@cf/meta/llama-3.3-70b-instruct-fp8-fast", {
          messages: [
            { role: "system", content: system + " Return valid JSON only." },
            { role: "user", content: userPrompt }
          ],
          max_tokens: 5000,
          response_format: { type: "json_schema", json_schema: schema }
        });
        let storyboard: any = result?.response ?? result;
        if (typeof storyboard === "string") storyboard = parseJson(storyboard);
        if (!Array.isArray(storyboard?.scenes) || storyboard.scenes.length !== sceneCount) {
          throw new Error("Cloudflare did not return the requested number of storyboard scenes. Please try again.");
        }
        storyboard.scenes = storyboard.scenes.map((scene: any, index: number) => ({
          scene: index + 1,
          duration_seconds: clampInt(scene.duration_seconds, 3, 6, durationSeconds),
          prompt: String(scene.prompt || scene.imagePrompt || "").slice(0, 3000),
          voiceover: String(scene.voiceover || "").slice(0, 500),
          imagePrompt: String(scene.imagePrompt || scene.prompt || "").slice(0, 3000),
          motionPrompt: String(scene.motionPrompt || scene.prompt || "").slice(0, 2000),
          caption: String(scene.caption || "").slice(0, 180),
          suggestedMotion: ["Slow Zoom In", "Slow Zoom Out", "Pan Left", "Pan Right"].includes(scene.suggestedMotion) ? scene.suggestedMotion : "Slow Zoom In"
        }));
        return reply({ ok: true, model: "@cf/meta/llama-3.3-70b-instruct-fp8-fast", storyboard, provider: "cloudflare" });
      } catch (error) {
        const message = error instanceof Error ? error.message : "Cloudflare storyboard generation failed.";
        console.error("Cloudflare storyboard generation failed", message);
        return reply({ error: message }, 502);
      }
    }

    if (action === "generate-images") {
      const cloudName = Deno.env.get("CLOUDINARY_CLOUD_NAME") || "";
      const cloudKey = Deno.env.get("CLOUDINARY_API_KEY") || "";
      const cloudSecret = Deno.env.get("CLOUDINARY_API_SECRET") || "";
      if (!cloudName || !cloudKey || !cloudSecret) return reply({ error: "Cloudinary credentials are missing from Supabase Edge Function secrets." }, 503);
      if (!userId) return reply({ error: "A signed-in user session is required for image storage." }, 401);
      const scenes = Array.isArray(body.scenes) ? body.scenes.slice(0, 5) : [];
      if (!scenes.length) return reply({ error: "Provide at least one storyboard scene." }, 400);
      const aspectRatio = ["9:16", "16:9", "1:1", "4:3", "3:4"].includes(body.aspectRatio) ? body.aspectRatio : "9:16";
      const mood = String(body.mood || "cinematic, photorealistic").slice(0, 100);
      const reference = body.reference && typeof body.reference === "object" ? body.reference : null;
      if (reference && (!["image/jpeg", "image/png", "image/webp"].includes(reference.mimeType) ||
          typeof reference.data !== "string" || reference.data.length > 9_000_000)) {
        return reply({ error: "Reference image must be a JPG, PNG or WebP under about 6 MB." }, 400);
      }
      const bucket = "video-studio-media";
      const output: Array<{scene:number;path:string;signedUrl:string;mimeType:string;cloudinaryUrl:string;provider:string}> = [];
      let referenceUrl = "";
      if (reference?.data) {
        const ext = reference.mimeType === "image/jpeg" ? "jpg" : reference.mimeType === "image/webp" ? "webp" : "png";
        const bytes = Uint8Array.from(atob(reference.data), (c) => c.charCodeAt(0));
        const refPath = userId + "/story-studio/reference-" + crypto.randomUUID() + "." + ext;
        const { error: upErr } = await admin.storage.from(bucket).upload(refPath, bytes, { contentType: reference.mimeType, upsert: false });
        if (upErr) return reply({ error: "Reference image could not be saved: " + upErr.message }, 500);
        const { data: signedRef, error: signErr } = await admin.storage.from(bucket).createSignedUrl(refPath, 3600);
        if (signErr || !signedRef?.signedUrl) return reply({ error: "Could not prepare the reference image for Cloudinary." }, 500);
        referenceUrl = signedRef.signedUrl;
      }
      const authHeader = "Basic " + btoa(cloudKey + ":" + cloudSecret);
      for (let i = 0; i < scenes.length; i++) {
        const scene = scenes[i] || {};
        const visualPrompt = String(scene.imagePrompt || scene.prompt || "").trim().slice(0, 3000);
        if (!visualPrompt) return reply({ error: "Scene " + (i + 1) + " is missing its image prompt.", completedScenes: output.length }, 400);
        const prompt = [
          "Create one cinematic film still for a coherent short film.",
          "Visual mood: " + mood + ".",
          referenceUrl ? "Use reference image [1] as the identity and appearance guide. Preserve the recognizable face and character identity from [1], while following the scene description." : "",
          "Maintain continuity in character identity, hairstyle, clothing, props, lighting and environment across this scene.",
          "No captions, text, logos, watermarks, borders or user-interface elements.",
          "Scene: " + visualPrompt,
        ].filter(Boolean).join("\n");

        let imageBytes: Uint8Array | null = null;
        let mimeType = "image/png";
        let cloudinaryUrl = "";
        let provider = "cloudinary";
        let cloudinaryFailure = "";
        try {
          const endpoint = "https://api.cloudinary.com/v2/generate/" + encodeURIComponent(cloudName) + (referenceUrl ? "/image_to_image" : "/text_to_image");
          const requestBody: any = {
            prompt,
            model: { mode: "auto", preference: "economy" },
            image_size: { aspect_ratio: aspectRatio, resolution: "1K" },
            format: "png",
            target: { target_type: "managed_asset", public_id: "video-studio/" + userId + "/" + Date.now() + "-" + (i + 1) + "-" + crypto.randomUUID() },
          };
          if (referenceUrl) requestBody.reference_images = [{ source_type: "url", url: referenceUrl }];
          const response = await fetch(endpoint, {
            method: "POST",
            headers: { "Authorization": authHeader, "Content-Type": "application/json" },
            body: JSON.stringify(requestBody),
            signal: AbortSignal.timeout(110000),
          });
          const result: any = await response.json().catch(() => ({}));
          if (!response.ok) throw new Error(result?.error?.message || result?.message || "Cloudinary returned HTTP " + response.status);
          let asset = result?.data?.assets?.[0] || result?.data?.result?.assets?.[0];
          if (result?.data?.task_id) {
            const taskUrl = "https://api.cloudinary.com/v2/generate/" + encodeURIComponent(cloudName) + "/tasks/" + encodeURIComponent(result.data.task_id);
            let task: any = null;
            for (let attempt = 0; attempt < 24; attempt++) {
              await new Promise((resolve) => setTimeout(resolve, 2500));
              const poll = await fetch(taskUrl, { headers: { "Authorization": authHeader }, signal: AbortSignal.timeout(15000) });
              task = await poll.json().catch(() => ({}));
              if (!poll.ok) throw new Error("Cloudinary task polling returned HTTP " + poll.status);
              const status = String(task?.data?.status || "").toLowerCase();
              if (status === "completed" || status === "succeeded" || task?.data?.result?.assets?.length) {
                asset = task?.data?.result?.assets?.[0] || task?.data?.assets?.[0];
                break;
              }
              if (status === "failed") throw new Error("Cloudinary image task failed.");
            }
            if (!asset) throw new Error("Cloudinary image task timed out before completing.");
          }
          cloudinaryUrl = asset?.storage?.secure_url || asset?.secure_url || "";
          if (!cloudinaryUrl) throw new Error("Cloudinary completed without returning an image URL.");
          const imageResponse = await fetch(cloudinaryUrl, { signal: AbortSignal.timeout(30000) });
          if (!imageResponse.ok) throw new Error("Could not retrieve the generated Cloudinary image.");
          imageBytes = new Uint8Array(await imageResponse.arrayBuffer());
          if (!imageBytes.length || imageBytes.length > 20 * 1024 * 1024) throw new Error("Cloudinary image is empty or exceeds the 20 MB storage limit.");
        } catch (error) {
          cloudinaryFailure = error instanceof Error ? error.message : "Cloudinary image generation failed.";
          console.warn("Cloudinary failed; attempting Cloudflare image backup.", cloudinaryFailure);
          const allowed = await reserveCloudflareUsage(admin, "fallback_image", clampInt(Deno.env.get("CLOUDFLARE_MAX_FALLBACK_IMAGES_PER_DAY"), 1, 100, 8));
          if (!allowed) return reply({ error: "Cloudinary failed (" + cloudinaryFailure + "), and Video Studio has reached its daily Cloudflare image-backup safety limit.", failedScene: i + 1, completedScenes: output.length }, 429);
          try {
            const fallback: any = await cloudflareRun("@cf/black-forest-labs/flux-1-schnell", {
              prompt: (prompt + (referenceUrl ? " The reference image is not available to this backup provider; follow the written character description carefully." : "")).slice(0, 2000),
              steps: 4
            });
            if (!fallback?.image) throw new Error("Cloudflare returned no image data.");
            const binary = atob(fallback.image);
            imageBytes = Uint8Array.from(binary, (c) => c.charCodeAt(0));
            if (!imageBytes.length || imageBytes.length > 20 * 1024 * 1024) throw new Error("Cloudflare image is empty or exceeds the 20 MB storage limit.");
            mimeType = "image/jpeg";
            provider = "cloudflare";
            cloudinaryUrl = "";
          } catch (fallbackError) {
            const fallbackMessage = fallbackError instanceof Error ? fallbackError.message : "Cloudflare backup failed.";
            return reply({ error: "Cloudinary failed: " + cloudinaryFailure + ". Cloudflare backup failed: " + fallbackMessage, failedScene: i + 1, completedScenes: output.length }, 502);
          }
        }

        if (!imageBytes) return reply({ error: "No image was produced for scene " + (i + 1) + ".", failedScene: i + 1, completedScenes: output.length }, 502);
        const ext = mimeType === "image/jpeg" ? "jpg" : "png";
        const path = userId + "/story-studio/" + Date.now() + "-" + crypto.randomUUID() + "-" + (i + 1) + "-" + provider + "." + ext;
        const { error: uploadError } = await admin.storage.from(bucket).upload(path, imageBytes, { contentType: mimeType, upsert: false });
        if (uploadError) return reply({ error: "Generated image could not be saved to private video storage: " + uploadError.message, failedScene: i + 1, completedScenes: output.length }, 500);
        const { data: signed, error: signedError } = await admin.storage.from(bucket).createSignedUrl(path, 3600);
        if (signedError || !signed?.signedUrl) return reply({ error: "Image saved, but a preview link could not be created.", failedScene: i + 1, completedScenes: output.length }, 500);
        output.push({ scene: i + 1, path, signedUrl: signed.signedUrl, mimeType, cloudinaryUrl, provider });
      }
      return reply({ ok: true, images: output, expiresInSeconds: 3600, provider: output.every((image) => image.provider === "cloudinary") ? "cloudinary" : output.every((image) => image.provider === "cloudflare") ? "cloudflare" : "mixed" });
    }

    return reply({ error: "Use action=script, create, generate-images or health." }, 400);
  } catch (error) {
    const message = error instanceof Error ? error.message : "AI studio request failed.";
    console.error("ai-storyboard unhandled error", message);
    return reply({ error: message }, 500);
  }
});