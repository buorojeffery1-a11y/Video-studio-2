import "jsr:@supabase/functions-js/edge-runtime.d.ts";
import { createClient } from "npm:@supabase/supabase-js@2";

const cors = {
  "Access-Control-Allow-Origin": "*",
  "Access-Control-Allow-Headers": "authorization, x-client-info, apikey, content-type",
  "Access-Control-Allow-Methods": "POST, OPTIONS",
};
const json = (body: unknown, status = 200) => new Response(JSON.stringify(body), {
  status, headers: { ...cors, "Content-Type": "application/json" },
});
const env = (name: string) => Deno.env.get(name) || "";
const LTX_SPACE = "https://lightricks-ltx-2-5.hf.space";
const STORAGE_BUCKET = "video-studio-media";

function ltxDimensions(ratio: string) {
  switch (ratio) {
    case "9:16": return { height: 1472, width: 832 };
    case "1:1": return { height: 1024, width: 1024 };
    case "4:3": return { height: 832, width: 1152 };
    case "3:4": return { height: 1152, width: 832 };
    default: return { height: 832, width: 1472 };
  }
}

async function saveLtxVideo(
  sb: ReturnType<typeof createClient>,
  userId: string,
  jobId: string,
  file: any,
  token: string,
) {
  const rawUrl = typeof file === "string" ? file : file?.url;
  if (!rawUrl) throw new Error("LTX-2.5 finished but did not return a downloadable video file.");
  const videoUrl = rawUrl.startsWith("http") ? rawUrl : new URL(rawUrl, LTX_SPACE).toString();
  const parsed = new URL(videoUrl);
  if (parsed.hostname !== new URL(LTX_SPACE).hostname) {
    throw new Error("The video provider returned an unexpected file host.");
  }
  const download = await fetch(videoUrl, {
    headers: { Authorization: `Bearer ${token}` },
    signal: AbortSignal.timeout(45000),
  });
  if (!download.ok) throw new Error(`Could not download the generated clip (HTTP ${download.status}).`);
  const bytes = await download.arrayBuffer();
  if (bytes.byteLength < 1024) throw new Error("The provider returned an empty or invalid video file.");
  const path = `${userId}/${jobId}.mp4`;
  const { error: uploadError } = await sb.storage.from(STORAGE_BUCKET).upload(path, bytes, {
    contentType: "video/mp4", upsert: true,
  });
  if (uploadError) throw new Error(`Video generated, but saving it to your library failed: ${uploadError.message}`);
  const { error: updateError } = await sb.from("generation_jobs").update({
    status: "completed", progress: 100, output_path: path, error_message: null,
  }).eq("id", jobId).eq("user_id", userId);
  if (updateError) throw new Error("Video uploaded, but the generation record could not be updated.");
  const { data: signed, error: signedError } = await sb.storage.from(STORAGE_BUCKET).createSignedUrl(path, 3600);
  if (signedError || !signed?.signedUrl) throw new Error("Video saved, but a preview link could not be created.");
  return { path, videoUrl: signed.signedUrl };
}

Deno.serve(async (req: Request) => {
  if (req.method === "OPTIONS") return new Response("ok", { headers: cors });
  if (req.method !== "POST") return json({ error: "Use POST." }, 405);
  const auth = req.headers.get("Authorization") || "";
  if (!auth.startsWith("Bearer ")) return json({ error: "Sign in is required." }, 401);
  const url = env("SUPABASE_URL");
  const anon = env("SUPABASE_ANON_KEY");
  if (!url || !anon) return json({ error: "Supabase function configuration is incomplete." }, 500);
  const sb = createClient(url, anon, { global: { headers: { Authorization: auth } } });
  const { data: { user }, error: authError } = await sb.auth.getUser();
  if (authError || !user) return json({ error: "Your session is invalid. Please sign in again." }, 401);

  try {
    const body = await req.json();
    const action = body.action;
    const jobId = String(body.jobId || "");
    if (!jobId) return json({ error: "A generation job ID is required." }, 400);
    const { data: job, error: readError } = await sb.from("generation_jobs")
      .select("id,user_id,provider,model,mode,prompt,aspect_ratio,duration_seconds,status,provider_task_id,output_path")
      .eq("id", jobId).eq("user_id", user.id).single();
    if (readError || !job) return json({ error: "Generation job not found." }, 404);

    if (action === "start") {
      if (job.status !== "queued" && job.status !== "draft") return json({ error: "This job has already been submitted.", job }, 409);
      const provider = String(body.provider || job.provider || "agnes").toLowerCase();
      let endpoint = "";
      let payload: Record<string, unknown> = {};
      let headers: Record<string, string> = { "Content-Type": "application/json" };
      if (provider === "ltx") {
        const token = env("HF_TOKEN");
        if (!token) {
          const message = "LTX-2.5 is not configured. Add HF_TOKEN to Supabase Edge Function secrets.";
          await sb.from("generation_jobs").update({ status: "failed", error_message: message }).eq("id", job.id);
          return json({ error: message }, 503);
        }
        const { height, width } = ltxDimensions(job.aspect_ratio || "16:9");
        const duration = Math.min(12, Math.max(4, Number(job.duration_seconds || 5)));
        endpoint = `${LTX_SPACE}/gradio_api/call/run`;
        headers.Authorization = `Bearer ${token}`;
        payload = { data: [job.prompt, null, height, width, duration, 42, "conv", false, true, true] };
      } else if (provider === "agnes") {
        const key = env("AGNES_API_KEY");
        if (!key) { const message = "Agnes is not configured yet. Add a rotated AGNES_API_KEY to Supabase Edge Function secrets."; await sb.from("generation_jobs").update({ status: "failed", error_message: message }).eq("id", job.id); return json({ error: message }, 503); }
        const model = env("AGNES_VIDEO_MODEL") || "agnes-video-2.5-flash";
        endpoint = "https://apihub.agnes-ai.com/v1/videos";
        headers.Authorization = `Bearer ${key}`;
        payload = { model, prompt: job.prompt, mode: "text", seconds: String(Math.min(12, Math.max(4, job.duration_seconds || 5))), size: "720P", aspect_ratio: job.aspect_ratio || "16:9", n: 1 };
      } else if (provider === "byteplus") {
        const key = env("BYTEPLUS_API_KEY");
        const model = env("BYTEPLUS_VIDEO_MODEL");
        if (!key || !model) { const message = "BytePlus is not configured. Add a rotated BYTEPLUS_API_KEY and BYTEPLUS_VIDEO_MODEL to Supabase Edge Function secrets."; await sb.from("generation_jobs").update({ status: "failed", error_message: message }).eq("id", job.id); return json({ error: message }, 503); }
        endpoint = env("BYTEPLUS_VIDEO_ENDPOINT") || "https://ark.ap-southeast.bytepluses.com/api/v3/contents/generations/tasks";
        headers.Authorization = `Bearer ${key}`;
        payload = { model, content: [{ type: "text", text: job.prompt }], ratio: job.aspect_ratio || "16:9", duration: Math.min(12, Math.max(4, job.duration_seconds || 5)), watermark: true };
      } else {
        return json({ error: "This provider is not enabled." }, 400);
      }
      const upstream = await fetch(endpoint, { method: "POST", headers, body: JSON.stringify(payload), signal: AbortSignal.timeout(25000) });
      const raw = await upstream.text();
      let result: any = {};
      try { result = raw ? JSON.parse(raw) : {}; } catch { result = { message: raw.slice(0, 500) }; }
      const responseSummary = JSON.stringify(result).toLowerCase();
      const successBodyQueueFull = /queue.{0,30}full|too many requests|rate.?limit|temporarily busy|overloaded|try again later/.test(responseSummary);
      if (upstream.ok && successBodyQueueFull) {
        const message = String(result.message || result.error?.message || result.error || result.detail || "The provider queue is full.").slice(0, 900);
        await sb.from("generation_jobs").update({
          status: "queued",
          progress: 0,
          provider_task_id: null,
          error_message: message,
          provider,
        }).eq("id", job.id);
        return json({
          ok: false,
          status: "queued",
          retryable: true,
          retryAfterSeconds: 15,
          provider,
          providerStatus: upstream.status,
          error: `${provider === "agnes" ? "Agnes AI" : "BytePlus"} is temporarily busy: ${message}`,
        });
      }
      if (!upstream.ok) {
        const message = String(
          result.message || result.error?.message || result.error || result.detail || result.code ||
          `Provider returned HTTP ${upstream.status}`
        ).slice(0, 900);
        const lowerMessage = message.toLowerCase();
        const retryableQueue = upstream.status === 429 || upstream.status === 503 ||
          /queue.{0,30}full|too many requests|rate.?limit|temporarily busy|overloaded|try again later/.test(lowerMessage);
        await sb.from("generation_jobs").update({
          status: retryableQueue ? "queued" : "failed",
          progress: retryableQueue ? 0 : 0,
          provider_task_id: null,
          error_message: message,
          provider,
        }).eq("id", job.id);
        if (retryableQueue) {
          return json({
            ok: false,
            status: "queued",
            retryable: true,
            retryAfterSeconds: 15,
            provider,
            providerStatus: upstream.status,
            error: `${provider === "agnes" ? "Agnes AI" : "BytePlus"} is temporarily busy: ${message}`,
          });
        }
        return json({ error: message, providerStatus: upstream.status }, 502);
      }
      const taskId = provider === "ltx"
        ? result.event_id
        : (result.video_id || result.id || result.task_id || result.data?.id);
      if (!taskId) {
        const message = "Provider accepted the request but did not return a task ID.";
        await sb.from("generation_jobs").update({ status: "failed", error_message: message }).eq("id", job.id);
        return json({ error: message }, 502);
      }
      const model = provider === "ltx" ? "Lightricks LTX-2.5 (Hugging Face Space)" :
        provider === "agnes" ? (env("AGNES_VIDEO_MODEL") || "agnes-video-2.5-flash") : env("BYTEPLUS_VIDEO_MODEL");
      const { error: updateError } = await sb.from("generation_jobs").update({
        provider, model, provider_task_id: String(taskId), status: "processing", progress: 1, error_message: null,
      }).eq("id", job.id);
      if (updateError) return json({ error: "The provider accepted the job, but saving its task ID failed. Contact support with job " + job.id }, 500);
      return json({ ok: true, status: "processing", jobId, provider, providerTaskId: String(taskId) });
    }

    if (action === "status") {
      if (job.provider === "ltx") {
        if (job.status === "completed" && job.output_path) {
          const { data: signed } = await sb.storage.from(STORAGE_BUCKET).createSignedUrl(job.output_path, 3600);
          return json({ ok: true, status: "completed", progress: 100, videoUrl: signed?.signedUrl || null });
        }
        if (!job.provider_task_id) return json({ error: "This LTX job has not been submitted." }, 409);
        const token = env("HF_TOKEN");
        if (!token) return json({ error: "HF_TOKEN is missing from Supabase function secrets." }, 503);
        const controller = new AbortController();
        const response = await fetch(`${LTX_SPACE}/gradio_api/call/run/${encodeURIComponent(job.provider_task_id)}`, {
          headers: { Authorization: `Bearer ${token}`, Accept: "text/event-stream" },
          signal: controller.signal,
        });
        if (!response.ok || !response.body) return json({ error: `LTX status request failed: HTTP ${response.status}` }, 502);
        const reader = response.body.getReader();
        const decoder = new TextDecoder();
        let buffer = "";
        let currentEvent = "";
        let completedData: any = null;
        let providerError = "";
        const deadline = Date.now() + 18000;
        try {
          while (Date.now() < deadline) {
            const next = await Promise.race([
              reader.read(),
              new Promise<{ timeout: true }>((resolve) => setTimeout(() => resolve({ timeout: true }), Math.max(1, deadline - Date.now()))),
            ]);
            if ("timeout" in next) break;
            if (next.done) break;
            buffer += decoder.decode(next.value, { stream: true });
            const lines = buffer.split("\n");
            buffer = lines.pop() || "";
            for (const line of lines) {
              if (line.startsWith("event:")) currentEvent = line.slice(6).trim();
              if (line.startsWith("data:")) {
                const dataText = line.slice(5).trim();
                if (currentEvent === "complete") {
                  try { completedData = JSON.parse(dataText); } catch { providerError = dataText; }
                } else if (currentEvent === "error") providerError = dataText;
              }
            }
            if (completedData || providerError) break;
          }
        } finally {
          controller.abort();
          try { await reader.cancel(); } catch { /* stream already closed */ }
        }
        if (providerError) {
          await sb.from("generation_jobs").update({ status: "failed", error_message: providerError.slice(0, 900) }).eq("id", job.id);
          return json({ ok: false, status: "failed", error: providerError });
        }
        if (!completedData) {
          await sb.from("generation_jobs").update({ status: "processing", progress: 15 }).eq("id", job.id);
          return json({ ok: true, status: "processing", progress: 15 });
        }
        const videoFile = Array.isArray(completedData) ? completedData[0] : completedData?.data?.[0];
        try {
          const saved = await saveLtxVideo(sb, user.id, job.id, videoFile, token);
          return json({ ok: true, status: "completed", progress: 100, videoUrl: saved.videoUrl });
        } catch (error) {
          const message = error instanceof Error ? error.message : "Could not save the generated LTX video.";
          await sb.from("generation_jobs").update({ status: "failed", error_message: message.slice(0, 900) }).eq("id", job.id);
          return json({ ok: false, status: "failed", error: message });
        }
      }

      if (!job.provider_task_id || !job.provider) return json({ error: "This job has not been submitted to a provider." }, 409);
      let endpoint = "";
      const headers: Record<string, string> = {};
      if (job.provider === "agnes") {
        const key = env("AGNES_API_KEY");
        if (!key) return json({ error: "AGNES_API_KEY is missing from Supabase function secrets." }, 503);
        endpoint = `https://apihub.agnes-ai.com/agnesapi?video_id=${encodeURIComponent(job.provider_task_id)}&model_name=${encodeURIComponent(job.model || env("AGNES_VIDEO_MODEL") || "agnes-video-2.5-flash")}`;
        headers.Authorization = `Bearer ${key}`;
      } else if (job.provider === "byteplus") {
        const key = env("BYTEPLUS_API_KEY");
        if (!key) return json({ error: "BYTEPLUS_API_KEY is missing from Supabase function secrets." }, 503);
        endpoint = `https://ark.ap-southeast.bytepluses.com/api/v3/contents/generations/tasks/${encodeURIComponent(job.provider_task_id)}`;
        headers.Authorization = `Bearer ${key}`;
      } else return json({ error: "Unknown provider for this job." }, 400);

      const upstream = await fetch(endpoint, { headers });
      const raw = await upstream.text();
      let result: any = {};
      try { result = raw ? JSON.parse(raw) : {}; } catch { result = { message: raw.slice(0, 400) }; }
      if (!upstream.ok) return json({ error: result.message || result.error || `Provider status check failed: HTTP ${upstream.status}` }, 502);
      const data = result.data || result;
      const status = String(data.status || result.status || "processing").toLowerCase();
      const videoUrl = data.video_url || data.url || result.video_url || result.url || data.content?.video_url || null;
      const failed = ["failed", "error", "cancelled"].includes(status);
      const complete = ["completed", "succeeded", "success"].includes(status) || (!!videoUrl && !["queued", "running"].includes(status));
      const update: Record<string, unknown> = { status: failed ? "failed" : complete ? "completed" : "processing", progress: complete ? 100 : Number(data.progress || result.progress || 10), error_message: failed ? String(data.error || data.message || result.message || "Generation failed").slice(0, 900) : null };
      if (videoUrl && complete) update.output_path = videoUrl;
      await sb.from("generation_jobs").update(update).eq("id", job.id);
      return json({ ok: true, status: update.status, progress: update.progress, videoUrl: complete ? videoUrl : null, error: update.error_message || null });
    }
    return json({ error: "Unknown action. Use start or status." }, 400);
  } catch (error) {
    return json({ error: error instanceof Error ? error.message : "Unexpected generation error." }, 500);
  }
});