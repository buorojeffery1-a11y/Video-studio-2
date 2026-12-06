import "jsr:@supabase/functions-js/edge-runtime.d.ts";
import { createClient } from "npm:@supabase/supabase-js@2";

const SPACE = "https://lightricks-ltx-2-5.hf.space";
const BUCKET = "video-studio-media";
const cors = {
  "Access-Control-Allow-Origin": "*",
  "Access-Control-Allow-Headers": "authorization, x-client-info, apikey, content-type",
  "Access-Control-Allow-Methods": "POST, OPTIONS",
};
const reply = (body: unknown, status = 200) => new Response(JSON.stringify(body), {
  status, headers: { ...cors, "Content-Type": "application/json" },
});
function dimensions(ratio: string) {
  switch (ratio) {
    case "9:16": return { height: 1472, width: 832 };
    case "1:1": return { height: 1024, width: 1024 };
    case "4:3": return { height: 832, width: 1152 };
    case "3:4": return { height: 1152, width: 832 };
    default: return { height: 832, width: 1472 };
  }
}
async function saveVideo(sb: ReturnType<typeof createClient>, userId: string, jobId: string, file: any, token: string) {
  const rawUrl = typeof file === "string" ? file : file?.url;
  if (!rawUrl) throw new Error("LTX finished but did not return a downloadable video file.");
  const fileUrl = rawUrl.startsWith("http") ? rawUrl : new URL(rawUrl, SPACE).toString();
  if (new URL(fileUrl).hostname !== new URL(SPACE).hostname) throw new Error("LTX returned an unexpected file host.");
  const download = await fetch(fileUrl, { headers: { Authorization: `Bearer ${token}` }, signal: AbortSignal.timeout(45000) });
  if (!download.ok) throw new Error(`Could not download the generated clip (HTTP ${download.status}).`);
  const bytes = await download.arrayBuffer();
  if (bytes.byteLength < 1024) throw new Error("LTX returned an empty video file.");
  const path = `${userId}/${jobId}.mp4`;
  const { error: uploadError } = await sb.storage.from(BUCKET).upload(path, bytes, { contentType: "video/mp4", upsert: true });
  if (uploadError) throw new Error(`Video generated, but saving it failed: ${uploadError.message}`);
  const { error: updateError } = await sb.from("generation_jobs").update({
    status: "completed", progress: 100, output_path: path, error_message: null,
  }).eq("id", jobId).eq("user_id", userId);
  if (updateError) throw new Error("Video saved, but its job record could not be updated.");
  const { data: signed, error: signedError } = await sb.storage.from(BUCKET).createSignedUrl(path, 3600);
  if (signedError || !signed?.signedUrl) throw new Error("Video saved, but a preview URL could not be created.");
  return { path, videoUrl: signed.signedUrl };
}
Deno.serve(async (req: Request) => {
  if (req.method === "OPTIONS") return new Response("ok", { headers: cors });
  if (req.method !== "POST") return reply({ error: "Use POST." }, 405);
  const auth = req.headers.get("Authorization") || "";
  if (!auth.startsWith("Bearer ")) return reply({ error: "Sign in is required." }, 401);
  const url = Deno.env.get("SUPABASE_URL") || "";
  const anon = Deno.env.get("SUPABASE_ANON_KEY") || "";
  const token = Deno.env.get("HF_TOKEN") || "";
  if (!url || !anon) return reply({ error: "Supabase function configuration is incomplete." }, 500);
  const sb = createClient(url, anon, { global: { headers: { Authorization: auth } } });
  const { data: { user }, error: authError } = await sb.auth.getUser();
  if (authError || !user) return reply({ error: "Your sign-in session is invalid. Please sign in again." }, 401);
  if (!token) return reply({ error: "HF_TOKEN is missing from Supabase Edge Function secrets." }, 503);

  try {
    const body = await req.json();
    const action = String(body.action || "");
    const jobId = String(body.jobId || "");
    if (!jobId) return reply({ error: "A generation job ID is required." }, 400);
    const { data: job, error: readError } = await sb.from("generation_jobs")
      .select("id,user_id,provider,model,mode,prompt,aspect_ratio,duration_seconds,status,provider_task_id,output_path,provider_metadata")
      .eq("id", jobId).eq("user_id", user.id).single();
    if (readError || !job) return reply({ error: "Generation job not found." }, 404);

    if (action === "start") {
      if (job.status !== "queued" && job.status !== "draft") return reply({ error: "This job has already been submitted." }, 409);
      const { height, width } = dimensions(job.aspect_ratio || "16:9");
      const duration = Math.min(5, Math.max(1, Number(job.duration_seconds || 5)));
      let imageInput: any = null;
      if (job.mode === "image_to_video") {
        const metadata = job.provider_metadata && typeof job.provider_metadata === "object" ? job.provider_metadata : {};
        const framePath = String((metadata as Record<string, unknown>).first_frame_path || "").trim();
        if (!framePath || !framePath.startsWith(user.id + "/story-studio/") || framePath.includes("..")) return reply({ error: "This image-to-video job is missing a valid storyboard image owned by your account." }, 400);
        const serviceKey = Deno.env.get("SUPABASE_SERVICE_ROLE_KEY") || "";
        if (!serviceKey) return reply({ error: "Private storyboard image access is not configured on the server." }, 503);
        const admin = createClient(url, serviceKey);
        const { data: signedFrame, error: signError } = await admin.storage.from(BUCKET).createSignedUrl(framePath, 3600);
        if (signError || !signedFrame?.signedUrl) return reply({ error: "Could not prepare the storyboard image for LTX animation." }, 500);
        const frameResponse = await fetch(signedFrame.signedUrl, { signal: AbortSignal.timeout(30000) });
        if (!frameResponse.ok) throw new Error("Could not download the storyboard image for LTX animation.");
        const frameBytes = await frameResponse.arrayBuffer();
        if (!frameBytes.byteLength || frameBytes.byteLength > 20 * 1024 * 1024) throw new Error("Storyboard image is empty or exceeds the 20 MB animation limit.");
        const form = new FormData();
        const frameType = frameResponse.headers.get("content-type") || "image/png";
        form.append("files", new Blob([frameBytes], { type: frameType }), "storyboard-scene.png");
        const upload = await fetch(`${SPACE}/gradio_api/upload`, { method: "POST", headers: { Authorization: `Bearer ${token}` }, body: form, signal: AbortSignal.timeout(30000) });
        const uploaded: any = await upload.json().catch(() => null);
        if (!upload.ok || !uploaded) throw new Error("LTX could not receive the storyboard image (HTTP " + upload.status + ").");
        const first = Array.isArray(uploaded) ? uploaded[0] : uploaded?.files?.[0] || uploaded?.file || uploaded;
        const uploadedPath = typeof first === "string" ? first : String(first?.path || first?.name || "");
        if (!uploadedPath) throw new Error("LTX received the image but did not return its upload path.");
        imageInput = { path: uploadedPath, orig_name: "storyboard-scene.png", size: frameBytes.byteLength, meta: { _type: "gradio.FileData" } };
      }
      const upstream = await fetch(`${SPACE}/gradio_api/call/run`, {
        method: "POST",
        headers: { "Content-Type": "application/json", Authorization: `Bearer ${token}` },
        body: JSON.stringify({ data: [job.prompt, imageInput, height, width, duration, 42, "conv", false, true, false] }),
        signal: AbortSignal.timeout(30000),
      });
      const raw = await upstream.text();
      let result: any = {};
      try { result = raw ? JSON.parse(raw) : {}; } catch { result = { message: raw.slice(0, 500) }; }
      if (!upstream.ok || !result.event_id) {
        const message = String(result.message || result.error || result.detail || `LTX returned HTTP ${upstream.status}`).slice(0, 900);
        await sb.from("generation_jobs").update({ status: "failed", error_message: message, provider: "ltx" }).eq("id", job.id);
        return reply({ error: message, providerStatus: upstream.status }, 502);
      }
      const { error: updateError } = await sb.from("generation_jobs").update({
        provider: "ltx", model: "Lightricks LTX-2.5", provider_task_id: String(result.event_id),
        status: "processing", progress: 1, error_message: null,
      }).eq("id", job.id);
      if (updateError) return reply({ error: "LTX accepted the job, but its event ID could not be saved." }, 500);
      return reply({ ok: true, status: "processing", jobId, provider: "ltx", providerTaskId: String(result.event_id) });
    }

    if (action === "status") {
      if (job.status === "completed" && job.output_path) {
        const { data: signed } = await sb.storage.from(BUCKET).createSignedUrl(job.output_path, 3600);
        return reply({ ok: true, status: "completed", progress: 100, videoUrl: signed?.signedUrl || null });
      }
      if (!job.provider_task_id) return reply({ error: "This LTX job has not been submitted." }, 409);
      const controller = new AbortController();
      const response = await fetch(`${SPACE}/gradio_api/call/run/${encodeURIComponent(job.provider_task_id)}`, {
        headers: { Authorization: `Bearer ${token}`, Accept: "text/event-stream" },
        signal: controller.signal,
      });
      if (!response.ok || !response.body) return reply({ error: `LTX status request failed: HTTP ${response.status}` }, 502);
      const reader = response.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "", currentEvent = "", completedData: any = null, providerError = "";
      const deadline = Date.now() + 19000;
      try {
        while (Date.now() < deadline) {
          let timer: ReturnType<typeof setTimeout> | undefined;
          const next = await Promise.race([
            reader.read(),
            new Promise<null>(resolve => { timer = setTimeout(() => resolve(null), Math.max(1, deadline - Date.now())); }),
          ]);
          if (timer) clearTimeout(timer);
          if (!next) break;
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
        try { await reader.cancel(); } catch { /* stream closed */ }
      }
      if (providerError) {
        const message = providerError.slice(0, 900);
        await sb.from("generation_jobs").update({ status: "failed", error_message: message }).eq("id", job.id);
        return reply({ ok: false, status: "failed", error: message });
      }
      if (!completedData) {
        await sb.from("generation_jobs").update({ status: "processing", progress: 20 }).eq("id", job.id);
        return reply({ ok: true, status: "processing", progress: 20 });
      }
      const file = Array.isArray(completedData) ? completedData[0] : completedData?.data?.[0];
      try {
        const saved = await saveVideo(sb, user.id, job.id, file, token);
        return reply({ ok: true, status: "completed", progress: 100, videoUrl: saved.videoUrl });
      } catch (error) {
        const message = error instanceof Error ? error.message : "Could not save the LTX video.";
        await sb.from("generation_jobs").update({ status: "failed", error_message: message.slice(0, 900) }).eq("id", job.id);
        return reply({ ok: false, status: "failed", error: message });
      }
    }
    return reply({ error: "Unknown action. Use start or status." }, 400);
  } catch (error) {
    return reply({ error: error instanceof Error ? error.message : "Unexpected LTX generation error." }, 500);
  }
});