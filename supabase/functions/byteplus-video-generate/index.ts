import "jsr:@supabase/functions-js/edge-runtime.d.ts";
import { createClient } from "npm:@supabase/supabase-js@2";

const API_BASE = "https://ark.ap-southeast.bytepluses.com/api/v3";
const BUCKET = "video-studio-media";
const DEFAULT_MODEL = "dreamina-seedance-2-5-flash-261115";
const cors = {
  "Access-Control-Allow-Origin": "*",
  "Access-Control-Allow-Headers": "authorization, x-client-info, apikey, content-type",
  "Access-Control-Allow-Methods": "POST, OPTIONS",
};
const reply = (body: unknown, status = 200) =>
  new Response(JSON.stringify(body), { status, headers: { ...cors, "Content-Type": "application/json" } });
const safeMessage = (value: unknown) =>
  String(value || "BytePlus request failed.").replace(/[\r\n]+/g, " ").slice(0, 900);

async function saveVideo(sb: ReturnType<typeof createClient>, userId: string, jobId: string, url: string) {
  let parsed: URL;
  try { parsed = new URL(url); } catch { throw new Error("BytePlus returned an invalid video URL."); }
  if (parsed.protocol !== "https:") throw new Error("BytePlus returned an insecure video URL.");
  const response = await fetch(parsed.toString(), { signal: AbortSignal.timeout(90000) });
  if (!response.ok) throw new Error("Could not download generated video (HTTP " + response.status + ").");
  const length = Number(response.headers.get("content-length") || 0);
  if (length > 300 * 1024 * 1024) throw new Error("Generated video exceeds the 300 MB storage limit.");
  const bytes = await response.arrayBuffer();
  if (bytes.byteLength < 1024 || bytes.byteLength > 300 * 1024 * 1024) throw new Error("BytePlus returned an invalid or oversized video file.");
  const contentType = response.headers.get("content-type")?.split(";")[0] || "video/mp4";
  if (!contentType.startsWith("video/") && contentType !== "application/octet-stream") {
    throw new Error("BytePlus response was not a video file.");
  }
  const path = userId + "/" + jobId + ".mp4";
  const { error: uploadError } = await sb.storage.from(BUCKET).upload(path, bytes, {
    contentType: "video/mp4", upsert: true,
  });
  if (uploadError) throw new Error("Video generated, but private storage failed: " + uploadError.message);
  const { error: updateError } = await sb.from("generation_jobs").update({
    status: "completed", progress: 100, output_path: path, error_message: null,
    provider_metadata: { provider: "byteplus", saved_at: new Date().toISOString() },
  }).eq("id", jobId).eq("user_id", userId);
  if (updateError) throw new Error("Video saved, but its generation record could not be updated.");
  const { data: signed, error: signedError } = await sb.storage.from(BUCKET).createSignedUrl(path, 3600);
  if (signedError || !signed?.signedUrl) throw new Error("Video saved, but a preview link could not be created.");
  return { path, videoUrl: signed.signedUrl };
}

Deno.serve(async (req: Request) => {
  if (req.method === "OPTIONS") return new Response("ok", { headers: cors });
  if (req.method !== "POST") return reply({ error: "Use POST." }, 405);
  const auth = req.headers.get("Authorization") || "";
  if (!auth.startsWith("Bearer ")) return reply({ error: "Sign in is required." }, 401);
  const url = Deno.env.get("SUPABASE_URL") || "";
  const anon = Deno.env.get("SUPABASE_ANON_KEY") || "";
  if (!url || !anon) return reply({ error: "Supabase function configuration is incomplete." }, 500);
  const sb = createClient(url, anon, { global: { headers: { Authorization: auth } } });
  const { data: { user }, error: authError } = await sb.auth.getUser();
  if (authError || !user) return reply({ error: "Your sign-in session is invalid. Please sign in again." }, 401);

  const apiKey = Deno.env.get("BYTEPLUS_API_KEY") || Deno.env.get("ARK_API_KEY") || "";
  const enabled = Deno.env.get("BYTEPLUS_VIDEO_ENABLED") === "true";
  const model = Deno.env.get("BYTEPLUS_VIDEO_MODEL") || DEFAULT_MODEL;

  try {
    const body = await req.json();
    const action = String(body.action || "");
    if (action === "health") {
      return reply({
        ok: true, provider: "byteplus", model, providerConfigured: Boolean(apiKey),
        enabled: Boolean(apiKey && enabled),
        message: !apiKey ? "BytePlus API key is missing. Add BYTEPLUS_API_KEY or ARK_API_KEY to Supabase function secrets."
          : !enabled ? "BytePlus is connected but generation is disabled. Set BYTEPLUS_VIDEO_ENABLED=true after confirming your model access and billing."
          : "BytePlus is configured. Check ModelArk model activation and billing before generating; this function has not submitted a generation request.",
      });
    }
    if (action !== "start" && action !== "status") return reply({ error: "Unknown action. Use health, start or status." }, 400);
    if (!apiKey || !enabled) return reply({ error: !apiKey ? "BYTEPLUS_API_KEY or ARK_API_KEY is not configured." : "BytePlus video generation is disabled in Supabase secrets." }, 503);
    const jobId = String(body.jobId || "");
    if (!jobId) return reply({ error: "A generation job ID is required." }, 400);
    const { data: job, error: readError } = await sb.from("generation_jobs")
      .select("id,user_id,provider,model,mode,prompt,aspect_ratio,duration_seconds,status,provider_task_id,output_path")
      .eq("id", jobId).eq("user_id", user.id).single();
    if (readError || !job || job.provider !== "byteplus") return reply({ error: "BytePlus generation job not found." }, 404);

    if (action === "start") {
      if (job.status !== "queued" && job.status !== "draft") return reply({ error: "This job has already been submitted." }, 409);
      const prompt = String(job.prompt || "").trim().slice(0, 4000);
      if (!prompt) return reply({ error: "A video prompt is required." }, 400);
      const duration = Number(job.duration_seconds || 5);
      if (!Number.isInteger(duration) || duration < 4 || duration > 30) return reply({ error: "Dreamina Seedance 2.5 supports 4–30 second videos." }, 400);
      const ratio = ["16:9", "9:16", "1:1", "4:3", "3:4", "21:9"].includes(String(job.aspect_ratio)) ? String(job.aspect_ratio) : "16:9";
      const upstream = await fetch(API_BASE + "/contents/generations/tasks", {
        method: "POST",
        headers: { Authorization: "Bearer " + apiKey, "Content-Type": "application/json" },
        body: JSON.stringify({
          model, content: [{ type: "text", text: prompt }],
          resolution: "720p", ratio, duration, watermark: true,
          execution_expires_after: 3600,
        }),
        signal: AbortSignal.timeout(30000),
      });
      const data = await upstream.json().catch(() => ({}));
      const taskId = String(data?.id || "");
      if (!upstream.ok || !taskId) {
        const msg = safeMessage(data?.error?.message || data?.message || ("BytePlus returned HTTP " + upstream.status + "."));
        await sb.from("generation_jobs").update({ status: "failed", error_message: msg }).eq("id", job.id).eq("user_id", user.id);
        return reply({ error: msg }, 502);
      }
      const { error: updateError } = await sb.from("generation_jobs").update({
        provider: "byteplus", model, provider_task_id: taskId, status: "processing",
        progress: 5, error_message: null,
      }).eq("id", job.id).eq("user_id", user.id);
      if (updateError) return reply({ error: "BytePlus accepted the task, but its task ID could not be saved." }, 500);
      return reply({ ok: true, status: "processing", jobId, providerTaskId: taskId, model });
    }

    if (job.status === "completed" && job.output_path) {
      const { data: signed } = await sb.storage.from(BUCKET).createSignedUrl(job.output_path, 3600);
      return reply({ ok: true, status: "completed", progress: 100, videoUrl: signed?.signedUrl || null });
    }
    if (!job.provider_task_id) return reply({ error: "This BytePlus job has not been submitted." }, 409);
    const upstream = await fetch(API_BASE + "/contents/generations/tasks/" + encodeURIComponent(job.provider_task_id), {
      headers: { Authorization: "Bearer " + apiKey },
      signal: AbortSignal.timeout(25000),
    });
    const data = await upstream.json().catch(() => ({}));
    if (!upstream.ok) return reply({ error: safeMessage(data?.error?.message || data?.message || ("BytePlus status returned HTTP " + upstream.status + ".")) }, 502);
    const status = String(data?.status || "queued").toLowerCase();
    if (status === "failed" || status === "expired" || status === "cancelled") {
      const msg = safeMessage(data?.error?.message || data?.error || ("BytePlus task " + status + "."));
      await sb.from("generation_jobs").update({ status: "failed", error_message: msg }).eq("id", job.id).eq("user_id", user.id);
      return reply({ ok: false, status: "failed", error: msg });
    }
    if (status === "succeeded") {
      const videoUrl = String(data?.content?.video_url || "");
      if (!videoUrl) return reply({ error: "BytePlus marked the task successful but did not return a video URL." }, 502);
      try {
        const saved = await saveVideo(sb, user.id, job.id, videoUrl);
        return reply({ ok: true, status: "completed", progress: 100, videoUrl: saved.videoUrl, outputPath: saved.path });
      } catch (e) {
        const msg = safeMessage(e instanceof Error ? e.message : "Could not save the generated BytePlus video.");
        await sb.from("generation_jobs").update({ status: "failed", error_message: msg }).eq("id", job.id).eq("user_id", user.id);
        return reply({ ok: false, status: "failed", error: msg });
      }
    }
    const progress = status === "running" ? 55 : 15;
    await sb.from("generation_jobs").update({ status: "processing", progress }).eq("id", job.id).eq("user_id", user.id);
    return reply({ ok: true, status: "processing", progress });
  } catch (e) {
    return reply({ error: safeMessage(e instanceof Error ? e.message : "Unexpected BytePlus generation error.") }, 500);
  }
});