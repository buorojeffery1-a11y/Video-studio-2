import "jsr:@supabase/functions-js/edge-runtime.d.ts";
import { createClient } from "npm:@supabase/supabase-js@2";

const BUCKET = "video-studio-media";
const cors = {
  "Access-Control-Allow-Origin": "*",
  "Access-Control-Allow-Headers": "authorization, x-client-info, apikey, content-type",
  "Access-Control-Allow-Methods": "POST, OPTIONS",
};
const reply = (body: unknown, status = 200) => new Response(JSON.stringify(body), {
  status, headers: { ...cors, "Content-Type": "application/json" },
});

Deno.serve(async (req: Request) => {
  if (req.method === "OPTIONS") return new Response("ok", { headers: cors });
  if (req.method !== "POST") return reply({ error: "Use POST." }, 405);

  const auth = req.headers.get("Authorization") || "";
  if (!auth.startsWith("Bearer ")) return reply({ error: "Sign in is required." }, 401);
  const url = Deno.env.get("SUPABASE_URL") || "";
  const anon = Deno.env.get("SUPABASE_ANON_KEY") || "";
  const inferenceUrl = (Deno.env.get("BUORON_INFERENCE_URL") || "").replace(/\/$/, "");
  const inferenceToken = Deno.env.get("BUORON_INFERENCE_TOKEN") || "";
  if (!url || !anon) return reply({ error: "Supabase function configuration is incomplete." }, 500);

  const sb = createClient(url, anon, { global: { headers: { Authorization: auth } } });
  const { data: { user }, error: authError } = await sb.auth.getUser();
  if (authError || !user) return reply({ error: "Your sign-in session is invalid. Please sign in again." }, 401);

  let activeJobId = "";
  try {
    const body = await req.json();
    const action = String(body.action || "");
    if (action === "health") {
      if (!inferenceUrl || !inferenceToken) return reply({ enabled: false, message: "BUORON inference server URL/token is not configured." });
      const response = await fetch(inferenceUrl + "/health", { signal: AbortSignal.timeout(10000) });
      const status = await response.json().catch(() => ({}));
      return reply({ enabled: response.ok && status.status === "ready", message: response.ok ? "BUORON server: " + status.status + ". CPU research preview." : "BUORON server health check failed." });
    }

    const jobId = String(body.jobId || "");
    activeJobId = jobId;
    if (!jobId) return reply({ error: "A generation job ID is required." }, 400);
    const { data: job, error: readError } = await sb.from("generation_jobs")
      .select("id,user_id,provider,prompt,status,output_path")
      .eq("id", jobId).eq("user_id", user.id).single();
    if (readError || !job) return reply({ error: "Generation job not found." }, 404);

    if (action === "status") {
      if (job.status !== "completed" || !job.output_path) {
        return reply({ status: job.status, progress: job.status === "processing" ? 50 : 0, error: job.status === "failed" ? "BUORON generation failed. Check the job message." : null });
      }
      const { data: signed, error: signedError } = await sb.storage.from(BUCKET).createSignedUrl(job.output_path, 3600);
      if (signedError || !signed?.signedUrl) return reply({ error: "Video saved, but a preview URL could not be created." }, 500);
      return reply({ status: "completed", progress: 100, videoUrl: signed.signedUrl });
    }

    if (action !== "start") return reply({ error: "Unsupported action." }, 400);
    if (job.provider !== "buoron") return reply({ error: "This job does not belong to the BUORON provider." }, 400);
    if (job.status !== "queued" && job.status !== "draft") return reply({ error: "This job has already been submitted." }, 409);
    if (!inferenceUrl || !inferenceToken) return reply({ error: "BUORON inference server is not configured yet. Deploy the CPU service and set its Supabase secrets." }, 503);

    await sb.from("generation_jobs").update({ status: "processing", progress: 10, error_message: null }).eq("id", jobId).eq("user_id", user.id);
    const response = await fetch(inferenceUrl + "/generate", {
      method: "POST",
      headers: { "Authorization": "Bearer " + inferenceToken, "Content-Type": "application/json" },
      body: JSON.stringify({ prompt: String(job.prompt || "").slice(0, 1000), fps: 4, format: "mp4" }),
      signal: AbortSignal.timeout(120000),
    });
    if (!response.ok) {
      const detail = await response.json().catch(() => ({}));
      throw new Error(String(detail.detail || "BUORON inference returned HTTP " + response.status));
    }
    const bytes = await response.arrayBuffer();
    if (bytes.byteLength < 1024) throw new Error("BUORON returned an empty video.");
    const path = user.id + "/" + jobId + ".mp4";
    const { error: uploadError } = await sb.storage.from(BUCKET).upload(path, bytes, { contentType: "video/mp4", upsert: true });
    if (uploadError) throw new Error("Video generated but saving failed: " + uploadError.message);
    const { error: updateError } = await sb.from("generation_jobs").update({
      status: "completed", progress: 100, output_path: path, error_message: null,
    }).eq("id", jobId).eq("user_id", user.id);
    if (updateError) throw new Error("Video saved but job status could not be updated.");
    const { data: signed, error: signedError } = await sb.storage.from(BUCKET).createSignedUrl(path, 3600);
    if (signedError || !signed?.signedUrl) throw new Error("Video saved but preview URL could not be created.");
    return reply({ status: "completed", progress: 100, videoUrl: signed.signedUrl });
  } catch (error) {
    const message = error instanceof Error ? error.message : "BUORON generation failed.";
    if (activeJobId) {
      await sb.from("generation_jobs").update({
        status: "failed", progress: 0, error_message: message.slice(0, 1000),
      }).eq("id", activeJobId).eq("user_id", user.id);
    }
    return reply({ error: message }, 502);
  }
});
