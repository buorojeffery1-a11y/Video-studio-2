"use client";

import { useEffect, useMemo, useRef, useState } from "react";
import Link from "next/link";

type Shape = "portrait" | "landscape" | "square";
type Motion = "zoom-in" | "zoom-out" | "pan-left" | "pan-right";
type VisualStyle = "cinematic" | "sunset" | "neon" | "nature" | "minimal";

const dimensions: Record<Shape, { width: number; height: number; label: string }> = {
  portrait: { width: 720, height: 1280, label: "9:16 · TikTok / Reels" },
  landscape: { width: 1280, height: 720, label: "16:9 · YouTube" },
  square: { width: 900, height: 900, label: "1:1 · Square" },
};

function drawCover(ctx: CanvasRenderingContext2D, image: HTMLImageElement | null, width: number, height: number, progress: number, motion: Motion, background: string, visualStyle: VisualStyle) {
  const palettes: Record<VisualStyle, [string, string, string]> = {
    cinematic: ["#081b25", "#164b55", "#e7a15c"],
    sunset: ["#321d46", "#b34e52", "#ffbf78"],
    neon: ["#080b25", "#30206e", "#22d3ee"],
    nature: ["#071f1b", "#28664d", "#b6d88b"],
    minimal: [background, "#263b49", "#8ed6ca"],
  };
  const [top, middle, accent] = palettes[visualStyle];
  const gradient = ctx.createLinearGradient(0, 0, width * 0.25, height);
  gradient.addColorStop(0, top);
  gradient.addColorStop(0.58, middle);
  gradient.addColorStop(1, background || accent);
  ctx.fillStyle = gradient;
  ctx.fillRect(0, 0, width, height);
  const glow = ctx.createRadialGradient(width * (0.72 + Math.sin(progress * Math.PI * 2) * 0.08), height * 0.28, 0, width * 0.72, height * 0.28, width * 0.72);
  glow.addColorStop(0, accent + "88");
  glow.addColorStop(1, accent + "00");
  ctx.fillStyle = glow;
  ctx.fillRect(0, 0, width, height);
  if (!image) {
    const drift = Math.sin(progress * Math.PI * 2) * width * 0.035;
    if (visualStyle === "neon") {
      ctx.save(); ctx.strokeStyle = accent + "88"; ctx.lineWidth = Math.max(1, width * 0.002);
      for (let i = 0; i < 12; i++) {
        const y = height * (0.55 + i * 0.055);
        ctx.beginPath(); ctx.moveTo(width * 0.5 - width * (0.08 + i * 0.055), y);
        ctx.lineTo(width * 0.5 + width * (0.08 + i * 0.055), y); ctx.stroke();
      }
      for (let i = -7; i <= 7; i++) { ctx.beginPath(); ctx.moveTo(width * 0.5 + i * width * 0.02, height * 0.48); ctx.lineTo(width * 0.5 + i * width * 0.16 + drift, height); ctx.stroke(); }
      ctx.restore();
    } else {
      const horizon = height * (visualStyle === "nature" || visualStyle === "sunset" ? 0.62 : 0.7);
      ctx.fillStyle = accent + "44"; ctx.beginPath(); ctx.arc(width * 0.72 + drift, height * 0.28, width * 0.12, 0, Math.PI * 2); ctx.fill();
      ctx.fillStyle = visualStyle === "nature" ? "#102f2b" : "#102a39";
      ctx.beginPath(); ctx.moveTo(0, horizon); ctx.quadraticCurveTo(width * 0.25, horizon - height * 0.18, width * 0.48, horizon); ctx.quadraticCurveTo(width * 0.78, horizon + height * 0.12, width, horizon - height * 0.1); ctx.lineTo(width, height); ctx.lineTo(0, height); ctx.closePath(); ctx.fill();
      ctx.fillStyle = accent + "55"; ctx.beginPath(); ctx.moveTo(0, horizon + height * 0.12); ctx.quadraticCurveTo(width * 0.35, horizon - height * 0.02, width * 0.62, horizon + height * 0.13); ctx.quadraticCurveTo(width * 0.83, horizon + height * 0.2, width, horizon + height * 0.04); ctx.lineTo(width, height); ctx.lineTo(0, height); ctx.closePath(); ctx.fill();
      if (visualStyle === "nature") { ctx.strokeStyle = "#d3e6a955"; ctx.lineWidth = width * 0.009; for (let i=0;i<8;i++){ const x=width*(0.08+i*0.12)+drift; ctx.beginPath(); ctx.moveTo(x,height*0.72); ctx.lineTo(x-width*0.025,height*0.48); ctx.moveTo(x,height*0.72); ctx.lineTo(x+width*0.025,height*0.48); ctx.stroke(); } }
    }
    ctx.fillStyle = "rgba(255,255,255,.10)";
    for (let i=0;i<18;i++){ const x=((i*0.173+progress*0.04)%1)*width; const y=((i*0.317)%0.58)*height; ctx.beginPath(); ctx.arc(x,y,Math.max(2,width*0.0025),0,Math.PI*2); ctx.fill(); }
    return;
  }
  const scale = Math.max(width / image.width, height / image.height);
  const zoom = motion === "zoom-in" ? 1 + progress * 0.12 : motion === "zoom-out" ? 1.12 - progress * 0.12 : 1.08;
  const extraX = motion === "pan-left" ? progress * width * 0.08 : motion === "pan-right" ? -progress * width * 0.08 : 0;
  const dw = image.width * scale * zoom;
  const dh = image.height * scale * zoom;
  ctx.drawImage(image, (width - dw) / 2 + extraX, (height - dh) / 2, dw, dh);
}

function wrapText(ctx: CanvasRenderingContext2D, text: string, maxWidth: number) {
  const words = text.trim().split(/\s+/);
  const lines: string[] = [];
  let line = "";
  for (const word of words) {
    const next = line ? line + " " + word : word;
    if (ctx.measureText(next).width > maxWidth && line) {
      lines.push(line);
      line = word;
    } else line = next;
  }
  if (line) lines.push(line);
  return lines;
}

function drawFrame(canvas: HTMLCanvasElement, image: HTMLImageElement | null, title: string, sceneText: string, width: number, height: number, progress: number, motion: Motion, background: string, visualStyle: VisualStyle) {
  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  drawCover(ctx, image, width, height, progress, motion, background, visualStyle);
  const pad = width * 0.09;
  ctx.fillStyle = "rgba(0,0,0,0.38)";
  ctx.fillRect(0, height * 0.58, width, height * 0.42);
  ctx.textAlign = "left";
  ctx.textBaseline = "top";
  ctx.fillStyle = "#fff";
  ctx.shadowColor = "rgba(0,0,0,.6)";
  ctx.shadowBlur = 18;
  ctx.font = `700 ${Math.round(width * 0.065)}px Arial, sans-serif`;
  wrapText(ctx, title, width - pad * 2).slice(0, 2).forEach((line, i) => ctx.fillText(line, pad, height * 0.65 + i * width * 0.085));
  ctx.font = `500 ${Math.round(width * 0.043)}px Arial, sans-serif`;
  wrapText(ctx, sceneText, width - pad * 2).slice(0, 5).forEach((line, i) => ctx.fillText(line, pad, height * 0.79 + i * width * 0.058));
  ctx.shadowBlur = 0;
  ctx.font = `600 ${Math.round(width * 0.022)}px Arial, sans-serif`;
  ctx.fillStyle = "rgba(255,255,255,.8)";
  ctx.fillText("CREATED WITH VIDEO STUDIO", pad, height - pad * 0.7);
}

export default function NoGpuStudioPage() {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const imageRef = useRef<HTMLImageElement | null>(null);
  const fileUrlRef = useRef<string | null>(null);
  const [title, setTitle] = useState("A story worth remembering");
  const [script, setScript] = useState("Every great journey begins with one small step.\n\nKeep moving, even when progress feels slow.\n\nYour next chapter starts today.");
  const [shape, setShape] = useState<Shape>("portrait");
  const [motion, setMotion] = useState<Motion>("zoom-in");
  const [background, setBackground] = useState("#142b2b");
  const [visualStyle, setVisualStyle] = useState<VisualStyle>("cinematic");
  const [duration, setDuration] = useState(12);
  const [imageName, setImageName] = useState("");
  const [busy, setBusy] = useState(false);
  const [progress, setProgress] = useState(0);
  const [message, setMessage] = useState("Choose a visual treatment or add an image. Your preview now renders animated scenes even without an upload.");
  const [previewTick, setPreviewTick] = useState(0);

  const scenes = useMemo(() => script.split(/\n\s*\n/).map((part) => part.trim()).filter(Boolean), [script]);
  const size = dimensions[shape];

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    canvas.width = size.width;
    canvas.height = size.height;
    const p = (previewTick % 100) / 100;
    const sceneIndex = Math.min(scenes.length - 1, Math.floor(p * Math.max(scenes.length, 1)));
    drawFrame(canvas, imageRef.current, title, scenes[sceneIndex] || title, size.width, size.height, p, motion, background, visualStyle);
  }, [background, motion, previewTick, scenes, shape, size.height, size.width, title, visualStyle]);

  useEffect(() => {
    if (busy) return;
    const timer = window.setInterval(() => setPreviewTick((v) => (v + 1) % 100), 120);
    return () => window.clearInterval(timer);
  }, [busy]);

  useEffect(() => () => {
    if (fileUrlRef.current) URL.revokeObjectURL(fileUrlRef.current);
  }, []);

  function loadImage(file?: File) {
    if (!file) return;
    if (!file.type.startsWith("image/")) {
      setMessage("Please choose an image file (JPG, PNG or WebP).");
      return;
    }
    if (fileUrlRef.current) URL.revokeObjectURL(fileUrlRef.current);
    const url = URL.createObjectURL(file);
    fileUrlRef.current = url;
    const image = new Image();
    image.onload = () => {
      imageRef.current = image;
      setImageName(file.name);
      setPreviewTick((v) => v + 1);
      setMessage("Image loaded. Your video preview is ready.");
    };
    image.onerror = () => setMessage("That image could not be opened. Try another file.");
    image.src = url;
  }

  async function exportVideo() {
    const canvas = canvasRef.current;
    if (!canvas) return;
    if (typeof MediaRecorder === "undefined" || !canvas.captureStream) {
      setMessage("Video export is not supported in this browser. Try the latest Chrome."); return;
    }
    const mimeType = ["video/webm;codecs=vp9", "video/webm;codecs=vp8", "video/webm"].find((type) => MediaRecorder.isTypeSupported(type));
    if (!mimeType) { setMessage("This browser does not support WebM recording. Try the latest Chrome."); return; }
    setBusy(true); setProgress(0); setMessage(`Rendering a ${duration}-second video. Keep this tab open and in the foreground.`);
    let timer: number | undefined;
    const stream = canvas.captureStream(30);
    let recorder: MediaRecorder;
    try { recorder = new MediaRecorder(stream, { mimeType, videoBitsPerSecond: 5_000_000 }); }
    catch { stream.getTracks().forEach(track => track.stop()); setBusy(false); setMessage("This browser could not start video recording. Try Chrome."); return; }
    const chunks: BlobPart[] = [];
    let lastProgress = -1;
    const startedAt = performance.now();
    const totalMs = duration * 1000;
    const renderFrame = () => {
      const ratio = Math.min(1, (performance.now() - startedAt) / totalMs);
      const sceneIndex = Math.min(Math.max(scenes.length - 1, 0), Math.floor(ratio * Math.max(scenes.length, 1)));
      drawFrame(canvas, imageRef.current, title, scenes[sceneIndex] || title, size.width, size.height, ratio, motion, background, visualStyle);
      const nextProgress = Math.round(ratio * 100);
      if (nextProgress !== lastProgress) { lastProgress = nextProgress; setProgress(nextProgress); }
      if (ratio >= 1) {
        if (timer !== undefined) window.clearInterval(timer);
        if (recorder.state === "recording") recorder.stop();
      }
    };
    const stopped = new Promise<Blob>((resolve, reject) => {
      recorder.ondataavailable = (event) => { if (event.data.size) chunks.push(event.data); };
      recorder.onerror = () => reject(new Error("The browser could not finish recording. Try a shorter video or close other tabs."));
      recorder.onstop = () => resolve(new Blob(chunks, { type: mimeType }));
    });
    try {
      renderFrame();
      recorder.start(500);
      timer = window.setInterval(renderFrame, 1000 / 30);
      const blob = await stopped;
      if (blob.size < 2048) throw new Error("The recording was empty. Keep the page visible and try again.");
      const url = URL.createObjectURL(blob);
      const anchor = document.createElement("a"); anchor.href = url; anchor.download = "video-studio-export.webm"; anchor.click();
      window.setTimeout(() => URL.revokeObjectURL(url), 60_000);
      setProgress(100); setMessage(`Export complete: ${duration} seconds (${(blob.size / 1024 / 1024).toFixed(1)} MB). Saved as WebM in your device downloads.`);
    } catch (error) {
      setMessage(error instanceof Error ? error.message : "Video rendering failed. Try a shorter video.");
    } finally {
      if (timer !== undefined) window.clearInterval(timer);
      if (recorder.state === "recording") recorder.stop();
      stream.getTracks().forEach(track => track.stop());
      setBusy(false);
    }
  }

  return (
    <main className="min-h-screen bg-[#0b1115] px-4 py-6 text-white sm:px-8">
      <div className="mx-auto max-w-6xl">
        <header className="mb-7 flex flex-wrap items-center justify-between gap-3">
          <div>
            <Link href="/" className="text-sm text-teal-300 hover:text-teal-200">← Back to Video Studio</Link>
            <h1 className="mt-2 text-3xl font-bold tracking-tight">No-GPU Video Maker</h1>
            <p className="mt-1 text-sm text-slate-400">Create animated motion-graphics scenes in your browser. No GPU or video-generation API required.</p>
          </div>
          <span className="rounded-full border border-teal-700/60 bg-teal-950/50 px-3 py-1.5 text-xs text-teal-200">Browser rendering</span>
        </header>

        <div className="grid gap-6 lg:grid-cols-[1fr_0.85fr]">
          <section className="space-y-5 rounded-2xl border border-slate-800 bg-[#121c22] p-5">
            <div>
              <label className="mb-2 block text-sm font-medium">Video title</label>
              <input value={title} onChange={(e) => setTitle(e.target.value)} maxLength={90} className="w-full rounded-xl border border-slate-700 bg-slate-950 px-3 py-3 outline-none focus:border-teal-500" />
            </div>
            <div>
              <label className="mb-2 block text-sm font-medium">Scenes / script</label>
              <textarea value={script} onChange={(e) => setScript(e.target.value)} rows={7} className="w-full resize-y rounded-xl border border-slate-700 bg-slate-950 px-3 py-3 outline-none focus:border-teal-500" />
              <p className="mt-1 text-xs text-slate-500">Separate scenes with a blank line. Each scene appears in sequence.</p>
            </div>
            <div>
              <label className="mb-2 block text-sm font-medium">Background image (optional)</label>
              <input type="file" accept="image/*" onChange={(e) => loadImage(e.target.files?.[0])} className="block w-full text-sm text-slate-300 file:mr-3 file:rounded-lg file:border-0 file:bg-teal-700 file:px-3 file:py-2 file:text-white" />
              {imageName && <p className="mt-1 text-xs text-teal-300">Loaded: {imageName}</p>}
            </div>
            <div className="grid gap-4 sm:grid-cols-2">
              <div>
                <label className="mb-2 block text-sm font-medium">Video format</label>
                <select value={shape} onChange={(e) => setShape(e.target.value as Shape)} className="w-full rounded-xl border border-slate-700 bg-slate-950 px-3 py-3">
                  {Object.entries(dimensions).map(([key, value]) => <option key={key} value={key}>{value.label}</option>)}
                </select>
              </div>
              <div>
                <label className="mb-2 block text-sm font-medium">Camera motion</label>
                <select value={motion} onChange={(e) => setMotion(e.target.value as Motion)} className="w-full rounded-xl border border-slate-700 bg-slate-950 px-3 py-3">
                  <option value="zoom-in">Slow zoom in</option>
                  <option value="zoom-out">Slow zoom out</option>
                  <option value="pan-left">Pan left</option>
                  <option value="pan-right">Pan right</option>
                </select>
              </div>
              <div>
                <label className="mb-2 block text-sm font-medium">Visual treatment</label>
                <select value={visualStyle} onChange={(e) => setVisualStyle(e.target.value as VisualStyle)} className="w-full rounded-xl border border-slate-700 bg-slate-950 px-3 py-3">
                  <option value="cinematic">Cinematic atmosphere</option><option value="sunset">Warm sunset</option><option value="neon">Neon motion graphics</option><option value="nature">Nature landscape</option><option value="minimal">Minimal abstract</option>
                </select>
              </div>
              <div>
                <label className="mb-2 block text-sm font-medium">Video duration</label>
                <select value={duration} onChange={(e) => setDuration(Number(e.target.value))} className="w-full rounded-xl border border-slate-700 bg-slate-950 px-3 py-3">
                  {[6, 10, 12, 15, 20, 30, 45, 60].map((n) => <option key={n} value={n}>{n} seconds</option>)}
                </select>
              </div>
              <div>
                <label className="mb-2 block text-sm font-medium">Background colour</label>
                <input type="color" value={background} onChange={(e) => setBackground(e.target.value)} className="h-12 w-full rounded-xl border border-slate-700 bg-slate-950 p-1" />
              </div>
            </div>
            <button onClick={exportVideo} disabled={busy || (!title.trim() && !script.trim())} className="w-full rounded-xl bg-teal-500 px-5 py-3.5 font-semibold text-slate-950 transition hover:bg-teal-400 disabled:cursor-not-allowed disabled:opacity-50">
              {busy ? `Rendering… ${progress}%` : "Render and export video"}
            </button>
            {busy && <div className="h-2 overflow-hidden rounded-full bg-slate-800"><div className="h-full bg-teal-400 transition-all" style={{ width: `${progress}%` }} /></div>}
            <p aria-live="polite" className="text-sm text-slate-300">{message}</p>
          </section>

          <section className="rounded-2xl border border-slate-800 bg-[#121c22] p-5">
            <div className="mb-3 flex items-center justify-between">
              <h2 className="font-semibold">Live preview</h2>
              <span className="text-xs text-slate-500">{size.width} × {size.height}</span>
            </div>
            <div className="mx-auto overflow-hidden rounded-xl bg-black" style={{ maxWidth: shape === "landscape" ? "100%" : shape === "square" ? 420 : 360 }}>
              <canvas ref={canvasRef} className="block h-auto w-full" />
            </div>
            <div className="mt-4 rounded-xl border border-slate-800 bg-slate-950/70 p-3 text-xs leading-5 text-slate-400">
              <strong className="text-slate-200">What this version does:</strong> animated visual backgrounds, optional image motion, scene-by-scene text, camera movement and 6–60 second WebM export. This is a motion-graphics maker, not an AI footage model. Use LTX-2.5 for newly generated moving footage.
            </div>
          </section>
        </div>
      </div>
    </main>
  );
}
