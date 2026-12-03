"use client";

import { useEffect, useRef, useState } from "react";
import Link from "next/link";

type Shape = "portrait" | "landscape" | "square";
type Motion = "zoom-in" | "zoom-out" | "pan-left" | "pan-right";

const dimensions: Record<Shape, { width: number; height: number; label: string }> = {
  portrait: { width: 720, height: 1280, label: "9:16 · TikTok / Reels" },
  landscape: { width: 1280, height: 720, label: "16:9 · YouTube" },
  square: { width: 900, height: 900, label: "1:1 · Square" },
};

function drawCover(
  ctx: CanvasRenderingContext2D,
  image: HTMLImageElement | null,
  width: number,
  height: number,
  progress: number,
  motion: Motion,
  background: string,
) {
  ctx.fillStyle = background;
  ctx.fillRect(0, 0, width, height);
  if (!image) return;
  const scale = Math.max(width / image.width, height / image.height);
  const baseW = image.width * scale;
  const baseH = image.height * scale;
  const zoom = motion === "zoom-in" ? 1 + progress * 0.12 : motion === "zoom-out" ? 1.12 - progress * 0.12 : 1.08;
  const extraX = motion === "pan-left" ? progress * width * 0.08 : motion === "pan-right" ? -progress * width * 0.08 : 0;
  const dw = baseW * zoom;
  const dh = baseH * zoom;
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

export default function NoGpuStudioPage() {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const imageRef = useRef<HTMLImageElement | null>(null);
  const fileUrlRef = useRef<string | null>(null);
  const [title, setTitle] = useState("A story worth remembering");
  const [script, setScript] = useState("Every great journey begins with one small step.\n\nKeep moving, even when progress feels slow.\n\nYour next chapter starts today.");
  const [shape, setShape] = useState<Shape>("portrait");
  const [motion, setMotion] = useState<Motion>("zoom-in");
  const [background, setBackground] = useState("#142b2b");
  const [duration, setDuration] = useState(12);
  const [imageName, setImageName] = useState("");
  const [busy, setBusy] = useState(false);
  const [progress, setProgress] = useState(0);
  const [message, setMessage] = useState("Add an image or use the colour background, then export your video.");
  const [previewTick, setPreviewTick] = useState(0);

  const scenes = script.split(/\n\s*\n/).map((part) => part.trim()).filter(Boolean);
  const size = dimensions[shape];

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    canvas.width = size.width;
    canvas.height = size.height;
    const p = (previewTick % 100) / 100;
    drawCover(ctx, imageRef.current, size.width, size.height, p, motion, background);
    const pad = size.width * 0.09;
    const sceneIndex = Math.min(scenes.length - 1, Math.floor(p * Math.max(scenes.length, 1)));
    const sceneText = scenes[sceneIndex] || title;
    const fade = Math.min(1, p * 7 + 0.15, (1 - p) * 7 + 0.15);
    ctx.save();
    ctx.globalAlpha = Math.max(0.35, fade);
    ctx.fillStyle = "rgba(0,0,0,0.28)";
    ctx.fillRect(0, size.height * 0.58, size.width, size.height * 0.42);
    ctx.textAlign = "left";
    ctx.textBaseline = "top";
    ctx.fillStyle = "#ffffff";
    ctx.shadowColor = "rgba(0,0,0,0.55)";
    ctx.shadowBlur = 18;
    ctx.font = `700 ${Math.round(size.width * 0.065)}px Arial, sans-serif`;
    const titleLines = wrapText(ctx, title, size.width - pad * 2);
    titleLines.slice(0, 2).forEach((line, i) => ctx.fillText(line, pad, size.height * 0.65 + i * size.width * 0.085));
    ctx.font = `500 ${Math.round(size.width * 0.043)}px Arial, sans-serif`;
    const bodyLines = wrapText(ctx, sceneText, size.width - pad * 2);
    bodyLines.slice(0, 5).forEach((line, i) => ctx.fillText(line, pad, size.height * 0.79 + i * size.width * 0.058));
    ctx.shadowBlur = 0;
    ctx.font = `600 ${Math.round(size.width * 0.022)}px Arial, sans-serif`;
    ctx.fillStyle = "rgba(255,255,255,0.8)";
    ctx.fillText("CREATED WITH VIDEO STUDIO", pad, size.height - pad * 0.7);
    ctx.restore();
  }, [background, motion, previewTick, scenes, shape, size.height, size.width, title]);

  useEffect(() => {
    const timer = window.setInterval(() => setPreviewTick((v) => (v + 1) % 100), 120);
    return () => window.clearInterval(timer);
  }, []);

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
      setMessage("Video export is not supported in this browser. Try the latest Chrome.");
      return;
    }
    setBusy(true);
    setProgress(0);
    setMessage("Rendering your video in this browser. Keep this tab open.");
    const stream = canvas.captureStream(30);
    const mimeType = ["video/webm;codecs=vp9", "video/webm;codecs=vp8", "video/webm"].find((type) => MediaRecorder.isTypeSupported(type));
    if (!mimeType) {
      setBusy(false);
      setMessage("This browser does not support WebM recording. Try the latest Chrome.");
      return;
    }
    const recorder = new MediaRecorder(stream, { mimeType, videoBitsPerSecond: 5_000_000 });
    const chunks: BlobPart[] = [];
    recorder.ondataavailable = (event) => {
      if (event.data.size) chunks.push(event.data);
    };
    recorder.onerror = () => {
      setBusy(false);
      setMessage("The browser could not finish recording. Try a shorter video.");
      stream.getTracks().forEach((track) => track.stop());
    };
    recorder.onstop = () => {
      const blob = new Blob(chunks, { type: mimeType });
      const url = URL.createObjectURL(blob);
      const anchor = document.createElement("a");
      anchor.href = url;
      anchor.download = "video-studio-export.webm";
      anchor.click();
      window.setTimeout(() => URL.revokeObjectURL(url), 60_000);
      stream.getTracks().forEach((track) => track.stop());
      setBusy(false);
      setProgress(100);
      setMessage("Video exported successfully. The file is in your device downloads.");
    };
    const startedAt = performance.now();
    const totalMs = duration * 1000;
    const renderFrame = (now: number) => {
      const elapsed = now - startedAt;
      const ratio = Math.min(1, elapsed / totalMs);
      const sceneIndex = Math.min(scenes.length - 1, Math.floor(ratio * Math.max(scenes.length, 1)));
      const sceneText = scenes[sceneIndex] || title;
      const ctx = canvas.getContext("2d");
      if (ctx) {
        drawCover(ctx, imageRef.current, size.width, size.height, ratio, motion, background);
        const pad = size.width * 0.09;
        ctx.fillStyle = "rgba(0,0,0,0.38)";
        ctx.fillRect(0, size.height * 0.58, size.width, size.height * 0.42);
        ctx.textAlign = "left";
        ctx.textBaseline = "top";
        ctx.fillStyle = "#fff";
        ctx.shadowColor = "rgba(0,0,0,.6)";
        ctx.shadowBlur = 18;
        ctx.font = `700 ${Math.round(size.width * 0.065)}px Arial, sans-serif`;
        wrapText(ctx, title, size.width - pad * 2).slice(0, 2).forEach((line, i) => ctx.fillText(line, pad, size.height * 0.65 + i * size.width * 0.085));
        ctx.font = `500 ${Math.round(size.width * 0.043)}px Arial, sans-serif`;
        wrapText(ctx, sceneText, size.width - pad * 2).slice(0, 5).forEach((line, i) => ctx.fillText(line, pad, size.height * 0.79 + i * size.width * 0.058));
        ctx.shadowBlur = 0;
        ctx.font = `600 ${Math.round(size.width * 0.022)}px Arial, sans-serif`;
        ctx.fillStyle = "rgba(255,255,255,.8)";
        ctx.fillText("CREATED WITH VIDEO STUDIO", pad, size.height - pad * 0.7);
      }
      setProgress(Math.round(ratio * 100));
      if (ratio < 1) requestAnimationFrame(renderFrame);
      else recorder.stop();
    };
    recorder.start(250);
    requestAnimationFrame(renderFrame);
  }

  return (
    <main className="min-h-screen bg-[#0b1115] px-4 py-6 text-white sm:px-8">
      <div className="mx-auto max-w-6xl">
        <header className="mb-7 flex flex-wrap items-center justify-between gap-3">
          <div>
            <Link href="/" className="text-sm text-teal-300 hover:text-teal-200">← Back to Video Studio</Link>
            <h1 className="mt-2 text-3xl font-bold tracking-tight">No-GPU Video Maker</h1>
            <p className="mt-1 text-sm text-slate-400">Create animated videos directly in your browser. No GPU or video-generation API.</p>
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
                <label className="mb-2 block text-sm font-medium">Duration</label>
                <select value={duration} onChange={(e) => setDuration(Number(e.target.value))} className="w-full rounded-xl border border-slate-700 bg-slate-950 px-3 py-3">
                  {[6, 10, 12, 15, 20, 30].map((n) => <option key={n} value={n}>{n} seconds</option>)}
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
              <strong className="text-slate-200">What this version does:</strong> animated still images, scene text, camera motion and browser-based WebM export. It does not create new photorealistic video footage or export MP4 yet. Keep this page open while rendering.
            </div>
          </section>
        </div>
      </div>
    </main>
  );
}
