"use client";

import { useEffect, useMemo, useRef, useState } from "react";
import Link from "next/link";
import { ArrowLeft, ArrowUp, ArrowDown, AudioLines, Captions, Clapperboard, Download, Film, Music2, Plus, Scissors, Sparkles, Trash2, UploadCloud, WandSparkles } from "lucide-react";
import { getSupabaseBrowserClient } from "../../lib/supabase/client";

type Clip = { id: string; name: string; file: File; url: string; duration: number; start: number; end: number };
type GeneratedClip = { id:string; prompt:string; output_path:string; duration_seconds:number|null; url:string };
const fmt = (n: number) => `${Math.floor(n / 60)}:${String(Math.floor(n % 60)).padStart(2, "0")}`;

export default function AutoEditPage() {
  const [clips, setClips] = useState<Clip[]>([]);
  const [selected, setSelected] = useState("");
  const [transition, setTransition] = useState("Crossfade");
  const [music, setMusic] = useState<File | null>(null);
  const [musicUrl, setMusicUrl] = useState("");
  const [caption, setCaption] = useState("");
  const [aspect, setAspect] = useState("16:9");
  const [busy, setBusy] = useState(false);
  const [progress, setProgress] = useState(0);
  const [message, setMessage] = useState("Add video clips to start editing.");
  const [exportUrl, setExportUrl] = useState("");
  const [savedPath, setSavedPath] = useState("");
  const [generatedClips, setGeneratedClips] = useState<GeneratedClip[]>([]);
  const [loadingGenerated, setLoadingGenerated] = useState(false);
  const [importingGenerated, setImportingGenerated] = useState(false);
  const [projectId, setProjectId] = useState("");
  const clipInput = useRef<HTMLInputElement>(null);
  const musicInput = useRef<HTMLInputElement>(null);
  const active = clips.find(c => c.id === selected) || clips[0];
  const total = useMemo(() => clips.reduce((sum, c) => sum + Math.max(0, (c.end || c.duration) - c.start), 0), [clips]);


  async function loadGeneratedClips() {
    setLoadingGenerated(true);
    try {
      const supabase = getSupabaseBrowserClient();
      const { data: { user }, error: userError } = await supabase.auth.getUser();
      if (userError || !user) { setGeneratedClips([]); return; }
      const { data, error } = await supabase.from("generation_jobs")
        .select("id,prompt,output_path,duration_seconds,created_at")
        .eq("user_id", user.id).eq("provider", "ltx").eq("status", "completed")
        .not("output_path", "is", null).order("created_at", { ascending: false }).limit(8);
      if (error) throw error;
      const items = await Promise.all((data || []).map(async (item:any) => {
        const { data: signed } = await supabase.storage.from("video-studio-media")
          .createSignedUrl(item.output_path, 3600);
        return { ...item, url: signed?.signedUrl || "" };
      }));
      setGeneratedClips(items.filter((item:any) => !!item.url) as GeneratedClip[]);
    } catch (error) {
      setMessage(error instanceof Error ? error.message : "Could not load generated clips.");
    } finally { setLoadingGenerated(false); }
  }

  useEffect(() => { loadGeneratedClips(); }, []);

  async function addGeneratedClip(item: GeneratedClip) {
    if (clips.some(c => c.id === item.id)) { setMessage("That generated clip is already on your timeline."); return; }
    try {
      setMessage("Importing generated clip into the editor...");
      const response = await fetch(item.url);
      if (!response.ok) throw new Error("Could not download this clip from private storage.");
      const blob = await response.blob();
      const file = new File([blob], `LTX-${item.id}.mp4`, { type: blob.type || "video/mp4" });
      const url = URL.createObjectURL(file);
      const duration = Number(item.duration_seconds) || 5;
      const clip: Clip = { id: item.id, name: item.prompt?.slice(0, 48) || "Generated LTX clip", file, url, duration, start: 0, end: duration };
      setClips(old => [...old, clip]); setSelected(clip.id); setExportUrl("");
      setMessage("Generated clip added to your timeline. You can trim, reorder and render it with your other scenes.");
    } catch (error) {
      setMessage(error instanceof Error ? error.message : "Could not import the generated clip.");
    }
  }

  async function autoAssembleGeneratedClips() {
    const pending = generatedClips.filter(item => !clips.some(c => c.id === item.id)).slice(0, 4);
    if (!pending.length) { setMessage("All available generated clips are already on your timeline."); return; }
    setImportingGenerated(true);
    const imported: Clip[] = [];
    try {
      for (const item of pending) {
        const response = await fetch(item.url);
        if (!response.ok) throw new Error("Could not download a generated clip from private storage.");
        const blob = await response.blob();
        const file = new File([blob], `LTX-${item.id}.mp4`, { type: blob.type || "video/mp4" });
        const duration = Number(item.duration_seconds) || 5;
        imported.push({ id: item.id, name: item.prompt?.slice(0, 48) || "Generated LTX clip", file, url: URL.createObjectURL(file), duration, start: 0, end: duration });
      }
      setClips(old => [...old, ...imported]);
      if (imported[0]) setSelected(imported[0].id);
      setTransition("Crossfade"); setExportUrl("");
      setMessage(`Auto-assembled ${imported.length} generated scene${imported.length === 1 ? "" : "s"} in order with Crossfade transitions. You can now render your video.`);
    } catch (error) {
      setMessage(error instanceof Error ? error.message : "Could not auto-assemble generated clips.");
    } finally { setImportingGenerated(false); }
  }

  const addClips = (files: FileList | null) => {
    if (!files) return;
    const accepted = Array.from(files).filter(f => f.type.startsWith("video/"));
    if (!accepted.length) { setMessage("Choose video files such as MP4, MOV or WebM."); return; }
    const added = accepted.map(file => ({ id: `${file.name}-${file.lastModified}-${Math.random()}`, name: file.name, file, url: URL.createObjectURL(file), duration: 0, start: 0, end: 0 }));
    setClips(old => [...old, ...added]); setSelected(added[0].id); setExportUrl("");
    setMessage(`${added.length} clip${added.length === 1 ? "" : "s"} added. Select scenes to trim or rearrange them.`);
  };
  const updateClip = (id: string, patch: Partial<Clip>) => setClips(old => old.map(c => c.id === id ? { ...c, ...patch } : c));
  const moveClip = (id: string, direction: -1 | 1) => setClips(old => { const i = old.findIndex(c => c.id === id), j = i + direction; if (i < 0 || j < 0 || j >= old.length) return old; const copy = [...old]; [copy[i], copy[j]] = [copy[j], copy[i]]; return copy; });
  const removeClip = (id: string) => { setClips(old => { const next = old.filter(c => c.id !== id); setSelected(next[0]?.id || ""); return next; }); setExportUrl(""); };

  async function renderVideo() {
    if (!clips.length || clips.some(c => !c.duration || (c.end || c.duration) <= c.start)) { setMessage("Wait for all clip durations to load and check each trim range."); return; }
    if (typeof MediaRecorder === "undefined" || !HTMLCanvasElement.prototype.captureStream) { setMessage("This browser does not support in-browser video export. Try the latest Chrome browser on a computer."); return; }
    setBusy(true); setProgress(0); setMessage("Preparing your video renderÃ¢ÂÂ¦"); setExportUrl("");
    let audioContext: AudioContext | null = null;
    let recorder: MediaRecorder | null = null;
    try {
      const width = aspect === "9:16" ? 720 : aspect === "1:1" ? 720 : aspect === "4:5" ? 720 : 1280;
      const height = aspect === "9:16" ? 1280 : aspect === "1:1" ? 720 : aspect === "4:5" ? 900 : 720;
      const canvas = document.createElement("canvas"); canvas.width = width; canvas.height = height;
      const ctx = canvas.getContext("2d"); if (!ctx) throw new Error("Could not create video canvas.");
      ctx.fillStyle = "#000"; ctx.fillRect(0, 0, width, height);
      const canvasStream = canvas.captureStream(30);
      const mime = ["video/webm;codecs=vp9,opus", "video/webm;codecs=vp8,opus", "video/webm"].find(t => MediaRecorder.isTypeSupported(t));
      if (!mime) throw new Error("This browser cannot encode a supported WebM video.");
      const ctxAudio = new AudioContext(); audioContext = ctxAudio; const audioOut = ctxAudio.createMediaStreamDestination();
      const videos = clips.map(clip => { const v = document.createElement("video"); v.src = clip.url; v.muted = false; v.playsInline = true; v.preload = "auto"; v.crossOrigin = "anonymous"; return { clip, v }; });
      for (const {v} of videos) { await new Promise<void>((resolve, reject) => { if (v.readyState >= 1) return resolve(); v.onloadedmetadata = () => resolve(); v.onerror = () => reject(new Error("A video file could not be read.")); }); const source = ctxAudio.createMediaElementSource(v); source.connect(audioOut); }
      let musicEl: HTMLAudioElement | null = null;
      if (musicUrl) { musicEl = new Audio(musicUrl); musicEl.loop = true; const ms = ctxAudio.createMediaElementSource(musicEl); ms.connect(audioOut); }
      const output = new MediaStream([...canvasStream.getVideoTracks(), ...audioOut.stream.getAudioTracks()]);
      const chunks: BlobPart[] = [];
      recorder = new MediaRecorder(output, { mimeType: mime, videoBitsPerSecond: 5_000_000 });
      const stopped = new Promise<Blob>((resolve, reject) => { recorder!.ondataavailable = e => { if (e.data.size) chunks.push(e.data); }; recorder!.onstop = () => resolve(new Blob(chunks, {type:mime})); recorder!.onerror = () => reject(new Error("The browser stopped recording unexpectedly.")); });
      recorder.start(1000); await ctxAudio.resume(); if (musicEl) await musicEl.play().catch(() => undefined);
      const draw = (video: HTMLVideoElement, alpha = 1) => { ctx!.fillStyle = "#000"; ctx!.fillRect(0,0,width,height); const scale = Math.min(width/video.videoWidth,height/video.videoHeight), w=video.videoWidth*scale, h=video.videoHeight*scale; ctx!.globalAlpha=alpha; ctx!.drawImage(video,(width-w)/2,(height-h)/2,w,h); ctx!.globalAlpha=1; if (caption.trim()) { const fontSize=Math.max(24,Math.round(width*.035)); ctx!.font=`600 ${fontSize}px Arial`; ctx!.textAlign="center"; ctx!.textBaseline="bottom"; const maxWidth=width*.88; const words=caption.split(/\s+/); const lines:string[]=[]; let line=""; for(const word of words){const test=line?line+" "+word:word;if(ctx!.measureText(test).width>maxWidth&&line){lines.push(line);line=word;}else line=test;} if(line)lines.push(line); const lineH=fontSize*1.25, boxH=lines.length*lineH+28; ctx!.fillStyle="rgba(0,0,0,.62)"; ctx!.fillRect(width*.04,height-boxH-30,width*.92,boxH); ctx!.fillStyle="#fff"; lines.forEach((t,i)=>ctx!.fillText(t,width/2,height-42-(lines.length-1-i)*lineH,maxWidth)); } };
      let elapsed=0;
      for (let index=0; index<videos.length; index++) {
        const {clip,v}=videos[index]; v.currentTime=clip.start; await new Promise<void>(resolve=>{ if(Math.abs(v.currentTime-clip.start)<.05)return resolve(); v.onseeked=()=>resolve(); });
        await v.play(); const end=Math.min(clip.end || clip.duration,clip.duration); const segment=end-clip.start; const fade=transition === "Cut" ? 0 : Math.min(.45,segment/4);
        while(v.currentTime<end && !v.ended){ const remaining=end-v.currentTime; const alpha=fade?Math.min(1,(v.currentTime-clip.start)/fade,remaining/fade):1; draw(v,Math.max(.15,alpha)); await new Promise<void>(resolve=>requestAnimationFrame(()=>resolve())); }
        v.pause(); elapsed += segment; setProgress(Math.min(95,Math.round(elapsed/Math.max(total,1)*95)));
      }
      if (musicEl) musicEl.pause(); recorder.stop(); const blob=await stopped; canvasStream.getTracks().forEach(t=>t.stop()); output.getTracks().forEach(t=>t.stop());
      const url=URL.createObjectURL(blob); setExportUrl(url); setProgress(100); setMessage(`Video rendered successfully (${(blob.size/1024/1024).toFixed(1)} MB). Download it or save it to your Video Studio library.`);
    } catch (error) { if(recorder?.state === "recording") recorder.stop(); setMessage(error instanceof Error ? error.message : "Video rendering failed. Try shorter clips or another browser."); }
    finally { if(audioContext && audioContext.state !== "closed") await audioContext.close().catch(()=>undefined); setBusy(false); }
  }

  async function saveToLibrary() {
    if (!exportUrl) return;
    setBusy(true); setMessage("Saving your rendered video to SupabaseÃ¢ÂÂ¦");
    try {
      const supabase=getSupabaseBrowserClient(); const {data:{user},error:userError}=await supabase.auth.getUser();
      if(userError||!user) throw new Error("Sign in to save videos to your cloud library.");
      let pid=projectId;
      if(!pid){const {data,error}=await supabase.from("projects").insert({user_id:user.id,title:`Auto Edit ${new Date().toLocaleDateString()}`,description:"Rendered with the Auto Edit workspace",status:"completed"}).select("id").single();if(error)throw error;pid=data.id;setProjectId(pid);}
      const blob=await fetch(exportUrl).then(r=>r.blob()); const path=`${user.id}/${pid}/exports/${Date.now()}.webm`;
      const {error:uploadError}=await supabase.storage.from("video-studio-media").upload(path,blob,{contentType:"video/webm",upsert:false});if(uploadError)throw uploadError;
      const {error:rowError}=await supabase.from("media_assets").insert({user_id:user.id,project_id:pid,storage_path:path,media_type:"video"});if(rowError)throw rowError;
      setSavedPath(path);setMessage("Saved successfully to your private Video Studio library.");
    }catch(error){setMessage(error instanceof Error?error.message:"Could not save this video to your library.");}
    finally{setBusy(false);}
  }

  return <main className="min-h-screen bg-[#090b12] text-[#f5f7fb]"><header className="sticky top-0 z-20 flex h-[68px] items-center justify-between border-b border-[#222b3a] bg-[#090b12]/95 px-4 backdrop-blur sm:px-7"><div className="flex items-center gap-3"><Link href="/" className="rounded-lg border border-[#273244] p-2 text-[#aab4c7]" aria-label="Back"><ArrowLeft size={17}/></Link><div className="flex h-9 w-9 items-center justify-center rounded-xl bg-[#173b3b] text-[#66e3c5]"><Clapperboard size={18}/></div><div><div className="font-semibold">Auto Edit</div><div className="text-[11px] text-[#8290a6]">Browser-based video editor</div></div></div><div className="text-[11px] text-[#7ee2cb]">Local render engine</div></header>
    <div className="mx-auto max-w-[1440px] space-y-5 p-4 sm:p-7"><div className="flex flex-col justify-between gap-3 md:flex-row md:items-end"><div><div className="mb-2 inline-flex items-center gap-2 rounded-full border border-[#2b6660]/50 bg-[#14312f] px-3 py-1 text-[10px] font-semibold tracking-wider text-[#7ce2cb]"><Sparkles size={12}/> EDITING STUDIO</div><h1 className="text-2xl font-semibold sm:text-3xl">Shape every scene into a story.</h1><p className="mt-2 text-sm text-[#929caf]">Arrange, trim, add captions and music, then render a video in your browser.</p></div><button onClick={()=>clipInput.current?.click()} className="inline-flex items-center justify-center gap-2 rounded-xl bg-[#63ddc0] px-4 py-3 text-sm font-semibold text-[#07120f]"><Plus size={16}/> Add video clips</button><input ref={clipInput} type="file" accept="video/*" multiple className="hidden" onChange={e=>addClips(e.target.files)}/></div>
      <section className="rounded-2xl border border-[#28615a]/40 bg-[#10201f] p-4 sm:p-5"><div className="mb-3 flex items-center justify-between gap-3"><div><div className="text-sm font-semibold text-[#a8f0df]">Your generated LTX clips</div><p className="mt-1 text-xs text-[#9abbb4]">Import completed clips directly from your private Video Studio storage.</p></div><div className="flex gap-2"><button onClick={loadGeneratedClips} disabled={loadingGenerated||importingGenerated} className="rounded-lg border border-[#31534f] px-3 py-2 text-xs text-[#a8f0df] disabled:opacity-50">{loadingGenerated?"Loading...":"Refresh"}</button><button onClick={autoAssembleGeneratedClips} disabled={loadingGenerated||importingGenerated||!generatedClips.length} className="rounded-lg bg-[#63ddc0] px-3 py-2 text-xs font-semibold text-[#07120f] disabled:opacity-50">{importingGenerated?"Assembling...":"Auto-add latest 4"}</button></div></div>{generatedClips.length ? <div className="grid gap-2 sm:grid-cols-2 lg:grid-cols-3">{generatedClips.map(item=><div key={item.id} className="rounded-xl border border-[#31534f] bg-[#0b1717] p-3"><p className="line-clamp-2 text-xs text-[#d7e6e2]">{item.prompt}</p><p className="mt-2 text-[10px] text-[#849c98]">{item.duration_seconds || 5}s generated clip</p><button onClick={()=>addGeneratedClip(item)} disabled={busy||clips.some(c=>c.id===item.id)} className="mt-3 w-full rounded-lg bg-[#63ddc0] px-3 py-2 text-xs font-semibold text-[#07120f] disabled:opacity-50">{clips.some(c=>c.id===item.id)?"Added to timeline":"Add to timeline"}</button></div>)}</div>:<p className="rounded-lg border border-dashed border-[#31534f] p-4 text-xs text-[#8fa9a2]">{loadingGenerated?"Loading your completed LTX clips...":"No completed LTX clips found yet. Generate a clip first, then refresh this section."}</p>}</section>
      <div className="grid gap-5 xl:grid-cols-[minmax(0,1.55fr)_minmax(290px,.75fr)]"><section className="overflow-hidden rounded-2xl border border-[#222b3a] bg-[#111722]"><div className="flex flex-wrap items-center justify-between gap-3 border-b border-[#222b3a] px-4 py-3"><div className="flex items-center gap-2 text-sm font-medium"><Film size={15} className="text-[#63ddc0]"/> Preview</div><select value={aspect} onChange={e=>setAspect(e.target.value)} className="rounded-lg border border-[#2a3446] bg-[#0b1019] px-3 py-2 text-xs"><option>16:9</option><option>9:16</option><option>1:1</option><option>4:5</option></select></div><div className="p-4 sm:p-5"><div className={`relative mx-auto flex ${aspect==="9:16"?"aspect-[9/16] max-h-[560px]":aspect==="1:1"?"aspect-square max-w-[560px]":aspect==="4:5"?"aspect-[4/5] max-w-[480px]":"aspect-video"} items-center justify-center overflow-hidden rounded-xl border border-white/10 bg-[#0b101b]`}>{active?<><video key={active.id} src={active.url} controls playsInline className="absolute inset-0 h-full w-full object-contain"/><div className="pointer-events-none absolute inset-x-4 bottom-8 text-center"><span className="rounded-md bg-black/65 px-3 py-1.5 text-sm font-semibold">{caption}</span></div></>:<div className="text-center"><Film size={30} className="mx-auto mb-3 text-[#63ddc0]"/><p className="text-sm">Your preview appears here</p><p className="mt-1 text-xs text-[#7f8ba0]">Upload clips to begin.</p></div>}</div><div className="mt-3 flex justify-between text-[11px] text-[#8290a6]"><span>{clips.length} scenes ÃÂ· {fmt(total)} timeline</span><span>Export: WebM</span></div></div></section>
      <section className="space-y-5"><div className="rounded-2xl border border-[#222b3a] bg-[#111722] p-4"><div className="mb-3 flex items-center gap-2 text-sm font-semibold"><Scissors size={16} className="text-[#63ddc0]"/> Scene controls</div>{active?<><p className="mb-3 truncate text-xs text-[#9ba7bb]">{active.name}</p><div className="grid grid-cols-2 gap-3"><label className="text-[11px] text-[#8794aa]">Start (seconds)<input type="number" min="0" max={active.duration} step="0.1" value={active.start} onChange={e=>updateClip(active.id,{start:Math.min(Number(e.target.value),active.end||active.duration)})} className="mt-1 w-full rounded-lg border border-[#2a3446] bg-[#0b1019] px-3 py-2 text-sm"/></label><label className="text-[11px] text-[#8794aa]">End (seconds)<input type="number" min={active.start} max={active.duration} step="0.1" value={active.end||active.duration} onChange={e=>updateClip(active.id,{end:Math.max(Number(e.target.value),active.start)})} className="mt-1 w-full rounded-lg border border-[#2a3446] bg-[#0b1019] px-3 py-2 text-sm"/></label></div></>:<p className="text-xs text-[#8290a6]">Select a scene in the timeline.</p>}<div className="mt-4 border-t border-[#222b3a] pt-4"><label className="mb-2 block text-[11px] text-[#8794aa]">Transition style</label><select value={transition} onChange={e=>setTransition(e.target.value)} className="w-full rounded-lg border border-[#2a3446] bg-[#0b1019] px-3 py-2.5 text-xs"><option>Crossfade</option><option>Cut</option><option>Dissolve</option><option>Fade to black</option></select><p className="mt-2 text-[10px] text-[#718097]">Use Cut for an immediate join or Crossfade for a soft fade at scene edges. The exported duration follows the actual trimmed media length.</p></div></div>
      <div className="rounded-2xl border border-[#222b3a] bg-[#111722] p-4"><div className="mb-3 flex items-center gap-2 text-sm font-semibold"><Captions size={16} className="text-[#63ddc0]"/> Caption overlay</div><textarea value={caption} onChange={e=>setCaption(e.target.value)} rows={3} placeholder="Type captions to burn into the exported videoÃ¢ÂÂ¦" className="w-full resize-y rounded-lg border border-[#2a3446] bg-[#0b1019] p-3 text-xs outline-none"/><p className="mt-2 text-[10px] text-[#718097]">Caption text is rendered into the exported video. Speech-to-text auto captions are not yet configured.</p></div>
      <div className="rounded-2xl border border-[#222b3a] bg-[#111722] p-4"><div className="mb-3 flex items-center gap-2 text-sm font-semibold"><Music2 size={16} className="text-[#63ddc0]"/> Background music</div><input ref={musicInput} type="file" accept="audio/*" className="hidden" onChange={e=>{const f=e.target.files?.[0];if(f){if(musicUrl)URL.revokeObjectURL(musicUrl);setMusic(f);setMusicUrl(URL.createObjectURL(f));}}}/><button onClick={()=>musicInput.current?.click()} className="flex w-full items-center justify-center gap-2 rounded-lg border border-dashed border-[#354257] px-3 py-3 text-xs text-[#aab5c7]"><AudioLines size={15}/>{music?.name||"Choose audio track"}</button>{musicUrl&&<audio controls src={musicUrl} className="mt-3 w-full"/>}</div></section></div>
      <section className="rounded-2xl border border-[#222b3a] bg-[#111722] p-4 sm:p-5"><div className="mb-4 flex items-center justify-between gap-3"><div><div className="flex items-center gap-2 text-sm font-semibold"><Film size={16} className="text-[#63ddc0]"/> Timeline</div><p className="mt-1 text-[11px] text-[#8290a6]">Reorder scenes and choose which part of each clip to keep.</p></div><button onClick={()=>clipInput.current?.click()} className="rounded-lg border border-[#344154] px-3 py-2 text-xs"><Plus size={13} className="mr-1 inline"/> Add scene</button></div>{clips.length?<div className="space-y-2">{clips.map((clip,i)=><div key={clip.id} onClick={()=>setSelected(clip.id)} className={`flex items-center gap-3 rounded-xl border p-3 ${selected===clip.id?"border-[#63ddc0]/50 bg-[#16302f]/50":"border-[#293447] bg-[#0c121c]"}`}><div className="flex h-10 w-14 shrink-0 items-center justify-center rounded-lg bg-[#202b3b] text-[#8b9ab0]"><Film size={18}/></div><div className="min-w-0 flex-1"><div className="truncate text-xs font-medium">{i+1}. {clip.name}</div><div className="mt-1 text-[10px] text-[#8190a5]">{clip.duration?`${fmt(Math.max(0,(clip.end||clip.duration)-clip.start))} selected`:"Reading durationÃ¢ÂÂ¦"}</div><video src={clip.url} preload="metadata" className="hidden" onLoadedMetadata={e=>{const d=e.currentTarget.duration;if(!Number.isFinite(d)||d<=0)return;const start=Math.min(clip.start,d);const end=Math.min(clip.end||d,d);updateClip(clip.id,{duration:d,start,end:Math.max(start,end)});}}/></div><div className="flex items-center"><button aria-label="Move up" onClick={e=>{e.stopPropagation();moveClip(clip.id,-1);}} className="p-2 text-[#9eabc0]"><ArrowUp size={14}/></button><button aria-label="Move down" onClick={e=>{e.stopPropagation();moveClip(clip.id,1);}} className="p-2 text-[#9eabc0]"><ArrowDown size={14}/></button><button aria-label="Remove scene" onClick={e=>{e.stopPropagation();removeClip(clip.id);}} className="p-2 text-rose-300"><Trash2 size={14}/></button></div></div>)}</div>:<div className="rounded-xl border border-dashed border-[#344154] py-10 text-center"><Film size={24} className="mx-auto mb-2 text-[#728097]"/><p className="text-xs">No scenes yet</p></div>}</section>
      <section className="rounded-2xl border border-[#28615a]/40 bg-[#10201f] p-4 sm:p-5"><div className="flex flex-col justify-between gap-4 sm:flex-row sm:items-center"><div><div className="flex items-center gap-2 text-sm font-semibold text-[#a8f0df]"><WandSparkles size={16}/> Render your video</div><p className="mt-1 text-xs leading-5 text-[#9abbb4]">Rendering happens in this browser. Keep this tab open until export finishes. Large projects may exceed mobile memory limits.</p>{busy&&<div className="mt-3 h-2 overflow-hidden rounded-full bg-black/30"><div className="h-full bg-[#63ddc0] transition-all" style={{width:`${progress}%`}}/></div>}</div><button disabled={busy||!clips.length} onClick={renderVideo} className="inline-flex items-center justify-center gap-2 rounded-xl bg-[#63ddc0] px-5 py-3 text-xs font-bold text-[#07120f] disabled:opacity-50"><Sparkles size={15}/>{busy?"WorkingÃ¢ÂÂ¦":"Render video"}</button></div>{exportUrl&&<div className="mt-4 flex flex-wrap gap-2 border-t border-[#31534f] pt-4"><a href={exportUrl} download="video-studio-export.webm" className="inline-flex items-center gap-2 rounded-lg bg-white px-4 py-2.5 text-xs font-bold text-black"><Download size={14}/> Download video</a><button disabled={busy||!!savedPath} onClick={saveToLibrary} className="inline-flex items-center gap-2 rounded-lg border border-[#45655f] px-4 py-2.5 text-xs font-semibold text-[#c6e9df] disabled:opacity-50"><UploadCloud size={14}/>{savedPath?"Saved to library":"Save to cloud library"}</button></div>}{savedPath&&<p className="mt-2 text-[10px] text-[#7ee2cb]">Saved privately: {savedPath}</p>}</section>
      <div role="status" className="rounded-xl border border-[#2b665e]/40 bg-[#10201f] px-4 py-3 text-xs leading-5 text-[#a9d8ce]">{message}</div>
      <p className="pb-4 text-center text-[10px] text-[#66748a]">Browser export produces WebM. Cloud saving requires sign-in and the configured private Supabase bucket.</p>
    </div></main>;
}
