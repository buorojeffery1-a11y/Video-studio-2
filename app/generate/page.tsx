"use client";
import { useEffect, useState } from "react";
import Link from "next/link";
import { getSupabaseBrowserClient } from "../../lib/supabase/client";
import { ArrowLeft, Clapperboard, Loader2, Play, CircleAlert } from "lucide-react";

const VIDEO_STYLE_PRESETS: Record<string,{label:string;prompt:string}> = {
 cinematic_3d:{label:"Cinematic 3D explainer",prompt:"high-end cinematic 3D animation, hyper-detailed 3D models, realistic physically based materials, expressive believable motion, dramatic volumetric lighting, rich shadows, macro close-ups, dynamic tracking camera, crisp depth of field, polished high-energy visual storytelling"},
 photoreal:{label:"Photorealistic live action",prompt:"photorealistic live-action cinematography, natural human and object proportions, realistic textures, natural lighting, subtle camera movement, cinematic color grading"},
 anime:{label:"Anime",prompt:"premium anime visual direction, expressive character animation, detailed illustrated environments, cinematic composition, fluid motion and rich atmosphere"},
 animation_2d:{label:"2D animation",prompt:"professional 2D animated short, clean expressive shapes, layered backgrounds, smooth character animation, deliberate composition and vibrant controlled colors"},
 stop_motion:{label:"Clay / stop motion",prompt:"handcrafted claymation stop-motion look, tactile sculpted surfaces, miniature practical sets, charming frame-by-frame movement, soft studio lighting"},
 product:{label:"3D product commercial",prompt:"premium product advertising film, polished 3D product visualization, precise reflections, elegant studio lighting, macro detail shots, smooth orbit camera and refined commercial composition"},
 documentary:{label:"Cinematic documentary",prompt:"cinematic documentary realism, observational camera, believable environments, natural light, authentic details, restrained color grade and clear visual storytelling"},
 fantasy:{label:"Fantasy / cinematic VFX",prompt:"epic fantasy cinematic visual effects, imaginative environments, atmospheric depth, detailed surfaces, dramatic light, sweeping camera movement and believable physical motion"}
};

type Job = { id:string; provider:string; status:string; progress:number; output_path?:string|null; error_message?:string|null; provider_task_id?:string|null };
export default function GeneratePage(){
 const [provider,setProvider]=useState("ltx");
 const [videoStyle,setVideoStyle]=useState("cinematic_3d");
 const [prompt,setPrompt]=useState("");
 const [duration,setDuration]=useState("5");
 const [ratio,setRatio]=useState("16:9");
 const [busy,setBusy]=useState(false);
 const [message,setMessage]=useState("Generate 2â5 second LTX-2.5 scenes, then join multiple clips in Auto Edit for a longer video.");
 const [health,setHealth]=useState("");
 const [checking,setChecking]=useState(false);
 const [storyboard,setStoryboard]=useState<any[]>([]);
 const [storyboardTitle,setStoryboardTitle]=useState("");
 const [storyboardStyle,setStoryboardStyle]=useState("");
 const [storyboardBusy,setStoryboardBusy]=useState(false);
 const [job,setJob]=useState<Job|null>(null);
 const [videoUrl,setVideoUrl]=useState("");
 const [history,setHistory]=useState<Job[]>([]);
 const [historyLoading,setHistoryLoading]=useState(false);
 async function loadHistory(){
  setHistoryLoading(true);
  try{const sb=getSupabaseBrowserClient();const {data,error}=await sb.from("generation_jobs").select("id,provider,status,progress,output_path,error_message,provider_task_id").order("created_at",{ascending:false}).limit(10);if(error)throw error;setHistory((data||[]) as Job[]);}catch(e){setMessage(e instanceof Error?e.message:"Could not load generation history.");}finally{setHistoryLoading(false);}
 }
 useEffect(()=>{loadHistory();},[]);
 useEffect(()=>{
  const params=new URLSearchParams(window.location.search);
  const initialPrompt=params.get("prompt");
  const initialAspect=params.get("aspect");
  const initialDuration=params.get("duration");
  if(initialPrompt) setPrompt(initialPrompt);
  if(initialAspect && ["16:9","9:16","1:1","4:3","3:4"].includes(initialAspect)) setRatio(initialAspect);
  if(initialDuration && ["2","3","4","5","10","15","20","25","30"].includes(initialDuration)) setDuration(initialDuration);
 },[]);
 async function checkEngine(){
  setChecking(true);setHealth("");
  try{
   const sb=getSupabaseBrowserClient();
   if(provider==="buoron"){
     const {data,error}=await sb.functions.invoke("buoron-video-generate",{body:{action:"health"}});
     if(error)throw new Error(error.message||"Could not check the BUORON engine.");
     if(data?.error)throw new Error(data.error);
     setHealth(data?.message||"BUORON research engine connection checked."); return;
    }
    if(provider==="personal"){
    const {data,error}=await sb.functions.invoke("personal-video-generate",{body:{action:"health"}});
    if(error)throw new Error(error.message||"Could not check the Agn connection.");
    if(data?.error)throw new Error(data.error);
    setHealth(data?.message|| (data?.enabled?"Agn video generation is enabled.":"Agn video generation is not enabled."));
    return;
   }
   if(provider==="byteplus"){
    const {data,error}=await sb.functions.invoke("byteplus-video-generate",{body:{action:"health"}});
    if(error)throw new Error(error.message||"Could not check the BytePlus connection.");
    if(data?.error)throw new Error(data.error);
    setHealth(data?.message||"BytePlus connection check completed.");
    return;
   }
   const {data,error}=await sb.functions.invoke("ltx-health",{body:{}});
   if(error)throw new Error(error.message||"Could not check the LTX connection.");
   if(data?.error)throw new Error(data.error);
   const modelNote=data?.modelAccess==="granted"?"Model access: confirmed.":data?.modelAccess==="restricted_or_license_not_accepted"?"Direct model access is restricted; the hosted Space may still work using its own model access.":"Model access: "+(data?.modelAccess||"unknown")+".";
   setHealth((data?.tokenValid?"Hugging Face token: valid. ":"Hugging Face token: not verified. ")+(data?.spaceReachable?"LTX Space: reachable. ":"LTX Space: not reachable. ")+ "Runtime: "+(data?.spaceRuntime||"unknown")+". "+modelNote);
  }catch(e){setHealth(e instanceof Error?e.message:"Connection check failed.");}
  finally{setChecking(false);}
 }
 async function createStoryboard(){
  if(!prompt.trim()){setMessage("Describe your video idea first.");return;}
  setStoryboardBusy(true);setStoryboard([]);setStoryboardTitle("");setStoryboardStyle("");
  try{
   const sb=getSupabaseBrowserClient();
   const {data,error}=await sb.functions.invoke("ai-storyboard",{body:{action:"create",prompt:prompt.trim()+"\n\nVisual style: "+VIDEO_STYLE_PRESETS[videoStyle].prompt,sceneCount:3,durationSeconds:Number(duration),aspectRatio:ratio}});
   if(error)throw new Error(error.message||"Could not contact the storyboard service.");
   if(data?.error)throw new Error(data.error);
   const result=data?.storyboard;
   if(!result?.scenes?.length)throw new Error("Cloudflare did not return any scenes.");
   setStoryboard(result.scenes);setStoryboardTitle(result.title||"Your storyboard");setStoryboardStyle(result.overall_style||"");
   setMessage("Cloudflare created your storyboard. Choose a scene prompt to generate its video clip.");
  }catch(e){setMessage(e instanceof Error?e.message:"Storyboard creation failed.");}
  finally{setStoryboardBusy(false);}
 }
 async function generate(){
  if(!prompt.trim()){setMessage("Please enter a video prompt.");return;}
  setBusy(true);setVideoUrl("");setJob(null);
  try{
   const sb=getSupabaseBrowserClient();const {data:{user},error:authError}=await sb.auth.getUser();if(authError||!user)throw new Error("Sign in to generate a video.");
   const finalPrompt=prompt.trim()+"\n\nVisual style: "+VIDEO_STYLE_PRESETS[videoStyle].prompt;
   const model=provider==="buoron"?"BUORON P5-B4 Experimental":provider==="personal"?"Agnes Video 2.5 Flash":provider==="byteplus"?"Dreamina Seedance 2.5 Flash (BytePlus)":"Lightricks LTX-2.5";
   const providerPrompt=provider==="personal"?finalPrompt.slice(0,512):finalPrompt;
   const {data:created,error}=await sb.from("generation_jobs").insert({user_id:user.id,provider,model,mode:"text_to_video",prompt:providerPrompt,aspect_ratio:ratio,duration_seconds:Number(duration),status:"queued"}).select("id,status,progress").single();
   if(error||!created)throw error||new Error("Could not create a generation job.");
   setJob({...created,provider} as Job);
   setMessage(provider==="buoron"?"Submitting a short experimental preview to the BUORON CPU engine...":provider==="personal"?"Submitting your prompt to the Agn Video 2.5 Flash engine...":provider==="byteplus"?"Submitting your prompt to BytePlus...":"Submitting your prompt to the hosted LTX-2.5 video engine...");
   const generationFunction=provider==="buoron"?"buoron-video-generate":provider==="personal"?"personal-video-generate":provider==="byteplus"?"byteplus-video-generate":"ltx-generate";
   let startData:any=null;
   for(let attempt=0;attempt<3;attempt++){
    const {data,error:invokeError}=await sb.functions.invoke(generationFunction,{body:{action:"start",jobId:created.id,provider}});
    if(invokeError)throw new Error(invokeError.message||"Could not contact the generation service.");
    startData=data;
    if(data?.retryable&&attempt<2){
     const waitSeconds=Number(data.retryAfterSeconds||15);
     setMessage("The provider is busy. Retrying automatically in "+waitSeconds+" seconds (attempt "+(attempt+2)+" of 3)...");
     await new Promise(r=>setTimeout(r,waitSeconds*1000));
     continue;
    }
    break;
   }
   if(startData?.retryable)throw new Error(startData.error||"The provider queue is still full. Wait a little and try again.");
   if(startData?.error)throw new Error(startData.error);
   setMessage(provider==="buoron"?"BUORON accepted the experimental preview request...":provider==="personal"?"Agn accepted your job. Waiting for the generated video...":provider==="byteplus"?"BytePlus accepted your job. Waiting for the generated video...":"LTX-2.5 accepted your job. The shared remote GPU may take time to start.");
   let completed = false;
   for(let i=0;i<90;i++){
    await new Promise(r=>setTimeout(r,8000));
    const {data:state,error:pollError}=await sb.functions.invoke(generationFunction,{body:{action:"status",jobId:created.id}});
    if(pollError)throw new Error(pollError.message||"Could not check generation status.");
    if(state?.error)throw new Error(state.error);
    setJob({id:created.id,provider,status:state.status,progress:state.progress||0});
    if(state.status==="completed"&&state.videoUrl){setVideoUrl(state.videoUrl);setMessage("Your video is saved in your Video Studio storage. Download it now.");completed=true;break;}
    if(state.status==="failed")throw new Error(state.error||"The provider could not generate this video.");
    setMessage((provider==="buoron"?"BUORON CPU renderer is working... ":provider==="personal"?"Agn is working... ":provider==="byteplus"?"BytePlus is working... ":"LTX-2.5 is working... ")+(state.progress||0)+"% · checking again shortly.");
   }
   if(!completed) setMessage("The job is still processing. Refresh history later to check its status.");
   await loadHistory();
  }catch(e){setMessage(e instanceof Error?e.message:"Generation failed.");}finally{setBusy(false);await loadHistory();}
 }
 async function refreshJob(id:string,provider:string){
  try{const sb=getSupabaseBrowserClient();const generationFunction=provider==="buoron"?"buoron-video-generate":provider==="personal"?"personal-video-generate":provider==="byteplus"?"byteplus-video-generate":"ltx-generate";const {data,error}=await sb.functions.invoke(generationFunction,{body:{action:"status",jobId:id}});if(error)throw error;if(data?.videoUrl)setVideoUrl(data.videoUrl);setMessage(data?.error||("Job status: "+data?.status));await loadHistory();}catch(e){setMessage(e instanceof Error?e.message:"Could not refresh job.");}
 }
 return <main className="min-h-screen bg-[#090b12] text-white"><header className="flex h-16 items-center gap-3 border-b border-[#252d3b] px-4 sm:px-8"><Link href="/" className="rounded-lg border border-[#30394a] p-2"><ArrowLeft size={17}/></Link><Clapperboard className="text-[#67ddc2]"/><div><div className="font-semibold">AI Video Generation</div><div className="text-xs text-[#8995aa]">AI video generation through your connected engines</div></div></header>
 <div className="mx-auto grid max-w-6xl gap-6 p-4 sm:p-8 lg:grid-cols-[1.2fr_.8fr]"><section className="rounded-2xl border border-[#293244] bg-[#111722] p-5 sm:p-7"><h1 className="text-2xl font-semibold">Create a video</h1><p className="mt-2 text-sm leading-6 text-[#98a4b8]">Choose an AI video engine for this project. All engines stay inside Video Studio.</p>
 <div className="mt-6"><div className="mb-3 text-xs font-semibold uppercase tracking-wide text-[#aab6c9]">Choose your video engine</div><div className="grid gap-3 sm:grid-cols-2"><button type="button" onClick={()=>{setProvider("ltx");if(Number(duration)>5)setDuration("5");setHealth("");}} disabled={busy} aria-pressed={provider==="ltx"} className={"rounded-xl border p-4 text-left transition "+(provider==="ltx"?"border-[#67ddc2] bg-[#17302d]":"border-[#52647a] bg-[#0a1019] hover:border-[#67ddc2]")}><div className="flex items-center justify-between gap-2"><span className="text-sm font-semibold">LTX-2.5 AI Video</span>{provider==="ltx"&&<span className="rounded-full bg-[#67ddc2] px-2 py-1 text-[10px] text-[#06130f]">Selected</span>}</div><p className="mt-2 text-xs leading-5 text-[#9ba9bc]">Generate AI video through the hosted Hugging Face LTX-2.5 Space. Free shared GPU capacity is limited.</p></button><button type="button" onClick={()=>{setProvider("personal");setDuration("5");setHealth("");}} disabled={busy} aria-pressed={provider==="personal"} className={"rounded-xl border p-4 text-left transition "+(provider==="personal"?"border-[#67ddc2] bg-[#17302d]":"border-[#52647a] bg-[#0a1019] hover:border-[#67ddc2]")}><div className="flex items-center justify-between gap-2"><span className="text-sm font-semibold">Agn Video 2.5 Flash</span>{provider==="personal"&&<span className="rounded-full bg-[#67ddc2] px-2 py-1 text-[10px] text-[#06130f]">Selected</span>}</div><p className="mt-2 text-xs leading-5 text-[#9ba9bc]">Generate video through your existing Agn API connection. Availability depends on the server-side key and provider access.</p></button><button type="button" onClick={()=>{setProvider("byteplus");if(Number(duration)<4)setDuration("5");setHealth("");}} disabled={busy} aria-pressed={provider==="byteplus"} className={"rounded-xl border p-4 text-left transition "+(provider==="byteplus"?"border-[#67ddc2] bg-[#17302d]":"border-[#52647a] bg-[#0a1019] hover:border-[#67ddc2]")}><div className="flex items-center justify-between gap-2"><span className="text-sm font-semibold">BytePlus Seedance 2.5 Flash</span>{provider==="byteplus"&&<span className="rounded-full bg-[#67ddc2] px-2 py-1 text-[10px] text-[#06130f]">Selected</span>}</div><p className="mt-2 text-xs leading-5 text-[#9ba9bc]">Text-to-video through your BytePlus ModelArk API. Model activation and billing access must be available on your account.</p></button><button type="button" onClick={()=>{setProvider("buoron");setDuration("2");setHealth("");}} disabled={busy} aria-pressed={provider==="buoron"} className={"rounded-xl border p-4 text-left transition "+(provider==="buoron"?"border-[#67ddc2] bg-[#17302d]":"border-[#52647a] bg-[#0a1019] hover:border-[#67ddc2]")}><div className="flex items-center justify-between gap-2"><span className="text-sm font-semibold">BUORON Original (Experimental)</span>{provider==="buoron"&&<span className="rounded-full bg-[#67ddc2] px-2 py-1 text-[10px] text-[#06130f]">Selected</span>}</div><p className="mt-2 text-xs leading-5 text-[#9ba9bc]">Our own P5-B4 research model. CPU-generated, very short low-resolution preview; server setup required. Not production quality.</p></button></div>
 </div>
 {(provider==="ltx"||provider==="personal"||provider==="byteplus"||provider==="buoron")&&<><button onClick={checkEngine} disabled={checking||busy} className="mt-3 rounded-lg border border-[#3b5262] px-3 py-2 text-xs font-medium text-[#9ee9d8] disabled:opacity-50">{checking?"Checking connection...":provider==="buoron"?"Test BUORON connection":provider==="personal"?"Test Agn connection":provider==="byteplus"?"Test BytePlus connection":"Test LTX connection"}</button>{health&&<p role="status" className="mt-2 text-xs leading-5 text-[#b7c7d5]">{health}</p>}</>}
 <label className="mt-4 block text-xs text-[#aab6c9]">Describe your video<textarea value={prompt} onChange={e=>setPrompt(e.target.value)} rows={6} maxLength={4000} placeholder="A cinematic close-up of a small fox running through a snowy forest at sunrise, realistic fur, smooth tracking camera..." className="mt-2 w-full rounded-xl border border-[#30394a] bg-[#0a1019] p-4 text-sm leading-6 outline-none focus:border-[#67ddc2]"/></label>
 <label className="mt-4 block text-xs text-[#aab6c9]">Visual style<select value={videoStyle} onChange={e=>setVideoStyle(e.target.value)} disabled={busy} className="mt-2 w-full rounded-xl border border-[#30394a] bg-[#0a1019] p-3 text-sm">{Object.entries(VIDEO_STYLE_PRESETS).map(([key,value])=><option key={key} value={key}>{value.label}</option>)}</select><span className="mt-1 block text-[11px] leading-4 text-[#8292a8]">Style is added to your generation prompt. Results still depend on the selected provider's capabilities.</span></label>
 <button onClick={createStoryboard} disabled={storyboardBusy||busy||!prompt.trim()} className="mt-3 w-full rounded-xl border border-[#52647a] bg-[#172334] p-3 text-sm font-semibold text-[#d6e8ff] disabled:opacity-50">{storyboardBusy?"Gemini is planning your scenes...":"Create 3-scene storyboard with Gemini"}</button>
 {storyboard.length>0&&<section className="mt-4 space-y-3 rounded-xl border border-[#34465a] bg-[#0b1420] p-4"><div><h3 className="font-semibold text-[#d8e9ff]">{storyboardTitle}</h3><p className="mt-1 text-xs text-[#9aaec4]">{storyboardStyle}</p></div>{storyboard.map((scene:any)=><div key={scene.scene} className="rounded-lg border border-[#2d3c50] bg-[#101c2b] p-3"><div className="flex items-center justify-between gap-2"><span className="text-xs font-semibold text-[#a8e9dc]">Scene {scene.scene}</span><span className="text-[11px] text-[#9aaec4]">{scene.duration_seconds}s</span></div><p className="mt-2 text-xs leading-5 text-[#d5e1ef]">{scene.prompt}</p><p className="mt-3 text-[11px] text-[#a8e9dc]">Voiceover</p><p className="text-xs leading-5 text-[#aebdd0]">{scene.voiceover}</p><p className="mt-2 text-[11px] text-[#a8e9dc]">Subtitle</p><p className="text-xs text-[#aebdd0]">{scene.caption}</p><button onClick={()=>{setPrompt(scene.prompt);setDuration(String(scene.duration_seconds));setMessage("Scene "+scene.scene+" prompt selected. Press Generate video to create this clip.");}} className="mt-3 rounded-lg bg-[#67ddc2] px-3 py-2 text-xs font-semibold text-[#06130f]">Use this scene prompt</button></div>)}</section>}
 <p className="mt-2 text-[11px] leading-4 text-[#8292a8]">Storyboard creation uses your configured Gemini API key and its available quota. No storyboard request is sent until you press the button.</p>
 <div className="mt-4 grid gap-3 sm:grid-cols-2"><label className="text-xs text-[#aab6c9]">Clip duration<select value={duration} onChange={e=>setDuration(e.target.value)} className="mt-2 w-full rounded-xl border border-[#30394a] bg-[#0a1019] p-3">{provider==="buoron"?<option value="2">2-second research preview</option>:provider==="personal"?<><option value="5">5 seconds</option><option value="10">10 seconds</option></>:provider==="byteplus"?<><option value="4">4 seconds</option><option value="5">5 seconds</option><option value="10">10 seconds</option><option value="15">15 seconds</option><option value="20">20 seconds</option><option value="25">25 seconds</option><option value="30">30 seconds</option></>:<><option value="2">2 seconds</option><option value="3">3 seconds</option><option value="4">4 seconds</option><option value="5">5 seconds</option></>}</select></label><label className="text-xs text-[#aab6c9]">Aspect ratio<select value={ratio} onChange={e=>setRatio(e.target.value)} className="mt-2 w-full rounded-xl border border-[#30394a] bg-[#0a1019] p-3"><option>16:9</option><option>9:16</option><option>1:1</option><option>4:3</option><option>3:4</option></select></label></div>
 <button onClick={generate} disabled={busy||!prompt.trim()} className="mt-6 flex w-full items-center justify-center gap-2 rounded-xl bg-[#67ddc2] p-4 text-sm font-bold text-[#06130f] disabled:opacity-50">{busy?<><Loader2 className="animate-spin" size={17}/> Generating...</>:<><Play size={17}/> Generate video</>}</button>
 <div className="mt-4 flex items-start gap-2 rounded-xl border border-[#344052] bg-[#0b111b] p-3 text-xs leading-5 text-[#9ba9bc]"><CircleAlert size={16} className="mt-0.5 shrink-0 text-amber-300"/> {provider==="buoron"?"BUORON P5-B4 is an experimental 8-frame research model. This preview is approximately 2 seconds at 4 FPS and low resolution; visual quality and prompt adherence are not production-validated. The CPU inference service must be deployed and configured first.":provider==="personal"?"Agn Video 2.5 Flash supports 5- or 10-second clips in this integration. Your Agn key must be stored in Supabase secrets and video generation must be enabled there.":provider==="byteplus"?"BytePlus Seedance 2.5 supports 4–30 second clips. Model activation may require a paid balance or a Seedance resource pack. No request is sent until you press Generate video.":"The hosted LTX-2.5 demo accepts short clips up to 5 seconds. Generate scenes separately, then combine them in the Video Studio editor. Hugging Face shared GPU capacity and free quota are limited."}</div>
 <p aria-live="polite" className="mt-4 text-sm text-[#b6c7c5]">{message}</p>
 </section><aside className="space-y-5"><section className="rounded-2xl border border-[#293244] bg-[#111722] p-5"><h2 className="font-semibold">Generation result</h2>{videoUrl?<><video controls playsInline src={videoUrl} className="mt-4 w-full rounded-xl bg-black"/><a href={videoUrl} target="_blank" rel="noreferrer" className="mt-3 block rounded-xl bg-[#67ddc2] p-3 text-center text-sm font-bold text-[#06130f]">Open / download generated video</a></>:<div className="mt-4 flex aspect-video items-center justify-center rounded-xl border border-dashed border-[#354155] text-xs text-[#7f8ba1]">Your generated video will appear here.</div>}</section>
 <section className="rounded-2xl border border-[#293244] bg-[#111722] p-5"><div className="flex items-center justify-between"><h2 className="font-semibold">Recent generation jobs</h2><button onClick={loadHistory} className="text-xs text-[#67ddc2]">{historyLoading?"Loading...":"Refresh"}</button></div><div className="mt-3 space-y-2">{history.length?history.map(j=><div key={j.id} className="rounded-xl border border-[#30394a] bg-[#0a1019] p-3"><div className="flex items-center justify-between gap-2 text-xs"><span className="font-medium">{j.status}</span><span className="text-[#8492a8]">{j.progress||0}%</span></div>{j.error_message&&<p className="mt-2 text-xs text-rose-300">{j.error_message}</p>}{j.status==="processing"&&<button onClick={()=>refreshJob(j.id,j.provider||"ltx")} className="mt-2 text-xs text-[#67ddc2]">Check status</button>}{j.output_path&&<span className="mt-2 block text-xs text-[#8492a8]">Saved in your Video Studio storage</span>}</div>):<p className="text-xs text-[#8492a8]">No jobs yet.</p>}</div></section></aside></div></main>
}