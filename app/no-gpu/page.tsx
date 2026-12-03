'use client';
import { useCallback, useEffect, useState } from 'react';
import Link from 'next/link';
import { getSupabaseBrowserClient } from '../../lib/supabase/client';
import { ArrowLeft, Download, Loader2, Play, RefreshCw, ShieldCheck, Video } from 'lucide-react';

type Job = { id:string; status:string; progress:number; output_path?:string|null; error_message?:string|null };
const styles = [
 {value:'cinematic_3d',label:'Cinematic 3D',suffix:'High-end cinematic 3D animation, detailed environments, realistic motion, dramatic volumetric lighting and smooth tracking camera.'},
 {value:'photoreal',label:'Photorealistic',suffix:'Photorealistic live-action cinematography, realistic textures, natural lighting, subtle camera movement and cinematic color grading.'},
 {value:'documentary',label:'Documentary',suffix:'Cinematic documentary realism, believable environments, natural light, authentic details and restrained color grading.'},
 {value:'product',label:'Product commercial',suffix:'Premium product commercial, precise reflections, elegant studio lighting, macro details and polished composition.'},
 {value:'fantasy',label:'Fantasy / VFX',suffix:'Epic fantasy cinematic visual effects, imaginative environments, atmospheric depth, dramatic light and believable physical motion.'},
 {value:'anime',label:'Anime',suffix:'Premium anime visual direction, expressive character animation, detailed environments, cinematic composition and fluid motion.'}
];

export default function PersonalVideoGeneratorPage() {
 const [prompt,setPrompt]=useState('');
 const [duration,setDuration]=useState('5');
 const [ratio,setRatio]=useState('16:9');
 const [style,setStyle]=useState('cinematic_3d');
 const [enabled,setEnabled]=useState(false);
 const [configured,setConfigured]=useState(false);
 const [providerMessage,setProviderMessage]=useState('Checking provider configuration...');
 const [checking,setChecking]=useState(true);
 const [busy,setBusy]=useState(false);
 const [message,setMessage]=useState('Write a prompt to create real AI-generated video footage.');
 const [videoUrl,setVideoUrl]=useState('');
 const [history,setHistory]=useState<Job[]>([]);
 const [historyBusy,setHistoryBusy]=useState(false);

 const refreshProvider=useCallback(async()=>{
  setChecking(true);
  try {
   const sb=getSupabaseBrowserClient();
   const {data,error}=await sb.functions.invoke('personal-video-generate',{body:{action:'health'}});
   if(error) throw new Error(error.message||'Could not check provider.');
   setConfigured(Boolean(data?.providerConfigured)); setEnabled(Boolean(data?.enabled));
   setProviderMessage(data?.message||'Provider status unavailable.');
  } catch(e) { setConfigured(false);setEnabled(false);setProviderMessage(e instanceof Error?e.message:'Provider check failed.'); }
  finally { setChecking(false); }
 },[]);
 const loadHistory=useCallback(async()=>{
  setHistoryBusy(true);
  try {
   const sb=getSupabaseBrowserClient();
   const {data,error}=await sb.from('generation_jobs').select('id,status,progress,output_path,error_message').eq('provider','personal').order('created_at',{ascending:false}).limit(8);
   if(error) throw error; setHistory((data||[]) as Job[]);
  } catch {} finally { setHistoryBusy(false); }
 },[]);
 useEffect(()=>{refreshProvider();loadHistory();},[refreshProvider,loadHistory]);

 async function checkJob(id:string) {
  try {
   const sb=getSupabaseBrowserClient();
   const {data,error}=await sb.functions.invoke('personal-video-generate',{body:{action:'status',jobId:id}});
   if(error) throw error;
   if(data?.videoUrl) setVideoUrl(data.videoUrl);
   setMessage(data?.error||('Job status: '+(data?.status||'unknown')));
   await loadHistory();
  } catch(e) {setMessage(e instanceof Error?e.message:'Could not refresh job.');}
 }

 async function generate() {
  if(!prompt.trim()){setMessage('Please describe the video you want to create.');return;}
  if(!enabled||!configured){setMessage('The provider is not configured. No generation request was sent.');return;}
  setBusy(true);setVideoUrl('');
  try {
   const sb=getSupabaseBrowserClient();
   const {data:auth,error:authError}=await sb.auth.getUser();
   if(authError||!auth.user) throw new Error('Sign in to generate a video.');
   const chosen=styles.find(x=>x.value===style);
   const finalPrompt=prompt.trim()+(chosen?'\\n\\nVisual direction: '+chosen.suffix:'');
   const {data:created,error:createError}=await sb.from('generation_jobs').insert({
    user_id:auth.user.id,provider:'personal',model:'CogVideoX-Flash',mode:'text_to_video',
    prompt:finalPrompt.slice(0,4000),aspect_ratio:ratio,duration_seconds:Number(duration),status:'queued'
   }).select('id').single();
   if(createError||!created) throw createError||new Error('Could not create generation job.');
   setMessage('Submitting your prompt to the Personal AI Video Generator...');
   const {data:started,error:startError}=await sb.functions.invoke('personal-video-generate',{body:{action:'start',jobId:created.id}});
   if(startError) throw new Error(startError.message||'Could not submit the video job.');
   if(started?.error) throw new Error(started.error);
   let finished=false;
   for(let i=0;i<60;i++){
    await new Promise(resolve=>setTimeout(resolve,10000));
    const {data:state,error:pollError}=await sb.functions.invoke('personal-video-generate',{body:{action:'status',jobId:created.id}});
    if(pollError) throw new Error(pollError.message||'Could not check video status.');
    if(state?.status==='failed') throw new Error(state.error||'The provider could not generate this video.');
    if(state?.status==='completed'&&state.videoUrl){setVideoUrl(state.videoUrl);setMessage('Your AI-generated video is saved in private Video Studio storage.');finished=true;break;}
    setMessage('Your video is being generated... '+Number(state?.progress||0)+'%.');
   }
   if(!finished) setMessage('The job is still processing. Refresh its status in Recent personal jobs.');
   await loadHistory();
  } catch(e) {setMessage(e instanceof Error?e.message:'Video generation failed.');await loadHistory();}
  finally {setBusy(false);}
 }

 return <main className="min-h-screen bg-[#090b12] text-white">
  <header className="flex h-16 items-center gap-3 border-b border-[#252d3b] px-4 sm:px-8">
   <Link href="/generate" className="rounded-lg border border-[#30394a] p-2"><ArrowLeft size={17}/></Link>
   <div className="grid h-9 w-9 place-items-center rounded-xl bg-[#17302d] text-[#67ddc2]"><Video size={19}/></div>
   <div><div className="font-semibold">Personal AI Video Generator</div><div className="text-xs text-[#8995aa]">Independent text-to-video engine</div></div>
  </header>
  <div className="mx-auto grid max-w-6xl gap-6 p-4 sm:p-8 lg:grid-cols-[1.15fr_.85fr]">
   <section className="rounded-2xl border border-[#293244] bg-[#111722] p-5 sm:p-7">
    <div className="text-xs font-semibold uppercase tracking-wide text-[#67ddc2]">Personal generator</div>
    <h1 className="mt-3 text-2xl font-semibold">Create real AI video footage</h1>
    <p className="mt-2 text-sm leading-6 text-[#98a4b8]">Describe a scene, choose a duration and visual direction. This engine has a separate provider route from LTX-2.5.</p>
    <div className="mt-5 rounded-xl border border-[#344052] bg-[#0b111b] p-4">
     <div className="flex items-center gap-2 text-sm font-medium"><ShieldCheck size={16} className="text-[#67ddc2]"/> Provider status</div>
     <p role="status" className="mt-2 text-xs leading-5 text-[#aab6c9]">{checking?'Checking...':providerMessage}</p>
     <button onClick={refreshProvider} disabled={checking||busy} className="mt-3 inline-flex items-center gap-2 rounded-lg border border-[#3b5262] px-3 py-2 text-xs text-[#9ee9d8] disabled:opacity-50"><RefreshCw size={13}/> Refresh status</button>
    </div>
    <label className="mt-5 block text-xs text-[#aab6c9]">Describe your video
     <textarea value={prompt} onChange={e=>setPrompt(e.target.value)} rows={6} maxLength={4000} placeholder="A cinematic close-up of a tiny robot walking through a rain-soaked neon city at night, reflections on the pavement, slow tracking camera..." className="mt-2 w-full rounded-xl border border-[#30394a] bg-[#0a1019] p-4 text-sm leading-6 outline-none focus:border-[#67ddc2]"/>
    </label>
    <div className="mt-4 grid gap-3 sm:grid-cols-2">
     <label className="text-xs text-[#aab6c9]">Visual style
      <select value={style} onChange={e=>setStyle(e.target.value)} disabled={busy} className="mt-2 w-full rounded-xl border border-[#30394a] bg-[#0a1019] p-3 text-sm">{styles.map(x=><option key={x.value} value={x.value}>{x.label}</option>)}</select>
     </label>
     <label className="text-xs text-[#aab6c9]">Clip duration
      <select value={duration} onChange={e=>setDuration(e.target.value)} disabled={busy} className="mt-2 w-full rounded-xl border border-[#30394a] bg-[#0a1019] p-3 text-sm"><option value="5">5 seconds</option><option value="10">10 seconds</option></select>
     </label>
     <label className="text-xs text-[#aab6c9] sm:col-span-2">Aspect ratio
      <select value={ratio} onChange={e=>setRatio(e.target.value)} disabled={busy} className="mt-2 w-full rounded-xl border border-[#30394a] bg-[#0a1019] p-3 text-sm"><option value="16:9">16:9 Landscape</option><option value="9:16">9:16 Vertical</option><option value="1:1">1:1 Square</option></select>
     </label>
    </div>
    <button onClick={generate} disabled={busy||checking||!enabled||!configured||!prompt.trim()} className="mt-6 flex w-full items-center justify-center gap-2 rounded-xl bg-[#67ddc2] p-4 text-sm font-bold text-[#06130f] disabled:cursor-not-allowed disabled:opacity-40">{busy?<><Loader2 className="animate-spin" size={17}/> Generating...</>:<><Play size={17}/> Generate AI video</>}</button>
    <p aria-live="polite" className="mt-4 text-sm leading-6 text-[#b6c7c5]">{message}</p>
    <p className="mt-3 text-[11px] leading-5 text-[#8292a8]">This is not the old Canvas animation tool. No request is sent while the provider is unconfigured or disabled. Provider availability, model access and free quotas are controlled by the provider.</p>
   </section>
   <aside className="space-y-5">
    <section className="rounded-2xl border border-[#293244] bg-[#111722] p-5">
     <h2 className="font-semibold">Generation result</h2>
     {videoUrl?<><video controls playsInline src={videoUrl} className="mt-4 w-full rounded-xl bg-black"/><a href={videoUrl} target="_blank" rel="noreferrer" className="mt-3 flex items-center justify-center gap-2 rounded-xl bg-[#67ddc2] p-3 text-sm font-bold text-[#06130f]"><Download size={16}/> Open / download video</a><Link href="/editor" className="mt-2 block rounded-xl border border-[#3b5262] p-3 text-center text-sm text-[#9ee9d8]">Open Auto Edit</Link></>:<div className="mt-4 flex aspect-video items-center justify-center rounded-xl border border-dashed border-[#354155] text-xs text-[#7f8ba1]">Your generated footage will appear here.</div>}
    </section>
    <section className="rounded-2xl border border-[#293244] bg-[#111722] p-5">
     <div className="flex items-center justify-between"><h2 className="font-semibold">Recent personal jobs</h2><button onClick={loadHistory} className="text-xs text-[#67ddc2]">{historyBusy?'Loading...':'Refresh'}</button></div>
     <div className="mt-3 space-y-2">{history.length?history.map(item=><div key={item.id} className="rounded-xl border border-[#30394a] bg-[#0a1019] p-3"><div className="flex items-center justify-between gap-2 text-xs"><span className="font-medium capitalize">{item.status}</span><span className="text-[#8492a8]">{item.progress||0}%</span></div>{item.error_message&&<p className="mt-2 text-xs text-rose-300">{item.error_message}</p>}{(item.status==='processing'||item.status==='queued')&&<button onClick={()=>checkJob(item.id)} className="mt-2 text-xs text-[#67ddc2]">Check status</button>}{item.output_path&&<span className="mt-2 block text-xs text-[#8492a8]">Saved in private storage</span>}</div>):<p className="text-xs text-[#8492a8]">No personal generator jobs yet.</p>}</div>
    </section>
   </aside>
  </div>
 </main>;
}
