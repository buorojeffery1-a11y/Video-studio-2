import "jsr:@supabase/functions-js/edge-runtime.d.ts";
import { createClient } from "npm:@supabase/supabase-js@2";
const API_BASE="https://open.bigmodel.cn/api/paas/v4";
const BUCKET="video-studio-media";
const MODEL=Deno.env.get("BIGMODEL_VIDEO_MODEL")||"cogvideox-flash";
const cors={"Access-Control-Allow-Origin":"*","Access-Control-Allow-Headers":"authorization, x-client-info, apikey, content-type","Access-Control-Allow-Methods":"POST, OPTIONS"};
const reply=(body:unknown,status=200)=>new Response(JSON.stringify(body),{status,headers:{...cors,"Content-Type":"application/json"}});
const safeMessage=(value:unknown)=>String(value||"Provider request failed.").replace(/[\\r\\n]+/g," ").slice(0,900);
function videoSize(ratio:string){if(ratio==="9:16")return "720x1280";if(ratio==="1:1")return "1024x1024";return "1280x720";}
async function saveVideo(sb:ReturnType<typeof createClient>,userId:string,jobId:string,url:string){
 let parsed:URL;try{parsed=new URL(url);}catch{throw new Error("Provider returned an invalid video URL.");}
 if(parsed.protocol!=="https:")throw new Error("Provider returned an insecure video URL.");
 const response=await fetch(parsed.toString(),{signal:AbortSignal.timeout(90000)});
 if(!response.ok)throw new Error("Could not download generated video (HTTP "+response.status+").");
 const length=Number(response.headers.get("content-length")||0);
 if(length>300*1024*1024)throw new Error("Generated video exceeds the 300 MB storage limit.");
 const bytes=await response.arrayBuffer();
 if(bytes.byteLength<1024||bytes.byteLength>300*1024*1024)throw new Error("Provider returned an invalid or oversized video file.");
 const type=response.headers.get("content-type")?.split(";")[0]||"video/mp4";
 if(!type.startsWith("video/"))throw new Error("Provider response was not a video file.");
 const ext=type.includes("webm")?"webm":"mp4";const path=userId+"/"+jobId+"."+ext;
 const {error:uploadError}=await sb.storage.from(BUCKET).upload(path,bytes,{contentType:type,upsert:true});
 if(uploadError)throw new Error("Video generated, but private storage failed: "+uploadError.message);
 const {error:updateError}=await sb.from("generation_jobs").update({status:"completed",progress:100,output_path:path,error_message:null,provider_metadata:{provider:"bigmodel",model:MODEL,saved_at:new Date().toISOString()}}).eq("id",jobId).eq("user_id",userId);
 if(updateError)throw new Error("Video saved, but its generation record could not be updated.");
 const {data:signed,error:signedError}=await sb.storage.from(BUCKET).createSignedUrl(path,3600);
 if(signedError||!signed?.signedUrl)throw new Error("Video saved, but a preview link could not be created.");
 return {path,videoUrl:signed.signedUrl};
}
Deno.serve(async(req:Request)=>{
 if(req.method==="OPTIONS")return new Response("ok",{headers:cors});
 if(req.method!=="POST")return reply({error:"Use POST."},405);
 const auth=req.headers.get("Authorization")||"";
 if(!auth.startsWith("Bearer "))return reply({error:"Sign in is required."},401);
 const url=Deno.env.get("SUPABASE_URL")||"";const anon=Deno.env.get("SUPABASE_ANON_KEY")||"";
 if(!url||!anon)return reply({error:"Supabase function configuration is incomplete."},500);
 const sb=createClient(url,anon,{global:{headers:{Authorization:auth}}});
 const {data:{user},error:authError}=await sb.auth.getUser();
 if(authError||!user)return reply({error:"Your sign-in session is invalid. Please sign in again."},401);
 const apiKey=Deno.env.get("BIGMODEL_API_KEY")||"";const enabled=Deno.env.get("BIGMODEL_VIDEO_ENABLED")==="true";
 try{
  const body=await req.json();const action=String(body.action||"");
  if(action==="health")return reply({ok:true,provider:"bigmodel",model:MODEL,providerConfigured:Boolean(apiKey),enabled:Boolean(apiKey&&enabled),message:!apiKey?"Personal generator is built, but its separate BigModel API key has not been added to Supabase secrets. No generation request was sent.":!enabled?"Provider key is present, but generation remains disabled until model access and billing terms are confirmed.":"Provider is configured. Check current provider quota before generating."});
  if(action!=="start"&&action!=="status")return reply({error:"Unknown action. Use health, start or status."},400);
  if(!apiKey||!enabled)return reply({error:!apiKey?"BIGMODEL_API_KEY is not configured. No generation request was sent.":"Personal generation is disabled until provider access and billing are verified."},503);
  const jobId=String(body.jobId||"");if(!jobId)return reply({error:"A generation job ID is required."},400);
  const {data:job,error:readError}=await sb.from("generation_jobs").select("id,user_id,provider,model,prompt,aspect_ratio,duration_seconds,status,provider_task_id,output_path").eq("id",jobId).eq("user_id",user.id).single();
  if(readError||!job||job.provider!=="personal")return reply({error:"Personal generation job not found."},404);
  if(action==="start"){
   if(job.status!=="queued"&&job.status!=="draft")return reply({error:"This job has already been submitted."},409);
   const duration=Number(job.duration_seconds||5);if(![5,10].includes(duration))return reply({error:"Duration must be 5 or 10 seconds."},400);
   const prompt=String(job.prompt||"").trim().slice(0,512);if(!prompt)return reply({error:"A video prompt is required."},400);
   const upstream=await fetch(API_BASE+"/videos/generations",{method:"POST",headers:{Authorization:"Bearer "+apiKey,"Content-Type":"application/json"},body:JSON.stringify({model:MODEL,prompt,quality:"speed",with_audio:false,watermark_enabled:true,size:videoSize(job.aspect_ratio||"16:9"),fps:30,duration,request_id:job.id,user_id:user.id}),signal:AbortSignal.timeout(30000)});
   const data=await upstream.json().catch(()=>({}));
   if(!upstream.ok||!data?.id){const msg=safeMessage(data?.error?.message||data?.message||("BigModel returned HTTP "+upstream.status+"."));await sb.from("generation_jobs").update({status:"failed",error_message:msg}).eq("id",job.id).eq("user_id",user.id);return reply({error:msg},502);}
   const {error:updateError}=await sb.from("generation_jobs").update({provider:"personal",model:MODEL,provider_task_id:String(data.id),status:"processing",progress:5,error_message:null,provider_metadata:{provider:"bigmodel",model:MODEL,task_status:data.task_status||"PROCESSING"}}).eq("id",job.id).eq("user_id",user.id);
   if(updateError)return reply({error:"Provider accepted the job, but its task ID could not be saved."},500);
   return reply({ok:true,status:"processing",jobId:job.id,providerTaskId:String(data.id),model:MODEL});
  }
  if(job.status==="completed"&&job.output_path){const {data:signed}=await sb.storage.from(BUCKET).createSignedUrl(job.output_path,3600);return reply({ok:true,status:"completed",progress:100,videoUrl:signed?.signedUrl||null});}
  if(!job.provider_task_id)return reply({error:"This personal video job has not been submitted."},409);
  const upstream=await fetch(API_BASE+"/async-result/"+encodeURIComponent(job.provider_task_id),{headers:{Authorization:"Bearer "+apiKey},signal:AbortSignal.timeout(25000)});
  const data=await upstream.json().catch(()=>({}));
  if(!upstream.ok||data?.error)return reply({ok:false,status:"processing",progress:10,error:safeMessage(data?.error?.message||("BigModel status returned HTTP "+upstream.status+"."))});
  const taskStatus=String(data.task_status||data.status||"PROCESSING").toUpperCase();
  if(taskStatus==="FAIL"||taskStatus==="FAILED"){const msg=safeMessage(data.error?.message||data.message||data.task_error||"Provider reported that generation failed.");await sb.from("generation_jobs").update({status:"failed",error_message:msg}).eq("id",job.id).eq("user_id",user.id);return reply({ok:false,status:"failed",error:msg});}
  const video=Array.isArray(data.video_result)?data.video_result[0]:null;
  if((taskStatus==="SUCCESS"||taskStatus==="SUCCEEDED"||taskStatus==="COMPLETED")&&video?.url){
   try{const saved=await saveVideo(sb,user.id,job.id,String(video.url));return reply({ok:true,status:"completed",progress:100,videoUrl:saved.videoUrl,outputPath:saved.path});}
   catch(e){const msg=safeMessage(e instanceof Error?e.message:"Could not save generated video.");await sb.from("generation_jobs").update({status:"failed",error_message:msg}).eq("id",job.id).eq("user_id",user.id);return reply({ok:false,status:"failed",error:msg});}
  }
  await sb.from("generation_jobs").update({status:"processing",progress:35,provider_metadata:{provider:"bigmodel",model:MODEL,task_status:taskStatus}}).eq("id",job.id).eq("user_id",user.id);
  return reply({ok:true,status:"processing",progress:35});
 }catch(e){return reply({error:safeMessage(e instanceof Error?e.message:"Unexpected personal video generation error.")},500);}
});
