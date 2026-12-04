import { Muxer, ArrayBufferTarget } from "https://esm.sh/mp4-muxer@5.2.2";
import { createClient } from "https://esm.sh/@supabase/supabase-js@2.57.4";
const supabase = createClient("https://tehaawsgcujzudsfpoop.supabase.co", "sb_publishable_pRfZwn4PQFmkhbmtv34uIg_JNw9q9Kh");
const $ = (id) => document.getElementById(id);
const palettes = {warm:["#192b38","#b66b42","#eabf84"],neon:["#071b31","#5d2c86","#1ac9d1"],noir:["#090d16","#394452","#b9c6cf"],storybook:["#123c46","#d76e54","#f4c96d"]};
const titles=["A hidden entrance","The first step","A world revealed","A new beginning","Beyond the horizon"];
const captions=["A doorway opens beneath the city.","A curious explorer steps into the unknown.","A forgotten garden glows beneath the stars.","A new world waits beyond the doorway.","The journey has only just begun."];
const motions=["in","left","right","out","in"];
let scenes=[],selected=0,playing=true,playStart=performance.now(),pausedAt=0,reference=null,exporting=false,painting=false,paintPointer=null;
const canvas=$("stage"),ctx=canvas.getContext("2d");
const motionCanvas=document.createElement("canvas"),motionCtx=motionCanvas.getContext("2d");
const depthCanvas=document.createElement("canvas"),foregroundCanvas=document.createElement("canvas");
function makeScenes(n){scenes=Array.from({length:n},(_,i)=>({title:titles[i]||"A new scene",caption:captions[i]||"The story continues.",motion:motions[i%motions.length],duration:4,seed:i+2}));selected=0;renderTimeline();updateEditor();playStart=performance.now();$("status").textContent="Storyboard created in offline demo mode."}
function dims(){const r=$("ratio").value;return r==="16:9"?[1280,720]:r==="1:1"?[900,900]:[720,1280]}
function resize(){const [w,h]=dims();canvas.width=w;canvas.height=h;for(const scene of scenes){if(scene.subjectMask&&(scene.subjectMask.width!==w||scene.subjectMask.height!==h)){const old=scene.subjectMask,tmp=document.createElement("canvas");tmp.width=w;tmp.height=h;tmp.getContext("2d").drawImage(old,0,0,w,h);scene.subjectMask=tmp;}}$("stage-frame").className="stage-frame "+(w>h?"ratio-169":w===h?"ratio-11":"ratio-916")}
function sceneAt(t){let elapsed=0;for(let i=0;i<scenes.length;i++){if(t<elapsed+scenes[i].duration)return {index:i,local:t-elapsed};elapsed+=scenes[i].duration}return {index:0,local:0}}
function totalDuration(){return scenes.reduce((s,x)=>s+x.duration,0)}
function cameraTransform(mode,p,w,h){let zoom=1.045,x=0,y=0;const wave=Math.sin(p*Math.PI*2);if(mode==="in")zoom=1+p*.105;else if(mode==="out")zoom=1.105-p*.105;else if(mode==="left")x=(p-.5)*w*.07;else if(mode==="right")x=(.5-p)*w*.07;else if(mode==="up")y=(p-.5)*h*.075;else if(mode==="down")y=(.5-p)*h*.075;else if(mode==="drift"){zoom=1.07;x=wave*w*.018;y=Math.cos(p*Math.PI*2)*h*.014}else if(mode==="orbit"){zoom=1.075+Math.sin(p*Math.PI)*.018;x=Math.sin(p*Math.PI*2)*w*.025;y=Math.cos(p*Math.PI*2)*h*.018}else if(mode==="handheld"){zoom=1.06;x=(Math.sin(p*31)+Math.sin(p*17)*.5)*w*.003;y=(Math.cos(p*27)+Math.sin(p*13)*.5)*h*.003}else if(mode==="depth"){zoom=1.13-p*.035;x=(p-.5)*w*.025;y=-p*h*.018}return {zoom,x,y}}
function drawImageAtmosphere(progress,seed,color){const w=canvas.width,h=canvas.height;ctx.save();ctx.globalCompositeOperation="screen";const beam=ctx.createLinearGradient(w*(.15+progress*.12),0,w*(.55+progress*.12),h);beam.addColorStop(0,"rgba(255,255,255,0)");beam.addColorStop(.48,"rgba(255,232,190,.075)");beam.addColorStop(1,"rgba(255,255,255,0)");ctx.fillStyle=beam;ctx.fillRect(0,0,w,h);for(let i=0;i<24;i++){const x=((i*83+seed*47)%997)/997*w;const y=((i*151+seed*29)%991)/991*h;const drift=Math.sin(progress*5+i*1.7)*h*.012;const r=Math.max(1,w*(i%4+1)*.0011);ctx.globalAlpha=.18+(i%3)*.08;ctx.fillStyle=i%5===0?color:"#fff2d8";ctx.beginPath();ctx.arc(x+Math.sin(progress*2+i)*w*.008,y+drift,r,0,Math.PI*2);ctx.fill()}ctx.globalCompositeOperation="source-over";const vignette=ctx.createRadialGradient(w/2,h/2,Math.min(w,h)*.18,w/2,h/2,Math.max(w,h)*.72);vignette.addColorStop(0,"rgba(0,0,0,0)");vignette.addColorStop(1,"rgba(3,8,16,.34)");ctx.globalAlpha=1;ctx.fillStyle=vignette;ctx.fillRect(0,0,w,h);ctx.restore()}
function drawParallaxImage(img,progress,index,strength,scene){const w=canvas.width,h=canvas.height,base=Math.max(w/img.width,h/img.height),move=cameraTransform(scene.motion,progress,w,h),dw=img.width*base*move.zoom,dh=img.height*base*move.zoom,originX=(w-dw)/2+move.x,originY=(h-dh)/2+move.y;const drift=Math.sin(progress*Math.PI*2+index*.7);ctx.drawImage(img,originX+drift*w*.004,originY,dw,dh);if(strength<=0)return;const level=strength/100;const layer=depthCanvas;layer.width=w;layer.height=h;const lc=layer.getContext("2d");lc.drawImage(img,originX,originY,dw,dh);lc.globalCompositeOperation="destination-in";const fx=Math.max(.08,Math.min(.92,Number(scene.focalX??.5))),fy=Math.max(.08,Math.min(.92,Number(scene.focalY??.49)));let mask=lc.createRadialGradient(w*fx,h*fy,Math.min(w,h)*.08,w*fx,h*fy,Math.max(w,h)*.48);mask.addColorStop(0,"rgba(255,255,255,.72)");mask.addColorStop(.62,"rgba(255,255,255,.55)");mask.addColorStop(1,"rgba(255,255,255,0)");lc.fillStyle=mask;lc.fillRect(0,0,w,h);lc.globalCompositeOperation="source-over";ctx.save();ctx.globalAlpha=.72;ctx.shadowColor="rgba(0,0,0,.3)";ctx.shadowBlur=w*.018;ctx.drawImage(layer,drift*w*.012*level,-Math.cos(progress*Math.PI*2+index)*h*.006*level);ctx.restore();layer.width=w;layer.height=h;const fc=layer.getContext("2d");fc.drawImage(img,originX,originY,dw,dh);fc.globalCompositeOperation="destination-in";const fg=fc.createLinearGradient(0,h*.53,0,h);fg.addColorStop(0,"rgba(255,255,255,0)");fg.addColorStop(.28,"rgba(255,255,255,.12)");fg.addColorStop(1,"rgba(255,255,255,.68)");fc.fillStyle=fg;fc.fillRect(0,0,w,h);fc.globalCompositeOperation="source-over";ctx.save();ctx.globalAlpha=.58;ctx.shadowColor="rgba(0,0,0,.34)";ctx.shadowBlur=w*.02;ctx.drawImage(layer,-drift*w*.018*level,Math.sin(progress*Math.PI*2+index)*h*.008*level);ctx.restore();if(s.subjectMask){const fc=foregroundCanvas;fc.width=w;fc.height=h;const fctx=fc.getContext("2d");fctx.drawImage(img,originX,originY,dw,dh);fctx.globalCompositeOperation="destination-in";fctx.drawImage(s.subjectMask,0,0,w,h);fctx.globalCompositeOperation="source-over";const lift=level;ctx.save();ctx.shadowColor="rgba(0,0,0,.42)";ctx.shadowBlur=w*.025;ctx.drawImage(fc,drift*w*.035*lift,-Math.cos(progress*Math.PI*2+index)*h*.014*lift);ctx.restore();if(painting&&!exporting){ctx.save();ctx.globalAlpha=.42;ctx.drawImage(s.subjectMask,0,0,w,h);ctx.restore();}}}
function drawScene(s,progress,index,alpha=1){const w=canvas.width,h=canvas.height,[a,b,c]=palettes[$("mood").value]||palettes.warm;ctx.save();ctx.globalAlpha=alpha;if(s.imageObj){const img=s.imageObj;const base=Math.max(w/img.width,h/img.height);drawParallaxImage(img,progress,index,Number($("depth-strength")?.value||55),s);ctx.fillStyle="rgba(8,12,18,.13)";ctx.fillRect(0,0,w,h);drawImageAtmosphere(progress,index+1,c);ctx.restore();return;}const seed=s.seed;const g=ctx.createLinearGradient(0,0,w,h);g.addColorStop(0,a);g.addColorStop(.55,b);g.addColorStop(1,c);ctx.fillStyle=g;ctx.fillRect(0,0,w,h);
  // Atmospheric horizon and cinematic environment, generated locally for the offline demo.
  const horizon=h*(.59+Math.sin(seed)*.035);let glow=ctx.createRadialGradient(w*.52,h*.42,2,w*.52,h*.42,w*.7);glow.addColorStop(0,c+"aa");glow.addColorStop(1,"#00000000");ctx.fillStyle=glow;ctx.fillRect(0,0,w,h);
  ctx.fillStyle="#07101966";ctx.beginPath();ctx.moveTo(0,horizon);for(let x=0;x<=w;x+=w/8)ctx.lineTo(x,horizon+Math.sin(x*.013+seed)*h*.035);ctx.lineTo(w,h);ctx.lineTo(0,h);ctx.fill();
  // Abstract doorway / focal structure.
  const cx=w*(.5+Math.sin(seed*2)*.07),base=h*.79,doorH=h*.43,doorW=w*.32;ctx.save();ctx.shadowColor=c;ctx.shadowBlur=w*.06;ctx.strokeStyle=c;ctx.lineWidth=Math.max(4,w*.012);ctx.beginPath();ctx.moveTo(cx-doorW/2,base);ctx.lineTo(cx-doorW/2,base-doorH*.72);ctx.quadraticCurveTo(cx-doorW/2,base-doorH,cx,base-doorH);ctx.quadraticCurveTo(cx+doorW/2,base-doorH,cx+doorW/2,base-doorH*.72);ctx.lineTo(cx+doorW/2,base);ctx.stroke();ctx.restore();
  const inside=ctx.createLinearGradient(cx,base-doorH,cx,base);inside.addColorStop(0,c+"cc");inside.addColorStop(1,b+"22");ctx.fillStyle=inside;ctx.fillRect(cx-doorW*.44,base-doorH*.72,doorW*.88,doorH*.7);
  // A small explorer silhouette for a sense of scale.
  const px=cx-w*.19,py=base;ctx.fillStyle="#081019";ctx.beginPath();ctx.arc(px,py-h*.12,w*.025,0,Math.PI*2);ctx.fill();ctx.fillRect(px-w*.018,py-h*.12,w*.036,h*.13);ctx.strokeStyle="#081019";ctx.lineWidth=w*.018;ctx.beginPath();ctx.moveTo(px,py-h*.02);ctx.lineTo(px-w*.035,py+h*.04);ctx.moveTo(px,py-h*.02);ctx.lineTo(px+w*.03,py+h*.035);ctx.stroke();
  // Slow-moving dust/light motes.
  for(let p=0;p<42;p++){const x=((p*97+seed*51)%997)/997*w;const y=((p*173+seed*33)%991)/991*h;const radius=(p%3+1)*w*.0015;ctx.fillStyle=p%4===0?c+"bb":"#ffffff66";ctx.beginPath();ctx.arc(x,y+Math.sin(progress*2+p)*h*.012,radius,0,Math.PI*2);ctx.fill()}
  // Image-like grain and a soft colour wash.
  ctx.fillStyle=$("mood").value==="noir"?"#09111b22":"#ffd7a10b";ctx.fillRect(0,0,w,h);
  // Gentle 2.5D camera motion.
  const move=cameraTransform(s.motion,progress,w,h);ctx.restore();
  if(move.zoom!==1||move.x||move.y){const snap=ctx.getImageData(0,0,w,h);motionCanvas.width=w;motionCanvas.height=h;motionCtx.putImageData(snap,0,0);ctx.save();ctx.clearRect(0,0,w,h);ctx.translate(w/2+move.x,h/2+move.y);ctx.scale(move.zoom,move.zoom);ctx.drawImage(motionCanvas,-w/2,-h/2);ctx.restore()}
}
function drawExportCaption(text){if(!text)return;const w=canvas.width,h=canvas.height;const size=Math.max(22,Math.round(w*.038));ctx.save();ctx.font=`700 ${size}px system-ui, sans-serif`;ctx.textAlign="center";ctx.textBaseline="middle";ctx.lineJoin="round";const words=String(text).split(/\s+/);const lines=[];let line="";for(const word of words){const test=line?line+" "+word:word;if(ctx.measureText(test).width>w*.82&&line){lines.push(line);line=word}else line=test}if(line)lines.push(line);const shown=lines.slice(0,2);const lineH=size*1.28;const y=h*.88-(shown.length-1)*lineH/2;shown.forEach((part,i)=>{ctx.lineWidth=Math.max(4,size*.22);ctx.strokeStyle="rgba(0,0,0,.72)";ctx.strokeText(part,w/2,y+i*lineH);ctx.fillStyle="#fff";ctx.fillText(part,w/2,y+i*lineH)});ctx.restore()}
function drawExportFrame(t){const {index,local}=sceneAt(t);const scene=scenes[index];ctx.clearRect(0,0,canvas.width,canvas.height);drawScene(scene,Math.min(1,local/scene.duration),index);if(local>scene.duration-.45&&index<scenes.length-1){const fade=(local-(scene.duration-.45))/.45;drawScene(scenes[index+1],0,index+1,fade)}drawExportCaption(scene.caption);}
function renderAt(now){if(!scenes.length)return;let t=playing?((now-playStart)/1000)%totalDuration():pausedAt;const {index,local}=sceneAt(t);selected=index;const s=scenes[index];const progress=Math.min(1,local/s.duration);ctx.clearRect(0,0,canvas.width,canvas.height);drawScene(s,progress,index);if(local>s.duration-.45&&index<scenes.length-1){const fade=(local-(s.duration-.45))/.45;drawScene(scenes[index+1],0,index+1,fade)}
  $("stage-caption").textContent=s.caption;$("scene-indicator").textContent="SCENE "+String(index+1).padStart(2,"0")+" / "+String(scenes.length).padStart(2,"0");document.querySelectorAll(".scene-card").forEach((el,i)=>el.classList.toggle("active",i===index));requestAnimationFrame(renderAt)}
function renderTimeline(){$("timeline").innerHTML="";scenes.forEach((s,i)=>{const b=document.createElement("button");b.className="scene-card";b.innerHTML='<span class="scene-thumb"></span><strong>SCENE '+String(i+1).padStart(2,"0")+'</strong><small>'+s.duration+' sec</small>';b.addEventListener("click",()=>{selected=i;let start=scenes.slice(0,i).reduce((a,x)=>a+x.duration,0);pausedAt=start;playStart=performance.now()-start*1000;playing=false;$("play").textContent="▶";updateEditor()});$("timeline").append(b)});$("total-time").textContent="00:"+String(totalDuration()).padStart(2,"0")}
function updateEditor(){const s=scenes[selected];if(!s)return;$("edit-title").textContent="Scene "+String(selected+1).padStart(2,"0");$("caption").value=s.caption;$("motion").value=s.motion;$("duration").value=s.duration;$("duration-value").textContent=s.duration+"s";$("focal-value").textContent=s.focalX==null?"Centre":Math.round(s.focalX*100)+"%, "+Math.round(s.focalY*100)+"%";$("scene-indicator").textContent="SCENE "+String(selected+1).padStart(2,"0")+" / "+String(scenes.length).padStart(2,"0")}
function updateScene(){const s=scenes[selected];if(!s)return;s.caption=$("caption").value;s.motion=$("motion").value;s.duration=Number($("duration").value);$("duration-value").textContent=s.duration+"s";renderTimeline()}
$("create").addEventListener("click",()=>{const n=Number($("count").value);makeScenes(n);resize()});
["caption","motion","duration"].forEach(id=>$(id).addEventListener("input",updateScene));
$("depth-strength").addEventListener("input",()=>{$("depth-value").textContent=$("depth-strength").value+"%";});
canvas.addEventListener("click",e=>{if(painting)return;const s=scenes[selected];if(!s)return;const r=canvas.getBoundingClientRect();s.focalX=Math.max(.05,Math.min(.95,(e.clientX-r.left)/r.width));s.focalY=Math.max(.05,Math.min(.95,(e.clientY-r.top)/r.height));$("focal-value").textContent=Math.round(s.focalX*100)+"%, "+Math.round(s.focalY*100)+"%";$("status").textContent="Focal point updated for Scene "+(selected+1)+". Export will use this position.";});
$("reset-focal").addEventListener("click",()=>{const s=scenes[selected];if(!s)return;s.focalX=.5;s.focalY=.49;$("focal-value").textContent="Centre";});
$("paint-subject").addEventListener("click",()=>{if(!painting&&!scenes[selected]?.imageObj){$("status").textContent="Load or generate an image for this scene before painting its subject cutout.";return;}painting=!painting;$("paint-subject").classList.toggle("active",painting);$("paint-subject").textContent=painting?"Finish subject selection":"Paint subject mask";$("status").textContent=painting?"Paint over the character or object in the preview. The painted area becomes a separate moving layer.":"Subject mask editing finished. Preview and export include the cutout.";});
$("clear-subject").addEventListener("click",()=>{const s=scenes[selected];if(!s||!s.subjectMask)return;s.subjectMask.getContext("2d").clearRect(0,0,s.subjectMask.width,s.subjectMask.height);s.hasSubjectMask=false;$("status").textContent="Subject mask cleared for this scene.";});
$("brush-size").addEventListener("input",()=>{$("brush-value").textContent=$("brush-size").value+" px";});
function paintAt(e){const s=scenes[selected];if(!s)return;if(!s.subjectMask){s.subjectMask=document.createElement("canvas");s.subjectMask.width=canvas.width;s.subjectMask.height=canvas.height;}const r=canvas.getBoundingClientRect(),x=(e.clientX-r.left)/r.width*canvas.width,y=(e.clientY-r.top)/r.height*canvas.height,m=s.subjectMask.getContext("2d");m.strokeStyle="#fff";m.fillStyle="#fff";m.lineCap="round";m.lineJoin="round";m.lineWidth=Number($("brush-size").value)*canvas.width/720;if(paintPointer){m.beginPath();m.moveTo(paintPointer.x,paintPointer.y);m.lineTo(x,y);m.stroke();}else{m.beginPath();m.arc(x,y,m.lineWidth/2,0,Math.PI*2);m.fill();}paintPointer={x,y};s.hasSubjectMask=true;}
canvas.addEventListener("pointerdown",e=>{if(!painting)return;e.preventDefault();canvas.setPointerCapture(e.pointerId);paintPointer=null;paintAt(e);});canvas.addEventListener("pointermove",e=>{if(!painting||!canvas.hasPointerCapture(e.pointerId))return;paintAt(e);});for(const ev of ["pointerup","pointercancel"]){canvas.addEventListener(ev,()=>{paintPointer=null;});}
$("ratio").addEventListener("change",resize);
$("play").addEventListener("click",()=>{if(playing){playing=false;pausedAt=((performance.now()-playStart)/1000)%totalDuration();$("play").textContent="▶"}else{playing=true;playStart=performance.now()-pausedAt*1000;$("play").textContent="Ⅱ"}});
$("reference").addEventListener("change",e=>{reference=e.target.files[0]||null;$("reference-name").textContent=reference?reference.name+" · available for AI mode later":"No reference image selected"});
async function exportVideo(){if(exporting)return;exporting=true;$("export").disabled=true;$("status").textContent="Preparing video export…";const wasPlaying=playing;playing=false;const [w,h]=dims();const fps=24;const duration=totalDuration();const frameCount=Math.ceil(duration*fps);const old=[canvas.width,canvas.height];canvas.width=w;canvas.height=h;
  try{if(!("VideoEncoder"in window)||!window.isSecureContext)throw new Error("WebCodecs unavailable");const muxer=new Muxer({target:new ArrayBufferTarget(),video:{codec:"avc",width:w,height:h,frameRate:fps},fastStart:"in-memory"});const encoder=new VideoEncoder({output:(chunk,meta)=>muxer.addVideoChunk(chunk,meta),error:e=>{throw e}});encoder.configure({codec:"avc1.42001f",width:w,height:h,bitrate:Math.min(8_000_000,w*h*fps*.12),framerate:fps});for(let i=0;i<frameCount;i++){const t=i/fps;drawExportFrame(t);const frame=new VideoFrame(canvas,{timestamp:Math.round(t*1e6),duration:Math.round(1e6/fps)});encoder.encode(frame);frame.close();if(i%24===0){$("status").textContent="Rendering "+Math.round(i/frameCount*100)+"%";await new Promise(r=>setTimeout(r,0))}}await encoder.flush();encoder.close();muxer.finalize();const blob=new Blob([muxer.target.buffer],{type:"video/mp4"});download(blob,"video-studio-demo.mp4");$("status").textContent="MP4 export complete. Your video has been downloaded."}
  catch(err){console.warn("MP4 export fallback",err);try{canvas.width=w;canvas.height=h;const stream=canvas.captureStream(fps);const mime=MediaRecorder.isTypeSupported("video/webm;codecs=vp9")?"video/webm;codecs=vp9":"video/webm";const rec=new MediaRecorder(stream,{mimeType:mime});const chunks=[];rec.ondataavailable=e=>{if(e.data.size)chunks.push(e.data)};const done=new Promise(resolve=>rec.onstop=resolve);rec.start();for(let i=0;i<frameCount;i++){const t=i/fps;drawExportFrame(t);if(i%24===0){$("status").textContent="Rendering "+Math.round(i/frameCount*100)+"%";await new Promise(r=>setTimeout(r,0))}}rec.stop();await done;download(new Blob(chunks,{type:mime}),"video-studio-demo.webm");$("status").textContent="Video exported as WebM. This browser does not support MP4 export here."}catch(fallback){$("status").textContent="Export unavailable in this browser. Try a current Chrome browser on HTTPS.";console.error(fallback)}}
  canvas.width=old[0];canvas.height=old[1];resize();playing=wasPlaying;if(playing)playStart=performance.now();$("export").disabled=false;exporting=false}
function download(blob,name){const a=document.createElement("a");const url=URL.createObjectURL(blob);a.href=url;a.download=name;a.click();setTimeout(()=>URL.revokeObjectURL(url),30000)}
$("export").addEventListener("click",exportVideo);
makeScenes(4);resize();requestAnimationFrame(renderAt);

const aiModeClientReady = true;
const aiMotion = v => v === "Pan Left" ? "left" : v === "Pan Right" ? "right" : v === "Slow Zoom Out" ? "out" : "in";
async function aiReferenceData(){
  if(!reference) return null;
  if(reference.size > 5900000) throw new Error("Please choose a reference image smaller than 6 MB.");
  const dataUrl = await new Promise((resolve,reject)=>{const r=new FileReader();r.onload=()=>resolve(r.result);r.onerror=reject;r.readAsDataURL(reference);});
  return {mimeType:reference.type,data:String(dataUrl).split(",")[1]};
}
async function runAiStoryboard(){
  const {data:{session}} = await supabase.auth.getSession();
  if(!session){$("status").textContent="Sign in to Video Studio first, then reopen the Creator.";return;}
  $("create").disabled=true;$("status").textContent="Creating your AI storyboard…";
  try{
    const {data,error}=await supabase.functions.invoke("ai-storyboard",{body:{action:"create",prompt:$("story").value+" Visual mood: "+$("mood").selectedOptions[0].textContent,sceneCount:Number($("count").value),durationSeconds:4,aspectRatio:$("ratio").value}});
    if(error)throw error;
    if(!data || !data.ok || !data.storyboard || !Array.isArray(data.storyboard.scenes))throw new Error(data?.error||"The storyboard response was incomplete.");
    scenes=data.storyboard.scenes.map((s,i)=>({title:"Scene "+(i+1),caption:s.caption||s.voiceover||"",motion:aiMotion(s.suggestedMotion),duration:Number(s.duration_seconds)||4,seed:i+1,prompt:s.prompt||"",imagePrompt:s.imagePrompt||s.prompt||"",imageObj:null,imageUrl:null}));
    selected=0;playing=true;pausedAt=0;playStart=performance.now();
    $("generate-images").hidden=false;$("generate-images").disabled=false;
    $("status").textContent="AI storyboard ready. Review it, then choose Generate scene images when you are ready.";
    renderTimeline();updateEditor();resize();
  }catch(e){$("status").textContent=e.message||"AI storyboard failed.";}
  finally{$("create").disabled=false;}
}
async function runAiImages(){
  if(!scenes.length)return;
  if(!window.confirm("Generate "+scenes.length+" scene images? This sends requests to Gemini and may use API quota or incur charges."))return;
  const {data:{session}}=await supabase.auth.getSession();
  if(!session){$("status").textContent="Please sign in again before generating images.";return;}
  $("generate-images").disabled=true;$("status").textContent="Generating scene images…";
  try{
    const referenceData=await aiReferenceData();
    const {data,error}=await supabase.functions.invoke("ai-storyboard",{body:{action:"generate-images",scenes:scenes.map(s=>({prompt:s.prompt,imagePrompt:s.imagePrompt,caption:s.caption})),aspectRatio:$("ratio").value,mood:$("mood").value,reference:referenceData}});
    if(error)throw error;
    if(!data || !data.ok || !Array.isArray(data.images))throw new Error(data?.error||"No scene images were returned.");
    for(const item of data.images){
      const scene=scenes[(Number(item.scene)||1)-1];if(!scene||!item.signedUrl)continue;
      scene.imageUrl=item.signedUrl;
      const img=new Image();img.crossOrigin="anonymous";
      img.onload=()=>{scene.imageObj=img;if(scenes[selected]===scene)drawScene(scene,0,selected);};
      img.onerror=()=>{$("status").textContent="An image preview could not load. Try generating that scene again.";};
      img.src=item.signedUrl;
    }
    $("status").textContent="Generated "+data.images.length+" scene image(s). Loading them into the preview…";
  }catch(e){$("status").textContent=e.message||"Image generation failed.";}
  finally{$("generate-images").disabled=false;}
}
$("demo").addEventListener("change",()=>{
  $("mode-label").textContent=$("demo").value==="ai"?"AI mode":"Offline demo";
  $("generate-images").hidden=true;
});
document.addEventListener("click",e=>{
  if(e.target.closest("#create") && $("demo").value==="ai"){
    e.preventDefault();e.stopImmediatePropagation();runAiStoryboard();
  }
  if(e.target.closest("#generate-images")){
    e.preventDefault();e.stopImmediatePropagation();runAiImages();
  }
},true);
