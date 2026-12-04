import { Muxer, ArrayBufferTarget } from "https://esm.sh/mp4-muxer@5.2.2";
import { createClient } from "https://esm.sh/@supabase/supabase-js@2.57.4";
const supabase = createClient("https://tehaawsgcujzudsfpoop.supabase.co", "sb_publishable_pRfZwn4PQFmkhbmtv34uIg_JNw9q9Kh");
const $ = (id) => document.getElementById(id);
const palettes = {warm:["#192b38","#b66b42","#eabf84"],neon:["#071b31","#5d2c86","#1ac9d1"],noir:["#090d16","#394452","#b9c6cf"],storybook:["#123c46","#d76e54","#f4c96d"]};
const titles=["A hidden entrance","The first step","A world revealed","A new beginning","Beyond the horizon"];
const captions=["A doorway opens beneath the city.","A curious explorer steps into the unknown.","A forgotten garden glows beneath the stars.","A new world waits beyond the doorway.","The journey has only just begun."];
const motions=["in","left","right","out","in"];
let scenes=[],selected=0,playing=true,playStart=performance.now(),pausedAt=0,reference=null,exporting=false,painting=false,paintPointer=null,subjectSelection=false,segmenterPromise=null,musicFile=null,voiceoverFile=null,activeAudioContext=null,voiceRecorder=null,voiceRecordingStream=null,voiceChunks=[],voicePreviewUrl=null,approvedScript="";
const canvas=$("stage"),ctx=canvas.getContext("2d");
const motionCanvas=document.createElement("canvas"),motionCtx=motionCanvas.getContext("2d");
const depthCanvas=document.createElement("canvas"),foregroundCanvas=document.createElement("canvas");
function makeScenes(n){scenes=Array.from({length:n},(_,i)=>({title:titles[i]||"A new scene",caption:captions[i]||"The story continues.",motion:motions[i%motions.length],duration:4,subtitleStart:0,subtitleEnd:4,seed:i+2}));selected=0;renderTimeline();updateEditor();playStart=performance.now();$("status").textContent="Storyboard created in offline demo mode."}
function dims(){const r=$("ratio").value;return r==="16:9"?[1280,720]:r==="1:1"?[900,900]:[720,1280]}
function resize(){const [w,h]=dims();canvas.width=w;canvas.height=h;for(const scene of scenes){if(scene.subjectMask&&(scene.subjectMask.width!==w||scene.subjectMask.height!==h)){const old=scene.subjectMask,tmp=document.createElement("canvas");tmp.width=w;tmp.height=h;tmp.getContext("2d").drawImage(old,0,0,w,h);scene.subjectMask=tmp;}}$("stage-frame").className="stage-frame "+(w>h?"ratio-169":w===h?"ratio-11":"ratio-916")}
function sceneAt(t){let elapsed=0;for(let i=0;i<scenes.length;i++){if(t<elapsed+scenes[i].duration)return {index:i,local:t-elapsed};elapsed+=scenes[i].duration}return {index:0,local:0}}
function totalDuration(){return scenes.reduce((s,x)=>s+x.duration,0)}
function cameraTransform(mode,p,w,h){let zoom=1.045,x=0,y=0;const wave=Math.sin(p*Math.PI*2);if(mode==="in")zoom=1+p*.105;else if(mode==="out")zoom=1.105-p*.105;else if(mode==="left")x=(p-.5)*w*.07;else if(mode==="right")x=(.5-p)*w*.07;else if(mode==="up")y=(p-.5)*h*.075;else if(mode==="down")y=(.5-p)*h*.075;else if(mode==="drift"){zoom=1.07;x=wave*w*.018;y=Math.cos(p*Math.PI*2)*h*.014}else if(mode==="orbit"){zoom=1.075+Math.sin(p*Math.PI)*.018;x=Math.sin(p*Math.PI*2)*w*.025;y=Math.cos(p*Math.PI*2)*h*.018}else if(mode==="handheld"){zoom=1.06;x=(Math.sin(p*31)+Math.sin(p*17)*.5)*w*.003;y=(Math.cos(p*27)+Math.sin(p*13)*.5)*h*.003}else if(mode==="depth"){zoom=1.13-p*.035;x=(p-.5)*w*.025;y=-p*h*.018}return {zoom,x,y}}
function drawImageAtmosphere(progress,seed,color){const w=canvas.width,h=canvas.height;ctx.save();ctx.globalCompositeOperation="screen";const beam=ctx.createLinearGradient(w*(.15+progress*.12),0,w*(.55+progress*.12),h);beam.addColorStop(0,"rgba(255,255,255,0)");beam.addColorStop(.48,"rgba(255,232,190,.075)");beam.addColorStop(1,"rgba(255,255,255,0)");ctx.fillStyle=beam;ctx.fillRect(0,0,w,h);for(let i=0;i<24;i++){const x=((i*83+seed*47)%997)/997*w;const y=((i*151+seed*29)%991)/991*h;const drift=Math.sin(progress*5+i*1.7)*h*.012;const r=Math.max(1,w*(i%4+1)*.0011);ctx.globalAlpha=.18+(i%3)*.08;ctx.fillStyle=i%5===0?color:"#fff2d8";ctx.beginPath();ctx.arc(x+Math.sin(progress*2+i)*w*.008,y+drift,r,0,Math.PI*2);ctx.fill()}ctx.globalCompositeOperation="source-over";const vignette=ctx.createRadialGradient(w/2,h/2,Math.min(w,h)*.18,w/2,h/2,Math.max(w,h)*.72);vignette.addColorStop(0,"rgba(0,0,0,0)");vignette.addColorStop(1,"rgba(3,8,16,.34)");ctx.globalAlpha=1;ctx.fillStyle=vignette;ctx.fillRect(0,0,w,h);ctx.restore()}
function drawParallaxImage(img,progress,index,strength,scene){const w=canvas.width,h=canvas.height,base=Math.max(w/img.width,h/img.height),move=cameraTransform(scene.motion,progress,w,h),dw=img.width*base*move.zoom,dh=img.height*base*move.zoom,originX=(w-dw)/2+move.x,originY=(h-dh)/2+move.y;const drift=Math.sin(progress*Math.PI*2+index*.7);ctx.drawImage(img,originX+drift*w*.004,originY,dw,dh);const level=strength/100;if(strength>0){const layer=depthCanvas;layer.width=w;layer.height=h;const lc=layer.getContext("2d");lc.drawImage(img,originX,originY,dw,dh);lc.globalCompositeOperation="destination-in";const fx=Math.max(.08,Math.min(.92,Number(scene.focalX??.5))),fy=Math.max(.08,Math.min(.92,Number(scene.focalY??.49)));let mask=lc.createRadialGradient(w*fx,h*fy,Math.min(w,h)*.08,w*fx,h*fy,Math.max(w,h)*.48);mask.addColorStop(0,"rgba(255,255,255,.72)");mask.addColorStop(.62,"rgba(255,255,255,.55)");mask.addColorStop(1,"rgba(255,255,255,0)");lc.fillStyle=mask;lc.fillRect(0,0,w,h);lc.globalCompositeOperation="source-over";ctx.save();ctx.globalAlpha=.72;ctx.shadowColor="rgba(0,0,0,.3)";ctx.shadowBlur=w*.018;ctx.drawImage(layer,drift*w*.012*level,-Math.cos(progress*Math.PI*2+index)*h*.006*level);ctx.restore();layer.width=w;layer.height=h;const fc=layer.getContext("2d");fc.drawImage(img,originX,originY,dw,dh);fc.globalCompositeOperation="destination-in";const fg=fc.createLinearGradient(0,h*.53,0,h);fg.addColorStop(0,"rgba(255,255,255,0)");fg.addColorStop(.28,"rgba(255,255,255,.12)");fg.addColorStop(1,"rgba(255,255,255,.68)");fc.fillStyle=fg;fc.fillRect(0,0,w,h);fc.globalCompositeOperation="source-over";ctx.save();ctx.globalAlpha=.58;ctx.shadowColor="rgba(0,0,0,.34)";ctx.shadowBlur=w*.02;ctx.drawImage(layer,-drift*w*.018*level,Math.sin(progress*Math.PI*2+index)*h*.008*level);ctx.restore();}if(scene.subjectImageMask){const fc=foregroundCanvas;fc.width=w;fc.height=h;const fctx=fc.getContext("2d");fctx.drawImage(img,originX,originY,dw,dh);fctx.globalCompositeOperation="destination-in";fctx.drawImage(scene.subjectImageMask,originX,originY,dw,dh);fctx.globalCompositeOperation="source-over";ctx.save();ctx.shadowColor="rgba(0,0,0,.42)";ctx.shadowBlur=w*.025;ctx.drawImage(fc,drift*w*.035*level,-Math.cos(progress*Math.PI*2+index)*h*.014*level);ctx.restore();}if(scene.subjectMask){const fc=foregroundCanvas;fc.width=w;fc.height=h;const fctx=fc.getContext("2d");fctx.drawImage(img,originX,originY,dw,dh);fctx.globalCompositeOperation="destination-in";fctx.drawImage(scene.subjectMask,0,0,w,h);fctx.globalCompositeOperation="source-over";ctx.save();ctx.shadowColor="rgba(0,0,0,.42)";ctx.shadowBlur=w*.025;ctx.drawImage(fc,drift*w*.035*level,-Math.cos(progress*Math.PI*2+index)*h*.014*level);ctx.restore();if(painting&&!exporting){ctx.save();ctx.globalAlpha=.42;ctx.drawImage(scene.subjectMask,0,0,w,h);ctx.restore();}}}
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
function drawExportFrame(t){const {index,local}=sceneAt(t);const scene=scenes[index];ctx.clearRect(0,0,canvas.width,canvas.height);drawScene(scene,Math.min(1,local/scene.duration),index);if(local>scene.duration-.45&&index<scenes.length-1){const fade=(local-(scene.duration-.45))/.45;drawScene(scenes[index+1],0,index+1,fade)}if(local>=(Number(scene.subtitleStart)||0)&&local<=(Number(scene.subtitleEnd)||scene.duration))drawExportCaption(scene.caption);}
function renderAt(now){if(!scenes.length)return;if(exporting){requestAnimationFrame(renderAt);return;}let t=playing?((now-playStart)/1000)%totalDuration():pausedAt;const {index,local}=sceneAt(t);selected=index;const s=scenes[index];const progress=Math.min(1,local/s.duration);ctx.clearRect(0,0,canvas.width,canvas.height);drawScene(s,progress,index);if(local>s.duration-.45&&index<scenes.length-1){const fade=(local-(s.duration-.45))/.45;drawScene(scenes[index+1],0,index+1,fade)}
  $("stage-caption").textContent=s.caption;$("stage-caption").style.visibility=(local>=(Number(s.subtitleStart)||0)&&local<=(Number(s.subtitleEnd)||s.duration)&&s.caption)?"visible":"hidden";$("scene-indicator").textContent="SCENE "+String(index+1).padStart(2,"0")+" / "+String(scenes.length).padStart(2,"0");document.querySelectorAll(".scene-card").forEach((el,i)=>el.classList.toggle("active",i===index));requestAnimationFrame(renderAt)}
function renderTimeline(){$("timeline").innerHTML="";scenes.forEach((s,i)=>{const b=document.createElement("button");b.className="scene-card";b.innerHTML='<span class="scene-thumb"></span><strong>SCENE '+String(i+1).padStart(2,"0")+'</strong><small>'+s.duration+' sec</small>';if(s.imageUrl)b.querySelector(".scene-thumb").style.backgroundImage=`url("${s.imageUrl}")`;b.addEventListener("click",()=>{selected=i;let start=scenes.slice(0,i).reduce((a,x)=>a+x.duration,0);pausedAt=start;playStart=performance.now()-start*1000;playing=false;$("play").textContent="▶";updateEditor()});$("timeline").append(b)});$("total-time").textContent="00:"+String(totalDuration()).padStart(2,"0")}
function updateEditor(){const s=scenes[selected];if(!s)return;$("edit-title").textContent="Scene "+String(selected+1).padStart(2,"0");$("scene-prompt").value=s.imagePrompt||s.prompt||"";$("caption").value=s.caption;$("motion").value=s.motion;$("duration").value=s.duration;$("duration-value").textContent=s.duration+"s";$("subtitle-start").max=s.duration;$("subtitle-end").max=s.duration;$("subtitle-start").value=s.subtitleStart??0;$("subtitle-end").value=s.subtitleEnd??s.duration;$("subtitle-start-value").textContent=(s.subtitleStart??0).toFixed(1)+"s";$("subtitle-end-value").textContent=(s.subtitleEnd??s.duration).toFixed(1)+"s";$("focal-value").textContent=s.focalX==null?"Centre":Math.round(s.focalX*100)+"%, "+Math.round(s.focalY*100)+"%";$("scene-indicator").textContent="SCENE "+String(selected+1).padStart(2,"0")+" / "+String(scenes.length).padStart(2,"0")}
function updateScene(){const s=scenes[selected];if(!s)return;const visualPrompt=$("scene-prompt").value;if(visualPrompt!==(s.imagePrompt||s.prompt||"")&&s.imageObj){s.imageObj=null;s.imageUrl=null;$("generate-video").hidden=true;$("generate-video").disabled=true;$("status").textContent="Scene prompt changed. Regenerate scene images before video generation.";}s.prompt=visualPrompt;s.imagePrompt=visualPrompt;s.caption=$("caption").value;s.motion=$("motion").value;s.duration=Number($("duration").value);s.subtitleStart=Math.min(Number(s.subtitleStart)||0,Math.max(0,s.duration-.1));s.subtitleEnd=Math.min(Number(s.subtitleEnd)||s.duration,s.duration);if(s.subtitleEnd<=s.subtitleStart)s.subtitleEnd=Math.min(s.duration,s.subtitleStart+.1);$("duration-value").textContent=s.duration+"s";$("subtitle-start").max=s.duration;$("subtitle-end").max=s.duration;$("subtitle-start").value=s.subtitleStart;$("subtitle-end").value=s.subtitleEnd;$("subtitle-end-value").textContent=s.subtitleEnd.toFixed(1)+"s";renderTimeline()}
$("create").addEventListener("click",()=>{const n=Number($("count").value);makeScenes(n);resize()});
["scene-prompt","caption","motion","duration"].forEach(id=>$(id).addEventListener("input",updateScene));
function updateSubtitleTiming(){const s=scenes[selected];if(!s)return;let start=Number($("subtitle-start").value),end=Number($("subtitle-end").value);if(start>=end){if(document.activeElement===$("subtitle-start"))end=Math.min(s.duration,start+.1);else start=Math.max(0,end-.1);}s.subtitleStart=start;s.subtitleEnd=end;$("subtitle-start").value=start;$("subtitle-end").value=end;$("subtitle-start-value").textContent=start.toFixed(1)+"s";$("subtitle-end-value").textContent=end.toFixed(1)+"s";}
["subtitle-start","subtitle-end"].forEach(id=>$(id).addEventListener("input",updateSubtitleTiming));
$("depth-strength").addEventListener("input",()=>{$("depth-value").textContent=$("depth-strength").value+"%";});
async function getSubjectSegmenter(){if(!segmenterPromise){segmenterPromise=(async()=>{const {FilesetResolver,InteractiveSegmenter}=await import("https://esm.sh/@mediapipe/tasks-vision@1.2.3");const vision=await FilesetResolver.forVisionTasks("https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.2.3/wasm");return InteractiveSegmenter.createFromOptions(vision,{baseOptions:{modelAssetPath:"https://storage.googleapis.com/mediapipe-models/interactive_segmenter_v2/magic_touch/int8/latest/interactive_segmentation.task"}})})();}return segmenterPromise;}
async function selectSubjectAt(e){const scene=scenes[selected];if(!scene?.imageObj){$("status").textContent="Load or generate a scene image before selecting a subject.";return;}const img=scene.imageObj;const r=canvas.getBoundingClientRect(),cx=(e.clientX-r.left)/r.width*canvas.width,cy=(e.clientY-r.top)/r.height*canvas.height,base=Math.max(canvas.width/img.width,canvas.height/img.height),move=cameraTransform(scene.motion,0,canvas.width,canvas.height),dw=img.width*base*move.zoom,dh=img.height*base*move.zoom,ox=(canvas.width-dw)/2+move.x,oy=(canvas.height-dh)/2+move.y,nx=Math.max(0,Math.min(1,(cx-ox)/dw)),ny=Math.max(0,Math.min(1,(cy-oy)/dh));try{$("status").textContent="Loading on-device subject selector… first use downloads the model.";const segmenter=await getSubjectSegmenter();const scale=Math.min(1,1280/Math.max(img.width,img.height));const segInput=document.createElement("canvas");segInput.width=Math.max(1,Math.round(img.width*scale));segInput.height=Math.max(1,Math.round(img.height*scale));segInput.getContext("2d").drawImage(img,0,0,segInput.width,segInput.height);segmenter.setImage(segInput);$("status").textContent="Finding the subject boundary…";const mask=segmenter.segment([{brushMode:1,point:[{x:nx,y:ny}],isCompleted:true}]);const width=mask.width,height=mask.height,values=new Float32Array(mask.getAsFloat32Array());mask.close();const cut=document.createElement("canvas");cut.width=width;cut.height=height;const c=cut.getContext("2d"),pixels=c.createImageData(width,height);for(let i=0;i<values.length;i++){const a=Math.max(0,Math.min(1,(values[i]-.22)/.62));const k=i*4;pixels.data[k]=255;pixels.data[k+1]=255;pixels.data[k+2]=255;pixels.data[k+3]=Math.round(a*255);}c.putImageData(pixels,0,0);scene.subjectImageMask=cut;$("status").textContent="Subject selected. The cutout now moves separately; use Paint subject mask to refine edges.";subjectSelection=false;$("auto-select-subject").classList.remove("active");$("auto-select-subject").textContent="Select subject with AI";}catch(err){console.error("Subject selection failed",err);$("status").textContent="Subject selection could not start. Check your connection and try again, or use the brush tool.";}} 
canvas.addEventListener("click",e=>{if(painting)return;if(subjectSelection){selectSubjectAt(e);return;}const s=scenes[selected];if(!s)return;const r=canvas.getBoundingClientRect();s.focalX=Math.max(.05,Math.min(.95,(e.clientX-r.left)/r.width));s.focalY=Math.max(.05,Math.min(.95,(e.clientY-r.top)/r.height));$("focal-value").textContent=Math.round(s.focalX*100)+"%, "+Math.round(s.focalY*100)+"%";$("status").textContent="Focal point updated for Scene "+(selected+1)+". Export will use this position.";});
$("auto-select-subject").addEventListener("click",()=>{const scene=scenes[selected];if(!scene?.imageObj){$("status").textContent="Load or generate an image for this scene first.";return;}subjectSelection=!subjectSelection;if(subjectSelection){painting=false;$("paint-subject").classList.remove("active");$("paint-subject").textContent="Paint subject mask";if(playing){playing=false;pausedAt=scenes.slice(0,selected).reduce((a,x)=>a+x.duration,0);playStart=performance.now()-pausedAt*1000;$("play").textContent="▶";}$("status").textContent="Tap once inside the person, animal or object you want to cut out.";}$("auto-select-subject").classList.toggle("active",subjectSelection);$("auto-select-subject").textContent=subjectSelection?"Cancel subject selection":"Select subject with AI";});
$("reset-focal").addEventListener("click",()=>{const s=scenes[selected];if(!s)return;s.focalX=.5;s.focalY=.49;$("focal-value").textContent="Centre";});
$("paint-subject").addEventListener("click",()=>{if(!painting&&!scenes[selected]?.imageObj){$("status").textContent="Load or generate an image for this scene before painting its subject cutout.";return;}painting=!painting;$("paint-subject").classList.toggle("active",painting);$("paint-subject").textContent=painting?"Finish subject selection":"Paint subject mask";$("status").textContent=painting?"Paint over the character or object in the preview. The painted area becomes a separate moving layer.":"Subject mask editing finished. Preview and export include the cutout.";});
$("clear-subject").addEventListener("click",()=>{const s=scenes[selected];if(!s)return;if(s.subjectMask)s.subjectMask.getContext("2d").clearRect(0,0,s.subjectMask.width,s.subjectMask.height);s.subjectMask=null;s.subjectImageMask=null;$("status").textContent="Subject cutout cleared for this scene.";});
$("brush-size").addEventListener("input",()=>{$("brush-value").textContent=$("brush-size").value+" px";});
function paintAt(e){const s=scenes[selected];if(!s)return;if(!s.subjectMask){s.subjectMask=document.createElement("canvas");s.subjectMask.width=canvas.width;s.subjectMask.height=canvas.height;}const r=canvas.getBoundingClientRect(),x=(e.clientX-r.left)/r.width*canvas.width,y=(e.clientY-r.top)/r.height*canvas.height,m=s.subjectMask.getContext("2d");m.strokeStyle="#fff";m.fillStyle="#fff";m.lineCap="round";m.lineJoin="round";m.lineWidth=Number($("brush-size").value)*canvas.width/720;if(paintPointer){m.beginPath();m.moveTo(paintPointer.x,paintPointer.y);m.lineTo(x,y);m.stroke();}else{m.beginPath();m.arc(x,y,m.lineWidth/2,0,Math.PI*2);m.fill();}paintPointer={x,y};s.hasSubjectMask=true;}
canvas.addEventListener("pointerdown",e=>{if(!painting)return;e.preventDefault();canvas.setPointerCapture(e.pointerId);paintPointer=null;paintAt(e);});canvas.addEventListener("pointermove",e=>{if(!painting||!canvas.hasPointerCapture(e.pointerId))return;paintAt(e);});for(const ev of ["pointerup","pointercancel"]){canvas.addEventListener(ev,()=>{paintPointer=null;});}
$("ratio").addEventListener("change",resize);
$("play").addEventListener("click",()=>{if(playing){playing=false;pausedAt=((performance.now()-playStart)/1000)%totalDuration();$("play").textContent="▶"}else{playing=true;playStart=performance.now()-pausedAt*1000;$("play").textContent="Ⅱ"}});
$("reference").addEventListener("change",e=>{reference=e.target.files[0]||null;$("reference-name").textContent=reference?reference.name+" · available for AI mode later":"No reference image selected"});
function bindAudioInput(id,kind){$(id).addEventListener("change",e=>{const file=e.target.files[0]||null;if(file&&file.size>40*1024*1024){e.target.value="";$(kind+"-name").textContent="File too large · choose audio under 40 MB";if(kind==="music")musicFile=null;else voiceoverFile=null;return;}if(file&&!file.type.startsWith("audio/")){e.target.value="";$(kind+"-name").textContent="Please choose an audio file";return;}if(kind==="music")musicFile=file;else voiceoverFile=file;$(kind+"-name").textContent=file?file.name+" · "+(file.size/1048576).toFixed(1)+" MB":"No "+(kind==="music"?"music":"voiceover")+" selected";if(kind==="voice")previewVoiceFile(file);});}
bindAudioInput("music-file","music");bindAudioInput("voice-file","voice");function previewVoiceFile(file){const player=$("voice-preview");if(voicePreviewUrl)URL.revokeObjectURL(voicePreviewUrl);voicePreviewUrl=null;if(!file){player.removeAttribute("src");player.style.display="none";return;}voicePreviewUrl=URL.createObjectURL(file);player.src=voicePreviewUrl;player.style.display="block";}
async function toggleVoiceRecording(){const button=$("record-voice");if(voiceRecorder&&voiceRecorder.state==="recording"){voiceRecorder.stop();button.textContent="Start voice recording";button.classList.remove("recording");return;}try{if(!navigator.mediaDevices?.getUserMedia||!window.MediaRecorder)throw new Error("This browser does not support microphone recording.");voiceRecordingStream=await navigator.mediaDevices.getUserMedia({audio:true});voiceChunks=[];const preferred=["audio/webm;codecs=opus","audio/webm","audio/mp4"].find(type=>MediaRecorder.isTypeSupported?.(type));voiceRecorder=preferred?new MediaRecorder(voiceRecordingStream,{mimeType:preferred}):new MediaRecorder(voiceRecordingStream);voiceRecorder.ondataavailable=e=>{if(e.data&&e.data.size)voiceChunks.push(e.data)};voiceRecorder.onerror=()=>{$("status").textContent="Microphone recording failed. Check browser permission and try again.";};voiceRecorder.onstop=()=>{const type=voiceRecorder.mimeType||"audio/webm";const blob=new Blob(voiceChunks,{type});voiceoverFile=new File([blob],"recorded-voiceover."+(type.includes("mp4")?"m4a":"webm"),{type});$("voice-name").textContent="Recorded narration · "+(blob.size/1048576).toFixed(1)+" MB";$("voice-file").value="";previewVoiceFile(voiceoverFile);if(voiceRecordingStream)voiceRecordingStream.getTracks().forEach(track=>track.stop());voiceRecordingStream=null;voiceChunks=[];$("status").textContent="Voiceover recorded on this device and ready for export.";};voiceRecorder.start();button.textContent="Stop recording";button.classList.add("recording");$("status").textContent="Recording voiceover… speak clearly into your microphone.";}catch(error){if(voiceRecordingStream)voiceRecordingStream.getTracks().forEach(track=>track.stop());voiceRecordingStream=null;button.textContent="Start voice recording";button.classList.remove("recording");$("status").textContent=error.message||"Could not start microphone recording.";}}
$("record-voice").addEventListener("click",toggleVoiceRecording);

$("music-volume").addEventListener("input",()=>$("music-volume-value").textContent=$("music-volume").value+"%");$("voice-volume").addEventListener("input",()=>$("voice-volume-value").textContent=$("voice-volume").value+"%");
async function exportVideo(){if(exporting)return;exporting=true;$("export").disabled=true;$("status").textContent="Preparing video export…";const wasPlaying=playing;playing=false;const [w,h]=dims();const fps=24;const duration=totalDuration();const frameCount=Math.ceil(duration*fps);const old=[canvas.width,canvas.height];canvas.width=w;canvas.height=h;
  try{if(musicFile||voiceoverFile)throw new Error("Audio tracks use the mixed WebM export path");if(!("VideoEncoder"in window)||!window.isSecureContext)throw new Error("WebCodecs unavailable");const muxer=new Muxer({target:new ArrayBufferTarget(),video:{codec:"avc",width:w,height:h,frameRate:fps},fastStart:"in-memory"});const encoder=new VideoEncoder({output:(chunk,meta)=>muxer.addVideoChunk(chunk,meta),error:e=>{throw e}});encoder.configure({codec:"avc1.42001f",width:w,height:h,bitrate:Math.min(8_000_000,w*h*fps*.12),framerate:fps});for(let i=0;i<frameCount;i++){const t=i/fps;drawExportFrame(t);const frame=new VideoFrame(canvas,{timestamp:Math.round(t*1e6),duration:Math.round(1e6/fps)});encoder.encode(frame);frame.close();if(i%24===0){$("status").textContent="Rendering "+Math.round(i/frameCount*100)+"%";await new Promise(r=>setTimeout(r,0))}}await encoder.flush();encoder.close();muxer.finalize();const blob=new Blob([muxer.target.buffer],{type:"video/mp4"});download(blob,"video-studio-demo.mp4");$("status").textContent="MP4 export complete. Your video has been downloaded."}
  catch(err){console.warn("MP4 export fallback",err);try{canvas.width=w;canvas.height=h;const stream=canvas.captureStream(fps);let audioSources=[];if(musicFile||voiceoverFile){const AudioCtx=window.AudioContext||window.webkitAudioContext;if(!AudioCtx)throw new Error("This browser cannot mix audio during export.");activeAudioContext=new AudioCtx();const destination=activeAudioContext.createMediaStreamDestination();const addTrack=async(file,volume,loop)=>{if(!file)return;const decoded=await activeAudioContext.decodeAudioData(await file.arrayBuffer());const source=activeAudioContext.createBufferSource();const gain=activeAudioContext.createGain();source.buffer=decoded;source.loop=loop;gain.gain.value=Number($(volume).value)/100;source.connect(gain);gain.connect(destination);audioSources.push(source);};await addTrack(musicFile,"music-volume",true);await addTrack(voiceoverFile,"voice-volume",false);destination.stream.getAudioTracks().forEach(track=>stream.addTrack(track));await activeAudioContext.resume();}const mime=MediaRecorder.isTypeSupported("video/webm;codecs=vp9,opus")?"video/webm;codecs=vp9,opus":(MediaRecorder.isTypeSupported("video/webm;codecs=vp9")?"video/webm;codecs=vp9":"video/webm");const rec=new MediaRecorder(stream,{mimeType:mime});const chunks=[];rec.ondataavailable=e=>{if(e.data.size)chunks.push(e.data)};const done=new Promise(resolve=>rec.onstop=resolve);rec.start();audioSources.forEach(source=>source.start(0));let nextFrameAt=performance.now();for(let i=0;i<frameCount;i++){const t=i/fps;drawExportFrame(t);if(i%24===0){$("status").textContent="Rendering "+Math.round(i/frameCount*100)+"%";}nextFrameAt+=1000/fps;await new Promise(r=>setTimeout(r,Math.max(0,nextFrameAt-performance.now())))}rec.stop();await done;stream.getTracks().forEach(track=>track.stop());download(new Blob(chunks,{type:mime}),"video-studio-export.webm");$("status").textContent=(musicFile||voiceoverFile)?"Video and audio exported as WebM.":"Video exported as WebM. This browser does not support MP4 export here."}catch(fallback){$("status").textContent="Export unavailable: "+(fallback.message||"try a current Chrome browser on HTTPS.");console.error(fallback)}}
  canvas.width=old[0];canvas.height=old[1];resize();if(activeAudioContext){try{await activeAudioContext.close()}catch(e){}activeAudioContext=null;}playing=wasPlaying;if(playing)playStart=performance.now();$("export").disabled=false;exporting=false}
function download(blob,name){const a=document.createElement("a");const url=URL.createObjectURL(blob);a.href=url;a.download=name;a.click();setTimeout(()=>URL.revokeObjectURL(url),30000)}
function srtTime(seconds){const ms=Math.max(0,Math.round(seconds*1000));const hh=String(Math.floor(ms/3600000)).padStart(2,"0");const mm=String(Math.floor(ms%3600000/60000)).padStart(2,"0");const ss=String(Math.floor(ms%60000/1000)).padStart(2,"0");const mmm=String(ms%1000).padStart(3,"0");return `${hh}:${mm}:${ss},${mmm}`;}
function downloadSubtitles(){if(!scenes.length){$("status").textContent="Create a storyboard before exporting subtitles.";return;}let cursor=0;const entries=[];scenes.forEach(scene=>{const sceneStart=cursor;const duration=Number(scene.duration)||0;cursor+=duration;const caption=String(scene.caption||"").trim();const start=sceneStart+Math.max(0,Math.min(duration,Number(scene.subtitleStart)||0));const end=sceneStart+Math.max(0,Math.min(duration,Number(scene.subtitleEnd??duration)));if(caption&&end>start)entries.push(`${entries.length+1}\n${srtTime(start)} --> ${srtTime(end)}\n${caption.replace(/\r?\n/g," ")}\n`);});if(!entries.length){$("status").textContent="Add captions to your scenes before downloading subtitles.";return;}download(new Blob([entries.join("\n")],{type:"application/x-subrip;charset=utf-8"}),"video-studio-subtitles.srt");$("status").textContent=`Downloaded ${entries.length} timed subtitles.`;}
$("download-srt").addEventListener("click",downloadSubtitles);
$("export").addEventListener("click",exportVideo);
makeScenes(4);resize();requestAnimationFrame(renderAt);

const aiModeClientReady = true;
const aiMotion = v => v === "Pan Left" ? "left" : v === "Pan Right" ? "right" : v === "Slow Zoom Out" ? "out" : "in";
async function invokeAiFunction(name, options){
  const result = await supabase.functions.invoke(name, options);
  if (result.error) {
    let detail = "";
    try {
      const response = result.error.context;
      if (response && typeof response.clone === "function") {
        const payload = await response.clone().json();
        detail = String(payload?.error || payload?.message || "");
      }
    } catch (_) {}
    throw new Error(detail || result.error.message || "The AI service request failed.");
  }
  if (result.data?.ok === false || result.data?.error) {
    throw new Error(String(result.data.error || "The AI service returned an unsuccessful response."));
  }
  return result;
}
async function aiReferenceData(){
  if(!reference) return null;
  if(reference.size > 5900000) throw new Error("Please choose a reference image smaller than 6 MB.");
  const dataUrl = await new Promise((resolve,reject)=>{const r=new FileReader();r.onload=()=>resolve(r.result);r.onerror=reject;r.readAsDataURL(reference);});
  return {mimeType:reference.type,data:String(dataUrl).split(",")[1]};
}
async function requestAiScript(revise=false){
  const {data:{session}}=await supabase.auth.getSession();
  if(!session){$("status").textContent="Sign in to Video Studio first, then reopen the Creator.";return;}
  const button=revise?$("improve-script"):$ ("create");
  button.disabled=true;$("status").textContent=revise?"The AI is revising your script…":"The AI is writing your first script draft…";
  try{
    const {data,error}=await invokeAiFunction("ai-storyboard",{body:{action:"script",prompt:$("story").value,previousScript:revise?$("script-editor").value:"",revisionNotes:revise?$("script-notes").value:""}});
    if(error)throw error;if(!data?.ok||!data.draft?.script)throw new Error(data?.error||"The AI script response was incomplete.");
    $("script-title").textContent=data.draft.title||"Your script draft";$("script-logline").textContent=data.draft.logline||"";$("script-editor").value=data.draft.script;
    $("script-meta").textContent=[data.draft.characters?"Characters: "+data.draft.characters:"",data.draft.visual_direction?"Visual direction: "+data.draft.visual_direction:""].filter(Boolean).join(" · ");
    $("script-workspace").hidden=false;$("script-notes").value="";$("status").textContent="Script draft ready. Edit it yourself or ask the AI for changes, then approve it.";
  }catch(e){$("status").textContent=e.message||"AI script generation failed.";}
  finally{button.disabled=false;}
}
async function buildAiStoryboard(){
  const {data:{session}}=await supabase.auth.getSession();if(!session){$("status").textContent="Sign in to Video Studio first, then reopen the Creator.";return;}
  approvedScript=$("script-editor").value.trim();if(!approvedScript){$("status").textContent="Add your script before approving it.";return;}
  $("approve-script").disabled=true;$("status").textContent="Turning your approved script into a scene-by-scene storyboard…";
  try{
    const prompt=approvedScript+"\n\nCharacters and visual direction: "+$("script-meta").textContent+"\nVisual mood: "+$("mood").selectedOptions[0].textContent;
    const {data,error}=await invokeAiFunction("ai-storyboard",{body:{action:"create",prompt,sceneCount:Number($("count").value),durationSeconds:4,aspectRatio:$("ratio").value}});
    if(error)throw error;if(!data?.ok||!data.storyboard||!Array.isArray(data.storyboard.scenes))throw new Error(data?.error||"The storyboard response was incomplete.");
    scenes=data.storyboard.scenes.map((scene,i)=>({title:"Scene "+(i+1),caption:scene.caption||scene.voiceover||"",motion:aiMotion(scene.suggestedMotion),duration:Number(scene.duration_seconds)||4,seed:i+1,prompt:scene.prompt||"",imagePrompt:scene.imagePrompt||scene.prompt||"",imageObj:null,imageUrl:null,subtitleStart:0,subtitleEnd:Number(scene.duration_seconds)||4}));
    selected=0;playing=true;pausedAt=0;playStart=performance.now();$("script-workspace").hidden=true;$("generate-images").hidden=false;$("generate-images").disabled=false;$("generate-video").hidden=true;$("generate-video").disabled=true;
    $("status").textContent="Storyboard ready. Review the scene order and prompts, then generate the scene images.";renderTimeline();updateEditor();resize();
  }catch(e){$("status").textContent=e.message||"AI storyboard failed.";}
  finally{$("approve-script").disabled=false;}
}
async function runAiImages(){
  if(!scenes.length)return;
  if(!window.confirm("Generate "+scenes.length+" scene images? Each image is a separate Gemini request and may use API quota or incur charges."))return;
  const {data:{session}}=await supabase.auth.getSession();if(!session){$("status").textContent="Please sign in again before generating images.";return;}
  $("generate-images").disabled=true;$("generate-video").hidden=true;$("generate-video").disabled=true;
  try{
    const referenceData=await aiReferenceData();let completed=0;
    for(let i=0;i<scenes.length;i++){
      const scene=scenes[i];$("status").textContent="Generating scene image "+(i+1)+" of "+scenes.length+"…";
      const {data,error}=await invokeAiFunction("ai-storyboard",{body:{action:"generate-images",scenes:[{prompt:scene.prompt,imagePrompt:scene.imagePrompt,caption:scene.caption}],aspectRatio:$("ratio").value,mood:$("mood").value,reference:referenceData}});
      if(error)throw error;if(!data?.ok||!Array.isArray(data.images)||!data.images[0]?.signedUrl)throw new Error(data?.error||"No image was returned for scene "+(i+1)+".");
      const item=data.images[0];scene.imageUrl=item.signedUrl;scene.imagePath=item.path||null;
      await new Promise((resolve,reject)=>{const img=new Image();img.crossOrigin="anonymous";img.onload=()=>{scene.imageObj=img;renderTimeline();if(scenes[selected]===scene)drawScene(scene,0,selected);resolve(true);};img.onerror=()=>reject(new Error("Scene "+(i+1)+" image preview could not load."));img.src=item.signedUrl;});
      completed++;$("status").textContent="Scene image "+completed+" of "+scenes.length+" is ready and visible in your storyboard.";
    }
    const allReady=scenes.length>0&&scenes.every(scene=>scene.imageObj&&scene.imageUrl);
    if(!allReady)throw new Error("Some scene images are missing. Regenerate the missing images before video generation.");
    $("generate-video").hidden=false;$("generate-video").disabled=false;
    $("status").textContent="All "+completed+" scene images are visible. Review your storyboard, then kickstart video generation.";renderTimeline();
  }catch(e){$("status").textContent=e.message||"Image generation failed. Completed scene images are still saved in the storyboard.";}
  finally{$("generate-images").disabled=false;}
}
async function kickstartVideoGeneration(){
  if(!scenes.length||!scenes.every(scene=>scene.imageObj&&scene.imageUrl)){ $("status").textContent="Generate and review every scene image before starting video generation.";return; }
  const confirmed=window.confirm("Kickstart video generation for "+scenes.length+" scenes? Video requests will be sent to Agnes Video 2.5 Flash using each approved scene image as its starting frame. Provider quotas, queue limits and charges may apply. Continue?");
  if(!confirmed)return;
  const {data:{session}}=await supabase.auth.getSession();if(!session){$("status").textContent="Please sign in again before video generation.";return;}
  const button=$("generate-video"),results=$("video-results"),list=$("video-clip-list");button.disabled=true;results.hidden=false;list.replaceChildren();$("assemble-video").hidden=true;$("final-video-link").hidden=true;
  const clipCards=[];
  scenes.forEach((scene,i)=>{const card=document.createElement("article");card.className="video-clip";const title=document.createElement("b");title.textContent="Scene "+(i+1)+" · "+(scene.title||"Scene");const state=document.createElement("small");state.textContent=scene.videoUrl?"Video ready · 5 seconds":"Waiting to start…";card.append(title,state);if(scene.videoUrl){const player=document.createElement("video");player.controls=true;player.playsInline=true;player.preload="metadata";player.src=scene.videoUrl;card.insertBefore(player,state);const link=document.createElement("a");link.href=scene.videoUrl;link.target="_blank";link.rel="noopener";link.textContent="Open generated clip";card.append(link);}list.append(card);clipCards.push({card,state});});
  try{
    for(let i=0;i<scenes.length;i++){
      const scene=scenes[i],ui=clipCards[i];if(scene.videoUrl)continue;ui.state.textContent="Preparing secure video job…";$("status").textContent="Generating moving scene "+(i+1)+" of "+scenes.length+". Keep this page open.";
      const prompt=[scene.prompt||scene.imagePrompt||approvedScript,"Animate the action naturally while preserving the exact subject identity, clothing, environment and visual style from the supplied starting frame.","Camera direction: "+(scene.motion||"subtle cinematic movement"),"No text, subtitles, logos or watermarks.","Scene narration context: "+(scene.caption||"")].join(" ").slice(0,500);
      const {data:created,error:createError}=await supabase.from("generation_jobs").insert({provider:"personal",model:"agnes-video-2.5-flash",mode:"image_to_video",prompt,aspect_ratio:$("ratio").value,duration_seconds:5,status:"queued",provider_metadata:{first_frame_path:scene.imagePath,scene_number:i+1,scene_title:scene.title||"Scene "+(i+1)}}).select("id").single();
      if(createError||!created?.id)throw createError||new Error("Could not create the video job.");
      const {data:started,error:startError}=await supabase.functions.invoke("personal-video-generate",{body:{action:"start",jobId:created.id}});
      if(startError||!started?.ok)throw startError||new Error(started?.error||"The video provider did not accept this scene.");
      ui.state.textContent="Submitted to Agnes. Waiting for the video…";
      let finished=null;
      for(let attempt=0;attempt<48;attempt++){
        await new Promise(resolve=>setTimeout(resolve,7000));
        const {data:status,error:statusError}=await supabase.functions.invoke("personal-video-generate",{body:{action:"status",jobId:created.id}});
        if(statusError)throw statusError;
        if(status?.status==="completed"&&status.videoUrl){finished=status;break;}
        if(status?.status==="failed")throw new Error(status.error||"The provider could not generate this scene.");
        ui.state.textContent="Generating… "+(status?.progress?status.progress+"%":"queued / processing");
      }
      if(!finished)throw new Error("This scene is still processing. You can check its status again later.");
      scene.videoUrl=finished.videoUrl;const player=document.createElement("video");player.controls=true;player.playsInline=true;player.preload="metadata";player.src=finished.videoUrl;ui.card.insertBefore(player,ui.state);ui.state.textContent="Video ready · 5 seconds";
      const link=document.createElement("a");link.href=finished.videoUrl;link.target="_blank";link.rel="noopener";link.textContent="Open generated clip";ui.card.append(link);
    }
    $("status").textContent="All "+scenes.length+" moving scene clips are ready. You can review each clip below.";
  }catch(error){$("status").textContent=error?.message||"Video generation stopped. Completed clips remain available below.";}
  finally{button.disabled=false;button.textContent="Generate video again ▶";if(scenes.length&&scenes.every(scene=>scene.videoUrl))$("assemble-video").hidden=false;}
}
async function assembleGeneratedFilm(){
  const clips=scenes.filter(scene=>scene.videoUrl);if(!scenes.length||clips.length!==scenes.length){$("assembly-status").textContent="Finish generating every scene clip before assembling the film.";return;}
  if(!window.MediaRecorder||!HTMLCanvasElement.prototype.captureStream){$("assembly-status").textContent="This browser cannot record a canvas video. Try the latest Chrome browser.";return;}
  const button=$("assemble-video");button.disabled=true;$("final-video-link").hidden=true;$("assembly-status").textContent="Preparing scene clips for assembly…";
  const [width,height]=dims(),out=document.createElement("canvas");out.width=width;out.height=height;const outCtx=out.getContext("2d");const stream=out.captureStream(24);let audioContext=null,audioDestination=null,recorder=null;
  const chunks=[];let failedAudio=false;const audioSources=[];
  const mime=["video/webm;codecs=vp9,opus","video/webm;codecs=vp8,opus","video/webm"].find(type=>MediaRecorder.isTypeSupported(type));
  if(!mime){button.disabled=false;$("assembly-status").textContent="This browser does not support WebM recording.";return;}
  try{
    try{
      audioContext=new AudioContext();await audioContext.resume();audioDestination=audioContext.createMediaStreamDestination();stream.addTrack(audioDestination.stream.getAudioTracks()[0]);
      for(const track of [{file:musicFile,volume:Number($("music-volume")?.value||35)/100,loop:true},{file:voiceoverFile,volume:Number($("voice-volume")?.value||100)/100,loop:false}]){
        if(!track.file)continue;
        try{const buffer=await audioContext.decodeAudioData(await track.file.arrayBuffer());const source=audioContext.createBufferSource(),gain=audioContext.createGain();source.buffer=buffer;source.loop=track.loop;gain.gain.value=track.volume;source.connect(gain);gain.connect(audioDestination);audioSources.push(source);}
        catch(_){failedAudio=true;}
      }
    }catch(_){failedAudio=true;}
    recorder=new MediaRecorder(stream,{mimeType:mime,videoBitsPerSecond:6000000,audioBitsPerSecond:128000});
    recorder.ondataavailable=e=>{if(e.data&&e.data.size)chunks.push(e.data);};
    const stopped=new Promise((resolve,reject)=>{recorder.onstop=resolve;recorder.onerror=()=>reject(new Error("The browser stopped recording unexpectedly."));});
    recorder.start(1000);for(const source of audioSources){try{source.start(0);}catch(_){failedAudio=true;}}
    for(let i=0;i<clips.length;i++){
      const scene=clips[i];$("assembly-status").textContent="Assembling scene "+(i+1)+" of "+clips.length+"…";
      const video=document.createElement("video");video.crossOrigin="anonymous";video.playsInline=true;video.preload="auto";video.muted=false;video.src=scene.videoUrl;
      await new Promise((resolve,reject)=>{video.onloadeddata=resolve;video.onerror=()=>reject(new Error("Scene "+(i+1)+" could not be loaded for assembly. Open its clip to check access, then try again."));video.load();});
      if(audioContext&&audioDestination){try{const source=audioContext.createMediaElementSource(video);source.connect(audioDestination);}catch(_){failedAudio=true;}}
      await video.play();
      await new Promise((resolve,reject)=>{
        let raf=0;const draw=()=>{
          if(video.error){cancelAnimationFrame(raf);reject(new Error("A scene clip failed during assembly."));return;}
          outCtx.fillStyle="#05070b";outCtx.fillRect(0,0,width,height);
          const vw=video.videoWidth||width,vh=video.videoHeight||height,scale=Math.max(width/vw,height/vh),dw=vw*scale,dh=vh*scale;
          outCtx.drawImage(video,(width-dw)/2,(height-dh)/2,dw,dh);
          const fade=.28,elapsed=video.currentTime,remaining=Math.max(0,(video.duration||5)-elapsed);const alpha=Math.max(0,Math.min(1,elapsed/fade,remaining/fade));
          if(alpha<1){outCtx.fillStyle="rgba(0,0,0,"+(1-alpha)+")";outCtx.fillRect(0,0,width,height);}
          const caption=String(scene.caption||"").trim();if(caption){const font=Math.max(22,Math.round(width*.035));outCtx.save();outCtx.font="700 "+font+"px system-ui, sans-serif";outCtx.textAlign="center";outCtx.textBaseline="middle";const words=caption.split(/\s+/),lines=[];let line="";for(const word of words){const test=line?line+" "+word:word;if(outCtx.measureText(test).width>width*.82&&line){lines.push(line);line=word;}else line=test;}if(line)lines.push(line);const lineH=font*1.25,pad=font*.65,boxH=lines.length*lineH+pad*2,y=height*.82;outCtx.fillStyle="rgba(0,0,0,.58)";outCtx.beginPath();outCtx.roundRect(width*.07,y-boxH/2,width*.86,boxH,font*.35);outCtx.fill();outCtx.fillStyle="#fff";lines.forEach((text,j)=>outCtx.fillText(text,width/2,y+(j-(lines.length-1)/2)*lineH,width*.82));outCtx.restore();}
          if(video.ended||video.currentTime>=video.duration-.015){cancelAnimationFrame(raf);resolve();return;}raf=requestAnimationFrame(draw);
        };raf=requestAnimationFrame(draw);
      });
      video.pause();video.removeAttribute("src");video.load();
    }
    recorder.stop();await stopped;
    const blob=new Blob(chunks,{type:mime});if(blob.size<10000)throw new Error("The assembled file is unexpectedly small. Please retry in Chrome.");
    const url=URL.createObjectURL(blob),link=$("final-video-link");link.href=url;link.download="my-ai-film.webm";link.textContent="Download your finished video · "+(blob.size/1024/1024).toFixed(1)+" MB";link.hidden=false;
    $("assembly-status").textContent="Your complete film is assembled. The generated scene audio is included when the browser supports audio capture."+(failedAudio?" Some audio tracks may not have been captured on this browser.":"");
  }catch(error){if(recorder&&recorder.state!=="inactive"){try{recorder.stop();}catch(_){}}$("assembly-status").textContent=error?.message||"Could not assemble the final film. Try again.";}
  finally{for(const source of audioSources){try{source.stop();}catch(_){}}if(audioContext){try{await audioContext.close();}catch(_){}}button.disabled=false;}
}
$("assemble-video").addEventListener("click",assembleGeneratedFilm);
$("demo").addEventListener("change",()=>{
  $("mode-label").textContent=$("demo").value==="ai"?"AI mode":"Offline demo";
  $("generate-images").hidden=true;$("generate-video").hidden=true;$("script-workspace").hidden=true;
});
document.addEventListener("click",e=>{
  if(e.target.closest("#create") && $("demo").value==="ai"){
    e.preventDefault();e.stopImmediatePropagation();requestAiScript(false);
  }
  if(e.target.closest("#improve-script")){
    e.preventDefault();e.stopImmediatePropagation();requestAiScript(true);
  }
  if(e.target.closest("#approve-script")){
    e.preventDefault();e.stopImmediatePropagation();buildAiStoryboard();
  }
  if(e.target.closest("#generate-images")){
    e.preventDefault();e.stopImmediatePropagation();runAiImages();
  }
  if(e.target.closest("#generate-video")){
    e.preventDefault();e.stopImmediatePropagation();kickstartVideoGeneration();
  }
},true);
