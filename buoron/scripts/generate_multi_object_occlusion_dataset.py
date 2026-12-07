#!/usr/bin/env python3
"""Generate BUORIN multi-object motion/occlusion clips (synthetic only)."""
from __future__ import annotations
import argparse, json, math, random, shutil
from pathlib import Path
from PIL import Image, ImageDraw

SHAPES = ("ellipse", "rectangle", "diamond", "triangle")
COLORS = [(235,90,75,255),(70,180,225,255),(245,190,65,255),(130,210,130,255)]

def center_for(obj, t, phase, size):
    # Intersecting horizontal/diagonal paths make ordering and occlusion change.
    if obj == 0:
        return size*(0.20 + 0.60*t), size*(0.30 + 0.08*math.sin(2*math.pi*t+phase))
    if obj == 1:
        return size*(0.80 - 0.60*t), size*(0.68 + 0.08*math.sin(2*math.pi*t+phase))
    return size*(0.50 + 0.20*math.sin(2*math.pi*t+phase)), size*(0.50 + 0.25*math.cos(2*math.pi*t+phase))

def shape_mask(size, shape, cx, cy, radius, angle):
    layer = Image.new("RGBA", (size,size), (0,0,0,0))
    d = ImageDraw.Draw(layer)
    r = radius
    if shape == "ellipse": d.ellipse((cx-r,cy-r,cx+r,cy+r), fill=(255,255,255,255))
    elif shape == "rectangle": d.rectangle((cx-r,cy-r,cx+r,cy+r), fill=(255,255,255,255))
    elif shape == "diamond": d.polygon([(cx,cy-r),(cx+r,cy),(cx,cy+r),(cx-r,cy)], fill=(255,255,255,255))
    else: d.polygon([(cx,cy-r),(cx+r,cy+r),(cx-r,cy+r)], fill=(255,255,255,255))
    if angle: layer = layer.rotate(angle, resample=Image.Resampling.BICUBIC)
    return layer

def make_clip(root, split, idx, frames, size, seed):
    rng = random.Random(seed)
    folder = root/split/f"clip_{idx:05d}"
    folder.mkdir(parents=True, exist_ok=True)
    count = 2 + (idx % 3 == 0)
    phases = [rng.uniform(-0.5,0.5) for _ in range(count)]
    radii = [rng.randint(max(5,size//11), max(7,size//8)) for _ in range(count)]
    shapes = [rng.choice(SHAPES) for _ in range(count)]
    records=[]
    bg = tuple(rng.randint(18,48) for _ in range(3))+(255,)
    for fi in range(frames):
        t=fi/max(1,frames-1)
        canvas=Image.new("RGBA",(size,size),bg)
        objects=[]
        masks=[]
        for oi in range(count):
            x,y=center_for(oi,t,phases[oi],size)
            # Slight size changes exercise scale variation without leaving frame.
            rad=radii[oi]*(0.88+0.12*math.sin(2*math.pi*t+phases[oi]))
            angle=18*math.sin(2*math.pi*t+phases[oi])
            mask=shape_mask(size,shapes[oi],x,y,rad,angle)
            masks.append(mask.getchannel("A"))
            objects.append({"id":f"object_{oi+1}","shape":shapes[oi],
              "center_xy_pixels":[round(x,2),round(y,2)],
              "radius_pixels":round(rad,2),"rotation_degrees":round(angle,2),
              "z_order":oi})
        # Later objects are in front. Compute approximate visible fraction per mask.
        for oi,mask in enumerate(masks):
            visible=mask.copy()
            for front in masks[oi+1:]:
                from PIL import ImageChops
                visible=ImageChops.subtract(visible,front)
            total=mask.histogram()[255]
            vis=visible.histogram()[255]
            objects[oi]["visible_fraction"]=round(vis/max(1,total),4)
            color=Image.new("RGBA",(size,size),COLORS[oi%len(COLORS)])
            canvas=Image.composite(color,canvas,mask)
        canvas.convert("RGB").save(folder/f"frame_{fi+1:06d}.jpg",quality=92)
        records.append({"frame":fi+1,"timestamp_seconds":round(t*2,4),
          "normalized_time":round(t,6),"objects":objects,
          "occlusion_present":any(o["visible_fraction"]<0.98 for o in objects)})
    return {"clip_id":folder.name,"split":split,"synthetic":True,
      "source":"BUORIN procedural multi-object generator",
      "motion":"crossing trajectories with scale variation and changing occlusion",
      "frame_count":frames,"size":[size,size],"frames":records}

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--output-dir",type=Path,required=True)
    p.add_argument("--size",type=int,default=64); p.add_argument("--frames",type=int,default=12)
    p.add_argument("--train-clips",type=int,default=48); p.add_argument("--validation-clips",type=int,default=8)
    p.add_argument("--test-clips",type=int,default=8); p.add_argument("--seed",type=int,default=20261209)
    p.add_argument("--overwrite",action="store_true"); a=p.parse_args()
    if a.size<32 or a.size%8: p.error("--size must be >=32 and divisible by 8")
    if min(a.frames,a.train_clips,a.validation_clips,a.test_clips)<1: p.error("all counts must be positive")
    if a.output_dir.exists() and any(a.output_dir.iterdir()):
        if not a.overwrite: p.error("output directory is not empty; pass --overwrite")
        shutil.rmtree(a.output_dir)
    a.output_dir.mkdir(parents=True,exist_ok=True)
    manifest=[]
    for split,n,offset in (("train",a.train_clips,0),("validation",a.validation_clips,10000),("test",a.test_clips,20000)):
        for i in range(1,n+1):
            manifest.append(make_clip(a.output_dir,split,i,a.frames,a.size,a.seed+offset+i*997))
    (a.output_dir/"manifest.jsonl").write_text("".join(json.dumps(x,separators=(",",":"))+"\n" for x in manifest))
    summary={"dataset":"BUORIN Multi-Object Occlusion v0.1","synthetic_only":True,
      "seed":a.seed,"size":[a.size,a.size],"frames_per_clip":a.frames,
      "splits":{"train":a.train_clips,"validation":a.validation_clips,"test":a.test_clips},
      "total_clips":len(manifest),"total_frames":len(manifest)*a.frames,
      "note":"Procedural geometric objects only; not real-world video or human/animal motion."}
    (a.output_dir/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(json.dumps(summary,indent=2))
if __name__=="__main__": main()
