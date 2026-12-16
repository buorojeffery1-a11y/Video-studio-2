#!/usr/bin/env python3
"""P5-B3E controlled motion-text video pilot on MOVi-A (train + official validation only)."""
from __future__ import annotations
import argparse, json, re
from pathlib import Path
import numpy as np
import tensorflow as tf
import tensorflow_datasets as tfds
from PIL import Image, ImageDraw
from audit_movi_p5b3d_motion_text import inspect_clip

FRAMES, SIZE, MAX_LEN = 8, 32, 128
CONDITIONS = ("matched", "shuffled", "ablated")

def encode(text, vocab):
    ids=[vocab.get(w,1) for w in re.findall(r"[a-z]+", text.lower())][:MAX_LEN]
    return np.asarray(ids+[0]*(MAX_LEN-len(ids)),dtype=np.int32)

def make_vocab(texts):
    words=sorted({w for text in texts for w in re.findall(r"[a-z]+",text.lower())})
    return {"<pad>":0,"<unk>":1,**{w:i+2 for i,w in enumerate(words)}}

def motion_caption(row):
    # Use only conservative object-level motion labels and static metadata.
    return row["caption"]

def load_split(split,count):
    ds=tfds.load("movi_a/128x128",split=f"{split}[:{count}]",data_dir="gs://kubric-public/tfds",shuffle_files=False,download=False)
    rows=[]
    for i,sample in enumerate(tfds.as_numpy(ds)):
        ann,video,_=inspect_clip(sample,split,i)
        idx=np.linspace(0,len(video)-1,FRAMES,dtype=np.int32)
        clip=[]
        for t in idx:
            im=Image.fromarray(np.asarray(video[int(t)],dtype=np.uint8)).resize((SIZE,SIZE),Image.Resampling.BILINEAR)
            clip.append(np.asarray(im,dtype=np.float32)/255.0)
        rows.append((motion_caption(ann),np.stack(clip)))
        print(f"LOADED {split} {i+1}/{count}",flush=True)
    if len(rows)!=count: raise RuntimeError(f"{split}: expected {count}, got {len(rows)}")
    return rows

def build_model(vocab_size):
    tokens=tf.keras.Input((MAX_LEN,),dtype=tf.int32,name="motion_text_token_ids")
    x=tf.keras.layers.Embedding(vocab_size,64,mask_zero=True)(tokens)
    x=tf.keras.layers.Bidirectional(tf.keras.layers.GRU(96))(x)
    text=tf.keras.layers.Dense(256,activation="swish",name="motion_text_conditioning")(x)
    x=tf.keras.layers.Dense(FRAMES*4*4*128,activation="swish")(text)
    x=tf.keras.layers.Reshape((FRAMES,4,4,128))(x)
    for i,ch in enumerate((96,64,32)):
        x=tf.keras.layers.Conv3DTranspose(ch,(1,4,4),strides=(1,2,2),padding="same",name=f"spatial_up_{i}")(x)
        x=tf.keras.layers.LayerNormalization(axis=-1)(x)
        g=tf.keras.layers.Reshape((1,1,1,ch))(tf.keras.layers.Dense(ch,activation="tanh")(text))
        b=tf.keras.layers.Reshape((1,1,1,ch))(tf.keras.layers.Dense(ch)(text))
        x=tf.keras.layers.Activation("swish")(x*(1.0+0.1*g)+b)
    # Temporal Conv3D mixes the eight frame slots after spatial decoding.
    x=tf.keras.layers.Conv3D(32,(3,3,3),padding="same",activation="swish")(x)
    out=tf.keras.layers.Conv3D(3,3,padding="same",activation="sigmoid",name="rgb_video_output")(x)
    model=tf.keras.Model(tokens,out,name="p5b3e_motion_text_video")
    if tuple(model.output_shape[1:])!=(FRAMES,SIZE,SIZE,3): raise RuntimeError(model.output_shape)
    return model

def mae(a,b): return float(np.mean(np.abs(a-b)))
def temporal_mae(a,b): return float(np.mean(np.abs(np.diff(a,axis=1)-np.diff(b,axis=1))))

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--train-clips",type=int,default=256); p.add_argument("--validation-clips",type=int,default=64)
    p.add_argument("--steps",type=int,default=300); p.add_argument("--seed",type=int,required=True)
    p.add_argument("--output-dir",type=Path,required=True); a=p.parse_args()
    if min(a.train_clips,a.validation_clips,a.steps)<2: p.error("counts and steps must be at least 2")
    tf.keras.utils.set_random_seed(a.seed)
    tf.config.threading.set_intra_op_parallelism_threads(2); tf.config.threading.set_inter_op_parallelism_threads(2)
    a.output_dir.mkdir(parents=True,exist_ok=True)
    train=load_split("train",a.train_clips); val=load_split("validation",a.validation_clips)
    vocab=make_vocab([t for t,_ in train])
    train_text=[t for t,_ in train]; val_text=[t for t,_ in val]
    train_rgb=np.stack([v for _,v in train]).astype(np.float32); val_rgb=np.stack([v for _,v in val]).astype(np.float32)
    train_ids=np.stack([encode(t,vocab) for t in train_text]); val_ids=np.stack([encode(t,vocab) for t in val_text])
    n=len(train); perm=np.roll(np.arange(n),1); val_perm=np.roll(np.arange(len(val)),1)
    train_conditions={"matched":train_ids,"shuffled":train_ids[perm],"ablated":np.ones_like(train_ids)}
    val_conditions={"matched":val_ids,"shuffled":val_ids[val_perm],"ablated":np.ones_like(val_ids)}
    reports={}; sheets=[]
    for condition in CONDITIONS:
        # Identical initialization seed and optimizer/training budget across conditions.
        tf.keras.utils.set_random_seed(a.seed)
        model=build_model(len(vocab)); opt=tf.keras.optimizers.Adam(learning_rate=2e-4)
        rng=np.random.default_rng(a.seed); batch=min(4,n); losses=[]
        ids=train_conditions[condition]
        for step in range(a.steps):
            ix=rng.integers(0,n,size=batch)
            with tf.GradientTape() as tape:
                pred=model(ids[ix],training=True); target=train_rgb[ix]
                pixel=tf.reduce_mean(tf.abs(pred-target))
                temporal=tf.reduce_mean(tf.abs((pred[:,1:]-pred[:,:-1])-(target[:,1:]-target[:,:-1])))
                loss=pixel+0.15*temporal
            grads=tape.gradient(loss,model.trainable_variables); opt.apply_gradients(zip(grads,model.trainable_variables))
            losses.append(float(loss.numpy()))
            if step==0 or (step+1)%100==0: print(f"seed={a.seed} condition={condition} step={step+1}/{a.steps} loss={losses[-1]:.5f}",flush=True)
        preds={k:model.predict(v,verbose=0) for k,v in val_conditions.items()}
        reports[condition]={"train_final_loss":losses[-1],"evaluation":{k:{"video_mae":mae(val_rgb,x),"temporal_difference_mae":temporal_mae(val_rgb,x)} for k,x in preds.items()},"matched_caption_vs_shuffled_generated_video_mae":mae(preds["matched"],preds["shuffled"])}
        model.save(a.output_dir/f"p5b3e_{condition}_seed_{a.seed}.keras")
        if condition=="matched":
            sheet=Image.new("RGB",(4*FRAMES*SIZE,4*(SIZE+18)),"white"); draw=ImageDraw.Draw(sheet)
            for i in range(min(4,len(val))):
                for j,(name,arr) in enumerate((("target",val_rgb),("matched",preds["matched"]),("shuffled",preds["shuffled"]),("ablated",preds["ablated"]))):
                    draw.text((j*FRAMES*SIZE,i*(SIZE+18)),name,fill="black")
                    for t in range(FRAMES): sheet.paste(Image.fromarray(np.uint8(np.clip(arr[i,t],0,1)*255)),(j*FRAMES*SIZE+t*SIZE,i*(SIZE+18)+18))
            sheet.save(a.output_dir/f"p5b3e_contact_seed_{a.seed}.png")
    report={"phase":"P5-B3E","status":"PILOT_COMPLETE","training_performed":True,"checkpoint_promoted":False,"tfds_test_split_accessed":False,"splits_read":["train","validation"],"dataset":"MOVi-A synthetic Kubric","train_clips":len(train),"official_validation_clips":len(val),"frames_per_clip":FRAMES,"resolution":[SIZE,SIZE],"steps_per_condition":a.steps,"seed":a.seed,"conditions":"independent models trained on matched, deranged-shuffled, or unknown-token captions","model_inputs":["motion_text_token_ids only"],"condition_results":reports,"limitations":["Synthetic MOVi-A only; no real-world generalization claim.","Captions describe conservative image-plane centroid movement, not actions or camera-compensated motion.","Pixel metrics do not establish semantic motion adherence or perceptual quality.","Small pilot; all checkpoints are research-only and not promoted."]}
    (a.output_dir/"p5b3e_report.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2),flush=True)
if __name__=="__main__": main()
