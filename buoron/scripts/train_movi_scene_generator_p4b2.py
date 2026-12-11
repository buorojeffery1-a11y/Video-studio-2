#!/usr/bin/env python3
"""P4-B2 controlled comparison: baseline vs mask-boundary-weighted RGB loss."""
from __future__ import annotations
import argparse,json,math,os,random,time,sys
from pathlib import Path
import numpy as np
import tensorflow as tf
import tensorflow_datasets as tfds
from PIL import Image
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"buoron"/"scripts"))
import train_movi_scene_generator_p4b as base

def boundary_map(x):
    masks=x[...,:base.MAX_OBJECTS]>.5
    occupied=np.any(masks,axis=-1)
    edge=np.zeros(occupied.shape,bool)
    for m in masks.transpose(2,0,1):
        d=m[1:]!=m[:-1]; edge[1:]|=d; edge[:-1]|=d
        d=m[:,1:]!=m[:,:-1]; edge[:,1:]|=d; edge[:,:-1]|=d
    d=occupied[1:]!=occupied[:-1]; edge[1:]|=d; edge[:-1]|=d
    d=occupied[:,1:]!=occupied[:,:-1]; edge[:,1:]|=d; edge[:,:-1]|=d
    dil=edge.copy()
    dil[1:]|=edge[:-1]; dil[:-1]|=edge[1:]
    dil[:,1:]|=edge[:,:-1]; dil[:,:-1]|=edge[:,1:]
    return dil.astype(np.float32)[...,None]

def packed_generator(ds,split,variant):
    for x,y,_,_ in base.frame_generator(ds,split):
        bm=boundary_map(x) if variant=="boundary" else np.zeros((base.SIZE,base.SIZE,1),np.float32)
        yield x,np.concatenate([y,bm],axis=-1)

def make_data(ds,split,batch,variant,shuffle=False,repeat=False,seed=0):
    sig=(tf.TensorSpec((base.SIZE,base.SIZE,base.INPUT_CHANNELS),tf.float32),tf.TensorSpec((base.SIZE,base.SIZE,4),tf.float32))
    d=tf.data.Dataset.from_generator(lambda:packed_generator(ds,split,variant),output_signature=sig)
    if shuffle:d=d.shuffle(128,seed=seed,reshuffle_each_iteration=True)
    d=d.batch(batch,drop_remainder=False)
    if repeat:d=d.repeat()
    o=tf.data.Options();o.threading.private_threadpool_size=2;o.threading.max_intra_op_parallelism=1
    return d.with_options(o).prefetch(1)

def loss_fn(yp,pred,variant):
    target=yp[...,:3]; edge=yp[...,3:4]
    err=tf.abs(target-pred)
    if variant=="boundary":
        w=1.0+3.0*edge
        l1=tf.reduce_sum(err*w)/(tf.reduce_sum(w)*3.0+1e-8)
    else:l1=tf.reduce_mean(err)
    dx=tf.reduce_mean(tf.abs((target[:,:,1:,:]-target[:,:,:-1,:])-(pred[:,:,1:,:]-pred[:,:,:-1,:])))
    dy=tf.reduce_mean(tf.abs((target[:,1:,:,:]-target[:,:-1,:,:])-(pred[:,1:,:,:]-pred[:,:-1,:,:])))
    return l1+0.1*(dx+dy)

def train_step(model,opt,x,y,variant):
    with tf.GradientTape() as tape:
        pred=model(x,training=True); loss=loss_fn(y,pred,variant)
    grads=tape.gradient(loss,model.trainable_variables);grads,_=tf.clip_by_global_norm(grads,1.0)
    opt.apply_gradients(zip(grads,model.trainable_variables))
    return loss

def edge_strength(a,mask):
    dx=np.abs(a[:,1:,:]-a[:,:-1,:]).mean(axis=-1);dy=np.abs(a[1:,:,:]-a[:-1,:,:]).mean(axis=-1)
    e=np.sqrt(np.pad(dx,((0,0),(0,1)))**2+np.pad(dy,((0,1),(0,0)))**2)
    return float(e[mask].mean()) if mask.any() else 0.0

def evaluate(model,ds,out):
    maes=[];psnrs=[];ssims=[];eg=[];et=[];be=[]
    for x,y,_,_ in base.frame_generator(ds,"test"):
        pred=model(x[None,...],training=False)[0].numpy()
        maes.append(float(np.abs(pred-y).mean()))
        psnrs.append(float(tf.image.psnr(y[None,...],pred[None,...],max_val=1.)[0].numpy()))
        ssims.append(float(tf.image.ssim(y[None,...],pred[None,...],max_val=1.)[0].numpy()))
        bm=boundary_map(x)[...,0]>.5
        a=edge_strength(pred,bm);b=edge_strength(y,bm);eg.append(a);et.append(b);be.append(abs(a-b))
        n=len(maes)-1
        if n<12:
            pal=np.asarray([[220,70,70],[70,180,90],[70,110,220],[220,180,60],[180,80,200],[60,190,190],[230,120,50],[130,130,130],[120,80,50],[210,140,170]],np.uint8)
            lay=np.zeros((base.SIZE,base.SIZE,3),np.uint8)
            for k in range(base.MAX_OBJECTS):lay[x[...,k]>.5]=pal[k]
            dep=np.uint8(np.clip(x[...,base.MAX_OBJECTS]*255,0,255))
            ims=[Image.fromarray(lay),Image.fromarray(dep).convert("RGB"),Image.fromarray(np.uint8(np.clip(pred*255,0,255))),Image.fromarray(np.uint8(np.clip(y*255,0,255)))]
            can=Image.new("RGB",(base.SIZE*4,base.SIZE),"white")
            for j,im in enumerate(ims):can.paste(im,(j*base.SIZE,0))
            can.save(out/"previews"/f"test_{n:02d}.png")
    return {"frames_evaluated":len(maes),"mae":float(np.mean(maes)),"psnr_db":float(np.mean(psnrs)),"ssim":float(np.mean(ssims)),
      "boundary_edge_generated":float(np.mean(eg)),"boundary_edge_target":float(np.mean(et)),"boundary_edge_abs_error":float(np.mean(be))}

def main():
    p=argparse.ArgumentParser()
    for name,default in [("train-clips",256),("validation-clips",32),("test-clips",32),("epochs",4),("batch-size",8)]:
        p.add_argument("--"+name,type=int,default=default)
    p.add_argument("--output-dir",type=Path,required=True);p.add_argument("--variant",choices=["baseline","boundary"],required=True);p.add_argument("--seed",type=int,required=True)
    a=p.parse_args();os.environ["TF_DETERMINISTIC_OPS"]="1"
    random.seed(a.seed);np.random.seed(a.seed);tf.keras.utils.set_random_seed(a.seed)
    try:tf.config.threading.set_intra_op_parallelism_threads(2);tf.config.threading.set_inter_op_parallelism_threads(2)
    except RuntimeError:pass
    a.output_dir.mkdir(parents=True,exist_ok=True);(a.output_dir/"previews").mkdir(exist_ok=True)
    total=a.train_clips+a.validation_clips
    tv=tfds.load("movi_a/128x128",split=f"train[:{total}]",data_dir="gs://kubric-public/tfds",shuffle_files=False)
    tr=tv.take(a.train_clips);va=tv.skip(a.train_clips).take(a.validation_clips)
    te=tfds.load("movi_a/128x128",split=f"validation[:{a.test_clips}]",data_dir="gs://kubric-public/tfds",shuffle_files=False)
    model=base.make_model();opt=tf.keras.optimizers.AdamW(learning_rate=1e-4,weight_decay=1e-5)
    train=make_data(tr,"train",a.batch_size,a.variant,True,True,a.seed);val=make_data(va,"validation",a.batch_size,a.variant)
    steps=math.ceil(a.train_clips*24/a.batch_size);vsteps=math.ceil(a.validation_clips*24/a.batch_size)
    best=float("inf");best_epoch=0;hist=[];start=time.time()
    for ep in range(a.epochs):
        tl=[]
        for xb,yb in train.take(steps):tl.append(float(train_step(model,opt,xb,yb,a.variant).numpy()))
        vl=[]
        for xb,yb in val.take(vsteps):vl.append(float(loss_fn(yb,model(xb,training=False),a.variant).numpy()))
        score=float(np.mean(vl));hist.append({"epoch":ep+1,"train_loss":float(np.mean(tl)),"val_loss":score});print(json.dumps(hist[-1]),flush=True)
        if score<best:
            best=score;best_epoch=ep+1;model.save(a.output_dir/"best_model.keras")
    model=tf.keras.models.load_model(a.output_dir/"best_model.keras",compile=False)
    metrics=evaluate(model,te,a.output_dir)
    result={"status":"COMPLETED","phase":"P4-B2","variant":a.variant,"seed":a.seed,
      "training":{"epochs_requested":a.epochs,"epochs_completed":len(hist),"best_epoch":best_epoch,"batch_size":a.batch_size,
      "learning_rate":1e-4,"optimizer":"AdamW","loss":"L1 + 0.1 image-gradient L1" if a.variant=="baseline" else "3x mask-boundary-weighted L1 + 0.1 image-gradient L1",
      "boundary_weight":3.0 if a.variant=="boundary" else 0.0,"runtime_seconds":round(time.time()-start,2),"parameters":int(model.count_params())},
      "test":metrics,"dataset":"synthetic Kubric MOVi-A","split":{"train_clips":a.train_clips,"validation_clips":a.validation_clips,"test_clips":a.test_clips,"frames_per_clip":24},
      "notes":["Same architecture, data splits, optimizer and epoch budget across variants.","Boundary weights come from input instance masks; target RGB is never a model input.","Boundary edge strength is a low-level proxy, not semantic mask adherence.","One synthetic dataset family; no real-world generalization claim."]}
    (a.output_dir/"results.json").write_text(json.dumps(result,indent=2));(a.output_dir/"history.json").write_text(json.dumps(hist,indent=2))
    print(json.dumps(result,indent=2),flush=True)
if __name__=="__main__":main()
