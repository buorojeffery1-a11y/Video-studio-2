#!/usr/bin/env python3
"""P4-B3: controlled region-colour + object/background-contrast loss experiment."""
from __future__ import annotations
import argparse, json, math, os, random, sys, time
from pathlib import Path
import numpy as np
import tensorflow as tf
import tensorflow_datasets as tfds
from PIL import Image

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"buoron"/"scripts"))
import train_movi_scene_generator_p4b as base
import evaluate_movi_scene_generator_p4c3 as adherence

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

def packed_generator(ds,split):
    for x,y in base.frame_generator(ds,split):
        yield x,np.concatenate([y,boundary_map(x)],axis=-1)

def make_data(ds,split,batch,shuffle=False,repeat=False,seed=0):
    sig=(tf.TensorSpec((base.SIZE,base.SIZE,base.INPUT_CHANNELS),tf.float32),
         tf.TensorSpec((base.SIZE,base.SIZE,4),tf.float32))
    d=tf.data.Dataset.from_generator(lambda:packed_generator(ds,split),output_signature=sig)
    if shuffle: d=d.shuffle(128,seed=seed,reshuffle_each_iteration=True)
    d=d.batch(batch,drop_remainder=False)
    if repeat: d=d.repeat()
    o=tf.data.Options();o.threading.private_threadpool_size=2;o.threading.max_intra_op_parallelism=1
    return d.with_options(o).prefetch(1)

def region_and_contrast_losses(x,target,pred):
    occupied=tf.cast(tf.reduce_max(x[...,:base.MAX_OBJECTS],axis=-1,keepdims=True)>.5,tf.float32)
    region_terms=[]; contrast_terms=[]
    for slot in range(base.MAX_OBJECTS):
        mask=tf.cast(x[...,slot:slot+1]>.5,tf.float32)
        dilated=tf.nn.max_pool2d(mask,ksize=3,strides=1,padding="SAME")
        outer=dilated*(1.0-occupied)
        count=tf.reduce_sum(mask,axis=[1,2],keepdims=True)
        outer_count=tf.reduce_sum(outer,axis=[1,2],keepdims=True)
        pred_in=tf.math.divide_no_nan(tf.reduce_sum(pred*mask,axis=[1,2],keepdims=True),count)
        true_in=tf.math.divide_no_nan(tf.reduce_sum(target*mask,axis=[1,2],keepdims=True),count)
        pred_out=tf.math.divide_no_nan(tf.reduce_sum(pred*outer,axis=[1,2],keepdims=True),outer_count)
        true_out=tf.math.divide_no_nan(tf.reduce_sum(target*outer,axis=[1,2],keepdims=True),outer_count)
        active=tf.cast((count>0)&(outer_count>0),tf.float32)
        region_terms.append(tf.reduce_mean(tf.abs(pred_in-true_in),axis=[1,2,3])*tf.squeeze(active,axis=[1,2,3]))
        pred_contrast=pred_in-pred_out
        true_contrast=true_in-true_out
        contrast_terms.append(tf.reduce_mean(tf.abs(pred_contrast-true_contrast),axis=[1,2,3])*tf.squeeze(active,axis=[1,2,3]))
    r=tf.stack(region_terms,axis=1); c=tf.stack(contrast_terms,axis=1)
    active=tf.cast(r>=0,tf.float32)
    # Reconstruct active slots from nonzero mask counts, including exact-zero errors.
    counts=[]
    for slot in range(base.MAX_OBJECTS):
        m=tf.cast(x[...,slot:slot+1]>.5,tf.float32)
        dil=tf.nn.max_pool2d(m,3,1,"SAME")
        out=dil*(1.0-occupied)
        counts.append(tf.cast((tf.reduce_sum(m,axis=[1,2,3])>0)&(tf.reduce_sum(out,axis=[1,2,3])>0),tf.float32))
    active=tf.stack(counts,axis=1)
    region=tf.math.divide_no_nan(tf.reduce_sum(r,axis=1),tf.reduce_sum(active,axis=1))
    contrast=tf.math.divide_no_nan(tf.reduce_sum(c,axis=1),tf.reduce_sum(active,axis=1))
    return tf.reduce_mean(region),tf.reduce_mean(contrast)

def loss_fn(x,packed,pred,variant):
    target=packed[...,:3]; edge=packed[...,3:4]
    err=tf.abs(target-pred)
    if variant=="region_boundary":
        w=1.0+2.0*edge
        pixel=tf.reduce_sum(err*w)/(tf.reduce_sum(w)*3.0+1e-8)
    else:
        pixel=tf.reduce_mean(err)
    dx=tf.reduce_mean(tf.abs((target[:,:,1:,:]-target[:,:,:-1,:])-(pred[:,:,1:,:]-pred[:,:,:-1,:])))
    dy=tf.reduce_mean(tf.abs((target[:,1:,:,:]-target[:,:-1,:,:])-(pred[:,1:,:,:]-pred[:,:-1,:,:])))
    total=pixel+0.1*(dx+dy)
    if variant=="region_boundary":
        region,contrast=region_and_contrast_losses(x,target,pred)
        total=total+0.25*region+0.15*contrast
    return total

@tf.function
def train_step(model,opt,x,y,variant_flag):
    with tf.GradientTape() as tape:
        pred=model(x,training=True)
        # A tensor flag keeps this step graph compatible for the two fixed variants.
        loss=loss_fn(x,y,pred,"region_boundary") if variant_flag else loss_fn(x,y,pred,"baseline")
    grads=tape.gradient(loss,model.trainable_variables)
    grads,_=tf.clip_by_global_norm(grads,1.0)
    opt.apply_gradients(zip(grads,model.trainable_variables))
    return loss

def evaluate(model,ds,out):
    maes=[];psnrs=[];ssims=[];edge_gen=[];edge_target=[];edge_err=[]
    region=[];boundary=[];contrast=[];contrast_gen=[];contrast_target=[]
    for x,y in base.frame_generator(ds,"test"):
        pred=model(x[None,...],training=False)[0].numpy()
        maes.append(float(np.abs(pred-y).mean()))
        psnrs.append(float(tf.image.psnr(y[None,...],pred[None,...],max_val=1.)[0].numpy()))
        ssims.append(float(tf.image.ssim(y[None,...],pred[None,...],max_val=1.)[0].numpy()))
        m=adherence.frame_metrics(pred,y,x)
        for src,dst in [
            ("object_region_mean_rgb_mae",region),
            ("mask_boundary_edge_abs_error",boundary),
            ("mask_boundary_contrast_abs_error",contrast),
            ("generated_boundary_edge_strength",edge_gen),
            ("target_boundary_edge_strength",edge_target),
            ("generated_boundary_contrast",contrast_gen),
            ("target_boundary_contrast",contrast_target)]:
            if m[src] is not None: dst.append(m[src])
        n=len(maes)-1
        if n<12:
            adherence.save_preview(out/"previews"/f"test_{n:02d}.png",x,pred,y)
    return {"frames_evaluated":len(maes),"mae":float(np.mean(maes)),
      "psnr_db":float(np.mean(psnrs)),"ssim":float(np.mean(ssims)),
      "object_region_mean_rgb_mae":float(np.mean(region)),
      "mask_boundary_edge_abs_error":float(np.mean(boundary)),
      "mask_boundary_contrast_abs_error":float(np.mean(contrast)),
      "generated_boundary_edge_strength":float(np.mean(edge_gen)),
      "target_boundary_edge_strength":float(np.mean(edge_target)),
      "generated_boundary_contrast":float(np.mean(contrast_gen)),
      "target_boundary_contrast":float(np.mean(contrast_target))}

def main():
    p=argparse.ArgumentParser()
    for name,default in [("train-clips",256),("validation-clips",32),("test-clips",32),("epochs",4),("batch-size",8)]:
        p.add_argument("--"+name,type=int,default=default)
    p.add_argument("--output-dir",type=Path,required=True)
    p.add_argument("--variant",choices=["baseline","region_boundary"],required=True)
    p.add_argument("--seed",type=int,required=True)
    a=p.parse_args()
    if min(a.train_clips,a.validation_clips,a.test_clips,a.epochs,a.batch_size)<1:p.error("all counts must be positive")
    os.environ["TF_DETERMINISTIC_OPS"]="1"
    random.seed(a.seed);np.random.seed(a.seed);tf.keras.utils.set_random_seed(a.seed)
    try:tf.config.threading.set_intra_op_parallelism_threads(2);tf.config.threading.set_inter_op_parallelism_threads(2)
    except RuntimeError:pass
    a.output_dir.mkdir(parents=True,exist_ok=True);(a.output_dir/"previews").mkdir(exist_ok=True)
    total=a.train_clips+a.validation_clips
    tv=tfds.load("movi_a/128x128",split=f"train[:{total}]",data_dir="gs://kubric-public/tfds",shuffle_files=False)
    tr=tv.take(a.train_clips);va=tv.skip(a.train_clips).take(a.validation_clips)
    te=tfds.load("movi_a/128x128",split=f"validation[:{a.test_clips}]",data_dir="gs://kubric-public/tfds",shuffle_files=False)
    model=base.make_model();opt=tf.keras.optimizers.AdamW(learning_rate=1e-4,weight_decay=1e-5)
    train=make_data(tr,"train",a.batch_size,True,True,a.seed);val=make_data(va,"validation",a.batch_size)
    steps=math.ceil(a.train_clips*24/a.batch_size);vsteps=math.ceil(a.validation_clips*24/a.batch_size)
    best=float("inf");best_epoch=0;hist=[];start=time.time()
    flag=(a.variant=="region_boundary")
    for ep in range(a.epochs):
        tl=[]
        for xb,yb in train.take(steps):tl.append(float(train_step(model,opt,xb,yb,flag).numpy()))
        vl=[]
        for xb,yb in val.take(vsteps):vl.append(float(loss_fn(xb,yb,model(xb,training=False),a.variant).numpy()))
        score=float(np.mean(vl));hist.append({"epoch":ep+1,"train_loss":float(np.mean(tl)),"val_loss":score})
        print(json.dumps(hist[-1]),flush=True)
        if score<best:
            best=score;best_epoch=ep+1;model.save(a.output_dir/"best_model.keras")
    model=tf.keras.models.load_model(a.output_dir/"best_model.keras",compile=False)
    metrics=evaluate(model,te,a.output_dir)
    result={"status":"COMPLETED","phase":"P4-B3","variant":a.variant,"seed":a.seed,
      "training":{"epochs_requested":a.epochs,"epochs_completed":len(hist),"best_epoch":best_epoch,
      "batch_size":a.batch_size,"learning_rate":1e-4,"optimizer":"AdamW",
      "loss":"L1 + 0.1 image-gradient L1" if not flag else "2x boundary-weighted L1 + 0.1 image-gradient L1 + 0.25 instance-region colour loss + 0.15 object/background contrast loss",
      "runtime_seconds":round(time.time()-start,2),"parameters":int(model.count_params())},
      "test":metrics,"dataset":"synthetic Kubric MOVi-A",
      "split":{"train_clips":a.train_clips,"validation_clips":a.validation_clips,"test_clips":a.test_clips,"frames_per_clip":24},
      "notes":["Two variants use matching seeds, architecture, data splits, optimizer, batch and epoch budget.",
      "Region and contrast terms are calculated from supplied instance masks; target RGB is never a model input.",
      "Metrics are proxies, not semantic object recognition or real-world quality.",
      "The original P4-B checkpoint is not overwritten."]}
    (a.output_dir/"results.json").write_text(json.dumps(result,indent=2))
    (a.output_dir/"history.json").write_text(json.dumps(hist,indent=2))
    print(json.dumps(result,indent=2),flush=True)

if __name__=="__main__":main()
