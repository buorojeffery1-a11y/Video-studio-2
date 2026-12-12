#!/usr/bin/env python3
from __future__ import annotations
import argparse, copy, json, math, sys
from pathlib import Path
import numpy as np
import tensorflow as tf
import tensorflow_datasets as tfds
import importlib.util
ROOT=Path(__file__).resolve().parents[2]
spec=importlib.util.spec_from_file_location("p4c4",ROOT/"buoron/scripts/train_movi_scene_generator_p4c4.py")
p4c4=importlib.util.module_from_spec(spec); spec.loader.exec_module(p4c4)
base=p4c4.base
SIZE=96; BASE=25
FIELDS=("material_label","shape_label","size_label")
VOCABS={"material_label":["metal","rubber"],"shape_label":["cube","cylinder","sphere"],"size_label":["large","small"]}
WORDS=["small","large","metal","rubber","cube","cylinder","sphere","blue","brown","cyan","gray","green","purple","red","yellow"]
WI={w:i for i,w in enumerate(WORDS)}
LABELS={"shape_label":("cube","cylinder","sphere"),"size_label":("small","large"),"material_label":("metal","rubber"),"color_label":("blue","brown","cyan","gray","green","purple","red","yellow")}
COLOURS=list(LABELS["color_label"])
def tok(v):
 a=np.asarray(v)
 if a.size!=1: raise ValueError("non-scalar metadata")
 x=a.reshape(()).item()
 return x.decode("utf-8") if isinstance(x,bytes) else str(x)
def prompt(sample):
 inst=sample["instances"]; raw=np.asarray(sample["segmentations"])
 if raw.ndim==4 and raw.shape[-1]==1: raw=raw[...,0]
 masks=[base.resize_mask(m) for m in raw]
 ids,counts=np.unique(np.concatenate([m.ravel() for m in masks]),return_counts=True)
 selected=[i for i,c in sorted([(int(i),int(c)) for i,c in zip(ids,counts) if int(i)!=0],key=lambda z:(-z[1],z[0]))[:base.MAX_OBJECTS]]
 v=np.zeros(len(WORDS),np.float32)
 for oid in selected:
  j=oid-1
  for f in FIELDS:
   raw=tok(inst[f][j])
   try: label_index=int(raw)
   except ValueError:
    if raw not in LABELS[f]: raise ValueError("Unknown "+f+" label "+raw)
    w=raw
   else:
    if not 0<=label_index<len(LABELS[f]): raise ValueError("Invalid "+f+" index "+raw)
    w=LABELS[f][label_index]
   if w not in WI: raise ValueError("Unknown text token "+w)
   v[WI[w]]=1
  ci=int(np.asarray(inst["color_label"])[j])
  if not 0<=ci<len(COLOURS): raise ValueError("Unknown colour index")
  v[WI[COLOURS[ci]]]=1
 return v
def make_expanded(path):
 old=tf.keras.models.load_model(path,compile=False)
 if old.input_shape[-1]!=BASE: raise ValueError("Expected 25-channel P4-C5 checkpoint")
 expanded_input=tf.keras.Input((SIZE,SIZE,BASE+len(WORDS)),name="text_conditioned_layout")
 new=tf.keras.models.clone_model(old,input_tensors=expanded_input)
 first=False
 for layer in old.layers:
  w=layer.get_weights()
  if not w: continue
  dst=new.get_layer(layer.name)
  if not first and w[0].ndim==4 and w[0].shape[2]==BASE:
   pad=np.zeros((w[0].shape[0],w[0].shape[1],BASE+len(WORDS),w[0].shape[3]),w[0].dtype)
   pad[:,:,:BASE,:]=w[0]; dst.set_weights([pad]+w[1:]); first=True
  else: dst.set_weights(w)
 if not first: raise RuntimeError("First convolution not found")
 return old,new
def clip_frames(sample,vec):
 p4c4.VOCABS=VOCABS
 xs,ys,_,_=p4c4.prepare_with_appearance(sample)
 if xs[0].shape[-1]!=BASE: raise ValueError("P4-C5 appearance channels mismatch")
 textmap=np.broadcast_to(vec[None,None,:],(SIZE,SIZE,len(WORDS)))
 for x,y in zip(xs,ys):
  yield np.concatenate([x,textmap],-1).astype("float32"),y.astype("float32")
def stream(ds,perm=None):
 samples=list(tfds.as_numpy(ds)); vecs=[prompt(s) for s in samples]
 if perm is not None: vecs=[vecs[i] for i in perm]
 for s,v in zip(samples,vecs): yield from clip_frames(s,v)
def data(ds,batch,perm=None,shuffle=False):
 sig=(tf.TensorSpec((SIZE,SIZE,BASE+len(WORDS)),tf.float32),tf.TensorSpec((SIZE,SIZE,3),tf.float32))
 d=tf.data.Dataset.from_generator(lambda:stream(ds,perm),output_signature=sig)
 if shuffle: d=d.shuffle(256,seed=20261212,reshuffle_each_iteration=True)
 o=tf.data.Options(); o.threading.private_threadpool_size=2; o.threading.max_intra_op_parallelism=1
 return d.batch(batch).with_options(o).prefetch(1)
def loss(y,p):
 l1=tf.reduce_mean(tf.abs(y-p))
 dx=tf.reduce_mean(tf.abs((y[:,:,1:]-y[:,:,:-1])-(p[:,:,1:]-p[:,:,:-1])))
 dy=tf.reduce_mean(tf.abs((y[:,1:]-y[:,:-1])-(p[:,1:]-p[:,:-1])))
 ss=tf.reduce_mean(tf.image.ssim(y,p,max_val=1.,filter_size=7))
 return l1+.1*(dx+dy)+.15*(1.-ss)
def score(model,d,base_only=False):
 sums=np.zeros(3); n=0
 for x,y in d:
  if base_only: x=x[:,:,:,:BASE]
  p=model(x,training=False)
  sums += [float(tf.reduce_sum(tf.reduce_mean(tf.abs(y-p),[1,2,3]))),
           float(tf.reduce_sum(tf.image.psnr(y,p,max_val=1.))),
           float(tf.reduce_sum(tf.image.ssim(y,p,max_val=1.,filter_size=7)))]
  n+=int(y.shape[0])
 return {"frames":n,"mae":sums[0]/n,"psnr_db":sums[1]/n,"ssim":sums[2]/n}
def main():
 a=argparse.ArgumentParser()
 a.add_argument("--checkpoint",type=Path,required=True); a.add_argument("--output-dir",type=Path,required=True)
 a.add_argument("--train-clips",type=int,default=16); a.add_argument("--validation-clips",type=int,default=4)
 a.add_argument("--test-clips",type=int,default=4); a.add_argument("--epochs",type=int,default=3)
 z=a.parse_args()
 if min(z.train_clips,z.validation_clips,z.test_clips,z.epochs)<1: a.error("counts must be positive")
 tf.keras.utils.set_random_seed(20261212)
 tf.config.threading.set_intra_op_parallelism_threads(2); tf.config.threading.set_inter_op_parallelism_threads(2)
 z.output_dir.mkdir(parents=True,exist_ok=True)
 old,model=make_expanded(z.checkpoint)
 tv=tfds.load("movi_a/128x128",split=f"train[:{z.train_clips+z.validation_clips}]",data_dir="gs://kubric-public/tfds",shuffle_files=False)
 tr=tv.take(z.train_clips); va=tv.skip(z.train_clips).take(z.validation_clips)
 te=tfds.load("movi_a/128x128",split=f"validation[:{z.test_clips}]",data_dir="gs://kubric-public/tfds",shuffle_files=False)
 model.compile(optimizer=tf.keras.optimizers.AdamW(learning_rate=2e-5,weight_decay=1e-5),loss=loss)
 h=model.fit(data(tr,4,shuffle=True),validation_data=data(va,4),
  steps_per_epoch=math.ceil(z.train_clips*24/4),validation_steps=math.ceil(z.validation_clips*24/4),epochs=z.epochs,verbose=2)
 model.save(z.output_dir/"p5b_text_conditioned.keras")
 rng=np.random.default_rng(20261212); perm=rng.permutation(z.test_clips).tolist()
 if z.test_clips>1 and perm==list(range(z.test_clips)): perm=perm[1:]+perm[:1]
 baseline=score(old,data(te,4),True)
 matched=score(model,data(te,4))
 shuffled=score(model,data(te,4,perm))
 result={"phase":"P5-B","status":"COMPLETED","dataset":"synthetic Kubric MOVi-A",
 "checkpoint_sha256_expected":"0daa966c3871ea14582eddab12c3442ef9519e11b8f92ea6b803692dbda8a153",
 "text_vocabulary":WORDS,"training":{"train_clips":z.train_clips,"validation_clips":z.validation_clips,"test_clips":z.test_clips,
 "epochs_requested":z.epochs,"epochs_completed":len(h.history.get("loss",[])),"first_convolution_extra_channels_zero_initialized":True},
 "evaluation":{"frozen_p4c5_baseline":baseline,"text_matched":matched,"text_shuffled":shuffled,"shuffle_permutation":perm},
 "limitations":["Fixed vocabulary only; not free-form language understanding.","Prompt attributes overlap with metadata already present in P4-C5 appearance maps; measures incremental value only.","Small synthetic-data pilot, not real-photo or general text-to-video evidence."]}
 (z.output_dir/"p5b_results.json").write_text(json.dumps(result,indent=2))
 (z.output_dir/"P5B_RESULTS.md").write_text("# P5-B Text Conditioning Pilot\n\n"+json.dumps(result,indent=2)+"\n")
 print(json.dumps(result,indent=2))
if __name__=="__main__": main()
