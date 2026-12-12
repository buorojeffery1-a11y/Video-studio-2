#!/usr/bin/env python3
import argparse, importlib.util, json, os, random, time
from pathlib import Path
import numpy as np
import tensorflow as tf
import tensorflow_datasets as tfds
ROOT=Path(__file__).resolve().parents[2]
def loadmod(rel,name):
 sp=importlib.util.spec_from_file_location(name,ROOT/rel); m=importlib.util.module_from_spec(sp); sp.loader.exec_module(m); return m
base=loadmod('buoron/scripts/train_movi_scene_generator_p4b.py','p4matched_base')
c4=loadmod('buoron/scripts/train_movi_scene_generator_p4c4.py','p4matched_c4'); c4.base=base

def metrics(model, xs, ys, segs, temporal):
 pred=[]; prev=np.zeros_like(ys[0],dtype=np.float32); frame=[]
 for x,y in zip(xs,ys):
  inp=np.concatenate([x,prev],axis=-1) if temporal else x
  p=np.clip(model(inp[None,...].astype(np.float32),training=False).numpy()[0],0,1)
  pred.append(p); prev=p
  frame.append({'mae':float(np.mean(np.abs(p-y))), 'psnr':float(tf.image.psnr(y[None,...],p[None,...],max_val=1.).numpy()[0]), 'ssim':float(tf.image.ssim(y[None,...],p[None,...],max_val=1.).numpy()[0])})
 sg=[]; st=[]; se=[]; paircount=0
 for t in range(1,len(pred)):
  same=segs[t]==segs[t-1]  # exactly P4-D1: includes background
  td=np.mean(np.abs(ys[t]-ys[t-1]),axis=-1); stable=same & (td<0.025)
  if stable.any():
   gd=np.mean(np.abs(pred[t]-pred[t-1]),axis=-1)
   sg.append(float(gd[stable].mean())); st.append(float(td[stable].mean())); se.append(float(np.abs(gd[stable]-td[stable]).mean())); paircount+=int(stable.sum())
 return {'image':{k:float(np.mean([f[k] for f in frame])) for k in ['mae','psnr','ssim']},'temporal':{'generated_stable_delta':float(np.mean(sg)),'target_stable_delta':float(np.mean(st)),'stable_delta_abs_error':float(np.mean(se)),'stable_pixel_pairs':paircount}}

def main():
 p=argparse.ArgumentParser(); p.add_argument('--p4c5',required=True); p.add_argument('--d3seed30',required=True); p.add_argument('--d3seed31',required=True); p.add_argument('--out',required=True); a=p.parse_args()
 os.environ['TF_DETERMINISTIC_OPS']='1'; random.seed(20261212); np.random.seed(20261212); tf.keras.utils.set_random_seed(20261212)
 try: tf.config.threading.set_intra_op_parallelism_threads(2); tf.config.threading.set_inter_op_parallelism_threads(2)
 except RuntimeError: pass
 train=tfds.load('movi_a/128x128',split='train[:256]',data_dir='gs://kubric-public/tfds',shuffle_files=False); c4.VOCABS=c4.build_vocabs(train,256)
 base.INPUT_CHANNELS=base.INPUT_CHANNELS+3+sum(len(c4.VOCABS[f])+1 for f in c4.FIELDS)
 baseline=tf.keras.models.load_model(a.p4c5,compile=False)
 temporal30=tf.keras.models.load_model(a.d3seed30,compile=False); temporal31=tf.keras.models.load_model(a.d3seed31,compile=False)
 ds=tfds.load('movi_a/128x128',split='validation[:4]',data_dir='gs://kubric-public/tfds',shuffle_files=False)
 rows=[]
 for ci,sample in enumerate(tfds.as_numpy(ds)):
  xs,ys,nobj,trunc=c4.prepare_with_appearance(sample); seg=np.asarray(sample['segmentations'])
  if seg.ndim==4 and seg.shape[-1]==1: seg=seg[...,0]
  segs=np.stack([base.resize_mask(m) for m in seg])
  row={'clip':ci,'objects':int(nobj),'baseline_p4c5':metrics(baseline,xs,ys,segs,False),'p4d3_seed30':metrics(temporal30,xs,ys,segs,True),'p4d3_seed31':metrics(temporal31,xs,ys,segs,True)}
  rows.append(row); print(json.dumps(row),flush=True)
 result={'status':'PASS','metric_definition':'Exact P4-D1 stable mask: segmentation unchanged between adjacent frames AND target RGB delta < 0.025; includes background pixels. P4-C5 predicts each frame independently; P4-D3 predicts autoregressively using previous generated RGB.','clips':rows}
 Path(a.out).parent.mkdir(parents=True,exist_ok=True); Path(a.out).write_text(json.dumps(result,indent=2))
 for model in [baseline,temporal30,temporal31]:
  pass
if __name__=='__main__': main()
