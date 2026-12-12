#!/usr/bin/env python3
"""P4-D3 pilot: previous-frame-conditioned MOVi-A RGB synthesis."""
from __future__ import annotations
import argparse, importlib.util, json, os, random, time, hashlib
from pathlib import Path
import numpy as np
import tensorflow as tf
import tensorflow_datasets as tfds
from PIL import Image, ImageDraw
ROOT=Path(__file__).resolve().parents[2]
def loadmod(path,name):
 s=importlib.util.spec_from_file_location(name,ROOT/path); m=importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
c4=loadmod('buoron/scripts/train_movi_scene_generator_p4c4.py','p4d3_c4')
c5=loadmod('buoron/scripts/train_movi_scene_generator_p4c5.py','p4d3_c5')
base=c4.base
SIZE=base.SIZE

def seed_all(seed):
 os.environ['TF_DETERMINISTIC_OPS']='1'; random.seed(seed); np.random.seed(seed); tf.keras.utils.set_random_seed(seed)
 try: tf.config.threading.set_intra_op_parallelism_threads(2); tf.config.threading.set_inter_op_parallelism_threads(2)
 except RuntimeError: pass

def copy_weights_expand_input(new_model, old_model, old_channels):
 if len(new_model.layers)!=len(old_model.layers): raise ValueError('Layer count mismatch; refusing partial checkpoint transfer')
 copied=0
 for nl,ol in zip(new_model.layers,old_model.layers):
  nw,ow=nl.get_weights(),ol.get_weights()
  if not ow: continue
  if len(nw)!=len(ow): raise ValueError(f'Weight count mismatch at {nl.name}/{ol.name}')
  fixed=[]
  for a,b in zip(nw,ow):
   if a.shape==b.shape: fixed.append(b); continue
   if a.ndim==4 and b.ndim==4 and a.shape[:2]==b.shape[:2] and a.shape[2]==old_channels+3 and a.shape[3]==b.shape[3] and b.shape[2]==old_channels:
    z=np.zeros_like(a); z[:,:,:old_channels,:]=b; fixed.append(z); continue
   raise ValueError(f'Cannot safely transfer {ol.name}: {b.shape} -> {a.shape}')
  nl.set_weights(fixed); copied+=1
 print(json.dumps({'transferred_weighted_layers':copied,'old_input_channels':old_channels,'new_input_channels':old_channels+3}),flush=True)

def make_generator(ds):
 for sample in tfds.as_numpy(ds):
  xs,ys,_,_=c4.prepare_with_appearance(sample)
  prev=np.zeros_like(ys[0],dtype=np.float32)
  for x,y in zip(xs,ys):
   yield np.concatenate([x,prev],axis=-1).astype(np.float32), y.astype(np.float32)
   prev=y

def data_for(ds,batch,shuffle=False,repeat=False):
 sig=(tf.TensorSpec((SIZE,SIZE,base.INPUT_CHANNELS),tf.float32),tf.TensorSpec((SIZE,SIZE,3),tf.float32))
 out=tf.data.Dataset.from_generator(lambda:make_generator(ds),output_signature=sig)
 if shuffle: out=out.shuffle(256,seed=20261212,reshuffle_each_iteration=True)
 out=out.batch(batch,drop_remainder=False)
 if repeat: out=out.repeat()
 opt=tf.data.Options(); opt.threading.private_threadpool_size=2; opt.threading.max_intra_op_parallelism=1
 return out.with_options(opt).prefetch(1)

def evaluate_sequences(model,ds,outdir,clips=4):
 rows=[]; all_sheets=[]
 for ci,sample in enumerate(tfds.as_numpy(ds.take(clips))):
  xs,ys,nobj,trunc=c4.prepare_with_appearance(sample)
  seg=np.asarray(sample['segmentations'])
  if seg.ndim==4 and seg.shape[-1]==1: seg=seg[...,0]
  segs=np.stack([base.resize_mask(m) for m in seg])
  prev=np.zeros_like(ys[0],dtype=np.float32); preds=[]; fmetrics=[]; sheet=Image.new('RGB',(SIZE*3,(SIZE+20)*len(xs)),'white')
  static_g=[]; static_t=[]; static_err=[]
  for t,(x,y) in enumerate(zip(xs,ys)):
   inp=np.concatenate([x,prev],axis=-1)[None,...].astype(np.float32)
   pred=np.clip(model(inp,training=False).numpy()[0],0,1)
   mae=float(np.mean(np.abs(pred-y))); psnr=float(tf.image.psnr(y[None,...],pred[None,...],max_val=1.0).numpy()[0]); ssim=float(tf.image.ssim(y[None,...],pred[None,...],max_val=1.0).numpy()[0])
   fmetrics.append({'frame':t,'mae':mae,'psnr_db':psnr,'ssim':ssim})
   ims=[Image.fromarray(np.clip(x[:,:,:3].mean(axis=-1)*255,0,255).astype(np.uint8)).convert('RGB'),Image.fromarray(np.clip(pred*255,0,255).astype(np.uint8)),Image.fromarray(np.clip(y*255,0,255).astype(np.uint8))]
   for k,im in enumerate(ims): sheet.paste(im,(k*SIZE,t*(SIZE+20)+20))
   d=ImageDraw.Draw(sheet); d.text((2,t*(SIZE+20)+2),f'Frame {t}',fill='black')
   if t>0:
    same=(segs[t]==segs[t-1]) & (segs[t]!=0)
    target_delta=np.mean(np.abs(y-ys[t-1]),axis=-1)
    stable=same & (target_delta<0.025)
    if stable.any():
     gen_delta=np.mean(np.abs(pred-preds[-1]),axis=-1)
     static_g.append(float(gen_delta[stable].mean())); static_t.append(float(target_delta[stable].mean())); static_err.append(float(np.abs(gen_delta[stable]-target_delta[stable]).mean()))
   preds.append(pred); prev=pred
  cdir=outdir/'clips'/f'clip_{ci:02d}'; cdir.mkdir(parents=True,exist_ok=True); sheet.save(cdir/'contact_sheet.png')
  gifframes=[Image.fromarray(np.clip(p*255,0,255).astype(np.uint8)) for p in preds]
  gifframes[0].save(cdir/'sequence_preview.gif',save_all=True,append_images=gifframes[1:],duration=83,loop=0,optimize=True)
  row={'clip_index':ci,'frames':len(preds),'objects':int(nobj),'image_metrics':{'mae_mean':float(np.mean([v['mae'] for v in fmetrics])),'psnr_db_mean':float(np.mean([v['psnr_db'] for v in fmetrics])),'ssim_mean':float(np.mean([v['ssim'] for v in fmetrics]))},'temporal_metrics':{'stable_region_generated_delta_mean':float(np.mean(static_g)) if static_g else None,'stable_region_target_delta_mean':float(np.mean(static_t)) if static_t else None,'stable_region_delta_abs_error_mean':float(np.mean(static_err)) if static_err else None},'per_frame':fmetrics}
  rows.append(row); print(json.dumps(row),flush=True)
 summary={'phase':'P4-D3','status':'PASS' if len(rows)==clips and all(x['frames']==24 for x in rows) else 'FAIL','training_performed':True,'clips_requested':clips,'clips_evaluated':len(rows),'frames_generated':sum(x['frames'] for x in rows),'resolution':[SIZE,SIZE],'evaluation_mode':'autoregressive: previous generated RGB frame is supplied to the next frame','clips':rows,'limitations':['Four fixed synthetic MOVi-A validation clips only.','Teacher-forced previous target frames are used during training; inference is autoregressive, so exposure mismatch is possible.','No text prompts, reference photographs, or real-world video evaluation.']}
 (outdir/'p4d3_results.json').write_text(json.dumps(summary,indent=2)); (outdir/'P4D3_REPORT.md').write_text('# P4-D3 Temporal-Conditioning Pilot\n\n'+json.dumps(summary,indent=2)+'\n')
 return summary

def main():
 p=argparse.ArgumentParser(); p.add_argument('--checkpoint',type=Path,required=True); p.add_argument('--output-dir',type=Path,required=True); p.add_argument('--train-clips',type=int,default=256); p.add_argument('--validation-clips',type=int,default=32); p.add_argument('--epochs',type=int,default=12); p.add_argument('--batch-size',type=int,default=8); p.add_argument('--seed',type=int,required=True); p.add_argument('--eval-clips',type=int,default=4); a=p.parse_args()
 if not a.checkpoint.is_file(): p.error('frozen P4-C5 checkpoint missing')
 seed_all(a.seed); a.output_dir.mkdir(parents=True,exist_ok=True)
 pool=tfds.load('movi_a/128x128',split=f'train[:{a.train_clips+a.validation_clips}]',data_dir='gs://kubric-public/tfds',shuffle_files=False)
 train_ds=pool.take(a.train_clips); val_ds=pool.skip(a.train_clips).take(a.validation_clips)
 c4.VOCABS=c4.build_vocabs(train_ds,a.train_clips)
 old_channels=base.INPUT_CHANNELS+3+sum(len(c4.VOCABS[f])+1 for f in c4.FIELDS)
 base.INPUT_CHANNELS=old_channels+3
 print(json.dumps({'seed':a.seed,'train_clips':a.train_clips,'validation_clips':a.validation_clips,'appearance_channels':old_channels,'temporal_channels':3,'total_input_channels':base.INPUT_CHANNELS,'epochs':a.epochs}),flush=True)
 model=base.make_model(); frozen=tf.keras.models.load_model(a.checkpoint,compile=False); copy_weights_expand_input(model,frozen,old_channels)
 model.compile(optimizer=tf.keras.optimizers.AdamW(learning_rate=5e-5,weight_decay=1e-5),loss=c5.ssim_detail_loss,metrics=[tf.keras.metrics.MeanAbsoluteError(name='mae')])
 train=data_for(train_ds,a.batch_size,shuffle=True,repeat=True); val=data_for(val_ds,a.batch_size)
 callbacks=[tf.keras.callbacks.CSVLogger(str(a.output_dir/'training_history.csv')),tf.keras.callbacks.ModelCheckpoint(str(a.output_dir/'best_model.keras'),monitor='val_mae',mode='min',save_best_only=True),tf.keras.callbacks.EarlyStopping(monitor='val_mae',mode='min',patience=2,restore_best_weights=True),tf.keras.callbacks.TerminateOnNaN()]
 steps=int(np.ceil(a.train_clips*24/a.batch_size)); valsteps=int(np.ceil(a.validation_clips*24/a.batch_size)); t0=time.time()
 hist=model.fit(train,epochs=a.epochs,steps_per_epoch=steps,validation_data=val,validation_steps=valsteps,callbacks=callbacks,verbose=2)
 best=a.output_dir/'best_model.keras'; model=tf.keras.models.load_model(best,compile=False)
 testpool=tfds.load('movi_a/128x128',split='validation[:4]',data_dir='gs://kubric-public/tfds',shuffle_files=False)
 summary=evaluate_sequences(model,testpool,a.output_dir,a.eval_clips)
 summary['training']={'seed':a.seed,'epochs_requested':a.epochs,'epochs_completed':len(hist.history.get('loss',[])),'batch_size':a.batch_size,'learning_rate':5e-5,'optimizer':'AdamW','initialization':'P4-C5 seed 20261231; first convolution input kernel zero-padded for previous-RGB channels','loss':'L1 + 0.1 gradient L1 + 0.15 (1 - mean SSIM)','elapsed_seconds':round(time.time()-t0,2),'checkpoint_sha256':hashlib.sha256(a.checkpoint.read_bytes()).hexdigest()}
 summary['architecture']={'input_channels':base.INPUT_CHANNELS,'previous_frame_rgb_channels':3,'parameters':int(model.count_params()),'resolution':[SIZE,SIZE]}
 (a.output_dir/'p4d3_results.json').write_text(json.dumps(summary,indent=2)); (a.output_dir/'P4D3_REPORT.md').write_text('# P4-D3 Temporal-Conditioning Pilot\n\n'+json.dumps(summary,indent=2)+'\n')
 print(json.dumps({'status':summary['status'],'seed':a.seed,'frames_generated':summary['frames_generated'],'training':summary['training'],'architecture':summary['architecture']}),flush=True)
if __name__=='__main__': main()
