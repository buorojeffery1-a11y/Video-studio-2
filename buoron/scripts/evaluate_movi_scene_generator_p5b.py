#!/usr/bin/env python3
from __future__ import annotations
import argparse, importlib.util, itertools, json
from pathlib import Path
import numpy as np
import tensorflow as tf
import tensorflow_datasets as tfds
ROOT=Path(__file__).resolve().parents[2]
spec=importlib.util.spec_from_file_location("p5b",ROOT/"buoron/scripts/train_movi_scene_generator_p5b.py")
p5b=importlib.util.module_from_spec(spec); spec.loader.exec_module(p5b)
def metrics(model, xs, ys):
    vals=[]
    for x,y in zip(xs,ys):
        p=model(tf.convert_to_tensor(x[None,...]),training=False)
        vals.append({"mae":float(tf.reduce_mean(tf.abs(y-p[0]))),"psnr_db":float(tf.image.psnr(y[None,...],p,max_val=1.)[0]),"ssim":float(tf.image.ssim(y[None,...],p,max_val=1.,filter_size=7)[0])})
    return vals
def main():
    a=argparse.ArgumentParser(); a.add_argument('--checkpoint',type=Path,required=True); a.add_argument('--p5b-model',type=Path,required=True); a.add_argument('--output-dir',type=Path,required=True); a.add_argument('--test-clips',type=int,default=4); z=a.parse_args()
    if z.test_clips!=4: raise SystemExit('This audit is intentionally fixed to the original four held-out clips.')
    tf.config.threading.set_intra_op_parallelism_threads(2); tf.config.threading.set_inter_op_parallelism_threads(2)
    old=tf.keras.models.load_model(z.checkpoint,compile=False); model=tf.keras.models.load_model(z.p5b_model,compile=False)
    ds=tfds.load('movi_a/128x128',split='validation[:4]',data_dir='gs://kubric-public/tfds',shuffle_files=False)
    samples=list(tfds.as_numpy(ds)); prompts=[p5b.prompt(s) for s in samples]
    xs=[]; ys=[]
    for s,v in zip(samples,prompts):
        pairs=list(p5b.clip_frames(s,v))
        if len(pairs)!=24: raise ValueError(f'Expected 24 frames per clip, got {len(pairs)}')
        # Evaluate one deterministic representative frame per clip? Keep all 24, then aggregate clip-level metrics.
        xs.append(np.stack([q[0] for q in pairs])); ys.append(np.stack([q[1] for q in pairs]))
    def eval_by_clip(m, xclips, base_only=False):
        out=[]
        for xc,yc in zip(xclips,ys):
            if base_only: xc=xc[:,:,:,:p5b.BASE]
            pred=m(tf.convert_to_tensor(xc),training=False)
            out.append({"frames":len(yc),"mae":float(tf.reduce_mean(tf.abs(yc-pred))),"psnr_db":float(tf.reduce_mean(tf.image.psnr(yc,pred,max_val=1.))),"ssim":float(tf.reduce_mean(tf.image.ssim(yc,pred,max_val=1.,filter_size=7)))})
        return out
    baseline=eval_by_clip(old,xs,True); matched=eval_by_clip(model,xs)
    derangements=[p for p in itertools.permutations(range(4)) if all(p[i]!=i for i in range(4))]
    shuffle_runs=[]
    for perm in derangements:
        xperm=[]
        for i in range(4):
            text=prompts[perm[i]]
            textmap=np.broadcast_to(text[None,None,:],(p5b.SIZE,p5b.SIZE,len(p5b.WORDS)))
            xperm.append(np.concatenate([xs[i][:,:,:,:p5b.BASE],np.broadcast_to(textmap,(24,p5b.SIZE,p5b.SIZE,len(p5b.WORDS)))],axis=-1).astype('float32'))
        shuffle_runs.append({"permutation":list(perm),"per_clip":eval_by_clip(model,xperm)})
    def avg(records):
        return {k:float(np.mean([r[k] for r in records])) for k in ('mae','psnr_db','ssim')}
    shuffled_per_clip=[]
    for i in range(4): shuffled_per_clip.append({k:float(np.mean([run['per_clip'][i][k] for run in shuffle_runs])) for k in ('mae','psnr_db','ssim')})
    result={"phase":"P5-B corrected evaluation audit","status":"COMPLETED","training_performed":False,"held_out_clips":4,"frames_per_clip":24,"derangement_count":len(derangements),"baseline_per_clip":baseline,"matched_per_clip":matched,"shuffled_mean_per_clip":shuffled_per_clip,"baseline_overall":avg(baseline),"matched_overall":avg(matched),"shuffled_overall":avg(shuffled_per_clip),"all_shuffled_permutations":shuffle_runs,"note":"All nine derangements of four prompts were tested; no clip retained its own prompt in any shuffled condition. The trained P5-B model and frozen P4-C5 baseline were loaded unchanged."}
    z.output_dir.mkdir(parents=True,exist_ok=True); (z.output_dir/'p5b_corrected_eval.json').write_text(json.dumps(result,indent=2)); (z.output_dir/'P5B_CORRECTED_EVAL.md').write_text('# P5-B Corrected Evaluation Audit\n\n'+json.dumps(result,indent=2)+'\n'); print(json.dumps(result,indent=2))
if __name__=='__main__': main()
