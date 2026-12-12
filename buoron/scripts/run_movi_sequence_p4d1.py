#!/usr/bin/env python3
"""P4-D1 inference-only temporal baseline on four held-out MOVi-A clips."""
import argparse, importlib.util, json, os, random, sys
from pathlib import Path
import numpy as np
import tensorflow as tf
import tensorflow_datasets as tfds
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]

def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--clips',type=int,default=4)
    p.add_argument('--train-clips',type=int,default=256)
    p.add_argument('--seed',type=int,default=20261231)
    a=p.parse_args()
    if not 1 <= a.clips <= 4: p.error('--clips must be between 1 and 4')
    if not a.checkpoint.is_file(): p.error('checkpoint file not found')
    os.environ['TF_DETERMINISTIC_OPS']='1'
    random.seed(a.seed); np.random.seed(a.seed); tf.keras.utils.set_random_seed(a.seed)
    try:
        tf.config.threading.set_intra_op_parallelism_threads(2)
        tf.config.threading.set_inter_op_parallelism_threads(2)
    except RuntimeError: pass
    a.output_dir.mkdir(parents=True,exist_ok=True)
    (a.output_dir/'clips').mkdir(exist_ok=True)

    c4=load_module(ROOT/'buoron/scripts/train_movi_scene_generator_p4c4.py','p4c4_infer')
    base=c4.base
    # Rebuild category vocabularies from exactly the 256 training clips used in P4-C4/C5.
    train_ds=tfds.load('movi_a/128x128',split='train[:288]',data_dir='gs://kubric-public/tfds',shuffle_files=False)
    c4.VOCABS=c4.build_vocabs(train_ds,a.train_clips)
    expected_channels=base.INPUT_CHANNELS+3+sum(len(c4.VOCABS[f])+1 for f in c4.FIELDS)
    base.INPUT_CHANNELS=expected_channels
    model=base.make_model()
    model=tf.keras.models.load_model(a.checkpoint,compile=False)
    if model.input_shape[-1] != expected_channels:
        raise ValueError(f'Checkpoint expects {model.input_shape[-1]} channels; rebuilt preprocessing gives {expected_channels}')
    print(json.dumps({'checkpoint':str(a.checkpoint),'input_channels':expected_channels,'parameters':int(model.count_params()),'clips':a.clips}),flush=True)

    ds=tfds.load('movi_a/128x128',split=f'validation[:{a.clips}]',data_dir='gs://kubric-public/tfds',shuffle_files=False)
    rows=[]
    for ci,sample in enumerate(tfds.as_numpy(ds)):
        xs,ys,nobj,truncated=c4.prepare_with_appearance(sample)
        xb=np.stack(xs).astype(np.float32)
        yb=np.stack(ys).astype(np.float32)
        pred=model.predict(xb,batch_size=8,verbose=0).astype(np.float32)
        if pred.shape != yb.shape: raise ValueError(f'prediction shape {pred.shape} != target {yb.shape}')
        seg=np.asarray(sample['segmentations'])
        if seg.ndim==4 and seg.shape[-1]==1: seg=seg[...,0]
        segs=np.stack([base.resize_mask(m) for m in seg])
        clipdir=a.output_dir/'clips'/f'clip_{ci:02d}'
        clipdir.mkdir(parents=True,exist_ok=True)
        frame_rows=[]; gif_frames=[]
        for t in range(len(pred)):
            mae=float(np.mean(np.abs(pred[t]-yb[t])))
            psnr=float(tf.image.psnr(yb[t][None,...],pred[t][None,...],max_val=1.0).numpy()[0])
            ssim=float(tf.image.ssim(yb[t][None,...],pred[t][None,...],max_val=1.0).numpy()[0])
            frame_rows.append({'frame':t,'mae':mae,'psnr_db':psnr,'ssim':ssim})
            gen=Image.fromarray(np.clip(pred[t]*255,0,255).astype(np.uint8))
            tgt=Image.fromarray(np.clip(yb[t]*255,0,255).astype(np.uint8))
            # First panel: stable instance-mask palette; then generated and target RGB.
            palette=np.asarray([[220,70,70],[70,180,90],[70,110,220],[220,180,60],[180,80,200],[60,190,190],[230,120,50],[130,130,130],[120,80,50],[210,140,170]],dtype=np.uint8)
            layout=np.zeros((base.SIZE,base.SIZE,3),dtype=np.uint8)
            for slot in range(base.MAX_OBJECTS): layout[xb[t,...,slot]>.5]=palette[slot]
            panel=Image.new('RGB',(base.SIZE*3,base.SIZE+18),'white')
            panel.paste(Image.fromarray(layout),(0,18)); panel.paste(gen,(base.SIZE,18)); panel.paste(tgt,(base.SIZE*2,18))
            dr=ImageDraw.Draw(panel); dr.text((3,2),'Layout',fill='black'); dr.text((base.SIZE+3,2),'Generated',fill='black'); dr.text((base.SIZE*2+3,2),'Target',fill='black')
            panel.save(clipdir/f'frame_{t:02d}.png')
            gif_frames.append(panel)
        # Temporal diagnostics compare generated vs target changes on adjacent frames.
        static_gen=[]; static_target=[]; static_delta_error=[]; repeated_mae=[]
        object_delta_errors=[]; stable_pixel_counts=[]
        for t in range(1,len(pred)):
            same_seg=segs[t]==segs[t-1]
            target_delta=np.mean(np.abs(yb[t]-yb[t-1]),axis=-1)
            stable=same_seg & (target_delta < 0.025)
            if stable.any():
                gd=np.mean(np.abs(pred[t]-pred[t-1]),axis=-1)
                static_gen.append(float(gd[stable].mean()))
                static_target.append(float(target_delta[stable].mean()))
                static_delta_error.append(float(np.abs(gd[stable]-target_delta[stable]).mean()))
                stable_pixel_counts.append(int(stable.sum()))
            repeated_mae.append(float(np.mean(np.abs(pred[t-1]-yb[t]))))
            # Track per-instance mean-colour change only where that ID is visible in both frames.
            ids=set(np.unique(segs[t]).tolist()) & set(np.unique(segs[t-1]).tolist())
            for oid in ids:
                if oid==0: continue
                m0=segs[t-1]==oid; m1=segs[t]==oid
                if m0.sum()<4 or m1.sum()<4: continue
                g0=pred[t-1][m0].mean(axis=0); g1=pred[t][m1].mean(axis=0)
                y0=yb[t-1][m0].mean(axis=0); y1=yb[t][m1].mean(axis=0)
                object_delta_errors.append(float(np.mean(np.abs((g1-g0)-(y1-y0)))))
        # A compact 6x4 contact sheet and a 12fps preview GIF.
        contact=Image.new('RGB',(base.SIZE*3*6,(base.SIZE+18)*4),'white')
        for t,im in enumerate(gif_frames): contact.paste(im,((t%6)*base.SIZE*3,(t//6)*(base.SIZE+18)))
        contact.save(clipdir/'contact_sheet.png')
        gif_frames[0].save(clipdir/'sequence_preview.gif',save_all=True,append_images=gif_frames[1:],duration=83,loop=0,optimize=True)
        row={'clip_index':ci,'frames':len(pred),'object_count':int(nobj),'objects_truncated':int(truncated),
             'image_metrics':{'mae_mean':float(np.mean([x['mae'] for x in frame_rows])),'psnr_db_mean':float(np.mean([x['psnr_db'] for x in frame_rows])),'ssim_mean':float(np.mean([x['ssim'] for x in frame_rows]))},
             'temporal_metrics':{'stable_region_generated_frame_delta_mean':float(np.mean(static_gen)) if static_gen else None,
               'stable_region_target_frame_delta_mean':float(np.mean(static_target)) if static_target else None,
               'stable_region_delta_abs_error_mean':float(np.mean(static_delta_error)) if static_delta_error else None,
               'stable_region_pixel_pairs':int(sum(stable_pixel_counts)),
               'instance_mean_colour_delta_error':float(np.mean(object_delta_errors)) if object_delta_errors else None,
               'repeated_previous_generated_frame_mae':float(np.mean(repeated_mae)) if repeated_mae else None},
             'per_frame':frame_rows}
        rows.append(row)
        print(json.dumps({'clip':ci,'image_metrics':row['image_metrics'],'temporal_metrics':row['temporal_metrics']}),flush=True)
    summary={'phase':'P4-D1','status':'PASS' if len(rows)==a.clips and all(r['frames']==24 for r in rows) else 'FAIL',
      'training_performed':False,'model_created':False,'checkpoint':'P4-C5 SSIM-detail seed 20261231',
      'checkpoint_sha256':__import__('hashlib').sha256(a.checkpoint.read_bytes()).hexdigest(),
      'clips_requested':a.clips,'clips_generated':len(rows),'frames_generated':sum(r['frames'] for r in rows),
      'resolution':[base.SIZE,base.SIZE], 'limitations':['Four synthetic MOVi-A validation clips only.','Frames are generated independently; no temporal state or recurrent conditioning is used.','Metrics are diagnostics, not proof of perceptual or real-world video consistency.']}
    (a.output_dir/'p4d1_results.json').write_text(json.dumps({'summary':summary,'clips':rows},indent=2))
    (a.output_dir/'P4D1_REPORT.md').write_text('# P4-D1 Inference-Only Sequence Baseline\n\n'+json.dumps(summary,indent=2)+'\n\nPer-clip image and temporal diagnostics are in `p4d1_results.json`. Contact sheets and GIF previews are under `clips/`.\n')
    print(json.dumps(summary,indent=2),flush=True)
    if summary['status']!='PASS': raise SystemExit(2)

if __name__=='__main__': main()
