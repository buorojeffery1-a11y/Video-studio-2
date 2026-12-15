"""Cross-dataset consistency analysis for Phase 5.3.30 sensitivity results.

Runs the unchanged Phase 5.3.30 validation sensitivity audit, then compares
per-clip camera-pose, camera-intrinsic, and object-geometry sensitivity across
MOVi-C and MOVi-E. Bootstrap resampling is at the clip level (not pair level).
This is descriptive validation, not causal attribution or real-world validation.
"""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
from research.p53_camera_geometry_sensitivity import audit_dataset
from research.p53_multi_clip_box_residual_audit import DATASETS

METRICS = {
 'camera_pose':'camera_pose_abs_delta',
 'camera_intrinsic':'camera_intrinsic_abs_delta',
 'object_geometry':'object_geometry_abs_delta',
}


def clip_value(clip, key):
    block=clip.get(key,{})
    value=block.get('mean')
    return None if value is None else float(value)


def bootstrap_mean_ci(values, rng, iterations=10000):
    x=np.asarray(values,dtype=np.float64)
    if len(x)==0: return {'mean':None,'ci95_low':None,'ci95_high':None,'clips':0}
    if len(x)==1: return {'mean':float(x[0]),'ci95_low':None,'ci95_high':None,'clips':1}
    draws=rng.choice(x,size=(iterations,len(x)),replace=True).mean(axis=1)
    return {'mean':float(x.mean()),'ci95_low':float(np.quantile(draws,.025)),
            'ci95_high':float(np.quantile(draws,.975)),'clips':int(len(x))}


def dataset_analysis(dataset, rng):
    clips=dataset['per_clip']; values={k:[] for k in METRICS}; rankings=[]
    for clip in clips:
        row={'clip_index':clip['clip_index'],'matched_pairs':clip['matched_pairs']}
        for key,field in METRICS.items():
            value=clip_value(clip,field); row[key]=value
            if value is not None: values[key].append(value)
        valid={k:v for k,v in row.items() if k in METRICS and v is not None}
        ranking=sorted(valid,key=valid.get,reverse=True)
        row['sensitivity_ranking_high_to_low']=ranking
        row['camera_pose_largest']=bool(ranking and ranking[0]=='camera_pose')
        rankings.append(row)
    summaries={k:bootstrap_mean_ci(v,rng) for k,v in values.items()}
    counts={k:sum(1 for r in rankings if r['sensitivity_ranking_high_to_low'] and r['sensitivity_ranking_high_to_low'][0]==k) for k in METRICS}
    return {'dataset':dataset['dataset'],'clips':len(clips),'matched_pairs':dataset['matched_pairs'],
      'clip_level_sensitivity':summaries,'largest_sensitivity_clip_counts':counts,
      'per_clip':rankings}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--seed',type=int,default=53031)
    args=p.parse_args(); rng=np.random.default_rng(args.seed)
    raw=[audit_dataset(name) for name in DATASETS]
    analyses=[dataset_analysis(d,rng) for d in raw]
    combined={k:[] for k in METRICS}
    for d in analyses:
        for clip in d['per_clip']:
            for k in METRICS:
                if clip[k] is not None: combined[k].append(clip[k])
    pooled={k:bootstrap_mean_ci(v,rng) for k,v in combined.items()}
    all_rows=[r for d in analyses for r in d['per_clip']]
    pooled_counts={k:sum(1 for r in all_rows if r['sensitivity_ranking_high_to_low'] and r['sensitivity_ranking_high_to_low'][0]==k) for k in METRICS}
    result={'phase':'5.3.31','purpose':'cross-dataset consistency check of controlled perturbation sensitivity',
      'resampling_unit':'validation clip; not object-frame pair',
      'bootstrap':{'iterations':10000,'seed':args.seed,'interval':'percentile 95% interval; descriptive with only eight clips per dataset'},
      'datasets':analyses,'pooled_clip_level_sensitivity':pooled,
      'largest_sensitivity_clip_counts_pooled':pooled_counts,
      'interpretation':'A repeated ranking across clips and datasets supports descriptive consistency only. The two datasets are synthetic Kubric validation datasets; results do not establish real-world accuracy, identify the true source of projection error, or prove causal camera/geometry faults.',
      'training_performed':False,'model_loaded_or_created':False,'optimizer_created':False,
      'checkpoint_written':False,'test_split_accessed':False,'shared_projection_modified':False}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result,indent=2))
if __name__=='__main__': main()
