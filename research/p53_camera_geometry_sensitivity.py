"""Controlled camera-versus-geometry projection sensitivity audit.

Validation-only diagnostic. Applies small, symmetric perturbations to camera
pose/intrinsics and object geometry independently, then compares projected
box residual changes against an unchanged baseline. Sensitivity is not a causal
attribution and does not establish which source is actually incorrect.
"""
from __future__ import annotations
import argparse, json
from pathlib import Path
from typing import Any
import numpy as np
import tensorflow_datasets as tfds
from research.p53_multi_clip_box_residual_audit import (
    DATA_DIR, DATASETS, CLIP_INDICES, as_rows, box_metrics,
)
from research.p53_camera_projection_candidate import project_world_points_candidate

ANGLE = np.deg2rad(1.0)
INTRINSIC_SCALE = 0.01
GEOMETRY_SCALE = 0.01
TRANSLATION_FRACTION = 0.01
EPS = 1e-9


def quaternion_multiply(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    aw, ax, ay, az = a; bw, bx, by, bz = b
    return np.asarray([
        aw*bw-ax*bx-ay*by-az*bz,
        aw*bx+ax*bw+ay*bz-az*by,
        aw*by-ax*bz+ay*bw+az*bx,
        aw*bz+ax*by-ay*bx+az*bw,
    ], dtype=np.float64)


def axis_angle_quaternion(axis: int, angle: float) -> np.ndarray:
    q = np.zeros(4, dtype=np.float64)
    q[0] = np.cos(angle/2); q[axis+1] = np.sin(angle/2)
    return q


def project_box(corners, position, quaternion, focal, sensor, height, width):
    points, valid = project_world_points_candidate(
        corners, position, quaternion, focal, sensor, height, width
    )
    if not bool(np.all(valid)):
        return None
    raw = np.asarray([points[:,0].min(), points[:,1].min(),
                      points[:,0].max(), points[:,1].max()], dtype=np.float64)
    return raw, np.clip(raw, 0.0, 1.0)


def box_diagonal(corners: np.ndarray) -> float:
    extent = np.ptp(np.asarray(corners, dtype=np.float64), axis=0)
    return max(float(np.linalg.norm(extent)), EPS)


def perturbations(corners, position, quaternion, focal, sensor):
    """Return independent perturbations with documented fixed magnitudes."""
    diag = box_diagonal(corners)
    out = {}
    for axis, label in enumerate(('x','y','z')):
        delta = np.zeros(3); delta[axis] = diag * TRANSLATION_FRACTION
        out[f'camera_position_{label}_plus'] = ('camera', position+delta, quaternion, focal, corners)
        out[f'camera_position_{label}_minus'] = ('camera', position-delta, quaternion, focal, corners)
        rot = axis_angle_quaternion(axis, ANGLE)
        out[f'camera_rotation_{label}_plus'] = ('camera', position, quaternion_multiply(quaternion, rot), focal, corners)
        out[f'camera_rotation_{label}_minus'] = ('camera', position, quaternion_multiply(quaternion, axis_angle_quaternion(axis, -ANGLE)), focal, corners)
        shift = np.zeros(3); shift[axis] = diag * TRANSLATION_FRACTION
        out[f'geometry_translation_{label}_plus'] = ('geometry', position, quaternion, focal, corners+shift)
        out[f'geometry_translation_{label}_minus'] = ('geometry', position, quaternion, focal, corners-shift)
    out['focal_plus_1pct'] = ('camera_intrinsic', position, quaternion, focal*(1+INTRINSIC_SCALE), corners)
    out['focal_minus_1pct'] = ('camera_intrinsic', position, quaternion, focal*(1-INTRINSIC_SCALE), corners)
    out['geometry_scale_plus_1pct'] = ('geometry', position, quaternion, focal, corners.mean(axis=0)+(corners-corners.mean(axis=0))*(1+GEOMETRY_SCALE))
    out['geometry_scale_minus_1pct'] = ('geometry', position, quaternion, focal, corners.mean(axis=0)+(corners-corners.mean(axis=0))*(1-GEOMETRY_SCALE))
    return out


def summarize(values):
    a=np.asarray(values,dtype=np.float64)
    if not len(a): return {'count':0,'mean':None,'median':None,'p95':None}
    return {'count':int(len(a)),'mean':float(a.mean()),'median':float(np.median(a)),
            'p95':float(np.percentile(a,95))}


def audit_dataset(name: str) -> dict[str, Any]:
    builder=tfds.builder(name,data_dir=DATA_DIR)
    if 'validation' not in builder.info.splits: raise ValueError(f'{name} has no validation split')
    ds=builder.as_dataset(split='validation',shuffle_files=False,
        read_config=tfds.ReadConfig(shuffle_seed=0))
    records=[]; per_clip=[]
    for clip_index in CLIP_INDICES:
        selected=list(tfds.as_numpy(ds.skip(clip_index).take(1)))
        if not selected: raise ValueError(f'{name}: missing validation clip {clip_index}')
        sample=selected[0]; video=np.asarray(sample['video']); frames,height,width=video.shape[:3]
        camera,instances=sample['camera'],sample['instances']
        positions=np.asarray(camera['positions'],dtype=np.float64)
        quats=np.asarray(camera['quaternions'],dtype=np.float64)
        focal=float(np.asarray(camera['focal_length'])); sensor=float(np.asarray(camera['sensor_width']))
        boxes3d=np.asarray(instances['bboxes_3d'],dtype=np.float64)
        native_boxes=as_rows(instances['bboxes']); native_frames=as_rows(instances['bbox_frames'])
        if boxes3d.shape != (len(native_boxes),frames,8,3) or len(native_frames)!=len(native_boxes):
            raise ValueError(f'{name} clip {clip_index}: incompatible native/3D box shapes')
        clip_records=[]
        for track,(box_row,frame_row) in enumerate(zip(native_boxes,native_frames)):
            if box_row.ndim!=2 or box_row.shape[1]!=4 or frame_row.ndim!=1 or len(box_row)!=len(frame_row):
                raise ValueError(f'{name} clip {clip_index}: malformed annotation row {track}')
            for native,frame_value in zip(box_row,frame_row):
                frame=int(frame_value)
                if frame<0 or frame>=frames or not np.isfinite(native).all() or np.any(native<0) or np.any(native>1):
                    raise ValueError('invalid native validation annotation')
                corners=boxes3d[track,frame]; pos=positions[frame]; quat=quats[frame]
                baseline=project_box(corners,pos,quat,focal,sensor,height,width)
                if baseline is None: raise RuntimeError(f'invalid baseline projection {name}/{clip_index}/{track}/{frame}')
                raw,clipped=baseline
                base=box_metrics(clipped,native)['box_mae']
                deltas={'camera_pose':[],'camera_intrinsic':[],'object_geometry':[]}
                invalid=[]
                for label,(kind,p,q,f,c) in perturbations(corners,pos,quat,focal,sensor).items():
                    projected=project_box(c,p,q,f,sensor,height,width)
                    if projected is None:
                        invalid.append(label); continue
                    err=box_metrics(projected[1],native)['box_mae']
                    kind_key = {'camera':'camera_pose', 'camera_intrinsic':'camera_intrinsic', 'geometry':'object_geometry'}[kind]
                    deltas[kind_key].append(err-base)
                row={'track':track,'frame':frame,'baseline_clipped_box_mae':base,
                     'baseline_raw_box_mae':box_metrics(raw,native)['box_mae'],
                     'camera_pose_abs_delta_mean':float(np.mean(np.abs(deltas['camera_pose']))) if deltas['camera_pose'] else None,
                     'camera_intrinsic_abs_delta_mean':float(np.mean(np.abs(deltas['camera_intrinsic']))) if deltas['camera_intrinsic'] else None,
                     'object_geometry_abs_delta_mean':float(np.mean(np.abs(deltas['object_geometry']))) if deltas['object_geometry'] else None,
                     'camera_pose_signed_delta_mean':float(np.mean(deltas['camera_pose'])) if deltas['camera_pose'] else None,
                     'camera_intrinsic_signed_delta_mean':float(np.mean(deltas['camera_intrinsic'])) if deltas['camera_intrinsic'] else None,
                     'object_geometry_signed_delta_mean':float(np.mean(deltas['object_geometry'])) if deltas['object_geometry'] else None,
                     'valid_perturbations':sum(map(len,deltas.values())), 'invalid_perturbations':invalid}
                clip_records.append(row); records.append(row)
        per_clip.append({'clip_index':clip_index,'matched_pairs':len(clip_records),
          'baseline_clipped_box_mae':summarize([r['baseline_clipped_box_mae'] for r in clip_records]),
          'camera_pose_abs_delta':summarize([r['camera_pose_abs_delta_mean'] for r in clip_records if r['camera_pose_abs_delta_mean'] is not None]),
          'camera_intrinsic_abs_delta':summarize([r['camera_intrinsic_abs_delta_mean'] for r in clip_records if r['camera_intrinsic_abs_delta_mean'] is not None]),
          'object_geometry_abs_delta':summarize([r['object_geometry_abs_delta_mean'] for r in clip_records if r['object_geometry_abs_delta_mean'] is not None])})
    def group(key): return summarize([r[key] for r in records if r[key] is not None])
    return {'dataset':name,'split':'validation','clips_audited':len(per_clip),'matched_pairs':len(records),
      'baseline_clipped_box_mae':group('baseline_clipped_box_mae'),
      'camera_pose_abs_error_change':group('camera_pose_abs_delta_mean'),
      'camera_intrinsic_abs_error_change':group('camera_intrinsic_abs_delta_mean'),
      'object_geometry_abs_error_change':group('object_geometry_abs_delta_mean'),
      'camera_pose_signed_error_change':group('camera_pose_signed_delta_mean'),
      'camera_intrinsic_signed_error_change':group('camera_intrinsic_signed_delta_mean'),
      'object_geometry_signed_error_change':group('object_geometry_signed_delta_mean'),
      'per_clip':per_clip}


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--output',type=Path,required=True); args=p.parse_args()
    result={'phase':'5.3.30','purpose':'controlled sensitivity comparison of camera pose/intrinsics versus object geometry',
      'perturbation_protocol':{'camera_position':'plus/minus 1% of current 3D box diagonal per world axis',
        'camera_rotation':'plus/minus 1 degree around each camera-local axis',
        'focal_length':'plus/minus 1%', 'object_geometry_translation':'plus/minus 1% of current 3D box diagonal per world axis',
        'object_geometry_scale':'plus/minus 1% around 3D box centroid',
        'metric':'absolute and signed change in clipped box MAE relative to unperturbed baseline'},
      'datasets':[audit_dataset(n) for n in DATASETS],
      'training_performed':False,'model_loaded_or_created':False,'optimizer_created':False,
      'checkpoint_written':False,'test_split_accessed':False,'shared_projection_modified':False,
      'interpretation':'Sensitivity only. Larger response to a perturbation family does not prove that family is the source of baseline error. Perturbation magnitudes are controlled diagnostics, not estimates of actual dataset parameter error.'}
    args.output.parent.mkdir(parents=True,exist_ok=True); args.output.write_text(json.dumps(result,indent=2),encoding='utf-8'); print(json.dumps(result,indent=2))
if __name__=='__main__': main()
