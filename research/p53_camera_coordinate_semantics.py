"""Phase 5.3.34: verify Kubric camera-to-world semantics and intrinsic matrix."""
from __future__ import annotations
import argparse,json
from pathlib import Path
import numpy as np
import tensorflow_datasets as tfds
DATASETS=("movi_c/128x128","movi_e/128x128")
DATA_DIR="gs://kubric-public/tfds"
EPS=1e-8

def quat_wxyz_matrix(q):
 q=np.asarray(q,dtype=np.float64)
 if q.shape!=(4,) or not np.isfinite(q).all() or np.linalg.norm(q)<EPS: raise ValueError("invalid WXYZ quaternion")
 w,x,y,z=q/np.linalg.norm(q)
 return np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],[2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],[2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])

def kubric_intrinsics(focal,sensor,height,width):
 if min(float(focal),float(sensor),int(height),int(width))<=0: raise ValueError("intrinsic inputs must be positive")
 fx=float(focal)/float(sensor); fy=fx*float(height)/float(width)
 return np.array([[fx,0.,-.5],[0.,-fy,-.5],[0.,0.,-1.]],dtype=np.float64)

def camera_to_world_matrix(position,quaternion):
 r=quat_wxyz_matrix(quaternion); t=np.asarray(position,dtype=np.float64)
 if t.shape!=(3,) or not np.isfinite(t).all(): raise ValueError("invalid camera position")
 out=np.eye(4); out[:3,:3]=r; out[:3,3]=t
 return out

def project_via_homogeneous(points_world,T,K):
 p=np.asarray(points_world,dtype=np.float64)
 ph=np.concatenate([p,np.ones((*p.shape[:-1],1))],axis=-1)
 world_to_camera=np.linalg.inv(T)
 pc=ph @ world_to_camera.T
 projected=pc[...,:3] @ K.T
 den=projected[...,2]
 valid=np.isfinite(projected).all(axis=-1)&(den>EPS)
 xy=np.full(projected.shape[:-1]+(2,),np.nan)
 xy[valid]=projected[valid,:2][:,::-1]/den[valid,None]
 return xy,valid,pc[...,:3]

def project_candidate_formula(points,pos,q,focal,sensor,h,w):
 R=quat_wxyz_matrix(q); cam=(np.asarray(points)-np.asarray(pos)) @ R
 depth=-cam[...,2]
 valid=np.isfinite(cam).all(axis=-1)&(depth>EPS)
 sh=float(sensor)*h/w
 xy=np.stack([.5-cam[...,1]/np.where(valid,depth,np.nan)*(float(focal)/sh),.5+cam[...,0]/np.where(valid,depth,np.nan)*(float(focal)/float(sensor))],axis=-1)
 return xy,valid

def audit_clip(sample,name,index):
 video=np.asarray(sample['video']); _,h,w=video.shape[:3]; c=sample['camera']
 pos=np.asarray(c['positions'],dtype=np.float64); qs=np.asarray(c['quaternions'],dtype=np.float64)
 focal=float(np.asarray(c['focal_length'])); sensor=float(np.asarray(c['sensor_width']))
 boxes3=np.asarray(sample['instances']['bboxes_3d'],dtype=np.float64)
 native=list(sample['instances']['bboxes']); frames=list(sample['instances']['bbox_frames'])
 errors=[]; axis_examples=[]; roundtrip=[]; count=0; rejected=0; native_K=None
 if 'K' in sample: native_K=np.asarray(sample['K'],dtype=np.float64)
 elif 'K' in c: native_K=np.asarray(c['K'],dtype=np.float64)
 for fi in range(len(video)):
  T=camera_to_world_matrix(pos[fi],qs[fi]); inv=np.linalg.inv(T)
  ident=inv@T; roundtrip.append(float(np.linalg.norm(ident-np.eye(4),ord='fro')))
  if fi==0:
   basis=np.array([[0.,0.,-2.],[.1,0.,-2.],[0.,.1,-2.]])
   basis_world=basis @ T[:3,:3].T + T[:3,3]
   axis_xy,axis_valid,_=project_via_homogeneous(basis_world,T,kubric_intrinsics(focal,sensor,h,w))
   axis_examples={'optical_axis_projection':axis_xy[0].tolist(),'positive_camera_x_delta_image_x':float(axis_xy[1,1]-axis_xy[0,1]),'positive_camera_y_delta_image_y':float(axis_xy[2,0]-axis_xy[0,0])}
 for oi,(bb,ff) in enumerate(zip(native,frames)):
  for target,frame in zip(np.asarray(bb,dtype=np.float64),np.asarray(ff,dtype=np.int64)):
   if frame<0 or frame>=len(pos) or oi>=len(boxes3): rejected+=1; continue
   T=camera_to_world_matrix(pos[frame],qs[frame]); K=kubric_intrinsics(focal,sensor,h,w)
   a,va,_=project_via_homogeneous(boxes3[oi,frame],T,K)
   b,vb=project_candidate_formula(boxes3[oi,frame],pos[frame],qs[frame],focal,sensor,h,w)
   if not (va.all() and vb.all()): rejected+=1; continue
   delta=float(np.max(np.abs(a-b)))
   errors.append(delta); count+=1
 return {'dataset':name,'clip_index':int(index),'video_shape':list(video.shape),'camera_to_world_roundtrip_max_frobenius':max(roundtrip),'camera_to_world_roundtrip_pass':max(roundtrip)<1e-10,'matrix_vs_candidate_max_abs_normalized_xy_delta':max(errors) if errors else None,'matrix_candidate_pairs':count,'rejected_pairs':rejected,'native_K_present':native_K is not None,'native_K_shape':list(native_K.shape) if native_K is not None else None,'axis_projection_diagnostic':axis_examples}

def audit_dataset(name,n):
 b=tfds.builder(name,data_dir=DATA_DIR)
 if 'validation' not in b.info.splits: raise RuntimeError('validation split unavailable')
 ds=tfds.load(name,split='validation',data_dir=DATA_DIR,download=False,shuffle_files=False)
 rows=[audit_clip(x,name,i) for i,x in enumerate(tfds.as_numpy(ds.take(n)))]
 if len(rows)!=n: raise RuntimeError(f'expected {n} clips; got {len(rows)}')
 return {'dataset':name,'split':'validation','clips_checked':len(rows),'clips_roundtrip_pass':sum(x['camera_to_world_roundtrip_pass'] for x in rows),'total_matrix_candidate_pairs':sum(x['matrix_candidate_pairs'] for x in rows),'max_matrix_candidate_delta':max((x['matrix_vs_candidate_max_abs_normalized_xy_delta'] or 0) for x in rows),'native_K_clips':sum(x['native_K_present'] for x in rows),'clips':rows}

def main():
 p=argparse.ArgumentParser(); p.add_argument('--clips',type=int,default=8); p.add_argument('--output',type=Path,required=True); a=p.parse_args()
 if not 2<=a.clips<=16:p.error('--clips must be 2..16')
 ds=[audit_dataset(x,a.clips) for x in DATASETS]
 bad=[(d['dataset'],c['clip_index']) for d in ds for c in d['clips'] if not c['camera_to_world_roundtrip_pass'] or (c['matrix_vs_candidate_max_abs_normalized_xy_delta'] is not None and c['matrix_vs_candidate_max_abs_normalized_xy_delta']>1e-10)]
 result={'phase':'5.3.34','status':'PASS' if not bad else 'REVIEW_REQUIRED','purpose':'read-only comparison of documented Kubric camera-to-world transform and intrinsic K projection against validated candidate formula','datasets':ds,'failures':[{'dataset':d,'clip_index':i} for d,i in bad],'documented_convention':{'extrinsic':'camera-to-world T=[R|t]; world-to-camera is inverse(T)','camera_axes':'positive Y up, positive Z back toward camera, positive X left per MOVi README','intrinsics':'K=[[f/sensor_width,0,-0.5],[0,-f/sensor_height,-0.5],[0,0,-1]] with sensor_height=sensor_width*height/width','projection':'normalized image coordinates obtained by K times camera-space point then homogeneous division'},'interpretation_limits':['The homogeneous-matrix equality check verifies algebraic equivalence, not independent physical camera ground truth.','The README directional description and image-coordinate signs must be interpreted together with Kubric K; this audit records axis projection diagnostics rather than inferring a semantic error from wording alone.','Synthetic Kubric MOVi validation only; no real-world footage or calibration target.','A missing native K field means K was reconstructed from documented focal length, sensor width, and resolution.'],'safety_scope':{'split_accessed':'validation only','training_performed':False,'model_loaded_or_created':False,'optimizer_created':False,'checkpoint_written':False,'test_split_accessed':False,'shared_projection_modified':False,'camera_values_modified':False}}
 a.output.parent.mkdir(parents=True,exist_ok=True); a.output.write_text(json.dumps(result,indent=2)+'\n'); print(json.dumps(result,indent=2))
 if bad: raise SystemExit(1)
if __name__=='__main__':main()
