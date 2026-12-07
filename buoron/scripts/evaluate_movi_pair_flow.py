#!/usr/bin/env python3
"""Evaluate BUORIN predicted backward flow against MOVi-A annotations."""
from __future__ import annotations
import argparse,json,sys
from pathlib import Path
import numpy as np,torch
from PIL import Image
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT/'src'))
from buoron_core.model import BuorinPairFlow

def image_tensor(path,size):
 im=Image.open(path).convert('RGB').resize((size,size),Image.Resampling.BILINEAR)
 return torch.from_numpy(np.asarray(im,dtype=np.float32).copy()).permute(2,0,1)/255.0

def evaluate(root,checkpoint,size,device):
 ck=torch.load(checkpoint,map_location='cpu',weights_only=True); bound=float(ck.get('max_displacement',0.45))
 model=BuorinPairFlow(max_displacement=bound).to(device).eval(); model.load_state_dict(ck['model'])
 epe=[]; zero=[]; photo=[]; valid_total=0; pairs=0
 with torch.inference_mode():
  for clip in sorted(p for p in root.iterdir() if p.is_dir()):
   annp=root/f'{clip.name}_annotations.npz';
   if not annp.exists(): continue
   frames=sorted(p for p in clip.iterdir() if p.suffix.lower() in {'.jpg','.jpeg','.png','.webp'})
   with np.load(annp) as ann: flow=np.asarray(ann['backward_flow'],dtype=np.float32)
   for i in range(1,min(len(frames),len(flow))):
    gt=np.stack((flow[i,...,1]*2/(size-1),flow[i,...,0]*2/(size-1)),axis=0)
    valid=np.isfinite(gt).all(0)&(np.max(np.abs(gt),axis=0)<=bound)
    if valid.sum()==0: continue
    src=image_tensor(frames[i-1],size).unsqueeze(0).to(device); dst=image_tensor(frames[i],size).unsqueeze(0).to(device)
    pred=model(src,dst); pred=pred[0].cpu().numpy()
    diff=np.sqrt(np.square(pred-gt).sum(0)); base=np.sqrt(np.square(gt).sum(0))
    epe.extend(diff[valid].tolist()); zero.extend(base[valid].tolist())
    photo.append(float((src-dst).abs().mean())); valid_total+=int(valid.sum()); pairs+=1
 if not epe: raise ValueError(f'No valid annotated pairs in {root}')
 model_epe=float(np.mean(epe)); zero_epe=float(np.mean(zero))
 return {'split':root.name,'checkpoint':checkpoint.name,'model_input':'source_and_target_frames','adjacent_pairs':pairs,'valid_pixels':valid_total,'flow_epe_normalized':model_epe,'zero_flow_baseline_epe_normalized':zero_epe,'flow_epe_improvement_percent':(zero_epe-model_epe)/max(zero_epe,1e-12)*100.0,'mean_adjacent_frame_mae':float(np.mean(photo)),'interpretation':'Two-frame backward-flow estimation against MOVi-A labels; target frame is an input, so this is not one-image future generation.'}
def main():
 p=argparse.ArgumentParser(); p.add_argument('--data-dir',type=Path,required=True); p.add_argument('--checkpoint',type=Path,required=True); p.add_argument('--output',type=Path,required=True); p.add_argument('--size',type=int,default=64); p.add_argument('--device',choices=['cpu','cuda'],default='cpu'); a=p.parse_args()
 d=torch.device('cuda' if a.device=='cuda' and torch.cuda.is_available() else 'cpu'); result=evaluate(a.data_dir,a.checkpoint,a.size,d); a.output.parent.mkdir(parents=True,exist_ok=True); a.output.write_text(json.dumps(result,indent=2)+'\n'); print(json.dumps(result,indent=2))
if __name__=='__main__': main()
