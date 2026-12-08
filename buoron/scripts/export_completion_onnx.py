#!/usr/bin/env python3
"""Export trained BUORIN completion checkpoint and verify ONNX Runtime parity."""
from __future__ import annotations
import argparse, sys
from pathlib import Path
import numpy as np
import torch
import onnx
import onnxruntime as ort
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from buoron_core import BuorinTinyMotionCompletion

class FrameOnly(torch.nn.Module):
    def __init__(self, model):
        super().__init__(); self.model = model
    def forward(self, source_image, time_fraction):
        frame, _, _ = self.model(source_image, time_fraction)
        return frame

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--size',type=int,default=64)
    a=p.parse_args()
    if a.size < 32 or a.size % 8: p.error('size must be >=32 and divisible by 8')
    ckpt=torch.load(a.checkpoint,map_location='cpu',weights_only=True)
    if ckpt.get('architecture') != 'BuorinTinyMotionCompletion-v0.1':
        raise ValueError('Checkpoint is not BuorinTinyMotionCompletion-v0.1')
    if int(ckpt.get('size',-1)) != a.size:
        raise ValueError(f"Checkpoint size {ckpt.get('size')} does not match requested {a.size}")
    model=BuorinTinyMotionCompletion().eval(); model.load_state_dict(ckpt['model'])
    wrapped=FrameOnly(model).eval()
    torch.manual_seed(20261210)
    image=torch.rand(1,3,a.size,a.size,dtype=torch.float32)
    time=torch.tensor([[0.5]],dtype=torch.float32)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    torch.onnx.export(wrapped,(image,time),str(a.output),opset_version=17,
      input_names=['source_image','time_fraction'],output_names=['generated_frame'],
      do_constant_folding=True,dynamo=False)
    graph=onnx.load(str(a.output)); onnx.checker.check_model(graph)
    session=ort.InferenceSession(str(a.output),providers=['CPUExecutionProvider'])
    max_error=0.0
    for t in (0.0,0.25,0.5,1.0):
      t_tensor=torch.tensor([[t]],dtype=torch.float32)
      with torch.inference_mode(): expected=wrapped(image,t_tensor).numpy()
      actual=session.run(['generated_frame'],{'source_image':image.numpy(),'time_fraction':t_tensor.numpy()})[0]
      if actual.shape != expected.shape: raise AssertionError(f'Output shape mismatch: {actual.shape} vs {expected.shape}')
      error=float(np.max(np.abs(actual-expected))); max_error=max(max_error,error)
      print(f't={t:.2f}: max_abs_error={error:.8f}')
      if not np.allclose(actual,expected,rtol=1e-4,atol=1e-4):
        raise AssertionError(f'ONNX/PyTorch mismatch at t={t}: max_abs_error={error}')
    print(f'ONNX export verified: {a.output} ({a.output.stat().st_size} bytes), max_abs_error={max_error:.8f}')

if __name__=='__main__': main()
