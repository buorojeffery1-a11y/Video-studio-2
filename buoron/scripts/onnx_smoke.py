#!/usr/bin/env python3
"""Create a deterministic BUORON checkpoint, export ONNX, and verify parity."""
from __future__ import annotations
import subprocess, sys
from pathlib import Path
import numpy as np
import onnx
import onnxruntime as ort
import torch
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from buoron_core import BuoronTinyMotion

def main() -> None:
    artifacts = ROOT / "artifacts"
    artifacts.mkdir(parents=True, exist_ok=True)
    checkpoint_path = artifacts / "buoron_tiny_motion_smoke.pt"
    model_path = artifacts / "buoron_tiny_motion.onnx"
    torch.manual_seed(20261207)
    model = BuoronTinyMotion().cpu().eval()
    torch.save({"model": model.state_dict(), "size": 64, "architecture": "BuoronTinyMotion-v0.1"}, checkpoint_path)
    subprocess.run([sys.executable, str(ROOT / "scripts" / "export_onnx.py"), str(checkpoint_path), "--output", str(model_path), "--size", "64"], check=True)
    onnx.checker.check_model(onnx.load(str(model_path)))
    session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(20261207)
    worst_error = 0.0
    for batch, height, width in [(1, 64, 64), (1, 80, 96), (2, 64, 80)]:
        image = rng.random((batch, 3, height, width), dtype=np.float32)
        time_value = rng.random((batch, 1), dtype=np.float32)
        with torch.no_grad():
            expected = model(torch.from_numpy(image), torch.from_numpy(time_value))[0].numpy()
        actual = session.run(["generated_frame"], {"source_image": image, "time_fraction": time_value})[0]
        error = float(np.max(np.abs(expected - actual)))
        worst_error = max(worst_error, error)
        print(f"shape={image.shape} max_abs_error={error:.8g}")
        if not np.allclose(expected, actual, rtol=1e-4, atol=2e-4):
            raise SystemExit(f"ONNX parity failed for shape {image.shape}: {error}")
    print(f"BUORON_ONNX_EXPORT_AND_PARITY_PASS worst_max_abs_error={worst_error:.8g}")
    print(f"MODEL={model_path} bytes={model_path.stat().st_size}")

if __name__ == "__main__":
    main()
