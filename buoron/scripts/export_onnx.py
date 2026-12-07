#!/usr/bin/env python3
"""Export a trained BUORON TinyMotion checkpoint to ONNX for Android evaluation."""
import argparse, sys
from pathlib import Path
import torch
from torch import nn
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from buoron_core import BuoronTinyMotion  # noqa: E402

class FrameOnly(nn.Module):
    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model
    def forward(self, image, time):
        frame, _, _ = self.model(image, time)
        return frame

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--output", type=Path, default=Path("buoron_tiny_motion.onnx"))
    parser.add_argument("--size", type=int, default=64)
    args = parser.parse_args()
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model = BuoronTinyMotion().eval()
    model.load_state_dict(checkpoint["model"])
    wrapper = FrameOnly(model).eval()
    image = torch.zeros(1, 3, args.size, args.size)
    time = torch.ones(1, 1) * 0.5
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(wrapper, (image, time), args.output,
        input_names=["source_image", "time_fraction"], output_names=["generated_frame"],
        dynamic_axes={"source_image": {0: "batch", 2: "height", 3: "width"},
                      "time_fraction": {0: "batch"},
                      "generated_frame": {0: "batch", 2: "height", 3: "width"}},
        opset_version=17, do_constant_folding=True, dynamo=False)
    print(f"Exported {args.output}; verify numerical parity and Android operator support before deployment.")

if __name__ == "__main__":
    main()
