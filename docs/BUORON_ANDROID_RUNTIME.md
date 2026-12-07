# BUORON Android runtime compatibility notes

Reviewed: 2026-12-07

## Initial choice

Use ONNX Runtime Android CPU execution as the first correctness baseline after exporting a trained BUORON checkpoint. ONNX Runtime's official mobile guide lists Android Java/C/C++ support and CPU as the default; it also describes XNNPACK and NNAPI as optional Android execution providers. Start with the full Android package during development, then consider a custom reduced package only after the model's required operators are known.

Official references:
- Mobile deployment: https://onnxruntime.ai/docs/tutorials/mobile/
- Android package/build: https://onnxruntime.ai/docs/build/android.html
- NNAPI provider: https://onnxruntime.ai/docs/execution-providers/NNAPI-ExecutionProvider.html
- Execution provider overview: https://onnxruntime.ai/docs/execution-providers/

## Important operator caveat

BUORON TinyMotion currently uses PyTorch grid_sample to warp the source image. The documented NNAPI supported-operator list does not include GridSample. Therefore, do not assume the full model will execute on an NNAPI accelerator: that operation may remain on the ONNX Runtime CPU path or cause a partition/fallback depending on runtime version and graph. Verify the exported graph and actual device logs.

The first goal is numerical correctness on CPU. If CPU inference is too slow, evaluate one change at a time:
1. Move image warping outside the ONNX graph and implement it with a separately tested Android/Vulkan path.
2. Replace grid sampling with a deployment-friendly operator decomposition only if it preserves numerical parity.
3. Evaluate NNAPI/XNNPACK on the exact OPPO device and record which graph nodes run on each provider.
4. Implement custom Vulkan kernels only for operators proven to be bottlenecks.

## Device-specific caution

Android 12 meets the documented Android 8.1+ baseline for NNAPI, but this does not guarantee that the Dimensity 700 exposes a useful GPU/NPU driver for every operation. Provider availability and actual node placement must be measured on the phone. The previous Vulkan shader tests do not prove ONNX Runtime can use Mali-G57 for this model.

## Performance record to collect

- ONNX Runtime version and enabled providers.
- Model file size and operator list.
- CPU-only latency for one 64x64 frame.
- NNAPI/XNNPACK latency and provider assignment.
- Peak process memory and temperature trend.
- Numerical difference versus PyTorch output.
- Whether repeated inference remains stable.
