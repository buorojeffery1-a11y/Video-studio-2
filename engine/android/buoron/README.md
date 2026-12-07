# BUORON Engine Test (Android)

A separate, minimal Android app for verifying that BUORON's exported ONNX graph can load and execute locally on a phone using ONNX Runtime's CPU execution provider.

The BUORON ONNX export workflow creates the model and places it at:
src/main/assets/buoron_tiny_motion.onnx

Build with Gradle 8.9+ and Android SDK 35:
gradle -p engine/android :buoron:assembleDebug

## Test scope

- Loads the packaged ONNX model from app assets.
- Runs one 64 × 64 RGB input at time fraction 0.5.
- Reports output tensor shape and inference latency.
- Runs locally; no network permission or hosted inference API is used.

Important: the current CI export uses deterministic randomly initialized weights. This app verifies Android model loading and inference only. It does not establish trained motion quality or finished-video generation. GPU acceleration is not enabled in this first test.
