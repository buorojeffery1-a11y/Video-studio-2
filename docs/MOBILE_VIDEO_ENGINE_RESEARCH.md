# Video Studio mobile video-engine research

## Decision
Use a native, on-device inference architecture inspired by the documented Saient Wan 2.1 mobile pipeline. Video Studio remains its own application and product. Do not copy Saient application code unless an explicit licence is located and its terms are reviewed.

## Upstream findings
Saient documentation describes two separate native processes, a video-generation process based on a pinned fork of stable-diffusion.cpp, Wan 2.1 T2V 1.3B, a CPU/Vulkan split, disk-backed weights, VAE tiling, and a model pack of about 4.73 GB. The documented demonstration is on a Samsung SM-S921B (Galaxy S24), Android 16. This is not evidence that the same model runs on a MediaTek Dimensity 700 device.

Saient repository: https://github.com/SaientAI/saient
Video pipeline documentation: https://github.com/SaientAI/saient/blob/main/docs/VIDEO_PIPELINE.md

The Saient repository root did not expose a LICENSE file during this review. Treat Saient-specific source as not cleared for copying until its licence is confirmed. The video-pipeline documentation identifies leejet/stable-diffusion.cpp as MIT-licensed, but its exact fork, commit, modifications, model weights, and model terms must be reviewed separately before importing code or weights.

## Video Studio implementation plan
1. Query the actual Android Vulkan loader and enumerate physical devices.
2. Check for a Vulkan compute-capable queue and whether a logical device can be created.
3. Only after that passes, build a small compute-shader test and memory-allocation test.
4. Evaluate the inference backend and a minimal model component on this device.
5. Attempt a reduced, quantised video model only if memory and thermal behaviour make it plausible.
6. Integrate generation as an isolated native component; do not change the web app or Supabase backend during hardware qualification.

## Current diagnostic scope
The diagnostic APK reports device details, OpenGL driver details, Vulkan physical-device properties, memory heaps, compute queue family, and logical-device creation. It does not load model weights, dispatch a compute shader, benchmark inference, or generate video.

## Device constraints
Target device: OPPO CPH2321, MediaTek Dimensity 700, Mali-G57 MC2, Android 12, reported Vulkan 1.1 feature. A Vulkan feature declaration alone is not proof that the native Vulkan loader, compute queue, required shader features, memory budget, or model are compatible.

The phone's physical RAM and available RAM must be measured at test time. RAM expansion is not equivalent to physical RAM or GPU memory. Model-pack disk size is not peak runtime memory.

## Safety and cost
The compatibility probe is read-only and does not download models or consume paid API credits. Do not run long generation tests until the small compute test, memory budget and thermal safeguards have passed. No rooting, bootloader changes, or disabling Android safety controls.
