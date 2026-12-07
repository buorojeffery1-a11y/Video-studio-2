# Video Studio mobile video-engine research

Last reviewed: 2026-12-07

## Goal and non-negotiable constraints

Build a Video Studio-owned native Android video-generation engine that performs inference on the user's phone. Internet may be used to research, fetch source code, and download model packs. Once the required model files are installed, generation should run locally without a hosted inference API or paid GPU server.

The website, Supabase project, and current Android Studio shell are separate product layers. Do not replace or modify them while testing the engine. Keep generation isolated behind a native engine interface.

The target device is OPPO CPH2321: MediaTek MT6833V/ZA (Dimensity 700), Mali-G57 MC2, Android 12, 64-bit ARM. Reported Vulkan 1.1 support is only a starting clue. We still need to verify the actual Vulkan loader, physical device, compute queue, required shader features, allocation limits, and sustained thermal behaviour.

## Decision

Proceed with a staged feasibility programme, not a blind port of a large model. Research proves that some phones can run text-to-video locally; it does not prove that this particular Dimensity 700 phone can run the same model. We will test progressively and stop if the device becomes unstable or overheats.

## Research catalogue

### 1. Saient Android — closest complete reference

- Repository: https://github.com/SaientAI/saient
- Pipeline notes: https://github.com/SaientAI/saient/blob/main/docs/VIDEO_PIPELINE.md
- Demonstrates Wan2.1 T2V 1.3B on-device on a Samsung Galaxy S24 (SM-S921B), Android 16. The project reports that generation continues with Wi-Fi and mobile data disabled after model files are installed.
- The app downloads model files separately into private storage rather than baking them into the APK.
- Its video path is a separate native binary based on a pinned fork of leejet/stable-diffusion.cpp; the app coordinates the native process and model files.
- Documented engineering techniques include CPU text encoding, Vulkan GPU diffusion, CPU VAE decoding, disk-backed weights, VAE tiling, and memory-aware execution.
- The documented model pack is approximately 4.73 GB. This is storage size, not a promise that peak RAM use is 4.73 GB.
- Hardware warning: the public demonstration is on a flagship Galaxy S24, not a Dimensity 700. Do not infer compatibility with the OPPO from this demo.
- Licensing warning: during this review the app repository did not expose a clear root licence for all app-specific code. Do not copy Saient app code until its licence and relevant file headers are checked. Its documentation identifies the companion backend as a pinned stable-diffusion.cpp fork; verify the exact commit, patches, notices and model terms before reuse.

### 2. Saient Quartz — native runtime reference

- Repository: https://github.com/SaientAI/saient-quartz
- Licence shown by repository: MIT.
- Rust runtime with Android ARM64 build instructions and optional Vulkan backend; supports GGUF inference and image-generation components.
- Important distinction: Quartz proper and the Saient Wan video binary are separate codebases. Do not describe Quartz alone as the complete shipped Wan video engine.
- The repository README describes a native Rust Wan2.1 implementation and a numerical parity harness, but also reports that its current unfused implementation is far slower than the C++/GPU reference (a reported five-frame test took about 639 seconds on an RTX 5060 Ti). This is useful research, not a ready-to-adopt fast mobile video backend.
- Candidate lessons: ARM64 build pipeline, quantized tensor handling, Vulkan backend structure, memory planning, model parsing and correctness testing.

### 3. MOVD — mobile diffusion optimisation research

- Repository: https://github.com/eai-lab/MOVD
- Paper: https://openaccess.thecvf.com/content/WACV2026/papers/Kim_Mobile-Oriented_Video_Diffusion_Enabling_Text-to-Video_Generation_on_Mobile_Devices_Without_WACV_2026_paper.pdf
- Repository licence: MIT.
- Techniques described in the paper/repository:
  - Linear Proportional Leap (LPL): reduce denoising work with a leap-based schedule.
  - Temporal Dimension Token Merging (TDTM): merge consecutive temporal tokens to reduce attention computation.
  - Concurrent Inference with Dynamic Loading (CI-DL): split a large model into segments and dynamically load them to fit limited memory.
- Important limitation: the published repository instructions target iPhone 15 Pro or newer, iOS 18+, Xcode and Apple MLPackage conversion. It is not an Android/MediaTek drop-in engine.
- Candidate lessons: algorithmic optimisation ideas and model-segment loading strategy. Porting requires independent Android implementation and validation; the MIT licence applies to repository code, not automatically to upstream model weights.

### 4. MobileWan — advanced mobile video research

- Repository: https://github.com/Qualcomm-AI-research/MobileWan
- Project page: https://qualcomm-ai-research.github.io/MobileWan/
- Repository licence: BSD-3-Clause-Clear (check individual source headers and checkpoint terms).
- Research adapts Wan2.2-5B with recurrent/chunk-wise generation, constant-memory attention, causal linear attention, attention-head pruning, and sampling-step distillation.
- The project page reports a demonstration on Snapdragon 8 Gen 6. This is Qualcomm-specific evidence, not proof of support on MediaTek Dimensity 700.
- The public sampler currently expects Python/PyTorch and a CUDA-oriented environment in its setup instructions. It is a research reference, not a ready Android ARM/Vulkan package.
- Candidate lessons: temporal chunking, attention memory control, model surgery and distillation. Reuse must respect BSD conditions and separately verified model/checkpoint terms.

### 5. Wan2.1 — model architecture and weights

- Repository: https://github.com/Wan-Video/Wan2.1
- The repository code is published under Apache-2.0. Model checkpoint terms must be reviewed separately; a repository licence does not automatically grant identical rights for every checkpoint, tokenizer, encoder or third-party component.
- It is the model family used by the Saient mobile demonstration. Use it as a model-architecture reference, not as proof that full-size weights fit the target phone.

### 6. stable-diffusion.cpp — native C/C++ inference reference

- Repository: https://github.com/leejet/stable-diffusion.cpp
- MIT-licensed upstream project (verify exact fork commit and notices before importing).
- Saient's documented Wan video companion is based on a pinned fork of this codebase.
- Candidate lessons: native C/C++ inference, ggml tensor execution, Vulkan integration and Android cross-compilation. A fork's patches and model-specific additions still need their own review.

## What is reusable versus what must be treated separately

1. **Application code:** Android screens, project management, file picking, downloads and playback. This is our own Video Studio code.
2. **Inference runtime:** native C++/Rust engine, tensor operators, Vulkan dispatch, CPU kernels and memory management. Check code licence and notices.
3. **Model architecture:** network layers, schedulers, tokenisers, VAE and attention mechanisms. Implementations may have separate code licences.
4. **Model weights:** checkpoints, text encoders, VAE files and tokenisers. Each download has its own licence and acceptable-use terms; never assume the repository's code licence covers them.
5. **Research techniques:** ideas can guide our design, but a paper is not a ready-to-run Android binary. Check paper/code licences and reproduce results carefully.

## Proposed Video Studio architecture

- Android app/UI: Kotlin, native project picker, prompt editor, model manager, generation queue, preview and export.
- Engine boundary: a small JNI interface with explicit operations such as device capabilities, model-pack validation, load/unload, generate, cancel and progress reporting.
- Native backend: initially evaluate a C++ Vulkan path because the nearest complete video reference uses a C++/ggml-derived backend. Keep the backend replaceable; do not bind the app permanently to one research project.
- Model manager: downloadable versioned model packs, resumable downloads, free-space checks, SHA-256 verification, licence metadata, and atomic install.
- Memory manager: staged loading, CPU/GPU split where supported, tiled VAE decode, bounded frame count and resolution, cancellation and cleanup.
- Video pipeline: prompt/text encoder -> denoising/inference -> VAE decode -> frame assembly -> MP4 encode. Keep the encoder/export stage separate from model inference.
- Offline guarantee: after the selected model pack and required runtime assets are installed, inference must not call a remote generation endpoint. Optional online model updates are separate from inference.

## Hardware qualification gates

Do these in order. Do not skip ahead to downloading the full multi-gigabyte model pack.

1. **Loader and device discovery:** confirm the actual Vulkan loader, physical GPU name, API version, extensions and memory properties.
2. **Compute queue:** verify a queue with compute capability and successfully create/destroy a logical device.
3. **Shader smoke test:** compile and dispatch a tiny compute shader; read back and validate its output.
4. **Memory and thermal test:** measure safe buffer allocations, available app memory, sustained load and temperature behaviour. Stop on repeated crashes, thermal warnings or instability.
5. **Native runtime microbenchmark:** benchmark small tensor operations and memory transfers; compare CPU and GPU paths.
6. **Tiny model component:** only after prior gates pass, test a small text/image component or reduced model piece with checksums and known outputs.
7. **Short low-resolution video test:** only after measured memory and thermal headroom, attempt a very short clip at conservative resolution/frame count.
8. **Quality and speed evaluation:** record time, peak memory, temperature, battery use, output correctness and repeatability.

The diagnostic APK currently contains a Vulkan capability probe, but it has not yet been confirmed installed and run successfully on the user's phone. The probe only enumerates devices/queues and attempts logical-device creation; it does not dispatch a shader, load model weights, benchmark inference or generate video.

## Current implementation status

- Existing web app and Supabase connection are to be preserved.
- Native Android Studio shell exists with local video import and preview playback.
- Local video import/preview is not a timeline editor and is not AI generation.
- A separate diagnostic Android app exists.
- Vulkan probe source was committed in commit 76dd6778b204cb5682bb3beaea023f326f7b171c. Build run: https://github.com/buorojeffery1-a11y/Video-studio-2/actions/runs/47771185218. Build completion and APK installation still require verification.
- No model pack has been downloaded for this target phone; no local video generation has been proven on it.

## Immediate next engineering tasks

1. Verify the GitHub Actions run for the Vulkan diagnostic APK and download the artifact only if the workflow succeeded.
2. Install the diagnostic APK on the OPPO and collect the full report.
3. If the device exposes a compute queue, add a tiny shader-dispatch test and readback validation.
4. Record measured limits and decide whether to pursue Vulkan, CPU-only fallback, a smaller model, or a hybrid strategy.
5. Only then choose a model pack and plan a controlled download.

## Safety, privacy and cost

- No paid generation APIs, no cloud GPU inference and no API-credit consumption for these tests.
- Do not download multi-gigabyte weights without explicit user approval after compatibility evidence.
- Do not root the phone, unlock its bootloader or disable Android safety controls.
- Keep original user videos local unless the user explicitly chooses upload.
- Avoid long generation tests on an older mid-range phone; monitor heat, battery and stability.
