# Wan2.1 local video engine integration

This integration adds a native Android text-to-video path to Video Studio's existing `:studio` app. It does not replace the Next.js web app, the current frame-processing experiment, or the existing generation providers.

## What was ported

- A standalone Android runner that launches the native `sd-cli` executable as a child process.
- CPU text-encoder/VAE plus Vulkan diffusion backend selection.
- Disk-backed model parameters, VRAM caps and tiled VAE decoding.
- Streaming log parsing that recognises carriage-return as well as newline progress output (so no upstream progress patch is required).
- Model file import through Android's document picker, streaming SHA-256 verification, output validation, cancellation and foreground-service ownership.

The runner is an independent Android adapter written for this repository. The Saient repository has no root-level licence covering its app-specific Kotlin/Expo integration, so those app-specific files were not copied. The inference backend is pinned to the MIT-licensed `stable-diffusion.cpp` source in `BACKEND_LOCK.json`; its MIT notice is included here.

## Build the native engine

Run from the repository root on Linux with Android NDK 27.2.12479018, CMake, Vulkan headers, glslang, glslc and SPIR-V headers installed:

```bash
chmod +x scripts/build-wan-android.sh
scripts/build-wan-android.sh
```

The script checks out the pinned upstream source commit and builds the ARM64 Vulkan CLI. It places the executable at:

`engine/android/studio/src/main/jniLibs/arm64-v8a/libquartz-wan.so`

The `.so` suffix is used because Android extracts files packaged under `jniLibs` into `nativeLibraryDir`; the file itself is an executable CLI launched with `ProcessBuilder`, not a JNI library loaded with `System.loadLibrary`.

The `Build Wan Android Engine` GitHub Actions workflow builds the native executable and Studio debug APK as downloadable workflow artifacts. The binary is intentionally not committed to Git.

## Install model files

Model weights are not included and are not downloaded automatically. Obtain the three files from a source whose terms you have reviewed, then use **Install / verify Wan model files** in the Android Studio app. Select the files together; their exact filenames, byte lengths and SHA-256 hashes are checked before installation into app-private storage:

- `wan2.1_t2v_1.3B_Q4_K.gguf` — 816,061,024 bytes
- `umt5-xxl-encoder-Q4_K_M.gguf` — 3,655,145,312 bytes
- `wan_2.1_vae.safetensors` — 253,815,318 bytes

The complete pack is about 4.73 GB, plus temporary storage headroom. Model weights have separate licensing from the MIT inference engine; verify their terms before redistribution or commercial use.

## Initial generation profile

- Text-to-video, 416×240, 8 FPS
- 17 frames by default (about 2.1 seconds); supported range 5–41 frames in increments of four
- 8–20 denoising steps
- Text encoder and VAE on CPU; diffusion transformer on Vulkan
- `--params-backend disk`, `--max-vram cpu=0.20,vulkan0=0.75`, `--vae-tiling`

These are inherited from the documented Wan2.1 mobile profile. They are not proof that the engine is compatible with every Vulkan driver. In particular, Video Studio's Mali-G57 / Dimensity 700 target remains unverified. A successful Vulkan device/queue probe is not enough: generation output must be checked for numerical correctness, memory use and visual quality on the target device.

## Safety and limitations

- No root access and no automatic model download.
- One generation process at a time.
- Generation runs in a foreground service and can be cancelled.
- Model files stay in app-private storage; generated WebM files stay under `files/generated/wan`.
- The current UI is in the native Android `:studio` app. The Next.js browser UI is unchanged; connecting a browser session to this local Android engine is a separate bridge task.
- The engine is experimental. Do not advertise local generation as supported on a device until the full model has passed GPU correctness, memory and output tests there.
