# Video Studio — Android engine

The Android project contains three applications: `:app` (read-only device/GPU diagnostics), `:studio` (the native Video Studio workspace), and `:buoron` (the separate motion-research test app).

## Studio app

The Studio app keeps its local media picker and existing frame-processing experiment. It now also includes an experimental local Wan2.1 text-to-video panel. The panel imports model files through Android's document picker, verifies file sizes and SHA-256, starts a native ARM64 CLI in a foreground service, reports parsed process progress, supports cancellation and previews a generated WebM when the device media player supports it.

The Wan engine binary is not committed. Build it with `scripts/build-wan-android.sh` or run the `Build Wan Android Engine` workflow. Model weights are not bundled; see `engine/wan/README.md`.

## Build

Open `engine/android/` in Android Studio, or use the existing Android workflow to build the diagnostic and Studio APKs. The Wan-specific workflow builds the pinned native engine first, then creates `studio-debug.apk`.

Requirements: Android SDK Platform 35, JDK 17, Android Gradle Plugin 8.7.3, Gradle 8.9-compatible environment. The Wan executable currently targets `arm64-v8a` only.

## Device compatibility

The Wan configuration uses 416×240 output, 8 FPS, CPU text encoder/VAE, Vulkan diffusion, disk-backed parameters and tiled VAE decoding. The OPPO CPH2321 / Dimensity 700 / Mali-G57 MC2 target remains unverified. Do not assume the engine will run correctly simply because the Vulkan diagnostic succeeds.
