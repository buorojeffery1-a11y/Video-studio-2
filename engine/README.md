# Video Studio Engine

This directory is the isolated development area for Video Studio's standalone Android generation engine.

## Current milestones

- Device diagnostics and a lightweight native Studio shell are retained.
- An experimental Wan2.1 text-to-video runner is integrated into the `:studio` Android app.
- The native ARM64 Vulkan CLI is built from a pinned MIT-licensed upstream source by `scripts/build-wan-android.sh`; the compiled binary is a CI artifact, not a committed binary.
- Model weights remain external and are imported explicitly by the user after checking their licence and storage requirements.

## Device compatibility

The integration uses the same general CPU/Vulkan split and disk-backed parameter strategy as the documented Saient Wan2.1 pipeline. It has not been proven on the OPPO CPH2321 / Dimensity 700 / Mali-G57 MC2. Vulkan initialisation alone does not prove that diffusion kernels produce correct results. Treat the engine as experimental until the target device passes inference correctness, memory and output-quality tests.

See [Android engine setup](android/README.md) and [Wan engine integration](wan/README.md).
