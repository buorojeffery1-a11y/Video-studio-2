# Video Studio Engine

This directory is the isolated development area for Video Studio's future standalone Android generation engine.

## Current milestone

**Milestone 0: safe device capability discovery.** The Android app in `android/` is a small, offline diagnostic shell. It reports Android build information, memory availability, supported ABIs, OpenGL ES version and Vulkan features declared by the device. It does not create a GPU context, benchmark the GPU, download models, or generate video.

## Architecture direction

- Keep the existing Next.js web application unchanged.
- Build the native Android engine as a separate Android application/module.
- Investigate a locally executing inference backend only after device compatibility is known.
- Keep model weights out of Git; models must be downloaded separately only after licence, storage and hardware checks.
- Treat Wan/other video diffusion models as experimental until they have been tested on the exact device.

## Safety and scope

- No root access, bootloader changes, system-file modifications or background generation.
- No paid APIs, automatic purchases or API keys in the Android app.
- Do not attempt large model downloads or generation during the diagnostic milestone.
- The diagnostic output is informational; advertised Vulkan features do not prove that a particular model/backend will run correctly or quickly.

See [Android engine setup](android/README.md).
