# Video Studio — Android engine

The Android project contains two separate applications:

- `:app` — read-only device/GPU diagnostic app. It does not run AI models.
- `:studio` — the first Video Studio app shell, designed to stay lightweight on Android 8.0+ devices and tested first on the OPPO CPH2321 / Android 12 target.

## Studio app, milestone 0.1.0

- Native Android home screen with a simple project entry point.
- Uses Android's system document picker to select a local video. It does not request broad storage access and does not upload the selected file.
- No AI model, API key, GPU workload, account sign-in, or Supabase connection is used in this milestone.
- The New project action is a placeholder until the editing timeline is implemented.

## Build

Open `engine/android/` in Android Studio, or use the GitHub Actions workflow `Android Engine Diagnostic APK` to build both APKs in the cloud. The Studio APK is at `studio/build/outputs/apk/debug/studio-debug.apk`.

Requirements: Android SDK Platform 35, JDK 17, Android Gradle Plugin 8.7.3, Gradle 8.9-compatible environment.

## Device compatibility approach

Keep the interface native and lightweight, use Android's Storage Access Framework for media selection, and avoid loading large media or AI models into memory. Video decoding/editing and any on-device inference will be added only after separate compatibility tests. The presence of Vulkan alone does not prove that a video-generation backend will run.
