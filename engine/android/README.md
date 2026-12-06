# Video Studio Engine — Android diagnostic app

This is the first native Android foundation for the standalone engine. It is deliberately limited to **read-only device diagnostics**.

## What it reports

- Manufacturer, model, Android version and SDK level
- SoC model/hardware identifiers when exposed by Android
- Supported CPU ABIs
- Total and currently available system RAM
- OpenGL ES version
- Vulkan hardware level/version features declared by Android

## What it does NOT do

- It does not load or run an AI model.
- It does not initialise a Vulkan/OpenGL rendering workload.
- It does not download model files or access the network.
- It does not change phone settings, request elevated permissions, or run in the background.

A listed Vulkan feature is only a capability declaration. It is not a GPU performance test and does not guarantee compatibility with Wan, MNN, stable-diffusion.cpp or any other inference backend.

## Build

Open this `android/` folder in Android Studio (or use a local Android SDK + Gradle installation) and build the `app` module. This initial scaffold does not include a Gradle wrapper.

Requirements:
- Android Studio with Android SDK Platform 35
- JDK 17
- Android Gradle Plugin 8.7.3 / Gradle 8.9-compatible environment

Install the debug APK on the target phone and open **Video Studio Engine Check**. No model download is needed.

## Next step

Compare the reported SoC/GPU/ABI/Vulkan information with the exact backend's supported requirements. Do not download or run a video model until that compatibility review is complete.
