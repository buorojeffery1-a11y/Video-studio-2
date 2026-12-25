plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
}

android {
    namespace = "com.videostudio.studio"
    compileSdk = 35

    defaultConfig {
        applicationId = "com.videostudio.studio"
        minSdk = 26
        targetSdk = 35
        versionCode = 2
        versionName = "0.3.0"
        ndk {
            abiFilters += "arm64-v8a"
        }
    }

    packaging {
        jniLibs {
            // The Wan CLI is an executable payload launched with ProcessBuilder.
            useLegacyPackaging = true
        }
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }

    kotlinOptions {
        jvmTarget = "17"
    }
}

dependencies {
    implementation("com.microsoft.onnxruntime:onnxruntime-android:1.20.0")
}
