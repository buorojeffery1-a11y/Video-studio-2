package com.videostudio.engine

import android.app.Activity
import android.app.ActivityManager
import android.os.Build
import android.os.Bundle
import android.view.Gravity
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.TextView
import android.content.pm.PackageManager

class MainActivity : Activity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)

        val scroll = ScrollView(this)
        val content = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(40, 48, 40, 48)
        }

        val title = TextView(this).apply {
            text = "Video Studio Engine Check"
            textSize = 24f
            gravity = Gravity.START
        }
        content.addView(title)

        val intro = TextView(this).apply {
            text = "Read-only device information. No AI model is loaded and no GPU workload is started."
            textSize = 14f
            setPadding(0, 16, 0, 24)
        }
        content.addView(intro)

        val activityManager = getSystemService(ACTIVITY_SERVICE) as ActivityManager
        val memory = ActivityManager.MemoryInfo()
        activityManager.getMemoryInfo(memory)

        val features = packageManager.systemAvailableFeatures
        val vulkanFeatures = features
            .filter { it.name?.startsWith("android.hardware.vulkan") == true }
            .sortedBy { it.name }

        val socModel = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
            Build.SOC_MODEL.takeIf { it.isNotBlank() } ?: "Not exposed by Android"
        } else {
            "Not exposed on this Android version"
        }

        val socManufacturer = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
            Build.SOC_MANUFACTURER.takeIf { it.isNotBlank() } ?: "Not exposed by Android"
        } else {
            "Not exposed on this Android version"
        }

        val glEs = packageManager.systemAvailableFeatures
            .firstOrNull { it.name == PackageManager.FEATURE_OPENGLES }
            ?.version
            ?.let { version ->
                val major = version shr 16
                val minor = version and 0xffff
                "$major.$minor"
            } ?: "Not declared"

        val report = buildString {
            appendLine("DEVICE")
            appendLine("Manufacturer: ${Build.MANUFACTURER}")
            appendLine("Model: ${Build.MODEL}")
            appendLine("Device: ${Build.DEVICE}")
            appendLine("Android: ${Build.VERSION.RELEASE} (SDK ${Build.VERSION.SDK_INT})")
            appendLine()
            appendLine("PROCESSOR")
            appendLine("SoC manufacturer: $socManufacturer")
            appendLine("SoC model: $socModel")
            appendLine("Hardware: ${Build.HARDWARE}")
            appendLine("Board: ${Build.BOARD}")
            appendLine("Supported ABIs: ${Build.SUPPORTED_ABIS.joinToString()}")
            appendLine()
            appendLine("MEMORY")
            appendLine("Total RAM: ${memory.totalMem / (1024 * 1024)} MB")
            appendLine("Available RAM now: ${memory.availMem / (1024 * 1024)} MB")
            appendLine("System reports low memory: ${memory.lowMemory}")
            appendLine()
            appendLine("GRAPHICS CAPABILITY DECLARATIONS")
            appendLine("OpenGL ES: $glEs")
            if (vulkanFeatures.isEmpty()) {
                appendLine("Vulkan: no Vulkan hardware feature declared by Android")
            } else {
                vulkanFeatures.forEach { feature ->
                    appendLine("${feature.name}: version ${feature.version}")
                }
            }
            appendLine()
            appendLine("IMPORTANT")
            appendLine("These are Android-reported capabilities, not a GPU benchmark. A listed Vulkan feature does not guarantee that a video model or inference backend is compatible.")
            appendLine("No model was downloaded or executed.")
        }

        val details = TextView(this).apply {
            text = report
            textSize = 15f
            setTextIsSelectable(true)
            setPadding(0, 8, 0, 8)
        }
        content.addView(details)

        scroll.addView(content)
        setContentView(scroll)
    }
}
