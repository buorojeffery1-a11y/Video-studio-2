package com.videostudio.engine

import android.app.Activity
import android.app.ActivityManager
import android.os.Build
import android.os.Bundle
import android.view.Gravity
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.TextView
import android.opengl.GLES20
import android.opengl.GLSurfaceView
import java.util.Locale
import javax.microedition.khronos.egl.EGLConfig
import javax.microedition.khronos.opengles.GL10

class MainActivity : Activity() {
    private external fun nativeVulkanReport(): String

    private fun runVulkanProbe(): String = try {
        System.loadLibrary("vulkan_probe")
        nativeVulkanReport()
    } catch (error: Throwable) {
        "VULKAN NATIVE PROBE\nCould not load or run native probe: ${error.javaClass.simpleName}: ${error.message ?: "no details"}"
    }

    private fun runMicroInference(): String = try {
        val tokens = assets.open("micro_model.txt").bufferedReader().use { it.readText() }
            .trim().split(Regex("\\s+")).map { it.toFloat() }
        var p = 0
        val inputSize = tokens[p++].toInt()
        val hiddenSize = tokens[p++].toInt()
        val outputSize = tokens[p++].toInt()
        require(inputSize == 4 && hiddenSize == 4 && outputSize == 2) { "Unexpected model shape" }
        val expectedCount = 3 + inputSize * hiddenSize + hiddenSize + outputSize * hiddenSize + outputSize
        require(tokens.size == expectedCount) { "Weight file length mismatch" }
        val w1 = tokens.subList(p, p + inputSize * hiddenSize).also { p += inputSize * hiddenSize }
        val b1 = tokens.subList(p, p + hiddenSize).also { p += hiddenSize }
        val w2 = tokens.subList(p, p + outputSize * hiddenSize).also { p += outputSize * hiddenSize }
        val b2 = tokens.subList(p, p + outputSize)
        val input = floatArrayOf(0.2f, -0.4f, 0.6f, 0.8f)
        val started = System.nanoTime()
        val hidden = FloatArray(hiddenSize) { h ->
            var sum = b1[h]
            for (i in 0 until inputSize) sum += input[i] * w1[h * inputSize + i]
            maxOf(0f, sum)
        }
        val output = FloatArray(outputSize) { o ->
            var sum = b2[o]
            for (h in 0 until hiddenSize) sum += hidden[h] * w2[o * hiddenSize + h]
            sum
        }
        val elapsedMs = (System.nanoTime() - started) / 1_000_000.0
        val passed = kotlin.math.abs(output[0] - 8.9f) < 0.0001f && kotlin.math.abs(output[1] - 10.2f) < 0.0001f
        "TINY MODEL CPU INFERENCE: ${if (passed) "PASS" else "FAIL"}\nModel weights loaded from app asset: ${tokens.size} values\nNetwork: 4 -> 4 (ReLU) -> 2\nOutput: ${output[0]}, ${output[1]}\nExpected: 8.9, 10.2\nForward-pass time: ${String.format(Locale.US, "%.3f", elapsedMs)} ms"
    } catch (error: Throwable) {
        "TINY MODEL CPU INFERENCE: FAIL\n${error.javaClass.simpleName}: ${error.message ?: "no details"}"
    }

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
            text = "Read-only device diagnostics. No AI model is loaded and no video generation is run."
            textSize = 14f
            setPadding(0, 16, 0, 24)
        }
        content.addView(intro)

        val am = getSystemService(ACTIVITY_SERVICE) as ActivityManager
        val memory = ActivityManager.MemoryInfo()
        am.getMemoryInfo(memory)
        val features = packageManager.systemAvailableFeatures
        val vulkanFeatures = features.filter {
            it.name?.startsWith("android.hardware.vulkan") == true
        }.sortedBy { it.name }
        val glFeature = features.firstOrNull { it.name == "android.hardware.opengles" }
        val glDeclared = glFeature?.version?.let { version ->
            "${version ushr 16}.${version and 0xffff}"
        } ?: "Not declared (actual driver queried below)"
        val socModel = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
            Build.SOC_MODEL.takeIf { it.isNotBlank() } ?: "Not exposed by Android"
        } else "Not exposed on this Android version"
        val socManufacturer = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
            Build.SOC_MANUFACTURER.takeIf { it.isNotBlank() } ?: "Not exposed by Android"
        } else "Not exposed on this Android version"

        val baseReport = buildString {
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
            appendLine("OpenGL ES declared: $glDeclared")
            if (vulkanFeatures.isEmpty()) {
                appendLine("Vulkan: no Vulkan hardware feature declared by Android")
            } else {
                vulkanFeatures.forEach { appendLine("${it.name}: version ${it.version}") }
            }
            appendLine()
            appendLine("Native Vulkan probe checks the real driver, physical device and compute queue.")
            appendLine("It does not load model weights, dispatch AI shaders or benchmark generation.")
        }
        val details = TextView(this).apply {
            text = baseReport
            textSize = 15f
            setTextIsSelectable(true)
            setPadding(0, 8, 0, 8)
        }
        content.addView(details)

        val glView = GLSurfaceView(this)
        glView.setEGLContextClientVersion(2)
        glView.setRenderer(object : GLSurfaceView.Renderer {
            override fun onSurfaceCreated(gl: GL10?, config: EGLConfig?) {
                val vendor = GLES20.glGetString(GLES20.GL_VENDOR) ?: "Unavailable"
                val renderer = GLES20.glGetString(GLES20.GL_RENDERER) ?: "Unavailable"
                val version = GLES20.glGetString(GLES20.GL_VERSION) ?: "Unavailable"
                val shading = GLES20.glGetString(GLES20.GL_SHADING_LANGUAGE_VERSION) ?: "Unavailable"
                val maxTexture = IntArray(1)
                GLES20.glGetIntegerv(GLES20.GL_MAX_TEXTURE_SIZE, maxTexture, 0)
                val error = GLES20.glGetError()
                val result = buildString {
                    appendLine()
                    appendLine("OPENGL DRIVER PROBE")
                    appendLine("OpenGL ES context: created")
                    appendLine("GL vendor: $vendor")
                    appendLine("GL renderer: $renderer")
                    appendLine("GL version: $version")
                    appendLine("GLSL version: $shading")
                    appendLine("Maximum texture dimension: ${maxTexture[0]}")
                    appendLine("GL error after queries: 0x${error.toString(16).uppercase(Locale.US)}")
                }
                runOnUiThread { details.append(result) }
            }
            override fun onSurfaceChanged(gl: GL10?, width: Int, height: Int) = Unit
            override fun onDrawFrame(gl: GL10?) = Unit
        })
        content.addView(glView, LinearLayout.LayoutParams(16, 16))
        scroll.addView(content)
        setContentView(scroll)

        Thread {
            val inference = runMicroInference()
            runOnUiThread { details.append("\n\n$inference") }
            val result = runVulkanProbe()
            runOnUiThread { details.append("\n\n$result") }
        }.start()
    }
}
