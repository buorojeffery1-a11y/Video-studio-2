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
import android.content.pm.PackageManager
import java.util.Locale
import javax.microedition.khronos.egl.EGLConfig
import javax.microedition.khronos.opengles.GL10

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
            text = "Read-only device and graphics diagnostics. No AI model is loaded and no GPU benchmark is run."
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
        } ?: "Not declared (will query the actual GL driver below)"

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
                vulkanFeatures.forEach {
                    appendLine("${it.name}: version ${it.version}")
                }
            }
            appendLine()
            appendLine("IMPORTANT")
            appendLine("The next section queries the graphics driver by creating a basic OpenGL ES 2.0 context.")
            appendLine("It does not run a performance benchmark or load an AI model.")
        }

        val details = TextView(this).apply {
            text = baseReport + "\n\nGPU DRIVER PROBE\nWaiting for graphics driver..."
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
                    appendLine("GPU DRIVER PROBE")
                    appendLine("OpenGL ES context: created")
                    appendLine("GL vendor: $vendor")
                    appendLine("GL renderer: $renderer")
                    appendLine("GL version: $version")
                    appendLine("GLSL version: $shading")
                    appendLine("Maximum texture dimension: ${maxTexture[0]}")
                    appendLine("GL error after queries: 0x${error.toString(16).uppercase(Locale.US)}")
                    appendLine()
                    appendLine("This is a capability query only, not a speed or AI compatibility test.")
                }
                runOnUiThread { details.text = baseReport + result }
            }

            override fun onSurfaceChanged(gl: GL10?, width: Int, height: Int) = Unit
            override fun onDrawFrame(gl: GL10?) = Unit
        })
        content.addView(glView, LinearLayout.LayoutParams(16, 16))

        scroll.addView(content)
        setContentView(scroll)
    }
}
