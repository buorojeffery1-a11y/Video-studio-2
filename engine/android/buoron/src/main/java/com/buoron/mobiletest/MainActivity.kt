package com.buoron.mobiletest

import android.app.Activity
import android.graphics.Color
import android.os.Bundle
import android.view.ViewGroup
import android.widget.Button
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.TextView
import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import java.nio.FloatBuffer
import java.util.concurrent.Executors

class MainActivity : Activity() {
    private val worker = Executors.newSingleThreadExecutor()
    private lateinit var status: TextView
    private lateinit var runButton: Button

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        val page = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(28, 36, 28, 28)
            setBackgroundColor(Color.rgb(248, 248, 243))
        }
        val scroll = ScrollView(this).apply { addView(page) }
        page.addView(TextView(this).apply {
            text = "BUORON"
            textSize = 30f
            setTextColor(Color.rgb(25, 125, 111))
            setTypeface(null, android.graphics.Typeface.BOLD)
        })
        page.addView(TextView(this).apply {
            text = "On-device model runtime test"
            textSize = 18f
            setTextColor(Color.rgb(35, 45, 43))
            setPadding(0, 8, 0, 18)
        })
        page.addView(TextView(this).apply {
            text = "This separate test app checks whether your phone can load the BUORON ONNX model and run a small 64 × 64 inference locally on the CPU. It does not use the internet or generate a finished video."
            textSize = 15f
            setTextColor(Color.DKGRAY)
        })
        runButton = Button(this).apply {
            text = "Run BUORON phone test"
            isAllCaps = false
            setOnClickListener { runPhoneTest() }
        }
        page.addView(runButton, LinearLayout.LayoutParams(
            ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT
        ).apply { topMargin = 28 })
        status = TextView(this).apply {
            text = "Ready. Press the button to load the model and run inference."
            textSize = 15f
            setTextColor(Color.rgb(35, 45, 43))
            setPadding(0, 22, 0, 0)
        }
        page.addView(status)
        setContentView(scroll)
    }

    private fun runPhoneTest() {
        runButton.isEnabled = false
        status.text = "Loading BUORON model and running CPU inference…"
        worker.execute {
            val resultText = try {
                val modelBytes = assets.open("buoron_tiny_motion.onnx").use { it.readBytes() }
                val env = OrtEnvironment.getEnvironment()
                val options = OrtSession.SessionOptions().apply { setIntraOpNumThreads(2) }
                options.use { sessionOptions ->
                    env.createSession(modelBytes, sessionOptions).use { session ->
                        val image = FloatArray(3 * 64 * 64) { 0.0f }
                        val time = floatArrayOf(0.5f)
                        OnnxTensor.createTensor(
                            env, FloatBuffer.wrap(image), longArrayOf(1, 3, 64, 64)
                        ).use { imageTensor ->
                            OnnxTensor.createTensor(
                                env, FloatBuffer.wrap(time), longArrayOf(1, 1)
                            ).use { timeTensor ->
                                val start = System.nanoTime()
                                session.run(mapOf(
                                    "source_image" to imageTensor,
                                    "time_fraction" to timeTensor
                                )).use { outputs ->
                                    val elapsedMs = (System.nanoTime() - start) / 1_000_000.0
                                    val output = outputs[0] as OnnxTensor
                                    val shape = output.info.shape.joinToString(" × ")
                                    "PASS — model loaded and inference completed.\n\nOutput shape: $shape\nInference time: %.2f ms\nRuntime: ONNX Runtime CPU\nInput: 64 × 64 RGB".format(elapsedMs)
                                }
                            }
                        }
                    }
                }
            } catch (error: Throwable) {
                "TEST FAILED\n\n${error.javaClass.simpleName}: ${error.message ?: "No details available"}"
            }
            runOnUiThread {
                status.text = resultText
                runButton.isEnabled = true
            }
        }
    }

    override fun onDestroy() {
        worker.shutdown()
        super.onDestroy()
    }
}
