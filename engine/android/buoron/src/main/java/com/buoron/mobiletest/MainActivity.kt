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
import java.util.Locale
import java.util.concurrent.Executors
import kotlin.math.ceil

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
            text = "BUORIN"
            textSize = 30f
            setTextColor(Color.rgb(25, 125, 111))
            setTypeface(null, android.graphics.Typeface.BOLD)
        })
        page.addView(TextView(this).apply {
            text = "Completion model on-device test"
            textSize = 18f
            setTextColor(Color.rgb(35, 45, 43))
            setPadding(0, 8, 0, 18)
        })
        page.addView(TextView(this).apply {
            text = "This test loads the trained BUORIN completion-head ONNX model and runs local 64 × 64 CPU inference at time fractions 0.0, 0.25, 0.5 and 1.0. It does not generate a finished video. No internet connection is used."
            textSize = 15f
            setTextColor(Color.DKGRAY)
        })
        runButton = Button(this).apply {
            text = "Run completion model test"
            isAllCaps = false
            setOnClickListener { runPhoneTest() }
        }
        page.addView(runButton, LinearLayout.LayoutParams(
            ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT
        ).apply { topMargin = 28 })
        status = TextView(this).apply {
            text = "Ready. Press the button to test the completion model on this phone."
            textSize = 15f
            setTextColor(Color.rgb(35, 45, 43))
            setPadding(0, 22, 0, 0)
        }
        page.addView(status)
        setContentView(scroll)
    }

    private fun runPhoneTest() {
        runButton.isEnabled = false
        status.text = "Loading the trained completion model and running CPU inference. Keep the app open…"
        worker.execute {
            val resultText = try {
                val modelBytes = assets.open("buoron_tinymotion_completion.onnx").use { it.readBytes() }
                val env = OrtEnvironment.getEnvironment()
                val image = FloatArray(3 * 64 * 64) { 0.0f }
                // A small deterministic test pattern ensures the model receives non-constant input.
                for (y in 0 until 64) for (x in 0 until 64) {
                    val i = y * 64 + x
                    image[i] = x / 63.0f
                    image[4096 + i] = y / 63.0f
                    image[8192 + i] = ((x + y) % 64) / 63.0f
                }
                val reports = mutableListOf<String>()
                val times = listOf(0.0f, 0.25f, 0.5f, 1.0f)
                val options = OrtSession.SessionOptions()
                options.setIntraOpNumThreads(2)
                options.setInterOpNumThreads(1)
                env.createSession(modelBytes, options).use { session ->
                    for (time in times) {
                        OnnxTensor.createTensor(
                            env, FloatBuffer.wrap(image), longArrayOf(1, 3, 64, 64)
                        ).use { imageTensor ->
                            OnnxTensor.createTensor(
                                env, FloatBuffer.wrap(floatArrayOf(time)), longArrayOf(1, 1)
                            ).use { timeTensor ->
                                val inputs = mapOf(
                                    "source_image" to imageTensor,
                                    "time_fraction" to timeTensor
                                )
                                val start = System.nanoTime()
                                session.run(inputs).use { outputs ->
                                    val elapsedMs = (System.nanoTime() - start) / 1_000_000.0
                                    val output = outputs[0].value as Array<Array<Array<FloatArray>>>
                                    val shape = "1 × ${output[0].size} × ${output[0][0].size} × ${output[0][0][0].size}"
                                    val finite = output[0].all { channel ->
                                        channel.all { row -> row.all { it.isFinite() } }
                                    }
                                    if (!finite) error("Model returned non-finite values at t=$time")
                                    reports.add(
                                        "t=${String.format(Locale.US, "%.2f", time)}: " +
                                            "${String.format(Locale.US, "%.1f", elapsedMs)} ms, output $shape"
                                    )
                                }
                            }
                        }
                    }
                }
                options.close()
                "COMPLETION MODEL TEST PASSED ✓\n\n${reports.joinToString("\n")}\n\nModel loaded locally from the app assets. All four outputs were finite."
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
