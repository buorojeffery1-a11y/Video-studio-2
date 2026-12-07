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
            text = "On-device model speed test"
            textSize = 18f
            setTextColor(Color.rgb(35, 45, 43))
            setPadding(0, 8, 0, 18)
        })
        page.addView(TextView(this).apply {
            text = "This test loads the BUORIN ONNX model and benchmarks local 64 × 64 CPU inference using 1, 2 and 4 CPU threads. It runs warm-up passes, then measures repeated runs. No internet connection is used and it does not generate a finished video."
            textSize = 15f
            setTextColor(Color.DKGRAY)
        })
        runButton = Button(this).apply {
            text = "Run BUORIN phone benchmark"
            isAllCaps = false
            setOnClickListener { runPhoneTest() }
        }
        page.addView(runButton, LinearLayout.LayoutParams(
            ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT
        ).apply { topMargin = 28 })
        status = TextView(this).apply {
            text = "Ready. Press the button to benchmark BUORIN on this phone."
            textSize = 15f
            setTextColor(Color.rgb(35, 45, 43))
            setPadding(0, 22, 0, 0)
        }
        page.addView(status)
        setContentView(scroll)
    }

    private fun runPhoneTest() {
        runButton.isEnabled = false
        status.text = "Loading BUORIN and measuring CPU inference. Keep the app open…"
        worker.execute {
            val resultText = try {
                val modelBytes = assets.open("buoron_tiny_motion.onnx").use { it.readBytes() }
                val env = OrtEnvironment.getEnvironment()
                val image = FloatArray(3 * 64 * 64) { 0.0f }
                val time = floatArrayOf(0.5f)
                OnnxTensor.createTensor(
                    env, FloatBuffer.wrap(image), longArrayOf(1, 3, 64, 64)
                ).use { imageTensor ->
                    OnnxTensor.createTensor(
                        env, FloatBuffer.wrap(time), longArrayOf(1, 1)
                    ).use { timeTensor ->
                        val inputs = mapOf(
                            "source_image" to imageTensor,
                            "time_fraction" to timeTensor
                        )
                        val reports = mutableListOf<String>()
                        for (threadCount in listOf(1, 2, 4)) {
                            val options = OrtSession.SessionOptions()
                            try {
                                options.setIntraOpNumThreads(threadCount)
                                options.setInterOpNumThreads(1)
                                env.createSession(modelBytes, options).use { session ->
                                    repeat(2) { session.run(inputs).use { } }
                                    val samples = LongArray(10)
                                    var outputShape = ""
                                    repeat(samples.size) { index ->
                                        val start = System.nanoTime()
                                        session.run(inputs).use { outputs ->
                                            val output = outputs[0] as OnnxTensor
                                            outputShape = output.info.shape.joinToString(" × ")
                                        }
                                        samples[index] = System.nanoTime() - start
                                    }
                                    val sortedMs = samples.map { it / 1_000_000.0 }.sorted()
                                    val median = (sortedMs[4] + sortedMs[5]) / 2.0
                                    val p95 = sortedMs[ceil(sortedMs.size * 0.95).toInt() - 1]
                                    reports.add(
                                        "${threadCount} thread(s): median ${String.format(Locale.US, "%.2f", median)} ms, p95 ${String.format(Locale.US, "%.2f", p95)} ms"
                                    )
                                    if (threadCount == 1) {
                                        reports.add("Output tensor: $outputShape")
                                    }
                                }
                            } finally {
                                options.close()
                            }
                        }
                        "BENCHMARK COMPLETE ✓\n\n${reports.joinToString("\n")}\n\n10 measured runs per setting after 2 warm-ups. Compare medians: lower is faster. Results are specific to this phone and current thermal/battery conditions.\n\nRuntime: ONNX Runtime CPU\nInput: 64 × 64 RGB"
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
