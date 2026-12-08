package com.videostudio.studio

import android.content.Context
import android.graphics.Bitmap
import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import java.nio.FloatBuffer

/**
 * Runs the experimental BUORIN completion model on one 64x64 RGB frame.
 * This is a frame-level research preview, not a video generator.
 */
object CompletionFrameRunner {
    fun run(context: Context, source: Bitmap, timeFraction: Float): Bitmap {
        val modelBytes = context.assets.open("buoron_tinymotion_completion.onnx").use {
            it.readBytes()
        }
        val environment = OrtEnvironment.getEnvironment()
        val options = OrtSession.SessionOptions().apply {
            setIntraOpNumThreads(2)
            setInterOpNumThreads(1)
        }
        options.use { sessionOptions ->
            environment.createSession(modelBytes, sessionOptions).use { session ->
                val scaled = Bitmap.createScaledBitmap(source, 64, 64, true)
                val input = FloatArray(3 * 64 * 64)
                for (y in 0 until 64) {
                    for (x in 0 until 64) {
                        val pixel = scaled.getPixel(x, y)
                        val index = y * 64 + x
                        input[index] = ColorChannels.red(pixel) / 255f
                        input[4096 + index] = ColorChannels.green(pixel) / 255f
                        input[8192 + index] = ColorChannels.blue(pixel) / 255f
                    }
                }
                if (scaled !== source) scaled.recycle()

                OnnxTensor.createTensor(
                    environment, FloatBuffer.wrap(input), longArrayOf(1, 3, 64, 64)
                ).use { imageTensor ->
                    OnnxTensor.createTensor(
                        environment,
                        FloatBuffer.wrap(floatArrayOf(timeFraction.coerceIn(0f, 1f))),
                        longArrayOf(1, 1)
                    ).use { timeTensor ->
                        session.run(
                            mapOf(
                                "source_image" to imageTensor,
                                "time_fraction" to timeTensor
                            )
                        ).use { result ->
                            @Suppress("UNCHECKED_CAST")
                            val output = result[0].value as Array<Array<Array<FloatArray>>>
                            val bitmap = Bitmap.createBitmap(64, 64, Bitmap.Config.ARGB_8888)
                            for (y in 0 until 64) {
                                for (x in 0 until 64) {
                                    val red = (output[0][0][y][x] * 255f).toInt().coerceIn(0, 255)
                                    val green = (output[0][1][y][x] * 255f).toInt().coerceIn(0, 255)
                                    val blue = (output[0][2][y][x] * 255f).toInt().coerceIn(0, 255)
                                    bitmap.setPixel(
                                        x, y,
                                        android.graphics.Color.rgb(red, green, blue)
                                    )
                                }
                            }
                            return bitmap
                        }
                    }
                }
            }
        }
    }
}

private object ColorChannels {
    fun red(color: Int) = android.graphics.Color.red(color)
    fun green(color: Int) = android.graphics.Color.green(color)
    fun blue(color: Int) = android.graphics.Color.blue(color)
}
