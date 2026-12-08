package com.videostudio.studio

import android.content.ContentValues
import android.content.Context
import android.graphics.Bitmap
import android.media.MediaCodec
import android.media.MediaCodecInfo
import android.media.MediaCodecList
import android.media.MediaFormat
import android.media.MediaMuxer
import android.media.MediaMetadataRetriever
import android.net.Uri
import android.os.Build
import android.os.ParcelFileDescriptor
import android.provider.MediaStore
import kotlin.math.ceil
import kotlin.math.min

/** Experimental multi-frame processing: first 12 seconds, sampled at 6 fps. */
object CompletionVideoProcessor {
    private const val FPS = 6
    private const val MAX_MS = 12_000L
    private const val MAX_FRAMES = 72
    private const val MAX_DIMENSION = 640

    fun process(context: Context, sourceUri: Uri, onProgress: (Int) -> Unit): Uri {
        val retriever = MediaMetadataRetriever()
        var outputUri: Uri? = null
        var descriptor: ParcelFileDescriptor? = null
        var encoder: MediaCodec? = null
        var muxer: MediaMuxer? = null
        var encoderStarted = false
        var muxerStarted = false
        try {
            retriever.setDataSource(context, sourceUri)
            val duration = retriever.extractMetadata(MediaMetadataRetriever.METADATA_KEY_DURATION)
                ?.toLongOrNull() ?: error("Could not read video duration.")
            require(duration > 0) { "The selected video has no readable duration." }
            val clipMs = min(duration, MAX_MS)
            val count = ceil(clipMs / 1000.0 * FPS).toInt().coerceIn(2, MAX_FRAMES)
            val intervalUs = clipMs * 1000L / count
            val first = retriever.getFrameAtTime(0L, MediaMetadataRetriever.OPTION_CLOSEST)
                ?: error("Could not decode the first frame.")
            val scale = min(1.0, MAX_DIMENSION.toDouble() / maxOf(first.width, first.height))
            val width = ((first.width * scale).toInt().coerceAtLeast(2) / 2) * 2
            val height = ((first.height * scale).toInt().coerceAtLeast(2) / 2) * 2
            first.recycle()

            val codecInfo = MediaCodecList(MediaCodecList.REGULAR_CODECS).codecInfos.firstOrNull { info ->
                info.isEncoder && info.supportedTypes.any { it.equals(MediaFormat.MIMETYPE_VIDEO_AVC, true) } &&
                    info.getCapabilitiesForType(MediaFormat.MIMETYPE_VIDEO_AVC).colorFormats.any {
                        it == MediaCodecInfo.CodecCapabilities.COLOR_FormatYUV420SemiPlanar ||
                            it == MediaCodecInfo.CodecCapabilities.COLOR_FormatYUV420Planar
                    }
            } ?: error("No compatible H.264 encoder is available on this phone.")
            val color = codecInfo.getCapabilitiesForType(MediaFormat.MIMETYPE_VIDEO_AVC).colorFormats.first {
                it == MediaCodecInfo.CodecCapabilities.COLOR_FormatYUV420SemiPlanar ||
                    it == MediaCodecInfo.CodecCapabilities.COLOR_FormatYUV420Planar
            }
            val format = MediaFormat.createVideoFormat(MediaFormat.MIMETYPE_VIDEO_AVC, width, height).apply {
                setInteger(MediaFormat.KEY_COLOR_FORMAT, color)
                setInteger(MediaFormat.KEY_BIT_RATE, 1_500_000)
                setInteger(MediaFormat.KEY_FRAME_RATE, FPS)
                setInteger(MediaFormat.KEY_I_FRAME_INTERVAL, 1)
            }
            val values = ContentValues().apply {
                put(MediaStore.Video.Media.DISPLAY_NAME, "VideoStudio_AI_${System.currentTimeMillis()}.mp4")
                put(MediaStore.Video.Media.MIME_TYPE, "video/mp4")
                if (Build.VERSION.SDK_INT >= 29) {
                    put(MediaStore.Video.Media.RELATIVE_PATH, "Movies/VideoStudio")
                    put(MediaStore.Video.Media.IS_PENDING, 1)
                }
            }
            val created = context.contentResolver.insert(MediaStore.Video.Media.EXTERNAL_CONTENT_URI, values)
                ?: error("Could not create output video.")
            outputUri = created
            val opened = context.contentResolver.openFileDescriptor(created, "rw")
                ?: error("Could not open output video.")
            descriptor = opened
            val activeMuxer = MediaMuxer(opened.fileDescriptor, MediaMuxer.OutputFormat.MUXER_OUTPUT_MPEG_4)
            muxer = activeMuxer
            val activeEncoder = MediaCodec.createByCodecName(codecInfo.name)
            encoder = activeEncoder
            activeEncoder.configure(format, null, null, MediaCodec.CONFIGURE_FLAG_ENCODE)
            activeEncoder.start()
            encoderStarted = true

            var track = -1
            var started = false
            val info = MediaCodec.BufferInfo()
            fun drain(eos: Boolean): Boolean {
                var ended = false
                var idle = 0
                while (true) {
                    val index = activeEncoder.dequeueOutputBuffer(info, 10_000)
                    when {
                        index == MediaCodec.INFO_TRY_AGAIN_LATER -> {
                            if (!eos || idle++ > 100) break
                        }
                        index == MediaCodec.INFO_OUTPUT_FORMAT_CHANGED -> {
                            check(!started) { "Unexpected second encoder format change." }
                            track = activeMuxer.addTrack(activeEncoder.outputFormat)
                            activeMuxer.start()
                            started = true
                            muxerStarted = true
                        }
                        index >= 0 -> {
                            val buffer = activeEncoder.getOutputBuffer(index)
                            if (buffer != null && info.size > 0 && started &&
                                (info.flags and MediaCodec.BUFFER_FLAG_CODEC_CONFIG) == 0
                            ) {
                                buffer.position(info.offset)
                                buffer.limit(info.offset + info.size)
                                activeMuxer.writeSampleData(track, buffer, info)
                            }
                            if ((info.flags and MediaCodec.BUFFER_FLAG_END_OF_STREAM) != 0) ended = true
                            activeEncoder.releaseOutputBuffer(index, false)
                            if (ended) break
                        }
                    }
                }
                return ended
            }

            for (i in 0 until count) {
                val frame = retriever.getFrameAtTime(i * intervalUs, MediaMetadataRetriever.OPTION_CLOSEST)
                    ?: error("Could not decode frame ${i + 1}.")
                val inferred = try {
                    CompletionFrameRunner.run(context, frame, i.toFloat() / (count - 1).toFloat())
                } finally { frame.recycle() }
                val scaled = Bitmap.createScaledBitmap(inferred, width, height, true)
                if (scaled !== inferred) inferred.recycle()
                val bytes = try { toYuv420(scaled, color) } finally { scaled.recycle() }
                var input = activeEncoder.dequeueInputBuffer(10_000)
                var wait = 0
                while (input < 0 && wait++ < 20) {
                    drain(false)
                    input = activeEncoder.dequeueInputBuffer(10_000)
                }
                check(input >= 0) { "Encoder stopped accepting frames." }
                val inputBuffer = activeEncoder.getInputBuffer(input) ?: error("Encoder input buffer unavailable.")
                inputBuffer.clear()
                check(bytes.size <= inputBuffer.remaining()) { "Frame exceeds encoder input buffer." }
                inputBuffer.put(bytes)
                activeEncoder.queueInputBuffer(input, 0, bytes.size, i * 1_000_000L / FPS, 0)
                drain(false)
                onProgress((i + 1) * 100 / count)
            }

            var eosInput = activeEncoder.dequeueInputBuffer(10_000)
            var tries = 0
            while (eosInput < 0 && tries++ < 20) {
                drain(false)
                eosInput = activeEncoder.dequeueInputBuffer(10_000)
            }
            check(eosInput >= 0) { "Could not signal end of video." }
            activeEncoder.queueInputBuffer(eosInput, 0, 0, count * 1_000_000L / FPS,
                MediaCodec.BUFFER_FLAG_END_OF_STREAM)
            var done = false
            var drainTries = 0
            while (!done && drainTries++ < 120) done = drain(true)
            check(done && started) { "MP4 encoder did not finish." }

            activeEncoder.stop()
            encoderStarted = false
            activeMuxer.stop()
            muxerStarted = false
            context.contentResolver.update(created, ContentValues().apply {
                if (Build.VERSION.SDK_INT >= 29) put(MediaStore.Video.Media.IS_PENDING, 0)
            }, null, null)
            return created
        } catch (t: Throwable) {
            outputUri?.let { try { context.contentResolver.delete(it, null, null) } catch (_: Exception) {} }
            throw t
        } finally {
            if (encoderStarted) try { encoder?.stop() } catch (_: Exception) {}
            try { encoder?.release() } catch (_: Exception) {}
            if (muxerStarted) try { muxer?.stop() } catch (_: Exception) {}
            try { muxer?.release() } catch (_: Exception) {}
            try { descriptor?.close() } catch (_: Exception) {}
            try { retriever.release() } catch (_: Exception) {}
        }
    }

    private fun toYuv420(bitmap: Bitmap, color: Int): ByteArray {
        val w = bitmap.width
        val h = bitmap.height
        val size = w * h
        val out = ByteArray(size + size / 2)
        val semi = color == MediaCodecInfo.CodecCapabilities.COLOR_FormatYUV420SemiPlanar
        val pixels = IntArray(size)
        bitmap.getPixels(pixels, 0, w, 0, 0, w, h)
        var yi = 0
        var uvi = size
        for (y in 0 until h) for (x in 0 until w) {
            val p = pixels[y * w + x]
            val r = (p shr 16) and 255
            val g = (p shr 8) and 255
            val b = p and 255
            out[yi++] = ((((66*r + 129*g + 25*b + 128) shr 8) + 16).coerceIn(0,255)).toByte()
            if (y % 2 == 0 && x % 2 == 0) {
                val u = (((-38*r - 74*g + 112*b + 128) shr 8) + 128).coerceIn(0,255)
                val v = (((112*r - 94*g - 18*b + 128) shr 8) + 128).coerceIn(0,255)
                if (semi) {
                    out[uvi++] = u.toByte()
                    out[uvi++] = v.toByte()
                } else {
                    out[size + (y/2)*(w/2) + x/2] = u.toByte()
                    out[size + size/4 + (y/2)*(w/2) + x/2] = v.toByte()
                }
            }
        }
        return out
    }
}
