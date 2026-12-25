package com.videostudio.studio

import android.app.Activity
import android.content.Intent
import android.content.BroadcastReceiver
import android.content.Context
import android.content.IntentFilter
import android.os.Build
import android.text.InputType
import android.widget.EditText
import android.database.Cursor
import android.graphics.Bitmap
import android.graphics.Color
import android.media.MediaMetadataRetriever
import android.net.Uri
import android.os.Bundle
import android.provider.OpenableColumns
import android.view.Gravity
import android.view.View
import android.view.ViewGroup
import android.widget.Button
import android.widget.ImageView
import android.widget.LinearLayout
import android.widget.MediaController
import android.widget.ScrollView
import android.widget.TextView
import android.widget.VideoView

class MainActivity : Activity() {
    private val ink = Color.rgb(25, 45, 43)
    private val teal = Color.rgb(25, 125, 111)
    private val paper = Color.rgb(248, 248, 243)
    private lateinit var selectedMedia: TextView
    private lateinit var videoPreview: VideoView
    private lateinit var previewHint: TextView
    private lateinit var modelStatus: TextView
    private lateinit var modelResult: ImageView
    private lateinit var modelButton: Button
    private var selectedVideoUri: Uri? = null
    private var wanPrompt: EditText? = null
    private var wanStatus: TextView? = null
    private var wanPreview: VideoView? = null

    private val wanReceiver = object : BroadcastReceiver() {
        override fun onReceive(context: Context?, intent: Intent?) {
            when (intent?.action) {
                WanEngineService.ACTION_PROGRESS -> {
                    val message = intent.getStringExtra("message") ?: "Local generation running…"
                    val progress = intent.getIntExtra("progress", -1)
                    runOnUiThread { wanStatus?.text = if (progress >= 0) "$message ($progress%)" else message }
                }
                WanEngineService.ACTION_COMPLETED -> {
                    val message = intent.getStringExtra("message") ?: "Video generation completed."
                    val uriText = intent.getStringExtra("uri")
                    runOnUiThread {
                        wanStatus?.text = message
                        if (!uriText.isNullOrBlank()) {
                            wanPreview?.apply {
                                visibility = View.VISIBLE
                                setMediaController(MediaController(this@MainActivity))
                                setVideoURI(Uri.parse(uriText))
                                setOnErrorListener { _, _, _ ->
                                    wanStatus?.text = "$message Playback is not supported by this device's media player; the WebM file remains saved in app storage."
                                    true
                                }
                            }
                        }
                    }
                }
                WanEngineService.ACTION_FAILED -> {
                    val message = intent.getStringExtra("message") ?: "Local video generation failed."
                    runOnUiThread { wanStatus?.text = "Generation stopped: $message" }
                }
            }
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        window.statusBarColor = paper
        window.navigationBarColor = paper
        window.decorView.systemUiVisibility =
            View.SYSTEM_UI_FLAG_LIGHT_STATUS_BAR or View.SYSTEM_UI_FLAG_LIGHT_NAVIGATION_BAR

        val page = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setBackgroundColor(paper)
            setPadding(dp(22), dp(26), dp(22), dp(24))
        }
        val scroll = ScrollView(this).apply { addView(page) }

        page.addView(label("VIDEO STUDIO", 13f, teal, true))
        page.addView(space(12))
        page.addView(label("Create something\nworth watching.", 30f, ink, true))
        page.addView(space(10))
        page.addView(label("Your video workspace. Start with an idea or bring in a clip from your phone.", 15f, Color.DKGRAY, false))
        page.addView(space(28))

        page.addView(label("START CREATING", 12f, teal, true))
        page.addView(space(10))
        page.addView(actionButton("＋  New project") {
            selectedMedia.text = "Your project workspace is ready. Import a clip to begin."
        })
        page.addView(space(12))
        page.addView(actionButton("▣  Import a video") { openVideoPicker() })
        page.addView(space(24))

        val mediaCard = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(dp(16), dp(16), dp(16), dp(16))
            setBackgroundColor(Color.WHITE)
        }
        mediaCard.addView(label("CURRENT PROJECT", 12f, teal, true))
        mediaCard.addView(space(8))
        selectedMedia = label("No video selected yet", 15f, ink, false)
        mediaCard.addView(selectedMedia)
        mediaCard.addView(space(12))
        previewHint = label("Import a video to see its preview here. Playback starts only when you press Play.", 13f, Color.DKGRAY, false)
        mediaCard.addView(previewHint)
        videoPreview = VideoView(this).apply {
            visibility = View.GONE
            layoutParams = LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, dp(220)
            )
        }
        mediaCard.addView(videoPreview)
        page.addView(mediaCard, ViewGroup.LayoutParams(-1, ViewGroup.LayoutParams.WRAP_CONTENT))
        page.addView(space(24))

        page.addView(label("ON-DEVICE AI EXPERIMENT", 12f, teal, true))
        page.addView(space(8))
        page.addView(label("Process up to the first 12 seconds of your selected video on this phone. The experimental model runs on sampled frames and exports an MP4. Your original video is not changed.", 14f, Color.DKGRAY, false))
        page.addView(space(10))
        modelButton = actionButton("Process short video (MP4)") { runMultiFrameProcessing() }
        page.addView(modelButton)
        page.addView(space(8))
        modelStatus = label("Select a video first. Processing runs locally on this phone.", 13f, Color.DKGRAY, false)
        page.addView(modelStatus)
        page.addView(space(8))
        modelResult = ImageView(this).apply {
            visibility = View.GONE
            scaleType = ImageView.ScaleType.FIT_CENTER
            layoutParams = LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, dp(220)
            )
        }
        page.addView(modelResult)

        page.addView(space(26))
        page.addView(label("LOCAL TEXT-TO-VIDEO ENGINE", 12f, teal, true))
        page.addView(space(8))
        page.addView(label("Experimental Wan2.1 T2V engine. It runs locally through a native Vulkan/CPU backend. The three model files (about 4.73 GB) are not bundled or downloaded automatically.", 14f, Color.DKGRAY, false))
        page.addView(space(10))
        wanPrompt = EditText(this).apply {
            hint = "Describe the video you want to generate…"
            minLines = 3
            maxLines = 5
            gravity = Gravity.TOP or Gravity.START
            inputType = InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_FLAG_MULTI_LINE or InputType.TYPE_TEXT_FLAG_CAP_SENTENCES
            setTextColor(ink)
            setPadding(dp(12), dp(12), dp(12), dp(12))
            setBackgroundColor(Color.WHITE)
        }
        page.addView(wanPrompt, ViewGroup.LayoutParams(-1, ViewGroup.LayoutParams.WRAP_CONTENT))
        page.addView(space(10))
        page.addView(actionButton("Install / verify Wan model files") { openWanModelPicker() })
        page.addView(space(8))
        page.addView(actionButton("Generate offline video (experimental)") { startWanGeneration() })
        page.addView(space(8))
        page.addView(actionButton("Cancel local generation") { cancelWanGeneration() })
        page.addView(space(8))
        wanStatus = label(WanVideoEngine.readinessMessage(this), 13f, Color.DKGRAY, false)
        page.addView(wanStatus)
        page.addView(space(8))
        wanPreview = VideoView(this).apply {
            visibility = View.GONE
            layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, dp(220))
        }
        page.addView(wanPreview)

        page.addView(space(26))
        page.addView(label("BUILT FOR YOUR PHONE", 12f, teal, true))
        page.addView(space(8))
        page.addView(label("Local media picker — no upload required\nExperimental 64 × 64 frame model\nEditing features will be added in tested stages", 14f, Color.DKGRAY, false))
        page.addView(space(28))
        page.addView(label("Video Studio • Early access build 0.3.0", 12f, Color.GRAY, false))

        setContentView(scroll)
    }

    override fun onStart() {
        super.onStart()
        wanStatus?.text = WanVideoEngine.readinessMessage(this)
        val filter = IntentFilter().apply {
            addAction(WanEngineService.ACTION_PROGRESS)
            addAction(WanEngineService.ACTION_COMPLETED)
            addAction(WanEngineService.ACTION_FAILED)
        }
        if (Build.VERSION.SDK_INT >= 33) {
            registerReceiver(wanReceiver, filter, Context.RECEIVER_NOT_EXPORTED)
        } else {
            @Suppress("DEPRECATION")
            registerReceiver(wanReceiver, filter)
        }
    }

    override fun onStop() {
        runCatching { unregisterReceiver(wanReceiver) }
        super.onStop()
    }

    private fun openWanModelPicker() {
        val intent = Intent(Intent.ACTION_OPEN_DOCUMENT).apply {
            addCategory(Intent.CATEGORY_OPENABLE)
            type = "*/*"
            putExtra(Intent.EXTRA_ALLOW_MULTIPLE, true)
            addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
        }
        startActivityForResult(intent, REQUEST_WAN_MODELS)
    }

    private fun importWanModelFiles(uris: List<Uri>) {
        wanStatus?.text = "Importing selected model files and checking their integrity…"
        Thread {
            try {
                val message = WanVideoEngine.importModelFiles(this, uris)
                runOnUiThread { wanStatus?.text = message }
            } catch (error: Throwable) {
                runOnUiThread { wanStatus?.text = "Model import failed: ${error.message ?: error.javaClass.simpleName}" }
            }
        }.start()
    }

    private fun startWanGeneration() {
        val prompt = wanPrompt?.text?.toString()?.trim().orEmpty()
        if (prompt.isBlank()) {
            wanStatus?.text = "Describe the video you want to generate first."
            return
        }
        if (!WanVideoEngine.isReady(this)) {
            wanStatus?.text = WanVideoEngine.readinessMessage(this)
            return
        }
        val intent = Intent(this, WanEngineService::class.java).apply {
            action = WanEngineService.ACTION_GENERATE
            putExtra("prompt", prompt)
            putExtra("frames", 17)
            putExtra("steps", 8)
        }
        try {
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) startForegroundService(intent) else startService(intent)
            wanStatus?.text = "Starting local video generation… Keep the device cool and connected to power."
        } catch (error: Throwable) {
            wanStatus?.text = "Could not start the local engine: ${error.message ?: error.javaClass.simpleName}"
        }
    }

    private fun cancelWanGeneration() {
        try {
            startService(Intent(this, WanEngineService::class.java).setAction(WanEngineService.ACTION_CANCEL))
            wanStatus?.text = "Cancellation requested…"
        } catch (error: Throwable) {
            wanStatus?.text = "Could not send cancellation: ${error.message ?: error.javaClass.simpleName}"
        }
    }

    private fun openVideoPicker() {
        val intent = Intent(Intent.ACTION_OPEN_DOCUMENT).apply {
            addCategory(Intent.CATEGORY_OPENABLE)
            type = "video/*"
            addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION or Intent.FLAG_GRANT_PERSISTABLE_URI_PERMISSION)
        }
        startActivityForResult(intent, REQUEST_VIDEO)
    }

    @Deprecated("Handled for compatibility with the lightweight Android base module")
    override fun onActivityResult(requestCode: Int, resultCode: Int, data: Intent?) {
        super.onActivityResult(requestCode, resultCode, data)
        if (requestCode == REQUEST_WAN_MODELS) {
            if (resultCode == RESULT_OK && data != null) {
                val uris = mutableListOf<Uri>()
                data.clipData?.let { clip ->
                    for (index in 0 until clip.itemCount) uris += clip.getItemAt(index).uri
                }
                data.data?.let { if (uris.isEmpty()) uris += it }
                if (uris.isNotEmpty()) importWanModelFiles(uris)
            }
            return
        }
        if (requestCode == REQUEST_VIDEO && resultCode == RESULT_OK) {
            val uri = data?.data ?: return
            try {
                contentResolver.takePersistableUriPermission(uri, Intent.FLAG_GRANT_READ_URI_PERMISSION)
            } catch (_: Exception) {
                // Some document providers do not offer persistable access.
            }
            selectedVideoUri = uri
            modelResult.visibility = View.GONE
            modelStatus.text = "Video selected. Run the local frame test when ready."
            val name = displayName(uri) ?: "Video selected"
            selectedMedia.text = "Selected: $name\nYour original file stays on your phone."
            previewHint.text = "Video preview. Use the controls to play or pause."
            videoPreview.visibility = View.VISIBLE
            videoPreview.setMediaController(MediaController(this))
            videoPreview.setVideoURI(uri)
            videoPreview.setOnErrorListener { _, _, _ ->
                previewHint.text = "This video format could not be previewed by this device. The original file has not been changed."
                true
            }
        }
    }

    private fun runCompletionTest() {
        val uri = selectedVideoUri
        if (uri == null) {
            modelStatus.text = "Import a video before running the frame test."
            return
        }
        modelButton.isEnabled = false
        modelStatus.text = "Reading one frame and running local CPU inference…"
        Thread {
            var retriever: MediaMetadataRetriever? = null
            try {
                retriever = MediaMetadataRetriever()
                retriever.setDataSource(this, uri)
                val durationMs = retriever.extractMetadata(
                    MediaMetadataRetriever.METADATA_KEY_DURATION
                )?.toLongOrNull() ?: 0L
                val frameTimeUs = (durationMs.coerceAtLeast(1L) * 500L)
                val frame = retriever.getFrameAtTime(
                    frameTimeUs, MediaMetadataRetriever.OPTION_CLOSEST_SYNC
                ) ?: error("This video did not provide a readable frame.")
                val result = CompletionFrameRunner.run(this, frame, 0.5f)
                runOnUiThread {
                    modelResult.setImageBitmap(result)
                    modelResult.visibility = View.VISIBLE
                    modelStatus.text = "Frame test completed on this phone. Preview is experimental and does not modify your video."
                    modelButton.isEnabled = true
                }
                frame.recycle()
            } catch (error: Throwable) {
                runOnUiThread {
                    modelStatus.text = "Frame test could not run: ${error.message ?: error.javaClass.simpleName}. Check that the model asset is installed and the video is readable."
                    modelButton.isEnabled = true
                }
            } finally {
                try { retriever?.release() } catch (_: Exception) {}
            }
        }.start()
    }

    private fun runMultiFrameProcessing() {
        val uri = selectedVideoUri
        if (uri == null) {
            modelStatus.text = "Import a video before processing."
            return
        }
        modelButton.isEnabled = false
        modelStatus.text = "Preparing video frames for on-device processing..."
        Thread {
            try {
                val resultUri = CompletionVideoProcessor.process(this, uri) { progress ->
                    runOnUiThread { modelStatus.text = "Processing frames and building MP4: $progress%" }
                }
                runOnUiThread {
                    modelButton.isEnabled = true
                    modelStatus.text = "Finished! Your processed MP4 is saved in Movies/VideoStudio. Opening it now."
                    try {
                        startActivity(Intent(Intent.ACTION_VIEW).apply {
                            setDataAndType(resultUri, "video/mp4")
                            addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
                        })
                    } catch (_: Exception) {
                        modelStatus.text = "MP4 saved in Movies/VideoStudio. Open it from your Gallery or Files app."
                    }
                }
            } catch (error: Throwable) {
                runOnUiThread {
                    modelButton.isEnabled = true
                    modelStatus.text = "Video processing failed: ${error.message ?: error.javaClass.simpleName}. Your original video is unchanged."
                }
            }
        }.start()
    }

    private fun displayName(uri: Uri): String? {
        var cursor: Cursor? = null
        return try {
            cursor = contentResolver.query(uri, arrayOf(OpenableColumns.DISPLAY_NAME), null, null, null)
            if (cursor != null && cursor.moveToFirst()) {
                cursor.getString(cursor.getColumnIndexOrThrow(OpenableColumns.DISPLAY_NAME))
            } else null
        } catch (_: Exception) {
            null
        } finally {
            cursor?.close()
        }
    }

    private fun actionButton(title: String, action: () -> Unit): Button = Button(this).apply {
        text = title
        isAllCaps = false
        textSize = 16f
        setTextColor(Color.WHITE)
        backgroundTintList = android.content.res.ColorStateList.valueOf(teal)
        gravity = Gravity.CENTER
        setPadding(dp(12), dp(8), dp(12), dp(8))
        setOnClickListener { action() }
        layoutParams = LinearLayout.LayoutParams(-1, dp(54))
    }

    private fun label(value: String, size: Float, color: Int, bold: Boolean): TextView =
        TextView(this).apply {
            text = value
            textSize = size
            setTextColor(color)
            if (bold) setTypeface(typeface, android.graphics.Typeface.BOLD)
            setLineSpacing(dp(3).toFloat(), 1f)
        }

    private fun space(height: Int): View = View(this).apply {
        layoutParams = LinearLayout.LayoutParams(1, dp(height))
    }

    private fun dp(value: Int): Int = (value * resources.displayMetrics.density).toInt()

    companion object {
        private const val REQUEST_VIDEO = 4102
        private const val REQUEST_WAN_MODELS = 4103
    }
}
