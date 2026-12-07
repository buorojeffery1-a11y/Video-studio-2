package com.videostudio.studio

import android.app.Activity
import android.content.Intent
import android.database.Cursor
import android.graphics.Color
import android.net.Uri
import android.os.Bundle
import android.provider.OpenableColumns
import android.view.Gravity
import android.view.View
import android.view.ViewGroup
import android.widget.Button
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
        page.addView(space(26))

        page.addView(label("BUILT FOR YOUR PHONE", 12f, teal, true))
        page.addView(space(8))
        page.addView(label("Lightweight Android interface\nLocal media picker — no upload required\nEditing features will be added in tested stages", 14f, Color.DKGRAY, false))
        page.addView(space(28))
        page.addView(label("Video Studio • Early access build 0.2.0", 12f, Color.GRAY, false))

        setContentView(scroll)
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
        if (requestCode == REQUEST_VIDEO && resultCode == RESULT_OK) {
            val uri = data?.data ?: return
            try {
                contentResolver.takePersistableUriPermission(uri, Intent.FLAG_GRANT_READ_URI_PERMISSION)
            } catch (_: Exception) {
                // Some document providers do not offer persistable access.
            }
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
    }
}
