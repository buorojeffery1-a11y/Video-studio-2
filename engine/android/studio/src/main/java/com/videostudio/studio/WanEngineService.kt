package com.videostudio.studio

import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.Service
import android.content.Intent
import android.content.pm.ServiceInfo
import android.net.Uri
import android.os.Build
import android.os.IBinder

/** Owns a single long-running local video-generation process while showing an honest FGS notification. */
class WanEngineService : Service() {
    companion object {
        const val ACTION_GENERATE = "com.videostudio.studio.WAN_GENERATE"
        const val ACTION_CANCEL = "com.videostudio.studio.WAN_CANCEL"
        const val ACTION_PROGRESS = "com.videostudio.studio.WAN_PROGRESS"
        const val ACTION_COMPLETED = "com.videostudio.studio.WAN_COMPLETED"
        const val ACTION_FAILED = "com.videostudio.studio.WAN_FAILED"
        private const val CHANNEL_ID = "video_studio_wan_generation"
        private const val NOTIFICATION_ID = 4201
    }

    @Volatile private var worker: Thread? = null

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        when (intent?.action) {
            ACTION_CANCEL -> {
                val wasRunning = worker?.isAlive == true
                WanVideoEngine.cancel()
                broadcast(ACTION_PROGRESS, "Cancellation requested…", -1)
                if (!wasRunning) stopSelf(startId)
                return START_NOT_STICKY
            }
            ACTION_GENERATE -> startGeneration(intent, startId)
            else -> stopSelf(startId)
        }
        return START_NOT_STICKY
    }

    private fun startGeneration(intent: Intent, startId: Int) {
        if (worker?.isAlive == true) {
            broadcast(ACTION_FAILED, "A local video generation is already running.", -1)
            return
        }
        startInForeground()
        val request = WanVideoEngine.Request(
            prompt = intent.getStringExtra("prompt") ?: "",
            negativePrompt = intent.getStringExtra("negativePrompt") ?: "",
            frames = intent.getIntExtra("frames", 17),
            steps = intent.getIntExtra("steps", 8),
            seed = intent.getLongExtra("seed", System.currentTimeMillis().rem(2_147_483_647L)),
        )
        worker = Thread({
            try {
                val output = WanVideoEngine.generate(this, request) { percent, message ->
                    broadcast(ACTION_PROGRESS, message, percent ?: -1)
                }
                sendBroadcast(Intent(ACTION_COMPLETED).setPackage(packageName)
                    .putExtra("uri", Uri.fromFile(output).toString())
                    .putExtra("message", "Video generated successfully: ${output.name}"))
            } catch (error: Throwable) {
                broadcast(ACTION_FAILED, error.message ?: error.javaClass.simpleName, -1)
            } finally {
                stopForeground(STOP_FOREGROUND_REMOVE)
                stopSelf(startId)
            }
        }, "wan-video-generation").apply { isDaemon = false; start() }
    }

    private fun broadcast(action: String, message: String, progress: Int) {
        sendBroadcast(Intent(action).setPackage(packageName)
            .putExtra("message", message)
            .putExtra("progress", progress))
    }

    @Suppress("DEPRECATION")
    private fun startInForeground() {
        val manager = getSystemService(NotificationManager::class.java)
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
            manager.createNotificationChannel(NotificationChannel(
                CHANNEL_ID, "Video generation", NotificationManager.IMPORTANCE_LOW
            ).apply { setShowBadge(false) })
        }
        val builder = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
            Notification.Builder(this, CHANNEL_ID)
        } else {
            Notification.Builder(this)
        }
        val notification = builder
            .setContentTitle("Video Studio")
            .setContentText("Generating a video on this device")
            .setSmallIcon(android.R.drawable.stat_sys_download)
            .setOngoing(true)
            .build()
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.UPSIDE_DOWN_CAKE) {
            startForeground(NOTIFICATION_ID, notification, ServiceInfo.FOREGROUND_SERVICE_TYPE_SPECIAL_USE)
        } else {
            startForeground(NOTIFICATION_ID, notification)
        }
    }

    override fun onDestroy() {
        if (worker?.isAlive == true) WanVideoEngine.cancel()
        super.onDestroy()
    }

    override fun onBind(intent: Intent?): IBinder? = null
}
