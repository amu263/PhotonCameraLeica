package com.hinnka.mycamera.leica

import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.content.Context
import android.os.Build
import android.os.Handler
import android.os.Looper
import android.widget.Toast
import androidx.core.app.NotificationCompat
import com.hinnka.mycamera.R

/**
 * Visible feedback for the on-device develop pass, which runs for tens of seconds.
 * A low-priority progress notification keeps the shutter usable meanwhile.
 */
internal object LeicaNeuralProgress {
    private const val CHANNEL_ID = "leica_neural_develop"
    private const val NOTIFICATION_ID = 4711
    private val main = Handler(Looper.getMainLooper())

    fun begin(context: Context) {
        main.post {
            runCatching {
                val manager = context.getSystemService(NotificationManager::class.java) ?: return@post
                if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
                    val channel = NotificationChannel(
                        CHANNEL_ID,
                        context.getString(R.string.settings_leica_neural),
                        NotificationManager.IMPORTANCE_LOW,
                    ).apply { setShowBadge(false) }
                    manager.createNotificationChannel(channel)
                }
                manager.notify(NOTIFICATION_ID, builder(context, 0).build())
            }
        }
    }

    fun update(context: Context, percent: Int) {
        main.post {
            runCatching {
                val manager = context.getSystemService(NotificationManager::class.java) ?: return@post
                manager.notify(NOTIFICATION_ID, builder(context, percent.coerceIn(0, 100)).build())
            }
        }
    }

    fun end(context: Context, developed: Boolean) {
        main.post {
            runCatching {
                context.getSystemService(NotificationManager::class.java)?.cancel(NOTIFICATION_ID)
                val text = if (developed) R.string.leica_neural_done else R.string.leica_neural_failed
                Toast.makeText(context, context.getString(text), Toast.LENGTH_SHORT).show()
            }
        }
    }

    private fun builder(context: Context, percent: Int): NotificationCompat.Builder =
        NotificationCompat.Builder(context, CHANNEL_ID)
            .setSmallIcon(R.mipmap.ic_launcher)
            .setContentTitle(context.getString(R.string.settings_leica_neural))
            .setContentText(context.getString(R.string.leica_neural_developing))
            .setOngoing(true)
            .setSilent(true)
            .setPriority(NotificationCompat.PRIORITY_LOW)
            .setCategory(Notification.CATEGORY_PROGRESS)
            .setProgress(100, percent, false)
}

