package com.depot.yolo.data

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import com.depot.yolo.Detection
import java.io.File
import java.io.FileOutputStream

/** Saves annotated JPEG evidence frames for important events (throttled, auto-pruned). */
class Snapshotter(context: Context) {
    private val dir = File(context.filesDir, "snapshots").apply { mkdirs() }
    private var lastMs = 0L
    private var lastPath: String? = null
    private var saves = 0

    private val boxPaint = Paint().apply { style = Paint.Style.STROKE; strokeWidth = 3f; color = Color.GREEN }
    private val textPaint = Paint().apply { color = Color.WHITE; textSize = 18f; isAntiAlias = true; setShadowLayer(3f, 0f, 0f, Color.BLACK) }

    /** Returns the file path. Events within 700 ms of each other share one image. */
    fun save(frame: Bitmap, dets: List<Detection>, tag: String, nowMs: Long): String? {
        if (nowMs - lastMs < 700 && lastPath != null) return lastPath
        return runCatching {
            val bmp = frame.copy(Bitmap.Config.ARGB_8888, true) ?: return null
            val c = Canvas(bmp)
            for (d in dets) {
                val r = d.box
                c.drawRect(r.left * bmp.width, r.top * bmp.height, r.right * bmp.width, r.bottom * bmp.height, boxPaint)
                c.drawText((if (d.trackId >= 0) "#${d.trackId} " else "") + d.label, r.left * bmp.width + 4f, r.top * bmp.height + 18f, textPaint)
            }
            c.drawText("$tag  $nowMs", 8f, bmp.height - 10f, textPaint)
            val f = File(dir, "${nowMs}_$tag.jpg")
            FileOutputStream(f).use { bmp.compress(Bitmap.CompressFormat.JPEG, 80, it) }
            bmp.recycle()
            lastMs = nowMs; lastPath = f.absolutePath
            if (++saves % 50 == 0) prune()
            f.absolutePath
        }.getOrNull()
    }

    /** Saves [image] as is (e.g. the vehicle photo a plate was read from). */
    fun saveImage(image: Bitmap, tag: String, nowMs: Long): String? = runCatching {
        val f = File(dir, "${nowMs}_$tag.jpg")
        FileOutputStream(f).use { image.compress(Bitmap.CompressFormat.JPEG, 85, it) }
        if (++saves % 50 == 0) prune()
        f.absolutePath
    }.getOrNull()

    private fun prune(keep: Int = 400) {
        val files = dir.listFiles()?.sortedBy { it.lastModified() } ?: return
        files.take((files.size - keep).coerceAtLeast(0)).forEach { it.delete() }
    }

    fun clear() { dir.listFiles()?.forEach { it.delete() }; lastPath = null }
}
