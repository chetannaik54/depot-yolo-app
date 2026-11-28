package com.depot.yolo

import android.content.Context
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.RectF
import android.util.AttributeSet
import android.view.View
import kotlin.math.min

/**
 * Draws detections on top of a PreviewView using scaleType FILL_CENTER
 * (the PreviewView default), so boxes line up with the cropped preview.
 */
class OverlayView @JvmOverloads constructor(
    context: Context, attrs: AttributeSet? = null,
) : View(context, attrs) {

    private var detections: List<Detection> = emptyList()
    private var frameW = 1
    private var frameH = 1

    private val boxPaint = Paint().apply { style = Paint.Style.STROKE; strokeWidth = 5f }
    private val textPaint = Paint().apply { color = Color.WHITE; textSize = 38f; isAntiAlias = true }
    private val bgPaint = Paint().apply { style = Paint.Style.FILL }

    fun update(dets: List<Detection>, frameWidth: Int, frameHeight: Int) {
        detections = dets; frameW = frameWidth; frameH = frameHeight
        postInvalidate()
    }

    override fun onDraw(canvas: Canvas) {
        // FILL_CENTER: scale frame to cover the view, crop the overflow equally.
        val scale = maxOf(width / frameW.toFloat(), height / frameH.toFloat())
        val dx = (width - frameW * scale) / 2f
        val dy = (height - frameH * scale) / 2f

        for (d in detections) {
            val r = RectF(
                d.box.left * frameW * scale + dx, d.box.top * frameH * scale + dy,
                d.box.right * frameW * scale + dx, d.box.bottom * frameH * scale + dy,
            )
            val hue = if (d.trackId >= 0) (d.trackId * 47) % 360f else (d.label.hashCode() and 0x7FFFFFFF) % 360f
            val color = Color.HSVToColor(floatArrayOf(hue, 0.85f, 1f))
            boxPaint.color = color; bgPaint.color = color
            canvas.drawRect(r, boxPaint)

            val id = if (d.trackId >= 0) "#${d.trackId} " else ""
            val text = "$id${d.label} ${(d.score * 100).toInt()}%"
            val tw = textPaint.measureText(text)
            val top = r.top - textPaint.textSize - 8f
            canvas.drawRect(r.left, min(top, r.top), r.left + tw + 16f, min(top, r.top) + textPaint.textSize + 10f, bgPaint)
            canvas.drawText(text, r.left + 8f, min(top, r.top) + textPaint.textSize, textPaint)
        }
    }
}
