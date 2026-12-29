package com.depot.yolo

import android.content.Context
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.Path
import android.graphics.RectF
import android.util.AttributeSet
import android.view.MotionEvent
import android.view.View
import com.depot.yolo.analytics.LineDef
import com.depot.yolo.analytics.Pt
import com.depot.yolo.analytics.ZoneDef
import com.depot.yolo.analytics.ZoneType
import kotlin.math.hypot
import kotlin.math.min
import kotlin.math.sqrt

/**
 * Draws detections, counting lines (with an arrow for the IN direction), zones and the
 * movement heatmap on top of a PreviewView using FILL_CENTER, and lets the user draw new
 * lines/zones by tapping. All stored geometry is normalized to the analysed frame.
 */
class OverlayView @JvmOverloads constructor(
    context: Context, attrs: AttributeSet? = null,
) : View(context, attrs) {

    enum class Mode { NONE, LINE, ZONE }

    @Volatile private var detections: List<Detection> = emptyList()
    @Volatile private var frameW = 1
    @Volatile private var frameH = 1
    @Volatile private var lines: List<LineDef> = emptyList()
    @Volatile private var zones: List<ZoneDef> = emptyList()
    @Volatile private var occupancy: Map<String, Int> = emptyMap()
    @Volatile private var heat: FloatArray? = null
    private var heatW = 1
    private var heatH = 1

    private var mode = Mode.NONE
    private val draft = ArrayList<Pt>()
    var onLineDrawn: ((Pt, Pt) -> Unit)? = null
    var onZoneProgress: ((Int) -> Unit)? = null

    private val boxPaint = Paint().apply { style = Paint.Style.STROKE; strokeWidth = 5f }
    private val textPaint = Paint().apply { color = Color.WHITE; textSize = 38f; isAntiAlias = true }
    private val bgPaint = Paint().apply { style = Paint.Style.FILL }
    private val fillPaint = Paint().apply { style = Paint.Style.FILL }
    private val strokePaint = Paint().apply { style = Paint.Style.STROKE; strokeWidth = 5f; isAntiAlias = true }
    private val labelPaint = Paint().apply {
        color = Color.WHITE; textSize = 32f; isAntiAlias = true; setShadowLayer(4f, 0f, 0f, Color.BLACK)
    }
    private val heatPaint = Paint().apply { style = Paint.Style.FILL }

    fun update(dets: List<Detection>, frameWidth: Int, frameHeight: Int) {
        detections = dets; frameW = frameWidth; frameH = frameHeight
        postInvalidate()
    }

    /** Confirmed number plates by track id, shown beside the vehicle label. */
    @Volatile var plates: Map<Int, String> = emptyMap()

    fun setAnalytics(lines: List<LineDef>, zones: List<ZoneDef>, occupancy: Map<String, Int>) {
        this.lines = lines; this.zones = zones; this.occupancy = occupancy
    }

    /** Pass null to hide. [data] is row-major, [w] x [h]. */
    fun setHeat(data: FloatArray?, w: Int = 1, h: Int = 1) { heat = data; heatW = w; heatH = h }

    // ---- drawing mode --------------------------------------------------------------------

    fun startLine() { mode = Mode.LINE; draft.clear(); invalidate() }
    fun startZone() { mode = Mode.ZONE; draft.clear(); invalidate() }
    fun cancelDrawing() { mode = Mode.NONE; draft.clear(); invalidate() }

    /** Returns the zone polygon (>= 3 points) and leaves drawing mode, or null if too few. */
    fun finishZone(): List<Pt>? {
        val pts = if (draft.size >= 3) draft.toList() else null
        mode = Mode.NONE; draft.clear(); invalidate()
        return pts
    }

    override fun onTouchEvent(e: MotionEvent): Boolean {
        if (mode == Mode.NONE) return false
        if (e.actionMasked == MotionEvent.ACTION_UP) {
            val s = scale()
            val nx = ((e.x - offX(s)) / (frameW * s)).coerceIn(0f, 1f)
            val ny = ((e.y - offY(s)) / (frameH * s)).coerceIn(0f, 1f)
            draft += Pt(nx, ny)
            when (mode) {
                Mode.LINE -> if (draft.size == 2) {
                    val a = draft[0]; val b = draft[1]
                    mode = Mode.NONE; draft.clear()
                    onLineDrawn?.invoke(a, b)
                }
                Mode.ZONE -> onZoneProgress?.invoke(draft.size)
                Mode.NONE -> {}
            }
            invalidate()
            performClick()
        }
        return true
    }

    override fun performClick(): Boolean { super.performClick(); return true }

    // ---- geometry helpers ----------------------------------------------------------------

    private fun scale() = maxOf(width / frameW.toFloat(), height / frameH.toFloat())
    private fun offX(s: Float) = (width - frameW * s) / 2f
    private fun offY(s: Float) = (height - frameH * s) / 2f

    private fun zoneColor(t: ZoneType) = when (t) {
        ZoneType.STORAGE -> Color.rgb(66, 133, 244)
        ZoneType.LOADING -> Color.rgb(52, 168, 83)
        ZoneType.UNLOADING -> Color.rgb(0, 172, 193)
        ZoneType.DISPATCH -> Color.rgb(251, 140, 0)
        ZoneType.RESTRICTED -> Color.rgb(229, 57, 53)
    }

    override fun onDraw(canvas: Canvas) {
        if (frameW <= 1 || frameH <= 1) return
        val s = scale(); val ox = offX(s); val oy = offY(s)
        fun vx(nx: Float) = nx * frameW * s + ox
        fun vy(ny: Float) = ny * frameH * s + oy

        drawHeat(canvas, ::vx, ::vy)

        for (z in zones) {
            if (z.points.size < 3) continue
            val c = zoneColor(z.type)
            val path = Path().apply {
                moveTo(vx(z.points[0].x), vy(z.points[0].y))
                for (i in 1 until z.points.size) lineTo(vx(z.points[i].x), vy(z.points[i].y))
                close()
            }
            fillPaint.color = Color.argb(60, Color.red(c), Color.green(c), Color.blue(c))
            canvas.drawPath(path, fillPaint)
            strokePaint.color = c
            canvas.drawPath(path, strokePaint)
            val cx = z.points.map { vx(it.x) }.average().toFloat()
            val cy = z.points.map { vy(it.y) }.average().toFloat()
            val n = occupancy[z.id] ?: 0
            canvas.drawText("${z.name} (${z.type.name.lowercase()}) · $n", cx - 60f, cy, labelPaint)
        }

        for (ln in lines) {
            val ax = vx(ln.a.x); val ay = vy(ln.a.y); val bx = vx(ln.b.x); val by = vy(ln.b.y)
            strokePaint.color = Color.CYAN
            canvas.drawLine(ax, ay, bx, by, strokePaint)
            drawArrow(canvas, ax, ay, bx, by)
            canvas.drawText(ln.name, ax + 8f, ay - 8f, labelPaint)
        }

        // In-progress drawing.
        if (draft.isNotEmpty()) {
            strokePaint.color = Color.YELLOW
            for (i in 0 until draft.size - 1)
                canvas.drawLine(vx(draft[i].x), vy(draft[i].y), vx(draft[i + 1].x), vy(draft[i + 1].y), strokePaint)
            fillPaint.color = Color.YELLOW
            for (p in draft) canvas.drawCircle(vx(p.x), vy(p.y), 12f, fillPaint)
        }

        for (d in detections) {
            val r = RectF(vx(d.box.left), vy(d.box.top), vx(d.box.right), vy(d.box.bottom))
            val hue = if (d.trackId >= 0) (d.trackId * 47) % 360f else (d.label.hashCode() and 0x7FFFFFFF) % 360f
            val color = Color.HSVToColor(floatArrayOf(hue, 0.85f, 1f))
            boxPaint.color = color; bgPaint.color = color
            canvas.drawRect(r, boxPaint)

            val id = if (d.trackId >= 0) "#${d.trackId} " else ""
            val plate = plates[d.trackId]?.let { " · $it" } ?: ""
            val text = "$id${d.label} ${(d.score * 100).toInt()}%$plate"
            val tw = textPaint.measureText(text)
            val top = min(r.top - textPaint.textSize - 8f, r.top)
            canvas.drawRect(r.left, top, r.left + tw + 16f, top + textPaint.textSize + 10f, bgPaint)
            canvas.drawText(text, r.left + 8f, top + textPaint.textSize, textPaint)
        }
    }

    /** Arrow from the line's midpoint along the IN direction (the line's normal). */
    private fun drawArrow(c: Canvas, ax: Float, ay: Float, bx: Float, by: Float) {
        val dx = bx - ax; val dy = by - ay
        val len = hypot(dx, dy)
        if (len < 1f) return
        val nx = -dy / len; val ny = dx / len
        val mx = (ax + bx) / 2f; val my = (ay + by) / 2f
        val tx = mx + nx * 60f; val ty = my + ny * 60f
        c.drawLine(mx, my, tx, ty, strokePaint)
        // arrow head
        val hx = -nx * 16f; val hy = -ny * 16f
        c.drawLine(tx, ty, tx + hx - ny * 10f, ty + hy + nx * 10f, strokePaint)
        c.drawLine(tx, ty, tx + hx + ny * 10f, ty + hy - nx * 10f, strokePaint)
        c.drawText("IN", tx + nx * 10f, ty + ny * 10f + 10f, labelPaint)
    }

    private fun drawHeat(canvas: Canvas, vx: (Float) -> Float, vy: (Float) -> Float) {
        val h = heat ?: return
        var max = 0f
        for (v in h) if (v > max) max = v
        if (max <= 0f) return
        for (gy in 0 until heatH) for (gx in 0 until heatW) {
            val v = h[gy * heatW + gx]
            if (v <= 0f) continue
            val t = sqrt(v / max)
            heatPaint.color = Color.argb((40 + 140 * t).toInt(), 255, (220 * (1f - t)).toInt(), 0)
            canvas.drawRect(vx(gx / heatW.toFloat()), vy(gy / heatH.toFloat()),
                vx((gx + 1) / heatW.toFloat()), vy((gy + 1) / heatH.toFloat()), heatPaint)
        }
    }
}
