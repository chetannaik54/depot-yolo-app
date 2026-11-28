package com.depot.yolo

import android.graphics.Bitmap
import android.graphics.Color
import android.graphics.RectF

/**
 * EXPERIMENTAL single-camera re-identification using colour histograms. When a brand-new
 * tracker ID appears, it is matched against recently vanished tracks of the same class and
 * inherits the old ID if the colours are similar enough. Keeps IDs stable across occlusions
 * longer than the tracker's memory. Not reliable for visually identical items (e.g. a row of
 * identical gunny bags): off by default, enable in Settings.
 */
class AppearanceReid {
    private class Info(val stable: Int, val label: String, val hist: FloatArray, var lastMs: Long) {
        var updates = 0
    }
    private class Ghost(val stable: Int, val label: String, val hist: FloatArray, val lastMs: Long)

    private val active = HashMap<Int, Info>()
    private val ghosts = ArrayList<Ghost>()

    fun reset() { active.clear(); ghosts.clear() }

    /** Rewrites trackId to the stable id. Call once per frame, on one thread. */
    fun apply(dets: List<Detection>, frame: Bitmap, now: Long): List<Detection> {
        val seen = HashSet<Int>()
        val out = ArrayList<Detection>(dets.size)
        for (d in dets) {
            if (d.trackId < 0) { out += d; continue }
            seen += d.trackId
            var info = active[d.trackId]
            if (info == null) {
                val h = histogram(frame, d.box)
                val inUse = active.values.map { it.stable }.toSet()
                val best = ghosts
                    .filter { it.label == d.label && it.stable !in inUse && now - it.lastMs <= GHOST_MS }
                    .maxByOrNull { similarity(it.hist, h) }
                var stable = d.trackId
                if (best != null && similarity(best.hist, h) >= THRESHOLD) {
                    stable = best.stable
                    ghosts.remove(best)
                }
                info = Info(stable, d.label, h, now)
                active[d.trackId] = info
            } else if (++info.updates % REFRESH_EVERY == 0) {
                val h = histogram(frame, d.box)
                for (i in h.indices) info.hist[i] = info.hist[i] * 0.8f + h[i] * 0.2f
            }
            info.lastMs = now
            out += d.copy(trackId = info.stable)
        }
        val iter = active.entries.iterator()
        while (iter.hasNext()) {
            val e = iter.next()
            if (e.key !in seen && now - e.value.lastMs > VANISH_MS) {
                ghosts += Ghost(e.value.stable, e.value.label, e.value.hist, e.value.lastMs)
                iter.remove()
            }
        }
        ghosts.removeAll { now - it.lastMs > GHOST_MS }
        return out
    }

    private fun histogram(bmp: Bitmap, b: RectF): FloatArray {
        val h = FloatArray(BINS)
        val w = bmp.width; val ht = bmp.height
        val x0 = (b.left + b.width() * 0.15f) * w; val x1 = (b.right - b.width() * 0.15f) * w
        val y0 = (b.top + b.height() * 0.15f) * ht; val y1 = (b.bottom - b.height() * 0.15f) * ht
        val hsv = FloatArray(3)
        var n = 0
        for (gy in 0 until GRID) for (gx in 0 until GRID) {
            val x = (x0 + (x1 - x0) * (gx + 0.5f) / GRID).toInt().coerceIn(0, w - 1)
            val y = (y0 + (y1 - y0) * (gy + 0.5f) / GRID).toInt().coerceIn(0, ht - 1)
            Color.colorToHSV(bmp.getPixel(x, y), hsv)
            val hb = (hsv[0] / 360f * 8).toInt().coerceIn(0, 7)
            val sb = (hsv[1] * 3).toInt().coerceIn(0, 2)
            val vb = (hsv[2] * 3).toInt().coerceIn(0, 2)
            h[(hb * 3 + sb) * 3 + vb] += 1f
            n++
        }
        if (n > 0) {
            val inv = 1f / n
            for (i in h.indices) h[i] = h[i] * inv
        }
        return h
    }

    private fun similarity(a: FloatArray, b: FloatArray): Float {
        var s = 0f
        for (i in a.indices) s += minOf(a[i], b[i])
        return s
    }

    private companion object {
        const val GRID = 12
        const val BINS = 8 * 3 * 3
        const val THRESHOLD = 0.85f
        const val GHOST_MS = 60_000L
        const val VANISH_MS = 1_500L
        const val REFRESH_EVERY = 15
    }
}
