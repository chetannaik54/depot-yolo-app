package com.depot.yolo.source

/** Chooses which video frames to analyse, using the frames' own presentation timestamps. */
object FrameSampler {
    /**
     * Walks a fixed grid of video time and picks the first real frame at or after each grid point.
     * Returned values are original timestamps from [ptsUs] (sorted, microseconds), never invented ones, and no
     * frame is picked twice. [stepMs] = 0 picks every frame. The choice depends only on the file, so it is
     * the same on every run and at every playback speed.
     */
    fun select(ptsUs: LongArray, stepMs: Long): LongArray {
        if (stepMs <= 0 || ptsUs.isEmpty()) return ptsUs.copyOf()
        val step = stepMs * 1000
        val out = ArrayList<Long>()
        var grid = ptsUs[0]
        for (p in ptsUs) {
            if (p < grid) continue
            out += p
            grid += ((p - grid) / step + 1) * step      // next grid point after this frame
        }
        return out.toLongArray()
    }
}

/**
 * Paces playback. It only decides *when* a frame is handed over, never which frame or what timestamp it
 * carries, so speed and pauses cannot change results. Not thread-safe; the caller synchronizes.
 */
class ReplayClock {
    /** Playback speed; [MAX] = no waiting at all. */
    var speed = 1.0
        set(value) { require(value > 0); field = value; reanchor() }

    private var anchored = false
    private var anchorWall = 0L
    private var anchorMedia = 0L

    /** Forget the pacing reference (pause, restart, speed change): the next frame is due immediately. */
    fun reanchor() { anchored = false }

    /** Milliseconds to wait before the frame at [mediaMs] is due; 0 = now. */
    fun delayMs(mediaMs: Long, nowMs: Long): Long {
        if (speed == MAX) return 0
        if (anchored) {
            val wait = anchorWall + ((mediaMs - anchorMedia) / speed).toLong() - nowMs
            if (wait > 0) return wait
            // Slightly late is normal jitter. Far behind (slow device): carry on from here rather than racing.
            if (wait > -LATE_MS) return 0
        }
        anchored = true; anchorWall = nowMs; anchorMedia = mediaMs
        return 0
    }

    companion object {
        const val MAX = Double.POSITIVE_INFINITY
        private const val LATE_MS = 250L
    }
}

/**
 * True when a sideways-recorded video (stored rotation 90/270) came back still lying on its side. Android
 * normally applies the rotation itself; this catches devices that do not, without ever rotating twice.
 */
fun needsRotation(storedW: Int, storedH: Int, rotation: Int, frameW: Int, frameH: Int): Boolean =
    rotation % 180 != 0 && storedW != storedH && (storedW > storedH) == (frameW > frameH)
