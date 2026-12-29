package com.depot.yolo.anpr

/** Normalized 0..1 rectangle. */
data class NRect(val left: Float, val top: Float, val right: Float, val bottom: Float) {
    val area get() = (right - left) * (bottom - top)
}

/** Accepts a plate for a track only when several photos agree, so one misread is never logged. */
class PlateVoter(private val minVotes: Int = 3, private val minShare: Float = 0.7f) {
    private val votes = HashMap<Int, HashMap<String, Int>>()
    private val accepted = HashMap<Int, String>()

    /** Adds one read. Returns the plate at the moment it becomes accepted, otherwise null. */
    fun vote(trackId: Int, plate: String): String? {
        if (trackId in accepted) return null
        val v = votes.getOrPut(trackId) { HashMap() }
        v[plate] = (v[plate] ?: 0) + 1
        val best = v.maxByOrNull { it.value }!!
        if (best.value < minVotes || best.value < minShare * v.values.sum()) return null
        accepted[trackId] = best.key
        votes.remove(trackId)
        return best.key
    }

    fun plates(): Map<Int, String> = HashMap(accepted)
    fun isDone(trackId: Int) = trackId in accepted
    fun reset() { votes.clear(); accepted.clear() }
}

/** Stops one parked truck from being logged again when its track ID changes. */
class RecentPlates(private val windowMs: Long = 120_000L) {
    private val lastSeen = HashMap<String, Long>()

    /** Marks a plate as present now. Returns true when it was not seen within the window. */
    fun seen(plate: String, now: Long): Boolean {
        lastSeen.values.removeAll { now - it > windowMs }
        return lastSeen.put(plate, now) == null
    }
}

data class Candidate(val trackId: Int, val box: NRect)

/** Decides which vehicle to photograph next: one photo at a time, biggest unread vehicle first. */
class AnprScheduler(
    private val intervalMs: Long = 400L,
    private val slowIntervalMs: Long = 3_000L,
    private val fastAttempts: Int = 15,
    private val minArea: Float = 0.03f,
) {
    private class Attempts(var count: Int = 0, var lastMs: Long = Long.MIN_VALUE / 2)
    private val attempts = HashMap<Int, Attempts>()
    private var lastAny = Long.MIN_VALUE / 2

    fun next(vehicles: List<Candidate>, isDone: (Int) -> Boolean, now: Long): Candidate? {
        if (now - lastAny < intervalMs) return null
        val pick = vehicles
            .filter { it.box.area >= minArea && !isDone(it.trackId) }
            .filter { v ->
                val a = attempts[v.trackId]
                // A plate that cannot be read (dirty, hidden) is retried slowly instead of forever at full rate.
                a == null || a.count < fastAttempts || now - a.lastMs >= slowIntervalMs
            }
            .maxByOrNull { it.box.area } ?: return null
        attempts.getOrPut(pick.trackId) { Attempts() }.apply { count++; lastMs = now }
        lastAny = now
        return pick
    }

    fun reset() { attempts.clear(); lastAny = Long.MIN_VALUE / 2 }
}

/** Maps a box found in the small analysis frame onto the high-resolution photo. */
object PhotoCrop {
    /**
     * @param box box in the upright analysis frame; [frameAspect] = its width / height.
     * @param rawW photo size as stored, before the clockwise [rotation] that makes it upright.
     * @return pixel rect [left, top, right, bottom] in the stored photo, enlarged by [margin] of the box
     *   because the vehicle moves a little between the frame and the photo; null if it is degenerate.
     */
    fun rect(box: NRect, frameAspect: Float, rawW: Int, rawH: Int, rotation: Int, margin: Float = 0.12f): IntArray? {
        val mx = (box.right - box.left) * margin
        val my = (box.bottom - box.top) * margin
        val l = box.left - mx; val r = box.right + mx; val t = box.top - my; val b = box.bottom + my

        var raw = when (rotation) {                    // undo the clockwise rotation
            90 -> NRect(t, 1 - r, b, 1 - l)
            180 -> NRect(1 - r, 1 - b, 1 - l, 1 - t)
            270 -> NRect(1 - b, l, 1 - t, r)
            else -> NRect(l, t, r, b)
        }
        // Both images are centred crops of the same sensor: the wider one has lost height, the other width.
        val frameRawAspect = if (rotation % 180 != 0) 1 / frameAspect else frameAspect
        val k = rawW / rawH.toFloat() / frameRawAspect
        if (k > 1.02f) raw = raw.copy(top = 0.5f + (raw.top - 0.5f) * k, bottom = 0.5f + (raw.bottom - 0.5f) * k)
        else if (k < 0.98f) raw = raw.copy(left = 0.5f + (raw.left - 0.5f) / k, right = 0.5f + (raw.right - 0.5f) / k)
        val out = intArrayOf(
            (raw.left * rawW).toInt().coerceIn(0, rawW), (raw.top * rawH).toInt().coerceIn(0, rawH),
            (raw.right * rawW).toInt().coerceIn(0, rawW), (raw.bottom * rawH).toInt().coerceIn(0, rawH),
        )
        return if (out[2] - out[0] >= 32 && out[3] - out[1] >= 32) out else null
    }
}
