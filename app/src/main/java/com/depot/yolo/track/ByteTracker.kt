package com.depot.yolo.track

import android.graphics.RectF
import android.os.SystemClock
import com.depot.yolo.Detection
import kotlin.math.max
import kotlin.math.min

/**
 * ByteTrack (Zhang et al., 2022): associates high-score detections first, then
 * recovers occluded/blurred objects by matching leftover tracks to LOW-score detections.
 * Boxes are normalized (0..1). Not thread-safe; call update() once per frame.
 *
 * Warehouse-oriented additions over the reference implementation:
 *  - classAware: a detection can only continue a track of the same class (no IDs jumping
 *    between e.g. a person and a forklift). Set false if your model flickers between classes.
 *  - Lost tracks expire by wall-clock time (maxLostMs), not frame count, so behaviour does
 *    not depend on fps. Their motion is damped so occluded/stationary objects don't drift.
 *  - Duplicate tracks (a lost track overlapping a live one) are pruned, keeping the older.
 */
class ByteTracker(
    private var highThresh: Float = 0.5f,       // detections >= this are "high"
    private val lowThresh: Float = 0.1f,        // detections below this are discarded
    private var newTrackThresh: Float = 0.6f,   // min score to start a new track
    private val matchThresh: Float = 0.8f,      // max (1-IoU) for first association
    private val maxLostMs: Long = 4000,        // keep lost tracks this long before dropping
    private val classAware: Boolean = true,
    private val duplicateIou: Float = 0.85f,    // lost vs live overlap above this = duplicate
) {
    private enum class S { TRACKED, LOST, REMOVED }

    private inner class Track(det: Detection) {
        var box: RectF = det.box
        var score = det.score
        var label = det.label
        var id = 0
        var state = S.TRACKED
        var isActivated = false
        var frameId = 0
        var startFrame = 0
        var lastSeenMs = 0L
        private var kf: KalmanFilter.State? = null

        fun measurement() = toXyah(box)

        fun currentBox(): RectF = kf?.mean?.let { fromXyah(it) } ?: box

        fun predict() {
            val s = kf ?: return
            // Lost tracks: damp velocity so an occluded object's box settles instead of drifting.
            if (state != S.TRACKED) for (i in 4..7) s.mean[i] *= 0.5
            kf = KalmanFilter.predict(s)
        }

        fun activate(frame: Int) {
            id = nextId++
            kf = KalmanFilter.initiate(measurement())
            state = S.TRACKED
            isActivated = frame == 1
            frameId = frame
            startFrame = frame
            lastSeenMs = nowMs
        }

        fun update(d: Track, frame: Int) {
            kf = KalmanFilter.update(kf!!, d.measurement())
            state = S.TRACKED
            isActivated = true
            score = d.score; label = d.label; box = d.box
            frameId = frame
            lastSeenMs = nowMs
        }
    }

    private var frame = 0
    private var nowMs = 0L
    private var nextId = 1
    private var tracked = LinkedHashSet<Track>()
    private var lost = LinkedHashSet<Track>()

    /**
     * Sets how sure the model must be once before an object is tracked. "High" detections start 10 points lower,
     * as in the defaults (60 % / 50 %). Call from the thread that calls [update].
     */
    fun setStartPercent(percent: Int) {
        newTrackThresh = percent / 100f
        highThresh = (percent - 10) / 100f
    }

    fun reset() { frame = 0; nextId = 1; tracked = LinkedHashSet(); lost = LinkedHashSet() }

    /** Returns confirmed tracks for this frame as Detections with trackId set. */
    fun update(detections: List<Detection>, timestampMs: Long = SystemClock.elapsedRealtime()): List<Detection> {
        frame++
        nowMs = timestampMs
        val high = detections.filter { it.score >= highThresh }.map { Track(it) }
        val low = detections.filter { it.score >= lowThresh && it.score < highThresh }.map { Track(it) }

        val unconfirmed = tracked.filter { !it.isActivated }
        val pool = LinkedHashSet<Track>(tracked.filter { it.isActivated }).also { it.addAll(lost) }.toList()
        pool.forEach { it.predict() }

        val activated = ArrayList<Track>()
        val refound = ArrayList<Track>()
        val newlyLost = ArrayList<Track>()
        val removed = ArrayList<Track>()

        // 1) high-score detections vs tracked + lost
        val m1 = associate(pool, high, matchThresh)
        for ((ti, di) in m1.matches) {
            val t = pool[ti]
            if (t.state == S.TRACKED) { t.update(high[di], frame); activated += t }
            else { t.update(high[di], frame); refound += t }
        }

        // 2) leftover (still tracked) tracks vs low-score detections
        val leftover = m1.unmatchedTracks.map { pool[it] }.filter { it.state == S.TRACKED }
        val m2 = associate(leftover, low, 0.5f)
        for ((ti, di) in m2.matches) { leftover[ti].update(low[di], frame); activated += leftover[ti] }
        for (i in m2.unmatchedTracks) leftover[i].let { if (it.state != S.LOST) { it.state = S.LOST; newlyLost += it } }

        // 3) unconfirmed (1-frame-old) tracks vs remaining high detections
        val remaining = m1.unmatchedDets.map { high[it] }
        val m3 = associate(unconfirmed, remaining, 0.7f)
        for ((ti, di) in m3.matches) { unconfirmed[ti].update(remaining[di], frame); activated += unconfirmed[ti] }
        for (i in m3.unmatchedTracks) unconfirmed[i].let { it.state = S.REMOVED; removed += it }

        // 4) start new tracks from unmatched confident detections
        for (i in m3.unmatchedDets) {
            val d = remaining[i]
            if (d.score >= newTrackThresh) { d.activate(frame); activated += d }
        }

        // 5) expire long-lost tracks
        for (t in lost) if (nowMs - t.lastSeenMs > maxLostMs) { t.state = S.REMOVED; removed += t }

        tracked = LinkedHashSet<Track>(tracked.filter { it.state == S.TRACKED }).also {
            it.addAll(activated); it.addAll(refound)
        }
        lost = LinkedHashSet<Track>(lost.filter { it.state == S.LOST && it !in tracked }).also {
            it.addAll(newlyLost); it.removeAll(removed.toSet())
        }

        removeDuplicates()

        return tracked.filter { it.isActivated }.map {
            Detection(it.currentBox(), it.label, it.score, it.id)
        }
    }

    /** A lost track sitting on top of a live one is a duplicate; keep the longer-lived. */
    private fun removeDuplicates() {
        if (lost.isEmpty()) return
        val dropTracked = HashSet<Track>(); val dropLost = HashSet<Track>()
        for (a in tracked) for (b in lost) {
            if (classAware && a.label != b.label) continue
            if (iou(a.currentBox(), b.currentBox()) > duplicateIou) {
                if (frame - a.startFrame > frame - b.startFrame) dropLost += b else dropTracked += a
            }
        }
        if (dropTracked.isNotEmpty()) tracked = LinkedHashSet(tracked.filter { it !in dropTracked })
        if (dropLost.isNotEmpty()) lost = LinkedHashSet(lost.filter { it !in dropLost })
    }

    // ---- association -------------------------------------------------------------------

    private class Assignment(
        val matches: List<Pair<Int, Int>>, val unmatchedTracks: List<Int>, val unmatchedDets: List<Int>,
    )

    private fun associate(tracks: List<Track>, dets: List<Track>, thresh: Float): Assignment {
        if (tracks.isEmpty() || dets.isEmpty())
            return Assignment(emptyList(), tracks.indices.toList(), dets.indices.toList())

        val n = max(tracks.size, dets.size)
        // Pad to square with cost == thresh so padded pairs are never accepted as real matches.
        val cost = Array(n) { i -> DoubleArray(n) { j ->
            if (i < tracks.size && j < dets.size) {
                if (classAware && tracks[i].label != dets[j].label) 1.0     // never match across classes
                else 1.0 - iou(tracks[i].currentBox(), dets[j].box)
            } else thresh.toDouble()
        } }
        val assign = hungarian(cost)

        val matches = ArrayList<Pair<Int, Int>>()
        val mt = BooleanArray(tracks.size); val md = BooleanArray(dets.size)
        for (i in tracks.indices) {
            val j = assign[i]
            if (j < dets.size && cost[i][j] <= thresh) { matches += i to j; mt[i] = true; md[j] = true }
        }
        return Assignment(matches, tracks.indices.filter { !mt[it] }, dets.indices.filter { !md[it] })
    }

    /** Hungarian algorithm (O(n^3)), minimizing cost. Returns column assigned to each row. */
    private fun hungarian(a: Array<DoubleArray>): IntArray {
        val n = a.size
        val inf = Double.MAX_VALUE / 4
        val u = DoubleArray(n + 1); val v = DoubleArray(n + 1)
        val p = IntArray(n + 1); val way = IntArray(n + 1)
        for (i in 1..n) {
            p[0] = i
            var j0 = 0
            val minv = DoubleArray(n + 1) { inf }
            val used = BooleanArray(n + 1)
            do {
                used[j0] = true
                val i0 = p[j0]
                var delta = inf; var j1 = 0
                for (j in 1..n) if (!used[j]) {
                    val cur = a[i0 - 1][j - 1] - u[i0] - v[j]
                    if (cur < minv[j]) { minv[j] = cur; way[j] = j0 }
                    if (minv[j] < delta) { delta = minv[j]; j1 = j }
                }
                for (j in 0..n) if (used[j]) { u[p[j]] += delta; v[j] -= delta } else minv[j] -= delta
                j0 = j1
            } while (p[j0] != 0)
            do { val j1 = way[j0]; p[j0] = p[j1]; j0 = j1 } while (j0 != 0)
        }
        val ans = IntArray(n)
        for (j in 1..n) ans[p[j] - 1] = j - 1
        return ans
    }

    private fun iou(a: RectF, b: RectF): Double {
        val iw = min(a.right, b.right) - max(a.left, b.left)
        val ih = min(a.bottom, b.bottom) - max(a.top, b.top)
        if (iw <= 0f || ih <= 0f) return 0.0
        val inter = iw.toDouble() * ih
        return inter / (a.width().toDouble() * a.height() + b.width().toDouble() * b.height() - inter)
    }

    private fun toXyah(r: RectF): DoubleArray {
        val h = max(r.height().toDouble(), 1e-6)
        return doubleArrayOf(r.centerX().toDouble(), r.centerY().toDouble(), r.width() / h, h)
    }

    private fun fromXyah(m: DoubleArray): RectF {
        val h = max(m[3], 1e-6); val w = m[2] * h
        return RectF(
            (m[0] - w / 2).toFloat().coerceIn(0f, 1f), (m[1] - h / 2).toFloat().coerceIn(0f, 1f),
            (m[0] + w / 2).toFloat().coerceIn(0f, 1f), (m[1] + h / 2).toFloat().coerceIn(0f, 1f),
        )
    }
}
