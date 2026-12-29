package com.depot.yolo.track

import android.graphics.RectF
import com.depot.yolo.Detection
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import java.util.Random

/** Scenario tests for ByteTracker (Kalman + Hungarian + two-stage association), 10 fps timeline. */
class ByteTrackerTest {

    private fun det(
        cx: Float, cy: Float, label: String = "box", score: Float = 0.9f, w: Float = 0.1f, h: Float = 0.2f,
    ) = Detection(RectF(cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2), label, score)

    /** Feeds [frames] frames starting after [t0]; returns the last timestamp. Collects output per frame. */
    private fun feed(
        t: ByteTracker, t0: Long, frames: Int, dets: (Int) -> List<Detection>,
        out: (List<Detection>) -> Unit = {},
    ): Long {
        var now = t0
        for (i in 0 until frames) { now += 100; out(t.update(dets(i), now)) }
        return now
    }

    @Test fun movingObjectKeepsSingleId() {
        val t = ByteTracker(); val ids = HashSet<Int>()
        feed(t, 0, 40, { i -> listOf(det(0.1f + i * 0.01f, 0.5f)) }) { o -> o.forEach { ids += it.trackId } }
        assertEquals(ids.toString(), 1, ids.size)
    }

    @Test fun twoSeparatedObjectsGetTwoIds() {
        val t = ByteTracker(); val ids = HashSet<Int>(); var last = emptyList<Detection>()
        feed(t, 0, 40, { i -> listOf(det(0.1f + i * 0.015f, 0.3f), det(0.7f - i * 0.015f, 0.7f)) }) { o ->
            last = o; o.forEach { ids += it.trackId }
        }
        assertEquals(ids.toString(), 2, ids.size)
        assertEquals(2, last.size)
    }

    @Test fun occlusionShorterThanMemoryKeepsId() {
        val t = ByteTracker(); var id0 = -1; var idAfter = -2
        var now = feed(t, 0, 10, { listOf(det(0.5f, 0.5f)) }) { o -> if (o.isNotEmpty()) id0 = o[0].trackId }
        now = feed(t, now, 15, { emptyList() })                              // 1.5 s hidden
        feed(t, now, 5, { listOf(det(0.5f, 0.5f)) }) { o -> if (o.isNotEmpty()) idAfter = o[0].trackId }
        assertTrue(id0 > 0)
        assertEquals(id0, idAfter)
    }

    @Test fun disappearanceLongerThanMemoryGetsNewId() {
        val t = ByteTracker(); var id0 = -1; var idAfter = -2
        var now = feed(t, 0, 10, { listOf(det(0.5f, 0.5f)) }) { o -> if (o.isNotEmpty()) id0 = o[0].trackId }
        now = feed(t, now, 60, { emptyList() })                              // 6 s > maxLostMs (4 s)
        feed(t, now, 5, { listOf(det(0.5f, 0.5f)) }) { o -> if (o.isNotEmpty()) idAfter = o[0].trackId }
        assertTrue(id0 > 0)
        assertNotEquals(id0, idAfter)
        assertTrue(idAfter > 0)
    }

    @Test fun lowScoreDetectionsKeepTrackAlive() {
        val t = ByteTracker(); var id0 = -1; var idLow = -2
        var now = feed(t, 0, 10, { listOf(det(0.5f, 0.5f, score = 0.9f)) }) { o -> if (o.isNotEmpty()) id0 = o[0].trackId }
        feed(t, now, 10, { listOf(det(0.5f, 0.5f, score = 0.25f)) }) { o -> if (o.isNotEmpty()) idLow = o[0].trackId }
        assertEquals(id0, idLow)
    }

    @Test fun lowScoreAloneNeverStartsATrack() {
        val t = ByteTracker(); var any = false
        feed(t, 0, 20, { listOf(det(0.5f, 0.5f, score = 0.3f)) }) { o -> if (o.isNotEmpty()) any = true }
        assertTrue("a track must not start below newTrackThresh", !any)
    }

    @Test fun classChangeDoesNotStealId() {
        val t = ByteTracker(); var idA = -1; var idB = -2
        var now = feed(t, 0, 10, { listOf(det(0.5f, 0.5f, "person")) }) { o -> if (o.isNotEmpty()) idA = o[0].trackId }
        feed(t, now, 6, { listOf(det(0.5f, 0.5f, "forklift")) }) { o -> if (o.isNotEmpty()) idB = o[0].trackId }
        assertTrue(idA > 0)
        assertNotEquals(idA, idB)
    }

    @Test fun classAwareCanBeDisabled() {
        val t = ByteTracker(classAware = false); var idA = -1; var idB = -2
        var now = feed(t, 0, 10, { listOf(det(0.5f, 0.5f, "chair")) }) { o -> if (o.isNotEmpty()) idA = o[0].trackId }
        feed(t, now, 6, { listOf(det(0.5f, 0.5f, "couch")) }) { o -> if (o.isNotEmpty()) idB = o[0].trackId }
        assertEquals(idA, idB)
    }

    @Test fun jitteryStationaryObjectKeepsSingleId() {
        val t = ByteTracker(); val ids = HashSet<Int>(); val rnd = Random(1)
        feed(t, 0, 300, {
            listOf(det(0.5f + (rnd.nextFloat() - 0.5f) * 0.01f, 0.5f + (rnd.nextFloat() - 0.5f) * 0.01f))
        }) { o -> o.forEach { ids += it.trackId } }
        assertEquals(ids.toString(), 1, ids.size)
    }

    @Test fun noDuplicateIdsWithinAFrame() {
        val t = ByteTracker(); val rnd = Random(2); var dup = false
        feed(t, 0, 100, { i ->
            (0 until 12).map { k ->
                det(0.05f + (k % 6) * 0.17f + i * 0.001f, 0.2f + (k / 6) * 0.5f,
                    score = 0.3f + rnd.nextFloat() * 0.6f, w = 0.08f, h = 0.12f)
            }
        }) { o -> if (o.map { it.trackId }.toSet().size != o.size) dup = true }
        assertTrue("duplicate track ids in one frame", !dup)
    }

    @Test fun startConfidenceIsAdjustablePerModel() {
        fun tracked(score: Float, percent: Int?): Boolean {
            val t = ByteTracker(); percent?.let { t.setStartPercent(it) }; var any = false
            feed(t, 0, 10, { listOf(det(0.5f, 0.5f, score = score)) }) { o -> if (o.isNotEmpty()) any = true }
            return any
        }
        assertTrue(!tracked(0.53f, null)); assertTrue(!tracked(0.53f, 60)); assertTrue(tracked(0.61f, 60))
        assertTrue(tracked(0.53f, 40)); assertTrue(!tracked(0.36f, 40))
    }
}
