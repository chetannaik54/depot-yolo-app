package com.depot.yolo.pipeline

import android.graphics.Bitmap
import android.graphics.RectF
import com.depot.yolo.AppearanceReid
import com.depot.yolo.Detection
import com.depot.yolo.analytics.AnalyticsEngine
import com.depot.yolo.analytics.EventType
import com.depot.yolo.analytics.LineDef
import com.depot.yolo.analytics.Pt
import com.depot.yolo.analytics.ZoneDef
import com.depot.yolo.analytics.ZoneType
import com.depot.yolo.source.Frame
import com.depot.yolo.track.ByteTracker
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

/** Pipeline behaviour driven purely by frame timestamps (the basis of repeatable video replay). */
class FramePipelineTest {

    /** Returns scripted detections for a given frame index. */
    private class ScriptedDetector(var frameIndex: Int = 0, private val script: (Int) -> List<Detection>) : FrameDetector {
        override fun detect(bitmap: Bitmap): List<Detection> = script(frameIndex)
        override val lastPrepNs = 1L
        override val lastInferNs = 2L
        override val lastPostNs = 3L
    }

    private fun det(cx: Float, cy: Float, label: String = "box", w: Float = 0.1f, h: Float = 0.2f) =
        Detection(RectF(cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2), label, 0.9f)

    private class Rig(val detector: ScriptedDetector, val engine: AnalyticsEngine, val pipeline: FramePipeline)

    private fun rig(script: (Int) -> List<Detection>, configure: (AnalyticsEngine) -> Unit = {}): Rig {
        val detector = ScriptedDetector(script = script)
        val engine = AnalyticsEngine().also(configure)
        return Rig(detector, engine, FramePipeline({ detector }, ByteTracker(), AppearanceReid(), engine) { false })
    }

    private val gate = LineDef("L1", "Gate", Pt(0.5f, 0f), Pt(0.5f, 1f))
    private val bay = ZoneDef("Z1", "Bay", ZoneType.DISPATCH, listOf(Pt(0.55f, 0.1f), Pt(1f, 0.1f), Pt(1f, 1f), Pt(0.55f, 1f)))

    /** One object walks left->right across the gate line and into the bay: 60 frames at 10 fps. */
    private val walk: (Int) -> List<Detection> = { i -> listOf(det(0.2f + i * 0.012f, 0.6f)) }
    private val configure: (AnalyticsEngine) -> Unit = { it.lines = listOf(gate); it.zones = listOf(bay) }

    private fun frame(i: Int, base: Long) = Frame(Bitmap(), base + i * 100L, i.toLong())

    /** Tracks and events of one frame as a string, so two runs can be compared exactly. */
    private fun render(r: FrameResult) =
        r.tracks.joinToString(";") { "${it.trackId}:${it.label}:%.4f,%.4f".format(it.box.left, it.box.top) } +
            "|" + r.events.joinToString(";") { "${it.type}@${it.ts}#${it.trackId}:${it.source}:${it.detail}" }

    private fun runWalk(r: Rig, base: Long, pauseMs: Long = 0): List<String> =
        (0 until 60).map { i ->
            if (pauseMs > 0) Thread.sleep(pauseMs)
            r.detector.frameIndex = i
            render(r.pipeline.process(frame(i, base))!!)
        }

    @Test fun trackExpiryFollowsFrameTimeNotWallClock() {
        // Object seen, absent for a gap, then back. Frames are processed in microseconds of wall time,
        // so only the *frame timestamps* can make the tracker forget it.
        fun keepsId(gapFrames: Int): Boolean {
            val r = rig(script = { i -> if (i < 10 || i >= 10 + gapFrames) listOf(det(0.5f, 0.5f)) else emptyList() })
            val ids = ArrayList<Int>()
            for (i in 0 until 10 + gapFrames + 5) {
                r.detector.frameIndex = i
                r.pipeline.process(frame(i, 5_000_000))!!.tracks.firstOrNull()?.let { ids += it.trackId }
            }
            assertTrue(ids.isNotEmpty())
            return ids.toSet().size == 1
        }
        assertTrue("1.5 s of frame time: id is kept", keepsId(15))
        assertTrue("5 s of frame time (> 4 s memory): a new id is issued", !keepsId(50))
    }

    @Test fun resultsDoNotDependOnProcessingSpeed() {
        val fast = runWalk(rig(walk, configure), base = 1_700_000_000_000L)
        val slow = runWalk(rig(walk, configure), base = 1_700_000_000_000L, pauseMs = 3)
        assertEquals(fast, slow)
        assertTrue("the walk must produce a line crossing", fast.any { it.contains("LINE_CROSS") })
        assertTrue("the walk must produce a zone entry", fast.any { it.contains("ZONE_ENTER") })
    }

    @Test fun replayAfterResetIsIdenticalToFirstRun() {
        val r = rig(walk, configure)
        val first = runWalk(r, base = 1_000L)
        val heatFirst = r.engine.heat.sum()
        r.pipeline.reset()
        assertEquals("heatmap cleared by reset", 0f, r.engine.heat.sum(), 0f)
        val second = runWalk(r, base = 1_000L)
        assertEquals("ids restart and events repeat exactly", first, second)
        assertEquals("heatmap is not doubled", heatFirst, r.engine.heat.sum(), 0.001f)
    }

    @Test fun eventTimestampsAreFrameTimestamps() {
        val base = 42_000_000L
        val r = rig(walk, configure)
        val events = (0 until 60).flatMap { i -> r.detector.frameIndex = i; r.pipeline.process(frame(i, base))!!.events }
        assertTrue(events.any { it.type == EventType.LINE_CROSS })
        assertTrue("event ts must come from frame time, not the wall clock", events.all { it.ts in base..(base + 6_000) })
    }

    @Test fun pipelineIsBoundToOneThread() {
        val r = rig(walk, configure)
        r.pipeline.process(frame(0, 0))
        assertNotNull(r.pipeline.threadName)

        var error: Throwable? = null
        Thread({ try { r.pipeline.process(frame(1, 0)) } catch (e: Throwable) { error = e } }, "other").apply { start(); join() }
        assertTrue("processing on a second thread must be rejected: $error", error is IllegalStateException)

        error = null
        Thread({ try { r.pipeline.reset() } catch (e: Throwable) { error = e } }, "other2").apply { start(); join() }
        assertTrue("reset on a second thread must be rejected too", error is IllegalStateException)

        r.pipeline.reset()   // the owning thread is still fine
    }

    @Test fun noDetectorMeansNoResult() {
        val p = FramePipeline({ null }, ByteTracker(), AppearanceReid(), AnalyticsEngine()) { false }
        assertNull(p.process(frame(0, 0)))
    }

    @Test fun stageTimingsAreReported() {
        val r = rig(walk, configure)
        val res = r.pipeline.process(frame(0, 0))!!
        assertEquals(listOf("letterbox+fill", "model", "decode+nms", "track", "analytics"), res.stageNanos.map { it.first })
        assertEquals(2L, res.stageNanos.first { it.first == "model" }.second)
    }
}
