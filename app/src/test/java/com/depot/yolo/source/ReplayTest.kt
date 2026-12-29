package com.depot.yolo.source

import android.graphics.Bitmap
import android.graphics.RectF
import com.depot.yolo.AppearanceReid
import com.depot.yolo.Detection
import com.depot.yolo.analytics.*
import com.depot.yolo.pipeline.FrameDetector
import com.depot.yolo.pipeline.FramePipeline
import com.depot.yolo.track.ByteTracker
import org.junit.After
import org.junit.Assert.*
import org.junit.Test
import java.util.Collections
import java.util.concurrent.CountDownLatch
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit

class ReplayTest {
    private val analysis = Executors.newSingleThreadExecutor { Thread(it, "analysis") }
    @After fun shutdown() { analysis.shutdownNow() }

    /** 30 fps with phone-like irregular timing (variable frame rate), 2 s, not starting at zero. */
    private val pts = LongArray(60) { 7_000L + it * 33_333L + (it * 7919L % 9_000L) }

    // ---- sampling ----

    @Test fun samplesAreOriginalTimestampsOnAGrid() {
        val s = FrameSampler.select(pts, 100)
        assertTrue("only real timestamps", s.all { it in pts })
        assertEquals(pts[0], s[0])
        assertEquals("strictly increasing", s.toSet().size, s.size)
        assertTrue("about 10 per second: ${s.size}", s.size in 19..21)
        for ((k, p) in s.withIndex()) assertTrue(p >= pts[0] + k * 100_000L && p < pts[0] + k * 100_000L + 45_000L)
    }

    @Test fun samplingEdgeCases() {
        assertArrayEquals("0 = every frame", pts, FrameSampler.select(pts, 0))
        assertEquals(0, FrameSampler.select(LongArray(0), 100).size)
        assertArrayEquals("video slower than the grid: each frame once",
            longArrayOf(0, 500_000, 1_000_000), FrameSampler.select(longArrayOf(0, 500_000, 1_000_000), 100))
        assertArrayEquals("exactly on the grid", longArrayOf(0, 100_000, 200_000), FrameSampler.select(longArrayOf(0, 50_000, 100_000, 150_000, 200_000), 100))
    }

    // ---- pacing ----

    @Test fun clockPacesBySpeed() {
        val c = ReplayClock()
        assertEquals("first frame at once", 0, c.delayMs(1_000, 50))
        assertEquals(100, c.delayMs(1_100, 50))
        c.speed = 2.0
        assertEquals(0, c.delayMs(1_100, 150)); assertEquals(50, c.delayMs(1_200, 150))
        c.speed = 0.25
        assertEquals(0, c.delayMs(1_200, 200)); assertEquals(400, c.delayMs(1_300, 200))
        c.speed = ReplayClock.MAX
        assertEquals(0, c.delayMs(999_999, 200))
    }

    @Test fun lateFramesDoNotCauseARaceToCatchUp() {
        val c = ReplayClock()
        c.delayMs(0, 0)
        assertEquals("small lateness keeps the schedule", 0, c.delayMs(100, 150))
        assertEquals(50, c.delayMs(200, 150))
        assertEquals("far behind: continue from here", 0, c.delayMs(300, 5_000))
        assertEquals(100, c.delayMs(400, 5_000))
    }

    @Test fun resumeStartsFresh() {
        val c = ReplayClock()
        c.delayMs(0, 0); c.reanchor()
        assertEquals(0, c.delayMs(100, 60_000)); assertEquals(100, c.delayMs(200, 60_000))
    }

    @Test fun rotationIsAppliedOnlyWhenTheFrameIsStillSideways() {
        assertFalse("already upright", needsRotation(1920, 1080, 90, 360, 640))
        assertTrue("still sideways", needsRotation(1920, 1080, 90, 640, 360))
        assertFalse(needsRotation(1920, 1080, 0, 640, 360))
        assertFalse(needsRotation(1080, 1080, 90, 640, 640))
    }

    // ---- the source with the real pipeline ----

    private inner class FakeDecoder(val broken: Set<Long> = emptySet()) : VideoDecoder {
        override val frameTimesUs = pts
        var closed = false
        override fun decode(ptsUs: Long): Bitmap? {
            assertEquals("video-decoder", Thread.currentThread().name)
            return if (ptsUs in broken) null else Bitmap(640, 360)
        }
        override fun close() { closed = true }
    }

    private class Run(val source: ReplayFrameSource, val log: MutableList<String>, val times: MutableList<Long>,
                      val progress: MutableList<ReplayProgress>)

    private fun newRun(step: Long = 0, base: Long = 1_700_000_000_000L, decoder: () -> VideoDecoder = { FakeDecoder() },
                       perFrame: (Int) -> Unit = {}, onEnd: () -> Unit): Run {
        var index = 0
        val detector = object : FrameDetector {
            override fun detect(bitmap: Bitmap): List<Detection> {
                val x = 0.2f + index * 0.011f
                return listOf(Detection(RectF(x - .05f, .4f, x + .05f, .6f), "person", .9f))
            }
            override val lastPrepNs = 0L; override val lastInferNs = 0L; override val lastPostNs = 0L
        }
        val engine = AnalyticsEngine().apply {
            lines = listOf(LineDef("L", "Gate", Pt(.5f, 0f), Pt(.5f, 1f)))
            zones = listOf(ZoneDef("Z", "Bay", ZoneType.DISPATCH, listOf(Pt(.3f, .1f), Pt(.7f, .1f), Pt(.7f, 1f), Pt(.3f, 1f))))
            settings = Settings(dwellAlertSec = 1)
        }
        val pipeline = FramePipeline({ detector }, ByteTracker(), AppearanceReid(), engine) { false }
        val log = Collections.synchronizedList(ArrayList<String>())
        val times = Collections.synchronizedList(ArrayList<Long>())
        val progress = Collections.synchronizedList(ArrayList<ReplayProgress>())
        val src = ReplayFrameSource(decoder, analysis, step, base,
            onReset = { pipeline.reset(); log.clear(); times.clear() },
            onProgress = { progress += it; if (it.state == ReplayState.ENDED || it.state == ReplayState.ERROR) onEnd() })
        val r = Run(src, log, times, progress)
        src.start { f ->
            assertEquals("analysis", Thread.currentThread().name)
            index = f.index.toInt()
            val res = pipeline.process(f)!!
            times += f.timestampMs
            log += res.tracks.joinToString { "${it.trackId}@${it.box.left}" } + "|" +
                res.events.joinToString { "${it.type}@${it.ts}:${it.detail}" }
            perFrame(index)
        }
        return r
    }

    private fun play(speed: Double, perFrame: (Int) -> Unit = {}, step: Long = 0): Run {
        val end = CountDownLatch(1)
        val r = newRun(step = step, perFrame = perFrame) { end.countDown() }
        r.source.setSpeed(speed)
        assertTrue("replay must finish", end.await(20, TimeUnit.SECONDS))
        r.source.stop(); assertTrue(r.source.join(2_000))
        return r
    }

    @Test fun maxSpeedDropsNothingEvenWhenAnalysisIsSlow() {
        val r = play(ReplayClock.MAX, perFrame = { Thread.sleep(5) })
        assertEquals("every frame, in order, with its own timestamp", pts.map { 1_700_000_000_000L + it / 1000 }, r.times.toList())
        assertEquals(60, r.progress.last().done); assertEquals(0, r.progress.last().failed)
    }

    @Test fun speedDoesNotChangeResults() {
        val max = play(ReplayClock.MAX); val fast = play(4.0); val slowDevice = play(ReplayClock.MAX, perFrame = { Thread.sleep(4) })
        assertEquals(max.log.toList(), fast.log.toList()); assertEquals(max.log.toList(), slowDevice.log.toList())
        for (type in listOf("LINE_CROSS", "ZONE_ENTER", "DWELL_ALERT")) assertEquals(type, 1, max.log.count { type in it })
    }

    @Test fun pauseFreezesVideoTimeSoDwellIsUnaffected() {
        val reference = play(ReplayClock.MAX)
        val end = CountDownLatch(1); val reached = CountDownLatch(1); lateinit var r: Run
        val ready = CountDownLatch(1)
        r = newRun(perFrame = { if (it == 20) { ready.await(); r.source.pause(); reached.countDown() } }) { end.countDown() }
        r.source.setSpeed(ReplayClock.MAX); ready.countDown()
        assertTrue(reached.await(5, TimeUnit.SECONDS))
        Thread.sleep(1_300)                                             // longer than the 1 s dwell limit
        assertEquals("nothing is analysed while paused", 21, r.times.size)
        assertEquals(ReplayState.PAUSED, r.progress.last().state)
        r.source.resume()
        assertTrue(end.await(10, TimeUnit.SECONDS)); r.source.stop()
        assertEquals(reference.log.toList(), r.log.toList())
    }

    @Test fun restartRepeatsExactlyFromMidwayAndAfterTheEnd() {
        val reference = play(ReplayClock.MAX)
        var end = CountDownLatch(1); val ready = CountDownLatch(1); var restarted = false; lateinit var r: Run
        r = newRun(perFrame = { if (it == 30 && !restarted) { ready.await(); restarted = true; r.source.restart() } }) { end.countDown() }
        r.source.setSpeed(ReplayClock.MAX); ready.countDown()
        assertTrue(end.await(10, TimeUnit.SECONDS))
        assertEquals("restart midway", reference.log.toList(), r.log.toList())
        end = CountDownLatch(1); r.source.restart()
        assertTrue(end.await(10, TimeUnit.SECONDS)); r.source.stop()
        assertEquals("restart after the end", reference.log.toList(), r.log.toList())
    }

    @Test fun normalSpeedTakesRealTime() {
        val t = System.nanoTime(); play(2.0, step = 100); val ms = (System.nanoTime() - t) / 1_000_000
        assertTrue("1.9 s of video at 2x took $ms ms", ms in 850..2_500)
    }

    @Test fun undecodableFramesAreReportedNotHidden() {
        val end = CountDownLatch(1)
        val r = newRun(decoder = { FakeDecoder(broken = setOf(pts[5], pts[6])) }) { end.countDown() }
        r.source.setSpeed(ReplayClock.MAX)
        assertTrue(end.await(10, TimeUnit.SECONDS)); r.source.stop()
        assertEquals(2, r.progress.last().failed); assertEquals(58, r.times.size)
    }

    @Test fun badFileEndsInErrorAndStopClosesTheDecoder() {
        val end = CountDownLatch(1)
        val bad = newRun(decoder = { throw IllegalArgumentException("No video track in this file") }) { end.countDown() }
        assertTrue(end.await(5, TimeUnit.SECONDS))
        assertEquals("No video track in this file", bad.progress.last().error)

        val d = FakeDecoder(); val started = CountDownLatch(1)
        val r = newRun(decoder = { d }, perFrame = { started.countDown() }) {}
        assertTrue(started.await(5, TimeUnit.SECONDS)); r.source.stop()
        assertTrue(r.source.join(2_000)); assertTrue(d.closed)
    }
}
