package com.depot.yolo.pipeline

import android.graphics.Bitmap
import android.graphics.RectF
import com.depot.yolo.AppearanceReid
import com.depot.yolo.Detection
import com.depot.yolo.analytics.AnalyticsEngine
import com.depot.yolo.source.Frame
import com.depot.yolo.track.ByteTracker
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class DetectionFilterTest {
    private val model = listOf("person", "truck", "cell phone", "Chair")
    private fun d(label: String, score: Float) = Detection(RectF(.4f, .4f, .6f, .6f), label, score)

    @Test fun defaultsKeepEverythingTheDetectorReports() {
        val all = listOf(d("person", .10f), d("truck", .9f), d("Chair", .3f))
        assertEquals(all, DetectionFilter.NONE.apply(all))
        assertEquals(all, DetectionFilter.of(emptySet(), model, DetectionFilter.DEFAULT_KEEP_PERCENT).apply(all))
    }

    @Test fun keepsOnlyChosenClasses() {
        val f = DetectionFilter.of(setOf("truck", "chair", "cell phone"), model, 10)
        assertEquals(listOf("truck", "Chair", "cell phone"),
            f.apply(listOf(d("person", .9f), d("truck", .9f), d("Chair", .9f), d("cell phone", .9f))).map { it.label })
    }

    @Test fun choiceUnknownToTheModelDoesNotHideEverything() {
        assertEquals(1, DetectionFilter.of(setOf("reel"), model, 10).apply(listOf(d("person", .9f))).size)
        assertEquals("the known part still applies", setOf("truck"), DetectionFilter.of(setOf("reel", "truck"), model, 10).classes)
    }

    @Test fun minimumIsInclusive() {
        val f = DetectionFilter.of(emptySet(), model, 40)
        assertEquals(listOf(.40f, .41f), f.apply(listOf(d("person", .39f), d("person", .40f), d("person", .41f))).map { it.score })
    }

    /** The reported case: shoes seen as "person", 65% for a moment and then 39%. */
    private fun shoes(filter: DetectionFilter): Int {
        var score = .65f
        val det = object : FrameDetector {
            override fun detect(bitmap: Bitmap) = listOf(d("person", score))
            override val lastPrepNs = 0L; override val lastInferNs = 0L; override val lastPostNs = 0L
        }
        val p = FramePipeline({ det }, ByteTracker(), AppearanceReid(), AnalyticsEngine(), { filter }) { false }
        var last = 0
        for (i in 0 until 20) { if (i == 3) score = .39f; last = p.process(Frame(Bitmap(), i * 100L))!!.tracks.size }
        return last
    }

    @Test fun falsePersonIsDroppedByEitherSetting() {
        assertEquals("default behaviour is unchanged: it lingers", 1, shoes(DetectionFilter.of(emptySet(), model, 10)))
        assertEquals(0, shoes(DetectionFilter.of(emptySet(), model, 45)))
        assertEquals(0, shoes(DetectionFilter.of(setOf("truck"), model, 10)))
    }

    @Test fun trackSurvivesADipAboveTheMinimum() {
        assertTrue(shoes(DetectionFilter.of(setOf("person"), model, 35)) == 1)
    }
}
