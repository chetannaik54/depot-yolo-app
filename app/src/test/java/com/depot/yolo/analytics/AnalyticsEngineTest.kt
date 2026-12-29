package com.depot.yolo.analytics

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Test

class AnalyticsEngineTest {

    private fun tr(id: Int, label: String, cx: Float, bottom: Float, w: Float = 0.06f, h: Float = 0.12f) =
        TrackInput(id, label, cx - w / 2, bottom - h, cx + w / 2, bottom)

    /** Runs frames at 10 fps; [pos] gives the tracks for frame i. Returns all events. */
    private fun run(
        engine: AnalyticsEngine, frames: Int, startMs: Long = 0L,
        pos: (Int) -> List<TrackInput>,
    ): List<EventRecord> {
        val all = ArrayList<EventRecord>()
        for (i in 0 until frames) all += engine.process(pos(i), startMs + i * 100L)
        return all
    }

    private val vLine = LineDef("L1", "Gate", Pt(0.5f, 0f), Pt(0.5f, 1f))

    @Test fun geometry() {
        assertTrue(Geo.segmentsCross(Pt(0.4f, 0.5f), Pt(0.6f, 0.5f), Pt(0.5f, 0f), Pt(0.5f, 1f)))
        assertFalse(Geo.segmentsCross(Pt(0.4f, 0.5f), Pt(0.45f, 0.5f), Pt(0.5f, 0f), Pt(0.5f, 1f)))
        val sq = listOf(Pt(0.2f, 0.2f), Pt(0.8f, 0.2f), Pt(0.8f, 0.8f), Pt(0.2f, 0.8f))
        assertTrue(Geo.inPolygon(Pt(0.5f, 0.5f), sq))
        assertFalse(Geo.inPolygon(Pt(0.9f, 0.5f), sq))
        assertFalse(Geo.inPolygon(Pt(0.5f, 0.1f), sq))
    }

    @Test fun lineCrossingDirectionAndCount() {
        val e = AnalyticsEngine().apply { lines = listOf(vLine) }
        // Moves left -> right across x=0.5: against the normal (-1,0) => OUT
        val ev1 = run(e, 20) { i -> listOf(tr(1, "box", 0.3f + i * 0.02f, 0.6f)) }
        assertEquals(1, ev1.count { it.type == EventType.LINE_CROSS })
        assertEquals("OUT", ev1.first { it.type == EventType.LINE_CROSS }.detail)
        // Another object moves right -> left => IN
        val ev2 = run(e, 20, 10_000) { i -> listOf(tr(2, "box", 0.7f - i * 0.02f, 0.6f)) }
        assertEquals(1, ev2.count { it.type == EventType.LINE_CROSS })
        assertEquals("IN", ev2.first { it.type == EventType.LINE_CROSS }.detail)
    }

    @Test fun jitterOnLineCountsOnce() {
        val e = AnalyticsEngine().apply { lines = listOf(vLine) }
        // Hovers around x=0.5 flipping sides every frame (jitter) for 1.5 s.
        val ev = run(e, 15) { i -> listOf(tr(1, "box", if (i < 3) 0.45f else if (i % 2 == 0) 0.47f else 0.53f, 0.6f)) }
        assertEquals(1, ev.count { it.type == EventType.LINE_CROSS })
    }

    @Test fun noCrossingWhenStayingOneSide() {
        val e = AnalyticsEngine().apply { lines = listOf(vLine) }
        val ev = run(e, 30) { i -> listOf(tr(1, "box", 0.2f + i * 0.005f, 0.6f)) }
        assertEquals(0, ev.count { it.type == EventType.LINE_CROSS })
    }

    @Test fun zoneEnterExitAndDwell() {
        val zone = ZoneDef("Z1", "Dock", ZoneType.DISPATCH,
            listOf(Pt(0.5f, 0.2f), Pt(0.9f, 0.2f), Pt(0.9f, 0.9f), Pt(0.5f, 0.9f)))
        val e = AnalyticsEngine().apply { zones = listOf(zone); settings = Settings(dwellAlertSec = 3) }
        // Walk in, stay 5 s (dwell alert at 3 s), walk out.
        val ev = run(e, 100) { i ->
            val x = when { i < 10 -> 0.3f + i * 0.03f; i < 70 -> 0.7f; else -> 0.7f - (i - 70) * 0.03f }
            listOf(tr(1, "person", x, 0.6f))
        }
        assertEquals(1, ev.count { it.type == EventType.ZONE_ENTER })
        assertEquals(1, ev.count { it.type == EventType.ZONE_EXIT })
        assertEquals(1, ev.count { it.type == EventType.DWELL_ALERT })
        assertTrue(ev.first { it.type == EventType.ZONE_EXIT }.detail.startsWith("dwell="))
        assertEquals(0, e.occupancy["Z1"] ?: 0)
    }

    @Test fun boundaryJitterDoesNotFlapOrReAlert() {
        val zone = ZoneDef("Z9", "Danger", ZoneType.RESTRICTED,
            listOf(Pt(0.5f, 0.2f), Pt(0.9f, 0.2f), Pt(0.9f, 0.9f), Pt(0.5f, 0.9f)))
        val e = AnalyticsEngine().apply { zones = listOf(zone) }
        // Walks in, then jitters across the x=0.5 edge every few frames for 6 s.
        val ev = run(e, 80) { i ->
            val x = if (i < 10) 0.4f + i * 0.02f else if ((i / 3) % 2 == 0) 0.52f else 0.48f
            listOf(tr(1, "person", x, 0.6f))
        }
        assertEquals(1, ev.count { it.type == EventType.ZONE_ENTER })
        assertEquals(1, ev.count { it.type == EventType.RESTRICTED_ALERT })
        assertEquals(0, ev.count { it.type == EventType.ZONE_EXIT })
    }

    @Test fun storageZoneNeverRaisesDwellAlert() {
        val zone = ZoneDef("Z1", "Rack", ZoneType.STORAGE,
            listOf(Pt(0.5f, 0.2f), Pt(0.9f, 0.2f), Pt(0.9f, 0.9f), Pt(0.5f, 0.9f)))
        val e = AnalyticsEngine().apply { zones = listOf(zone); settings = Settings(dwellAlertSec = 1) }
        val ev = run(e, 100) { listOf(tr(1, "reel", 0.7f, 0.6f)) }
        assertEquals(0, ev.count { it.type == EventType.DWELL_ALERT })
        assertEquals(1, e.occupancy["Z1"])
    }

    @Test fun restrictedZoneAlert() {
        val zone = ZoneDef("Z9", "Danger", ZoneType.RESTRICTED,
            listOf(Pt(0.5f, 0.2f), Pt(0.9f, 0.2f), Pt(0.9f, 0.9f), Pt(0.5f, 0.9f)))
        val e = AnalyticsEngine().apply { zones = listOf(zone) }
        val ev = run(e, 20) { i -> listOf(tr(1, "person", 0.3f + i * 0.03f, 0.6f)) }
        assertEquals(1, ev.count { it.type == EventType.RESTRICTED_ALERT })
    }

    @Test fun loadingSessionCountsItemsAndEnds() {
        val zone = ZoneDef("Z2", "Bay 1", ZoneType.LOADING,
            listOf(Pt(0.5f, 0.1f), Pt(1f, 0.1f), Pt(1f, 1f), Pt(0.5f, 1f)))
        val e = AnalyticsEngine().apply { zones = listOf(zone); lines = listOf(vLine) }
        val ev = ArrayList<EventRecord>()
        // 5 s: truck parked in bay; two bags cross the line into the bay (OUT per normal).
        ev += run(e, 50) { i ->
            val l = arrayListOf(tr(10, "truck", 0.8f, 0.9f, 0.3f, 0.5f))
            if (i in 5..25) l += tr(1, "bag", 0.3f + (i - 5) * 0.02f, 0.5f)
            if (i in 20..40) l += tr(2, "bag", 0.3f + (i - 20) * 0.02f, 0.7f)
            l
        }
        assertEquals(1, ev.count { it.type == EventType.SESSION_START })
        // Truck leaves; session ends after the 5 s gap.
        ev += run(e, 100, 5_000) { i -> listOf(tr(3, "person", 0.1f, 0.5f)) }
        val end = ev.firstOrNull { it.type == EventType.SESSION_END }
        assertNotNull(end)
        assertTrue(end!!.detail, end.detail.contains("out=bag:2"))
        assertEquals("truck", end.label)
    }

    @Test fun forkliftIdleReportedOnce() {
        val e = AnalyticsEngine().apply { settings = Settings(idleSec = 5) }
        val ev = run(e, 120) { listOf(tr(1, "forklift", 0.5f, 0.7f)) }
        assertEquals(1, ev.count { it.type == EventType.FORKLIFT_IDLE })
    }

    @Test fun pickupAndDropAssociatedWithForklift() {
        val e = AnalyticsEngine()
        val ev = ArrayList<EventRecord>()
        // Reel sits still 5 s, forklift beside it. Then both move right together, then stop.
        ev += run(e, 200) { i ->
            val moving = i in 50..100
            val dx = if (moving) (i - 50) * 0.01f else if (i > 100) 0.5f else 0f
            listOf(
                tr(1, "reel", 0.30f + dx, 0.6f),
                tr(2, "forklift", 0.38f + dx, 0.6f, 0.12f, 0.2f),
            )
        }
        assertEquals(1, ev.count { it.type == EventType.PICKUP })
        assertEquals("forklift #2", ev.first { it.type == EventType.PICKUP }.source)
        assertEquals(1, ev.count { it.type == EventType.DROP })
        assertEquals(0, ev.count { it.type == EventType.UNEXPECTED_MOVE })
    }

    @Test fun unexpectedMovementWhenNobodyNearby() {
        val e = AnalyticsEngine()
        val ev = run(e, 300) { i ->
            // Stationary for 15 s, then slides away alone.
            val x = if (i < 150) 0.3f else 0.3f + (i - 150) * 0.01f
            listOf(tr(1, "reel", x, 0.6f))
        }
        assertEquals(1, ev.count { it.type == EventType.UNEXPECTED_MOVE })
        assertEquals(0, ev.count { it.type == EventType.PICKUP })
    }

    @Test fun personMovingItemIsNotUnexpected() {
        val e = AnalyticsEngine()
        val ev = run(e, 300) { i ->
            val x = if (i < 150) 0.3f else 0.3f + (i - 150) * 0.01f
            listOf(tr(1, "reel", x, 0.6f), tr(2, "person", x + 0.06f, 0.6f, 0.08f, 0.3f))
        }
        assertEquals(0, ev.count { it.type == EventType.UNEXPECTED_MOVE })
    }

    @Test fun unaccountedWhenStationaryItemVanishesMidFrame() {
        val e = AnalyticsEngine()
        val ev = ArrayList<EventRecord>()
        ev += run(e, 400) { listOf(tr(1, "reel", 0.5f, 0.6f)) }           // 40 s stationary
        ev += run(e, 100, 40_000) { emptyList() }                         // vanishes
        assertEquals(1, ev.count { it.type == EventType.UNACCOUNTED })
    }

    @Test fun itemLeavingAtEdgeIsNotUnaccounted() {
        val e = AnalyticsEngine()
        val ev = ArrayList<EventRecord>()
        ev += run(e, 400) { listOf(tr(1, "reel", 0.97f, 0.97f)) }
        ev += run(e, 100, 40_000) { emptyList() }
        assertEquals(0, ev.count { it.type == EventType.UNACCOUNTED })
    }

    @Test fun heatmapAccumulates() {
        val e = AnalyticsEngine()
        run(e, 10) { listOf(tr(1, "box", 0.5f, 0.5f)) }
        assertEquals(10f, e.heat.sum(), 0.001f)
    }

    @Test fun resetForgetsStateAndRepeatsIdentically() {
        val zone = ZoneDef("Z2", "Bay 1", ZoneType.LOADING,
            listOf(Pt(0.5f, 0.1f), Pt(1f, 0.1f), Pt(1f, 1f), Pt(0.5f, 1f)))
        val e = AnalyticsEngine().apply { zones = listOf(zone); lines = listOf(vLine) }
        fun scenario() = run(e, 80) { i ->
            val l = arrayListOf(tr(10, "truck", 0.8f, 0.9f, 0.3f, 0.5f))
            if (i in 5..25) l += tr(1, "bag", 0.3f + (i - 5) * 0.02f, 0.5f)
            l
        }.map { "${it.type}@${it.ts}#${it.trackId}:${it.source}:${it.detail}" }

        val first = scenario()
        val heat1 = e.heat.sum()
        assertTrue(first.any { it.startsWith(EventType.SESSION_START) })
        e.reset()
        assertEquals(0f, e.heat.sum(), 0f)
        assertEquals(emptyMap<String, Int>(), e.occupancy)
        val second = scenario()
        assertEquals("a replay after reset must repeat the same events", first, second)
        assertEquals(heat1, e.heat.sum(), 0.001f)
    }

    @Test fun plateIsReportedInTheLoadingSession() {
        val zone = ZoneDef("Z2", "Bay 1", ZoneType.LOADING,
            listOf(Pt(0.5f, 0.1f), Pt(1f, 0.1f), Pt(1f, 1f), Pt(0.5f, 1f)))
        fun sessionEnd(plateAtFrame: Int?): String {
            val e = AnalyticsEngine().apply { zones = listOf(zone) }
            val ev = ArrayList<EventRecord>()
            for (i in 0 until 50) {
                ev += e.process(listOf(tr(10, "truck", if (i < 10) 0.3f else 0.8f, 0.9f, 0.3f, 0.5f)), i * 100L)
                if (i == plateAtFrame) e.setPlate(10, "KA01AB1234")
            }
            ev += run(e, 100, 5_000) { emptyList() }
            return ev.first { it.type == EventType.SESSION_END }.detail
        }
        assertTrue("read before entering the bay", sessionEnd(3).endsWith("; plate=KA01AB1234"))
        assertTrue("read while in the bay", sessionEnd(30).endsWith("; plate=KA01AB1234"))
        assertFalse("no plate, unchanged text", sessionEnd(null).contains("plate"))
        AnalyticsEngine().setPlate(99, "X")   // unknown track: ignored
    }
}
