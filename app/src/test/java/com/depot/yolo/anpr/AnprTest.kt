package com.depot.yolo.anpr

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class AnprTest {
    private fun p(s: String) = IndianPlate.parse(s)?.plate

    @Test fun cleanPlates() {
        assertEquals("KA01AB1234", p("KA 01 AB 1234"))
        assertEquals("MH12DE1433", p("mh-12-de-1433"))
        assertEquals("TN09C4567", p("TN 09 C 4567"))
        assertEquals("GJ05ABC0007", p("GJ05ABC0007"))
        assertEquals("22BH1234AA", p("22 BH 1234 AA"))
        assertEquals("KA01AB1234", p("IND KA01AB1234"))
        assertEquals("MH121234", p("MH 12 1234"))
    }

    @Test fun oneSpellingPerVehicle() {
        assertEquals("GJ01AB1234", p("GJ1AB1234"))
        assertEquals("DL1CAB1234", p("DL1CAB1234"))
        assertEquals("DL1CAB1234", p("DL01CAB1234"))
    }

    @Test fun lookAlikesFixedByPosition() {
        assertEquals("KA01AB1234", p("KAO1AB1234"))
        assertEquals("KA01AB1234", p("KA01A81234"))
        assertEquals("KA01AB1280", p("KA01AB12BO"))
        assertEquals(1, IndianPlate.parse("KAO1AB1234")!!.corrections)
        assertEquals(0, IndianPlate.parse("KA01AB1234")!!.corrections)
        assertNull("three fixes is guessing", p("KAOIAB12B4"))
    }

    @Test fun truncatedReadIsRejectedNotReinvented() {
        for (s in listOf("KA01AB123", "MH12DB143", "TN09CS456")) assertNull(s, p(s))
    }

    @Test fun textOnTrucksIsNotAPlate() {
        for (s in listOf("", "GOODS CARRIER", "HORN OK PLEASE", "9845012345", "98450 12345", "TATA MOTORS", "ALL INDIA PERMIT",
            "SPEED 40 KM", "XX01AB1234", "KA00AB1234", "KA01AB0000", "KA01AB123", "KA01AB12345", "STOP", "1613TC", "NATIONAL PERMIT",
            "KA01AO1234", "19BH1234AA")) assertNull(s, p(s))
    }

    @Test fun twoRowTruckPlate() {
        val lines = listOf(
            OcrLine("GOODS CARRIER", 0f, 0f, 400f, 40f),
            OcrLine("KA 01 AB", 100f, 200f, 260f, 240f),
            OcrLine("1234", 120f, 248f, 240f, 290f),
        )
        assertEquals("KA01AB1234", IndianPlate.find(lines)?.plate)
        assertEquals("order must not matter", "KA01AB1234", IndianPlate.find(lines.reversed())?.plate)
    }

    @Test fun splitRowIsJoinedButDistantTextIsNot() {
        val a = OcrLine("KA 01", 100f, 200f, 180f, 240f)
        assertEquals("KA01AB1234", IndianPlate.find(listOf(a, OcrLine("AB 1234", 195f, 201f, 330f, 241f)))?.plate)
        assertNull(IndianPlate.find(listOf(a, OcrLine("AB 1234", 600f, 201f, 730f, 241f))))
        assertNull(IndianPlate.find(listOf(a, OcrLine("AB 1234", 100f, 500f, 230f, 540f))))
        assertNull("different letter size", IndianPlate.find(listOf(a, OcrLine("AB 1234", 100f, 245f, 400f, 400f))))
    }

    @Test fun cleanReadBeatsCorrectedRead() {
        val r = IndianPlate.find(listOf(OcrLine("KA01A81234", 0f, 0f, 9f, 9f), OcrLine("MH12DE1433", 0f, 90f, 9f, 99f)))
        assertEquals("MH12DE1433", r?.plate)
    }

    @Test fun plateNeedsThreeAgreeingReads() {
        val v = PlateVoter()
        assertNull(v.vote(7, "KA01AB1234"))
        assertNull(v.vote(7, "KA01AB1284"))
        assertNull(v.vote(7, "KA01AB1234"))
        assertEquals("KA01AB1234", v.vote(7, "KA01AB1234"))
        assertNull("reported once", v.vote(7, "KA01AB1234"))
        assertTrue(v.isDone(7)); assertFalse(v.isDone(8))
        assertEquals(mapOf(7 to "KA01AB1234"), v.plates())
    }

    @Test fun disagreementIsNotAccepted() {
        val w = PlateVoter()
        val out = (0 until 10).flatMap { listOf(w.vote(1, "A"), w.vote(1, "B")) }
        assertTrue("50/50 split must stay undecided", out.all { it == null })
    }

    @Test fun parkedTruckIsLoggedOnce() {
        val r = RecentPlates(120_000)
        assertTrue(r.seen("X", 0))
        assertFalse(r.seen("X", 100_000))
        assertFalse("presence keeps extending the window", r.seen("X", 200_000))
        assertTrue("a later visit is a new event", r.seen("X", 400_000))
    }

    private val big = Candidate(1, NRect(0f, 0f, 0.5f, 0.5f))
    private val small = Candidate(2, NRect(0f, 0f, 0.3f, 0.3f))
    private val tiny = Candidate(3, NRect(0f, 0f, 0.1f, 0.1f))

    @Test fun schedulerPicksBiggestUnreadAndPaces() {
        val s = AnprScheduler()
        assertEquals(1, s.next(listOf(small, big, tiny), { false }, 0)?.trackId)
        assertNull("too soon", s.next(listOf(small, big), { false }, 200))
        assertEquals(2, s.next(listOf(small, big), { it == 1 }, 400)?.trackId)
        assertNull("too far away to read", s.next(listOf(tiny), { false }, 1000))
    }

    @Test fun unreadablePlateDoesNotBlockOthers() {
        val s = AnprScheduler(fastAttempts = 2)
        assertEquals(1, s.next(listOf(big, small), { false }, 0)?.trackId)
        assertEquals(1, s.next(listOf(big, small), { false }, 400)?.trackId)
        assertEquals(2, s.next(listOf(big, small), { false }, 800)?.trackId)
        assertEquals("retried after the slow interval", 1, s.next(listOf(big, small), { false }, 3400)?.trackId)
    }

    @Test fun cropSameAspect() {
        val r = PhotoCrop.rect(NRect(0.25f, 0.5f, 0.5f, 0.75f), 4 / 3f, 2000, 1500, 0, margin = 0f)
        assertArrayEquals(intArrayOf(500, 750, 1000, 1125), r)
    }

    @Test fun cropUndoesRotation() {
        // Rotate a stored-photo point clockwise by hand and check the box comes back to where it was.
        val raw = NRect(0.1f, 0.2f, 0.4f, 0.3f)
        val upright = mapOf(
            90 to NRect(1 - raw.bottom, raw.left, 1 - raw.top, raw.right),
            180 to NRect(1 - raw.right, 1 - raw.bottom, 1 - raw.left, 1 - raw.top),
            270 to NRect(raw.top, 1 - raw.right, raw.bottom, 1 - raw.left),
        )
        for ((rot, box) in upright) {
            val aspect = if (rot == 180) 4 / 3f else 3 / 4f
            val r = PhotoCrop.rect(box, aspect, 2000, 1500, rot, margin = 0f)!!
            val want = intArrayOf(200, 300, 800, 450)
            for (i in 0..3) assertEquals("rot $rot side $i", want[i].toFloat(), r[i].toFloat(), 2f)
        }
    }

    @Test fun cropWithDifferentAspect() {
        // 4:3 frame, 16:9 photo (same width, less height): the centre stays, y stretches by 4/3.
        val land = PhotoCrop.rect(NRect(0.4f, 0.4f, 0.6f, 0.6f), 4 / 3f, 1920, 1080, 0, margin = 0f)!!
        assertArrayEquals(intArrayOf(768, 396, 1152, 684), land.map { (it + 1) / 2 * 2 }.toIntArray())
        // Same thing held in portrait: the sensor's lost "height" is now the upright width.
        val port = PhotoCrop.rect(NRect(0.4f, 0.4f, 0.6f, 0.6f), 3 / 4f, 1920, 1080, 90, margin = 0f)!!
        assertArrayEquals(intArrayOf(768, 396, 1152, 684), port.map { (it + 1) / 2 * 2 }.toIntArray())
    }

    @Test fun cropIsClampedAndRejectsSlivers() {
        val r = PhotoCrop.rect(NRect(0f, 0f, 1f, 1f), 4 / 3f, 2000, 1500, 0)!!
        assertArrayEquals(intArrayOf(0, 0, 2000, 1500), r)
        assertNull(PhotoCrop.rect(NRect(0.5f, 0.5f, 0.505f, 0.9f), 4 / 3f, 2000, 1500, 0))
    }
}
