package com.depot.yolo.analytics

import org.junit.Assert.assertEquals
import org.junit.Test

class LiveClassCounterTest {

    private fun frames(c: LiveClassCounter, vararg f: List<String>) = f.map { c.update(it) }
    private val kb = "keyboard"

    @Test fun countsEachClass() {
        val r = LiveClassCounter().update(listOf(kb, kb, "mouse", "person", kb))
        assertEquals(listOf(kb to 3, "mouse" to 1, "person" to 1), r)
    }

    @Test fun emptyFrameIsEmpty() {
        assertEquals(emptyList<Pair<String, Int>>(), LiveClassCounter().update(emptyList()))
    }

    @Test fun singleMissedDetectionDoesNotChangeTheCount() {
        val c = LiveClassCounter(5)
        val out = frames(c, listOf(kb, kb), listOf(kb, kb), listOf(kb), listOf(kb, kb), listOf(kb, kb))
        assertEquals("flicker frame must be absorbed", listOf(kb to 2), out.last())
        assertEquals(listOf(kb to 2), out[2])   // even right at the missed frame
    }

    @Test fun realRemovalShowsAfterAboutHalfAWindow() {
        val c = LiveClassCounter(5)
        repeat(5) { c.update(listOf(kb, kb)) }
        assertEquals(listOf(kb to 2), c.update(listOf(kb)))      // 1 frame at 1: still 2
        assertEquals(listOf(kb to 2), c.update(listOf(kb)))      // 2 frames: still 2
        assertEquals(listOf(kb to 1), c.update(listOf(kb)))      // 3 of 5 frames at 1: now 1
    }

    @Test fun realAdditionShowsAfterAboutHalfAWindow() {
        val c = LiveClassCounter(5)
        repeat(5) { c.update(listOf(kb)) }
        assertEquals(listOf(kb to 1), c.update(listOf(kb, kb)))
        assertEquals(listOf(kb to 1), c.update(listOf(kb, kb)))
        assertEquals(listOf(kb to 2), c.update(listOf(kb, kb)))
    }

    @Test fun classDisappearsOnceGone() {
        val c = LiveClassCounter(5)
        repeat(5) { c.update(listOf(kb)) }
        var last = c.update(emptyList())
        repeat(4) { last = c.update(emptyList()) }
        assertEquals(emptyList<Pair<String, Int>>(), last)
    }

    @Test fun sortedByCountThenName() {
        val r = LiveClassCounter().update(listOf("b", "a", "c", "c", "c"))
        assertEquals(listOf("c" to 3, "a" to 1, "b" to 1), r)
    }

    @Test fun resetForgetsHistory() {
        val c = LiveClassCounter(5)
        repeat(5) { c.update(listOf(kb, kb)) }
        c.reset()
        assertEquals(listOf(kb to 1), c.update(listOf(kb)))
    }

    @Test fun formatting() {
        assertEquals("LIVE  none", LiveClassCounter.format(emptyList()))
        assertEquals("LIVE  keyboard 2 · mouse 1", LiveClassCounter.format(listOf(kb to 2, "mouse" to 1)))
        val many = (1..8).map { "c$it" to 1 }
        assertEquals("LIVE  c1 1 · c2 1 · +6 more", LiveClassCounter.format(many, max = 2))
    }
}
