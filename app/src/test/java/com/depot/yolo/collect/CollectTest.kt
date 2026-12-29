package com.depot.yolo.collect

import org.junit.Assert.*
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.io.ByteArrayInputStream
import java.io.ByteArrayOutputStream
import java.util.zip.ZipInputStream

class CollectTest {
    @get:Rule val tmp = TemporaryFolder()

    @Test fun namesAreSafeFolders() {
        assertEquals("paper_reel", PhotoStore.folderFor("Paper reel"))
        assertEquals("paper_reel_big", PhotoStore.folderFor("  Paper Reel (big)! "))
        assertEquals("etc_passwd", PhotoStore.folderFor("../../etc/passwd"))
        for (s in listOf("", "  ", "../..", "!!!")) assertNull(s, PhotoStore.folderFor(s))
        assertTrue(PhotoStore.folderFor("x".repeat(99))!!.length <= 40)
    }

    @Test fun countsUndoAndDelete() {
        val s = PhotoStore(tmp.root)
        assertEquals(emptyMap<String, Int>(), s.counts())
        val a = s.newFile("reel", 5).apply { writeText("1") }
        val b = s.newFile("reel", 5).apply { writeText("2") }
        assertNotEquals("same millisecond must not overwrite", a, b)
        s.newFile("bag", 6).writeText("3")
        assertEquals(mapOf("bag" to 1, "reel" to 2), s.counts())
        b.delete(); assertEquals(1, s.count("reel"))
        s.delete("reel"); assertEquals(mapOf("bag" to 1), s.counts())
        s.delete(null); assertEquals(0, s.counts().size)
    }

    @Test fun zipHoldsEveryPhotoUnchanged() {
        val s = PhotoStore(tmp.root)
        s.newFile("reel", 1).writeBytes(byteArrayOf(1, 2, 3)); s.newFile("bag", 2).writeBytes(ByteArray(100_000) { it.toByte() })
        val out = ByteArrayOutputStream(); val steps = ArrayList<Int>()
        assertEquals(2, s.zip(out) { i, _ -> steps += i })
        val got = HashMap<String, ByteArray>()
        ZipInputStream(ByteArrayInputStream(out.toByteArray())).use { z -> while (true) { val e = z.nextEntry ?: break; got[e.name] = z.readBytes() } }
        assertEquals(setOf("reel/reel_1.jpg", "bag/bag_2.jpg"), got.keys)
        assertArrayEquals(byteArrayOf(1, 2, 3), got["reel/reel_1.jpg"]); assertEquals(100_000, got["bag/bag_2.jpg"]!!.size)
        assertEquals(listOf(1, 2), steps)
    }

    @Test fun onlyChangedViewsAreNew() {
        val n = SceneChange.W * SceneChange.H
        val scene = FloatArray(n) { (it * 37 % 200).toFloat() }
        val c = SceneChange()
        assertTrue("first view", c.isNew(scene)); c.remember(scene)
        assertFalse("standing still", c.isNew(scene.copyOf()))
        assertFalse("camera noise", c.isNew(FloatArray(n) { scene[it] + if (it % 2 == 0) 3 else -3 }))
        assertFalse("auto exposure", c.isNew(FloatArray(n) { scene[it] + 40 }))
        assertTrue("moved", c.isNew(FloatArray(n) { scene[(it + 1) % n] }))
        c.reset(); assertTrue(c.isNew(scene))
    }
}
