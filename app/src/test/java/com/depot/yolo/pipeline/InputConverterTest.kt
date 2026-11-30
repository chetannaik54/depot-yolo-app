package com.depot.yolo.pipeline

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.Random

/**
 * Proves the bulk conversion is byte-identical to the original per-float loop, which is reproduced
 * below verbatim as the oracle (NOT taken from production code, so the comparison is not circular).
 */
class InputConverterTest {

    /** The code that was in YoloDetector.detect() before WP1.5, unchanged. */
    private fun oracle(pixels: IntArray): ByteArray {
        val inputBuffer = ByteBuffer.allocateDirect(4 * pixels.size * 3).order(ByteOrder.nativeOrder())
        inputBuffer.rewind()
        for (p in pixels) {
            inputBuffer.putFloat(((p shr 16) and 0xFF) / 255f)
            inputBuffer.putFloat(((p shr 8) and 0xFF) / 255f)
            inputBuffer.putFloat((p and 0xFF) / 255f)
        }
        inputBuffer.rewind()
        return bytes(inputBuffer)
    }

    /** The new production path, exactly as YoloDetector uses it. */
    private fun bulk(pixels: IntArray): ByteArray {
        val inputBuffer = ByteBuffer.allocateDirect(4 * pixels.size * 3).order(ByteOrder.nativeOrder())
        val view = inputBuffer.asFloatBuffer()
        InputConverter.fill(pixels, FloatArray(pixels.size * 3), view)
        inputBuffer.rewind()
        return bytes(inputBuffer)
    }

    private fun legacy(pixels: IntArray): ByteArray {
        val b = ByteBuffer.allocateDirect(4 * pixels.size * 3).order(ByteOrder.nativeOrder())
        InputConverter.legacyFill(pixels, b)
        return bytes(b)
    }

    private fun bytes(b: ByteBuffer): ByteArray { val a = ByteArray(b.remaining()); b.duplicate().get(a); return a }

    private fun assertIdentical(pixels: IntArray, what: String) {
        val expected = oracle(pixels)
        assertArrayEquals("$what: bulk must be byte-identical", expected, bulk(pixels))
        assertArrayEquals("$what: kept reference implementation must equal the oracle", expected, legacy(pixels))
    }

    @Test fun everyChannelValueInEveryChannel() {
        // 256 pixels where each of R, G, B takes every value 0..255 (in all three channel positions).
        val px = IntArray(256 * 3) { i ->
            val v = i % 256
            when (i / 256) { 0 -> v shl 16; 1 -> v shl 8; else -> v } or (0xFF shl 24)
        }
        assertIdentical(px, "all 256 values x 3 channels")
    }

    @Test fun extremesAndSignBit() {
        val px = intArrayOf(
            0x00000000, 0xFFFFFFFF.toInt(), 0xFF000000.toInt(), 0x00FFFFFF, 0x80000000.toInt(), 0x7FFFFFFF,
            0xFFFF0000.toInt(), 0xFF00FF00.toInt(), 0xFF0000FF.toInt(), 0x01020304, 0xFE808182.toInt(),
            Int.MIN_VALUE, Int.MAX_VALUE, -1, 1, 255, 256, 65535, 65536,
        )
        assertIdentical(px, "extremes incl. negative ints (alpha >= 0x80)")
    }

    @Test fun alphaIsIgnored() {
        val rgb = 0x00123456
        val withAlpha = IntArray(256) { (it shl 24) or rgb }
        assertIdentical(withAlpha, "all 256 alpha values")
        val first = bulk(IntArray(1) { rgb })
        for (a in intArrayOf(0, 1, 127, 128, 254, 255)) {
            assertArrayEquals("alpha $a must not change the output", first, bulk(IntArray(1) { (a shl 24) or rgb }))
        }
    }

    @Test fun randomImagesAtRealModelSizes() {
        val rnd = Random(20261129)
        for (size in intArrayOf(320 * 320, 416 * 416, 640 * 640)) {
            assertIdentical(IntArray(size) { rnd.nextInt() }, "random $size px")
        }
    }

    @Test fun oddAndTinySizes() {
        val rnd = Random(7)
        for (size in intArrayOf(0, 1, 2, 3, 7, 255, 257, 1023)) {
            assertIdentical(IntArray(size) { rnd.nextInt() }, "size $size")
        }
    }

    @Test fun letterboxGreyPaddingValue() {
        // 114/255 is the letterbox padding colour; it must convert exactly as before.
        val grey = 0xFF000000.toInt() or (114 shl 16) or (114 shl 8) or 114
        assertIdentical(IntArray(320 * 320) { grey }, "uniform letterbox grey")
    }

    @Test fun valuesAreTheExactFloatsOfTheDivision() {
        val out = FloatArray(3)
        for (v in 0..255) {
            InputConverter.argbToRgb(intArrayOf((v shl 16) or (v shl 8) or v), out)
            val expected = v / 255f
            for (c in 0..2) assertEquals("channel $c value $v", java.lang.Float.floatToRawIntBits(expected), java.lang.Float.floatToRawIntBits(out[c]))
        }
    }

    @Test fun destinationIsReusableAndPositionIsReset() {
        val buf = ByteBuffer.allocateDirect(4 * 3 * 4).order(ByteOrder.nativeOrder())
        val view = buf.asFloatBuffer()
        val scratch = FloatArray(12)
        val a = intArrayOf(0x00112233, 0x00445566, 0x00778899, 0x00AABBCC)
        val b = intArrayOf(0x00CCBBAA, 0x00998877, 0x00665544, 0x00332211)
        InputConverter.fill(a, scratch, view); assertEquals(0, view.position())
        InputConverter.fill(b, scratch, view); assertEquals(0, view.position())
        buf.rewind()
        assertArrayEquals("second fill fully overwrites the first", oracle(b), bytes(buf))
        assertTrue(buf.position() == 0)
    }
}
