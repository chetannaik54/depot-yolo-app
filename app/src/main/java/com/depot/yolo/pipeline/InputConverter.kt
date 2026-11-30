package com.depot.yolo.pipeline

import java.nio.ByteBuffer
import java.nio.FloatBuffer

/**
 * ARGB_8888 pixels -> the model's float input (interleaved R,G,B, each value / 255f; alpha ignored).
 *
 * [fill] is the fast path. It produces **byte-identical** output to the original per-pixel loop
 * ([legacyFill], kept as the reference implementation): the divisions use the same Int/Float
 * expression (precomputed once per 0..255 value, so each float is bit-for-bit the same), and the
 * floats are written in the same native byte order, just in one bulk copy instead of 3 calls per pixel.
 * Pure java.nio / Kotlin with no Android types so it is unit-tested on the JVM.
 */
object InputConverter {

    /** LUT[i] == i / 255f exactly as the original code computed it (Int / Float). */
    private val LUT = FloatArray(256) { it / 255f }

    /** Converts [count] pixels into [out] (size >= 3 * count). */
    fun argbToRgb(pixels: IntArray, out: FloatArray, count: Int = pixels.size) {
        var o = 0
        for (i in 0 until count) {
            val p = pixels[i]
            out[o] = LUT[(p shr 16) and 0xFF]
            out[o + 1] = LUT[(p shr 8) and 0xFF]
            out[o + 2] = LUT[p and 0xFF]
            o += 3
        }
    }

    /**
     * Converts [pixels] and writes them with one bulk put into [dst], a FloatBuffer view of the model's
     * direct, native-order input ByteBuffer. [scratch] is a reusable array of size >= 3 * pixels.size.
     * Leaves [dst] positioned at 0.
     */
    fun fill(pixels: IntArray, scratch: FloatArray, dst: FloatBuffer) {
        argbToRgb(pixels, scratch)
        dst.clear()
        dst.put(scratch, 0, pixels.size * 3)
        dst.clear()
    }

    /**
     * The original implementation (3 putFloat calls per pixel), unchanged. Kept so the fast path can be
     * A/B-timed on the device and proven equivalent in tests. [dst] must be a native-order buffer.
     */
    fun legacyFill(pixels: IntArray, dst: ByteBuffer) {
        dst.rewind()
        for (p in pixels) {
            dst.putFloat(((p shr 16) and 0xFF) / 255f)
            dst.putFloat(((p shr 8) and 0xFF) / 255f)
            dst.putFloat((p and 0xFF) / 255f)
        }
        dst.rewind()
    }
}
