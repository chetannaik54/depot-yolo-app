package com.depot.yolo.source

import android.content.Context
import android.graphics.Bitmap
import android.media.MediaCodec
import android.media.MediaCodecInfo
import android.media.MediaExtractor
import android.media.MediaFormat
import android.net.Uri
import java.util.Locale

/**
 * WP2 decision gate: how fast can this tablet deliver video frames? Measures the retriever used by
 * [AndroidVideoDecoder] and, for comparison, plain sequential MediaCodec decoding of the same stretch.
 * Touches no tracker, analytics, database or sync. Blocking; run on a background thread.
 */
class DecoderBenchmark(private val context: Context, private val uri: Uri) {
    class Report(val text: String, val firstFrame: Bitmap?)

    /** [detect] runs the current model on one frame and returns its milliseconds. */
    fun run(stepMs: Long, detect: (Bitmap) -> Double, progress: (String) -> Unit): Report {
        val opened = System.nanoTime()
        AndroidVideoDecoder(context, uri).use { d ->
            val openMs = ms(opened)
            val samples = FrameSampler.select(d.frameTimesUs, stepMs).take(MAX_FRAMES)
            require(samples.isNotEmpty()) { "The video has no frames" }
            val decode = ArrayList<Double>(); val model = ArrayList<Double>()
            var first: Bitmap? = null; var failed = 0
            for ((i, pts) in samples.withIndex()) {
                if (i % 5 == 0) progress("Decoding frame ${i + 1} of ${samples.size}…")
                val t = System.nanoTime()
                val frame = d.decode(pts)
                val took = ms(t)
                if (frame == null) { failed++; continue }
                if (first == null) first = frame
                decode += took
                model += detect(frame)
            }
            check(decode.isNotEmpty()) { "This tablet could not decode any frame (${d.mime})" }
            progress("Measuring MediaCodec…")
            val codec = try { codecMs(samples.last()) } catch (e: Exception) { "failed: ${e.javaClass.simpleName} ${e.message ?: ""}" }
            val perFrame = median(decode)
            val total = perFrame + median(model)
            val fps = d.frameTimesUs.let { if (it.size > 1) (it.size - 1) * 1e6 / (it.last() - it.first()) else 0.0 }
            return Report(
                "Video: ${d.mime} ${d.width}x${d.height} rot ${d.rotation}, %.1f s, ${d.frameTimesUs.size} frames, %.1f fps\n".f(
                    (d.frameTimesUs.last() - d.frameTimesUs.first()) / 1e6, fps) +
                    "Opened in %.0f ms; shown frame ${first!!.width}x${first.height}\n\n".f(openMs) +
                    "RETRIEVER (every $stepMs ms, ${decode.size} frames, $failed failed)\n" +
                    "  decode median %.0f ms, p95 %.0f ms, max %.0f ms\n".f(perFrame, p95(decode), decode.max()) +
                    "  model  median %.0f ms\n".f(median(model)) +
                    "  Max speed about %.1f frames/s = %.1fx real time\n\n".f(1000 / total, stepMs / total) +
                    "MEDIACODEC: $codec\n\n" +
                    "GATE (retriever median <= $GATE_MS ms): " + if (perFrame <= GATE_MS && failed == 0) "PASS" else "NOT PASSED",
                first,
            )
        }
    }

    /** Decodes from the start up to [endUs] with MediaCodec, without colour conversion or scaling. */
    private fun codecMs(endUs: Long): String {
        val extractor = MediaExtractor()
        var codec: MediaCodec? = null
        try {
            extractor.setDataSource(context, uri, null)
            val format = AndroidVideoDecoder.selectVideoTrack(extractor)
            format.setInteger(MediaFormat.KEY_COLOR_FORMAT, MediaCodecInfo.CodecCapabilities.COLOR_FormatYUV420Flexible)
            val c = MediaCodec.createDecoderByType(format.getString(MediaFormat.KEY_MIME)!!).also { codec = it }
            c.configure(format, null, null, 0)
            c.start()
            val info = MediaCodec.BufferInfo()
            val start = System.nanoTime()
            var frames = 0; var inputDone = false; var outputDone = false
            while (!outputDone) {
                check(ms(start) < 30_000) { "timeout" }
                if (!inputDone) {
                    val i = c.dequeueInputBuffer(5_000)
                    if (i >= 0) {
                        val n = extractor.readSampleData(c.getInputBuffer(i)!!, 0)
                        if (n < 0 || extractor.sampleTime > endUs) {
                            c.queueInputBuffer(i, 0, 0, 0, MediaCodec.BUFFER_FLAG_END_OF_STREAM); inputDone = true
                        } else { c.queueInputBuffer(i, 0, n, extractor.sampleTime, 0); extractor.advance() }
                    }
                }
                val o = c.dequeueOutputBuffer(info, 5_000)
                if (o >= 0) {
                    if (info.size > 0) frames++
                    outputDone = info.flags and MediaCodec.BUFFER_FLAG_END_OF_STREAM != 0
                    c.releaseOutputBuffer(o, false)
                }
            }
            check(frames > 0) { "no frames" }
            return "%.1f ms per source frame ($frames frames, no conversion)".f(ms(start) / frames)
        } finally {
            codec?.let { runCatching { it.stop() }; it.release() }
            extractor.release()
        }
    }

    private fun ms(since: Long) = (System.nanoTime() - since) / 1e6
    private fun median(v: List<Double>) = v.sorted()[v.size / 2]
    private fun p95(v: List<Double>) = v.sorted()[(v.size * 95 / 100).coerceAtMost(v.size - 1)]
    private fun String.f(vararg a: Any) = String.format(Locale.US, this, *a)

    private companion object { const val MAX_FRAMES = 60; const val GATE_MS = 100 }
}
