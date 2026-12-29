package com.depot.yolo.source

import android.graphics.Bitmap
import java.util.concurrent.CountDownLatch
import java.util.concurrent.Executor
import java.util.concurrent.TimeUnit

/** Random access to the frames of one video. Used from a single thread. */
interface VideoDecoder : AutoCloseable {
    /** Presentation times of all frames, sorted, microseconds. */
    val frameTimesUs: LongArray

    /** The upright frame at exactly this presentation time, or null if it cannot be decoded. */
    fun decode(ptsUs: Long): Bitmap?
}

enum class ReplayState { IDLE, PLAYING, PAUSED, ENDED, ERROR }

/** Where a replay is. [failed] counts sampled frames the decoder could not deliver (0 in a valid test). */
data class ReplayProgress(
    val state: ReplayState, val done: Int, val total: Int, val positionMs: Long, val failed: Int, val error: String? = null,
)

/**
 * Plays a video file through the same consumer as the camera.
 *
 * - Decoding runs on its own thread; each frame is handed over on [analysis] (the thread that owns the GPU
 *   delegate and the tracker) and the next one waits until it is finished. So no frame is ever dropped:
 *   speed MAX simply means no waiting in between.
 * - Frames carry [baseMs] + their original presentation time. Pausing or a slow device changes nothing.
 * - [onReset] runs on [analysis] before the first frame of every run, so each run starts clean.
 *
 * Controls may be called from any thread.
 */
class ReplayFrameSource(
    private val openDecoder: () -> VideoDecoder,
    private val analysis: Executor,
    private val stepMs: Long = 100L,
    private val baseMs: Long = 0L,
    private val onReset: () -> Unit = {},
    private val onProgress: (ReplayProgress) -> Unit = {},
) : FrameSource {

    private val lock = Object()
    private val clock = ReplayClock()
    private var paused = false
    private var restart = true
    private var stopped = false
    private var thread: Thread? = null

    override fun start(consumer: FrameConsumer) = synchronized(lock) {
        check(thread == null) { "A replay source can be started once" }
        thread = Thread({ run(consumer) }, "video-decoder").apply { start() }
    }

    override fun stop() = signal { stopped = true }
    fun pause() = signal { paused = true }
    fun resume() = signal { paused = false; clock.reanchor() }
    /** Back to the first frame, playing. Also works after the end. */
    fun restart() = signal { restart = true; paused = false }
    fun setSpeed(speed: Double) = signal { clock.speed = speed }

    /** Waits for the decoder thread to finish after [stop]; true if it did. */
    fun join(timeoutMs: Long): Boolean { val t = synchronized(lock) { thread }; t?.join(timeoutMs); return t?.isAlive != true }

    private inline fun signal(change: () -> Unit) { synchronized(lock) { change(); lock.notifyAll() } }

    private fun run(consumer: FrameConsumer) {
        var next = 0; var total = 0; var failed = 0; var position = 0L
        fun report(state: ReplayState, error: String? = null) =
            onProgress(ReplayProgress(state, next, total, position, failed, error))
        try {
            openDecoder().use { decoder ->
                val samples = FrameSampler.select(decoder.frameTimesUs, stepMs)
                total = samples.size
                check(total > 0) { "The video has no frames" }
                while (true) {
                    val begin = synchronized(lock) {
                        if (stopped) return
                        restart.also { if (it) { restart = false; clock.reanchor() } }
                    }
                    if (begin) {
                        next = 0; failed = 0; position = 0
                        if (!onAnalysis(onReset)) return
                    }
                    if (next == total) {
                        report(ReplayState.ENDED)
                        synchronized(lock) { while (!stopped && !restart) lock.wait() }
                        continue
                    }
                    val pts = samples[next]
                    val bitmapStart = System.nanoTime()
                    val bitmap = decoder.decode(pts)
                    val decodeNs = System.nanoTime() - bitmapStart
                    if (!waitUntilDue(pts / 1000) { report(ReplayState.PAUSED) }) continue     // restarted or stopped
                    if (bitmap == null) {
                        failed++
                        check(failed < total) { "No frame of this video could be decoded" }
                    } else {
                        val frame = Frame(bitmap, baseMs + pts / 1000, next.toLong(), listOf("decode" to decodeNs))
                        if (!onAnalysis { consumer.onFrame(frame) }) return
                    }
                    next++
                    position = pts / 1000
                    report(ReplayState.PLAYING)
                }
            }
        } catch (e: Exception) {
            report(ReplayState.ERROR, e.message ?: e.javaClass.simpleName)
        }
    }

    /** False if the run was restarted or stopped while waiting; the frame in hand must then be discarded. */
    private inline fun waitUntilDue(mediaMs: Long, onPaused: () -> Unit): Boolean {
        var announced = false
        while (true) {
            var announce = false
            synchronized(lock) {
                if (stopped || restart) return false
                if (paused) {
                    if (announced) lock.wait() else { announce = true; announced = true }
                } else {
                    val wait = clock.delayMs(mediaMs, System.nanoTime() / 1_000_000)
                    if (wait <= 0) return true
                    lock.wait(wait)
                }
            }
            if (announce) onPaused()          // outside the lock: the callback may call back into the controls
        }
    }

    /** Runs [work] on the analysis thread and waits for it. False if stopped meanwhile; rethrows its failure. */
    private fun onAnalysis(work: () -> Unit): Boolean {
        val finished = CountDownLatch(1)
        var failure: Exception? = null
        analysis.execute {
            try { work() } catch (e: Exception) { failure = e } finally { finished.countDown() }
        }
        while (!finished.await(200, TimeUnit.MILLISECONDS)) if (synchronized(lock) { stopped }) return false
        failure?.let { throw it }
        return true
    }
}
