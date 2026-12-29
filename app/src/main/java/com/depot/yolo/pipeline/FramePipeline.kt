package com.depot.yolo.pipeline

import com.depot.yolo.AppearanceReid
import com.depot.yolo.Detection
import com.depot.yolo.analytics.AnalyticsEngine
import com.depot.yolo.analytics.EventRecord
import com.depot.yolo.analytics.TrackInput
import com.depot.yolo.source.Frame
import com.depot.yolo.track.ByteTracker
import com.depot.yolo.util.ThreadOwner

/** Everything produced for one frame. */
class FrameResult(
    val frame: Frame,
    val tracks: List<Detection>,
    val events: List<EventRecord>,
    /** (stage name, nanoseconds) for detect, track, re-ID and analytics. */
    val stageNanos: List<Pair<String, Long>>,
    /** Time spent inside [FramePipeline.process] (detect + track + re-ID + analytics). */
    val pipelineNanos: Long,
)

/**
 * detect -> ByteTrack -> (optional re-ID) -> analytics, for one frame at a time.
 *
 * Time comes **only** from [Frame.timestampMs]; this class never reads a clock. That is what makes
 * replays repeatable: the same frames with the same timestamps always give the same tracks and
 * events, however fast or slow the device processes them.
 *
 * Thread-confined: the first thread to call [process] or [reset] owns it, because the detector's
 * GPU delegate and the tracker/engine state are not thread-safe. Any other thread gets an
 * IllegalStateException instead of silently corrupting state.
 */
class FramePipeline(
    private val detectorProvider: () -> FrameDetector?,
    private val tracker: ByteTracker,
    private val reid: AppearanceReid,
    private val engine: AnalyticsEngine,
    /** Asked once per frame, after the detector is loaded. */
    private val filter: () -> DetectionFilter = { DetectionFilter.NONE },
    private val reidEnabled: () -> Boolean,
) {
    private val owner = ThreadOwner("FramePipeline")

    /** Name of the pipeline thread once bound (for diagnostics). */
    val threadName: String? get() = owner.threadName

    /** Returns null when no detector is available (model failed to load). */
    fun process(frame: Frame): FrameResult? {
        owner.check()
        val det = detectorProvider() ?: return null
        val t0 = System.nanoTime()

        val dets = filter().apply(det.detect(frame.bitmap))
        val t1 = System.nanoTime()
        var tracks = tracker.update(dets, frame.timestampMs)
        val t2 = System.nanoTime()
        val useReid = reidEnabled()
        if (useReid) tracks = reid.apply(tracks, frame.bitmap, frame.timestampMs)
        val t3 = System.nanoTime()

        val events = engine.process(
            tracks.filter { it.trackId >= 0 }.map {
                TrackInput(it.trackId, it.label.lowercase(), it.box.left, it.box.top, it.box.right, it.box.bottom)
            },
            frame.timestampMs,
        )
        val t4 = System.nanoTime()

        val stages = ArrayList<Pair<String, Long>>(7)
        stages += "letterbox+fill" to det.lastPrepNs
        stages += "model" to det.lastInferNs
        stages += "decode+nms" to det.lastPostNs
        stages += "track" to (t2 - t1)
        if (useReid) stages += "reid" to (t3 - t2)
        stages += "analytics" to (t4 - t3)
        return FrameResult(frame, tracks, events, stages, t4 - t0)
    }

    /** Clears tracker, re-ID and analytics state (new replay / restart). Must run on the pipeline thread. */
    fun reset() {
        owner.check()
        tracker.reset()
        reid.reset()
        engine.reset()
    }
}
