package com.depot.yolo.source

import android.graphics.Bitmap

/**
 * One analysable frame, independent of where it came from.
 *
 * @param bitmap upright (already rotated) image the detector will see.
 * @param timestampMs source time in milliseconds. This single value drives tracker expiry,
 *   analytics dwell/debounce/sessions and event timestamps. Camera frames use wall-clock time;
 *   video frames use their presentation time, so pausing or slow processing never changes results.
 * @param index 0-based frame counter within the source session.
 * @param sourceStages (name, nanoseconds) the source spent producing this frame, e.g. conversion.
 */
class Frame(
    val bitmap: Bitmap,
    val timestampMs: Long,
    val index: Long = 0L,
    val sourceStages: List<Pair<String, Long>> = emptyList(),
) {
    /** Total time the source spent producing this frame. */
    val sourceNanos: Long get() = sourceStages.sumOf { it.second }
}
