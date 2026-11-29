package com.depot.yolo.pipeline

import android.graphics.Bitmap
import com.depot.yolo.Detection

/** Detector contract the pipeline needs. Implemented by YoloDetector; faked in unit tests. */
interface FrameDetector {
    fun detect(bitmap: Bitmap): List<Detection>

    /** Stage timings of the last detect() call, nanoseconds. */
    val lastPrepNs: Long
    val lastInferNs: Long
    val lastPostNs: Long
}
