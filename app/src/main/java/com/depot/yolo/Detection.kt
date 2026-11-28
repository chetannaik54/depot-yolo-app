package com.depot.yolo

import android.graphics.RectF

data class Detection(
    /** Normalized (0..1) box relative to the analysed frame. */
    val box: RectF,
    val label: String,
    val score: Float,
    /** Track ID, or -1 when the detection is untracked. */
    val trackId: Int = -1,
)
