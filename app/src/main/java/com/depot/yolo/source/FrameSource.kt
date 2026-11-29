package com.depot.yolo.source

/** Receives frames from a [FrameSource]. Called synchronously on the source's analysis thread. */
fun interface FrameConsumer {
    fun onFrame(frame: Frame)
}

/**
 * A producer of frames (live camera, video file, ...). Implementations deliver frames to the
 * consumer on the single analysis thread so the detector's GPU delegate and the tracker/analytics
 * state stay thread-confined.
 */
interface FrameSource {
    fun start(consumer: FrameConsumer)
    fun stop()
}
