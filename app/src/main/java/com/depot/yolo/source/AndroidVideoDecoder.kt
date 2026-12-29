package com.depot.yolo.source

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Matrix
import android.media.MediaExtractor
import android.media.MediaFormat
import android.media.MediaMetadataRetriever
import android.net.Uri
import android.os.Build

/**
 * [VideoDecoder] on MediaMetadataRetriever. The retriever does not say which frame it returned, so the exact
 * presentation times are listed first with MediaExtractor and frames are requested by those times.
 * The file is only read through its [uri]; it is never copied.
 */
class AndroidVideoDecoder(context: Context, uri: Uri, private val maxSide: Int = 640) : VideoDecoder {
    override val frameTimesUs: LongArray
    /** Codec, e.g. video/avc (H.264) or video/hevc. */
    val mime: String
    val width: Int
    val height: Int
    /** Clockwise rotation stored in the file (phones record portrait as rotated landscape). */
    val rotation: Int

    private val retriever = MediaMetadataRetriever()

    init {
        val extractor = MediaExtractor()
        try {
            extractor.setDataSource(context, uri, null)
            val format = selectVideoTrack(extractor)
            mime = format.getString(MediaFormat.KEY_MIME) ?: "?"
            width = format.getInteger(MediaFormat.KEY_WIDTH)
            height = format.getInteger(MediaFormat.KEY_HEIGHT)
            val times = ArrayList<Long>()
            while (extractor.sampleTime >= 0) { times += extractor.sampleTime; extractor.advance() }
            frameTimesUs = times.distinct().sorted().toLongArray()    // stored in decode order; B-frames reorder
            retriever.setDataSource(context, uri)
            rotation = retriever.extractMetadata(MediaMetadataRetriever.METADATA_KEY_VIDEO_ROTATION)?.toIntOrNull() ?: 0
        } catch (e: Exception) {
            runCatching { retriever.release() }
            throw e
        } finally { extractor.release() }
    }

    override fun decode(ptsUs: Long): Bitmap? {
        val scale = minOf(1f, maxSide / maxOf(width, height).toFloat())
        val option = MediaMetadataRetriever.OPTION_CLOSEST
        val frame = if (Build.VERSION.SDK_INT >= 27) {
            // Request a square bound: the retriever keeps the aspect ratio whichever way the video is turned.
            val side = (maxOf(width, height) * scale).toInt()
            retriever.getScaledFrameAtTime(ptsUs, option, side, side)
        } else {
            retriever.getFrameAtTime(ptsUs, option)?.let {
                val s = minOf(1f, maxSide / maxOf(it.width, it.height).toFloat())
                Bitmap.createScaledBitmap(it, (it.width * s).toInt(), (it.height * s).toInt(), true)
            }
        } ?: return null
        if (!needsRotation(width, height, rotation, frame.width, frame.height)) return frame
        return Bitmap.createBitmap(frame, 0, 0, frame.width, frame.height, Matrix().apply { postRotate(rotation.toFloat()) }, true)
    }

    override fun close() { retriever.release() }

    companion object {
        /** Selects the first video track and returns its format. */
        fun selectVideoTrack(extractor: MediaExtractor): MediaFormat {
            for (i in 0 until extractor.trackCount) {
                val f = extractor.getTrackFormat(i)
                if (f.getString(MediaFormat.KEY_MIME)?.startsWith("video/") == true) { extractor.selectTrack(i); return f }
            }
            throw IllegalArgumentException("No video track in this file")
        }
    }
}
