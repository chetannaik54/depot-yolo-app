package com.depot.yolo.anpr

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.BitmapRegionDecoder
import android.graphics.Matrix
import android.graphics.Rect
import android.util.Log
import com.depot.yolo.Detection
import com.depot.yolo.source.CameraFrameSource
import com.google.mlkit.vision.common.InputImage
import com.google.mlkit.vision.text.TextRecognition
import com.google.mlkit.vision.text.latin.TextRecognizerOptions
import java.util.concurrent.Executor
import java.util.concurrent.Executors

/**
 * Reads number plates of tracked vehicles without slowing detection:
 * pick a vehicle -> one high-resolution photo -> crop it -> OCR (ML Kit, on device) -> validate -> vote.
 *
 * All state lives on the analysis thread ([analysis]); only JPEG decoding and OCR run elsewhere.
 */
class AnprController(
    private val camera: CameraFrameSource,
    analysis: Executor,
    private val onPlate: (trackId: Int, label: String, plate: String, photo: Bitmap, now: Long, isNewVisit: Boolean) -> Unit,
) {
    // Late results after the activity is gone must be dropped, not crash on a closed executor.
    private val analysis = Executor { r -> runCatching { analysis.execute(r) } }
    private val worker = Executors.newSingleThreadExecutor()
    private val workerSafe = Executor { r -> runCatching { worker.execute(r) } }
    private val recognizer = TextRecognition.getClient(TextRecognizerOptions.DEFAULT_OPTIONS)

    private val scheduler = AnprScheduler()
    private val voter = PlateVoter()
    private val recent = RecentPlates()

    /** Number of the photo being processed; 0 = idle. Results of any other number are stale. */
    private var inFlight = 0L
    private var counter = 0L
    private var startedMs = 0L
    private var clock = 0L
    private var lastVehicleMs = 0L
    private var photos = 0
    private var reads = 0
    private var lastText = "-"

    /** Call once per frame on the analysis thread. */
    fun onFrame(tracks: List<Detection>, extraClasses: Set<String>, frameAspect: Float, now: Long) {
        clock = now
        val vehicles = tracks.filter { it.trackId >= 0 && it.label.lowercase().let { l -> l in VEHICLES || l in extraClasses } }
        val live = vehicles.map { it.trackId }.toSet()
        voter.plates().forEach { (id, plate) -> if (id in live) recent.seen(plate, now) }

        if (inFlight != 0L && now - startedMs > TIMEOUT_MS) inFlight = 0L
        if (inFlight != 0L || !camera.photosReady) return
        // Clean up only after the gate has been empty for a while: detection flicker must not lose votes.
        if (vehicles.isNotEmpty()) lastVehicleMs = now
        else if (now - lastVehicleMs > FORGET_MS) { voter.reset(); scheduler.reset() }

        val pick = scheduler.next(
            vehicles.map { Candidate(it.trackId, NRect(it.box.left, it.box.top, it.box.right, it.box.bottom)) },
            voter::isDone, now,
        ) ?: return
        val label = vehicles.first { it.trackId == pick.trackId }.label
        val job = ++counter
        inFlight = job
        startedMs = now
        val started = camera.takePhoto(workerSafe) { jpeg, rotation ->
            val crop = jpeg?.let { runCatching { decode(it, pick.box, frameAspect, rotation) }
                .onFailure { e -> Log.w(TAG, "Photo decode failed", e) }.getOrNull() }
            if (crop == null) analysis.execute { if (inFlight == job) inFlight = 0L }
            else recognise(job, pick.trackId, label, crop)
        }
        if (!started) inFlight = 0L
    }

    /** Decodes only the vehicle's part of the photo and turns it upright. */
    private fun decode(jpeg: ByteArray, box: NRect, frameAspect: Float, rotation: Int): Bitmap? {
        val size = BitmapFactory.Options().apply { inJustDecodeBounds = true }
        BitmapFactory.decodeByteArray(jpeg, 0, jpeg.size, size)
        val r = PhotoCrop.rect(box, frameAspect, size.outWidth, size.outHeight, rotation) ?: return null
        @Suppress("DEPRECATION")
        val decoder = BitmapRegionDecoder.newInstance(jpeg, 0, jpeg.size, false) ?: return null
        val part = try { decoder.decodeRegion(Rect(r[0], r[1], r[2], r[3]), null) } finally { decoder.recycle() }
        if (part == null || rotation == 0) return part
        return Bitmap.createBitmap(part, 0, 0, part.width, part.height, Matrix().apply { postRotate(rotation.toFloat()) }, true)
    }

    private fun recognise(job: Long, trackId: Int, label: String, crop: Bitmap) {
        try {
            recognizer.process(InputImage.fromBitmap(crop, 0)).addOnCompleteListener(analysis) { task ->
                if (inFlight != job) return@addOnCompleteListener      // timed out or reset meanwhile
                inFlight = 0L
                photos++
                if (!task.isSuccessful) { Log.w(TAG, "OCR failed", task.exception); return@addOnCompleteListener }
                val lines = task.result.textBlocks.flatMap { it.lines }.mapNotNull { l ->
                    l.boundingBox?.let { b -> OcrLine(l.text, b.left.toFloat(), b.top.toFloat(), b.right.toFloat(), b.bottom.toFloat()) }
                }
                val read = IndianPlate.find(lines) ?: return@addOnCompleteListener
                reads++
                lastText = read.plate
                val confirmed = voter.vote(trackId, read.plate) ?: return@addOnCompleteListener
                onPlate(trackId, label, confirmed, crop, clock, recent.seen(confirmed, clock))
            }
        } catch (e: Exception) {
            Log.w(TAG, "OCR could not start", e)
            analysis.execute { if (inFlight == job) inFlight = 0L }
        }
    }

    /** Confirmed plates by track id. Analysis thread. */
    fun plates(): Map<Int, String> = voter.plates()

    fun status(): String =
        if (!camera.photosReady) "ANPR: this camera cannot take photos while analysing"
        else "ANPR: $photos photos · $reads plate reads · last $lastText"

    /** Track IDs restart (model switched): forget per-track state and ignore any result still on its way. */
    fun reset() { voter.reset(); scheduler.reset(); inFlight = 0L }

    fun close() { worker.shutdown(); recognizer.close() }

    private companion object {
        const val TAG = "Anpr"
        const val TIMEOUT_MS = 5_000L
        const val FORGET_MS = 10_000L
        val VEHICLES = setOf("truck", "car", "bus")
    }
}
