package com.depot.yolo

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.Rect
import android.graphics.RectF
import android.util.Log
import org.tensorflow.lite.Interpreter
import org.tensorflow.lite.gpu.CompatibilityList
import org.tensorflow.lite.gpu.GpuDelegate
import com.depot.yolo.pipeline.FrameDetector
import com.depot.yolo.pipeline.InputConverter
import com.depot.yolo.util.ThreadOwner
import java.io.Closeable
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import java.nio.channels.FileChannel
import kotlin.math.max
import kotlin.math.min

private const val TAG = "YoloDetector"

/**
 * YOLOv8 / YOLO11 / YOLO26 (detection head) TFLite wrapper.
 * Expects model output [1, 4+numClasses, numAnchors]: the Ultralytics default for v8/11, and YOLO26
 * exported without its one-to-one head (see tools/export_models.py).
 */
class YoloDetector(
    context: Context,
    modelFile: String = "yolov8n.tflite",
    labelFile: String = "labels.txt",
    private val confThreshold: Float = 0.10f, // low: ByteTrack needs low-score boxes too,
    private val iouThreshold: Float = 0.45f,
    useGpu: Boolean = true,
    /** Optional user-imported model + labels (e.g. a custom paper-reel/gunny-bag model). */
    customModel: java.io.File? = null,
    customLabels: java.io.File? = null,
) : FrameDetector, Closeable {

    /**
     * The TFLite GPU delegate must be created and used on one thread. This binds the detector to the
     * thread that constructs it (the analysis thread) and detect() throws if anything else calls it.
     */
    private val threadOwner = ThreadOwner("YoloDetector").also { it.check() }

    /** Name of the thread this detector (and its GPU delegate) belongs to. */
    val threadName: String get() = threadOwner.threadName ?: "?"

    val usingCustomModel: Boolean = customModel != null

    /** Class names of the loaded model. */
    val labels: List<String> =
        (if (customLabels != null) customLabels.bufferedReader().readLines()
        else context.assets.open(labelFile).bufferedReader().readLines()).map { it.trim() }.filter { it.isNotBlank() }

    private var gpuDelegate: GpuDelegate? = null

    /** "GPU" or "CPU" - what the interpreter actually runs on. */
    var backend = "CPU"
        private set

    /** Time spent inside interpreter.run for the last frame (ms). */
    var lastInferMs = 0L
        private set

    // Per-stage timings of the last detect() call, for profiling (nanoseconds).
    /** Letterbox draw + pixel read + float conversion into the input buffer. */
    override var lastPrepNs = 0L
        private set

    // Breakdown of lastPrepNs (nanoseconds) so the dominant cost can be measured on the device.
    /** Letterbox: fill grey + draw the frame into the model-size bitmap. */
    var lastDrawNs = 0L
        private set
    /** Bitmap.getPixels into the int array. */
    var lastPixelsNs = 0L
        private set
    /** ARGB ints -> float model input. */
    var lastConvertNs = 0L
        private set

    /**
     * Benchmark switch. false (default) = bulk conversion; true = the original per-float loop.
     * Both produce byte-identical model input (proven in InputConverterTest); this only exists so the
     * two can be timed on the same scene in one session (long-press the stats box in the app).
     */
    @Volatile var legacyConversion = false
    override var lastInferNs = 0L
        private set
    /** Output decode + class-aware NMS. */
    override var lastPostNs = 0L
        private set
    private var interpreter: Interpreter

    val inputW: Int
    private val inputH: Int
    private val numChannels: Int   // 4 + classes
    private val numAnchors: Int
    private val channelsFirst: Boolean

    private val inputBuffer: ByteBuffer
    private val pixels: IntArray
    private val inputFloats: FloatBuffer     // float view of inputBuffer, for the bulk copy
    private val floatScratch: FloatArray
    private val output: Array<Array<FloatArray>>

    init {
        val model = if (customModel != null) {
            java.io.FileInputStream(customModel).use { it.channel.map(FileChannel.MapMode.READ_ONLY, 0, it.channel.size()) }
        } else {
            context.assets.openFd(modelFile).use { fd ->
                fd.createInputStream().channel.map(
                    FileChannel.MapMode.READ_ONLY, fd.startOffset, fd.declaredLength
                )
            }
        }
        fun cpuInterpreter() = Interpreter(model, Interpreter.Options().setNumThreads(4))

        // Try the GPU on every device (many tablets are missing from Google's allowlist but
        // work fine); a test inference below verifies it, with CPU fallback on any failure.
        val listed = runCatching { CompatibilityList().isDelegateSupportedOnThisDevice }.getOrDefault(false)
        var gpuInterpreter: Interpreter? = null
        var gpuError: String? = null
        if (useGpu) {
            try {
                val d = GpuDelegate()
                gpuDelegate = d
                gpuInterpreter = Interpreter(model, Interpreter.Options().addDelegate(d))
            } catch (e: Throwable) {
                Log.w(TAG, "GPU delegate unavailable", e)
                gpuError = e.javaClass.simpleName
                gpuDelegate?.close(); gpuDelegate = null
            }
        }
        interpreter = gpuInterpreter ?: cpuInterpreter()
        backend = when {
            gpuDelegate == null -> if (gpuError != null) "CPU (GPU unavailable: $gpuError)" else "CPU"
            listed -> "GPU"
            else -> "GPU (unlisted device)"
        }

        val inShape = interpreter.getInputTensor(0).shape()   // [1, H, W, 3]
        inputH = inShape[1]; inputW = inShape[2]
        val outShape = interpreter.getOutputTensor(0).shape() // [1, C, N] or [1, N, C]
        channelsFirst = outShape[1] < outShape[2]
        numChannels = if (channelsFirst) outShape[1] else outShape[2]
        numAnchors = if (channelsFirst) outShape[2] else outShape[1]
        require(outShape[1] != 300 || outShape[2] != 6) {
            "end-to-end [1,300,6] export not supported; export with tools/export_models.py"
        }
        require(numChannels - 4 == labels.size) {
            "Model has ${numChannels - 4} classes but labels.txt has ${labels.size}"
        }

        inputBuffer = ByteBuffer.allocateDirect(4 * inputW * inputH * 3).order(ByteOrder.nativeOrder())
        pixels = IntArray(inputW * inputH)
        inputFloats = inputBuffer.asFloatBuffer()
        floatScratch = FloatArray(inputW * inputH * 3)
        output = Array(1) { Array(outShape[1]) { FloatArray(outShape[2]) } }

        // Warm-up doubles as a GPU sanity check; it must run on the thread that created
        // the delegate, which is why the detector is constructed on the analysis thread.
        if (gpuDelegate != null) {
            try {
                interpreter.run(inputBuffer, output)
            } catch (e: Throwable) {
                Log.w(TAG, "GPU inference failed, falling back to CPU", e)
                runCatching { interpreter.close() }
                gpuDelegate?.close(); gpuDelegate = null
                interpreter = cpuInterpreter()
                backend = "CPU (GPU failed: ${e.javaClass.simpleName})"
            }
        }
    }

    // Letterbox state: the frame is scaled to fit the model input with its aspect ratio
    // preserved and grey (114) padding, exactly like Ultralytics does during training.
    private val letterboxBitmap = Bitmap.createBitmap(inputW, inputH, Bitmap.Config.ARGB_8888)
    private val letterboxCanvas = Canvas(letterboxBitmap)
    private val letterboxPaint = Paint(Paint.FILTER_BITMAP_FLAG)
    private val letterboxDst = Rect()
    private var lbScale = 1f
    private var lbPadX = 0f
    private var lbPadY = 0f
    private var frameW = 1
    private var frameH = 1

    /** Runs inference on an upright (already rotated) bitmap. Not thread-safe. */
    override fun detect(bitmap: Bitmap): List<Detection> {
        threadOwner.check()
        val tPrep0 = System.nanoTime()
        frameW = bitmap.width; frameH = bitmap.height
        lbScale = min(inputW / frameW.toFloat(), inputH / frameH.toFloat())
        val newW = Math.round(frameW * lbScale)
        val newH = Math.round(frameH * lbScale)
        val padX = (inputW - newW) / 2
        val padY = (inputH - newH) / 2
        lbPadX = padX.toFloat(); lbPadY = padY.toFloat()

        letterboxCanvas.drawColor(Color.rgb(114, 114, 114))
        letterboxDst.set(padX, padY, padX + newW, padY + newH)
        letterboxCanvas.drawBitmap(bitmap, null, letterboxDst, letterboxPaint)
        val tDraw = System.nanoTime()
        letterboxBitmap.getPixels(pixels, 0, inputW, 0, 0, inputW, inputH)
        val tPixels = System.nanoTime()

        if (legacyConversion) InputConverter.legacyFill(pixels, inputBuffer)
        else InputConverter.fill(pixels, floatScratch, inputFloats)
        inputBuffer.rewind()   // the model reads the ByteBuffer from position 0
        val t0 = System.nanoTime()
        lastDrawNs = tDraw - tPrep0
        lastPixelsNs = tPixels - tDraw
        lastConvertNs = t0 - tPixels
        lastPrepNs = t0 - tPrep0
        interpreter.run(inputBuffer, output)
        val t1 = System.nanoTime()
        lastInferNs = t1 - t0
        lastInferMs = lastInferNs / 1_000_000
        val result = postProcess()
        lastPostNs = System.nanoTime() - t1
        return result
    }

    private fun value(channel: Int, anchor: Int): Float =
        if (channelsFirst) output[0][channel][anchor] else output[0][anchor][channel]

    private fun postProcess(): List<Detection> {
        // Some exports emit pixel coords, others normalized 0..1.
        var maxW = 0f
        for (i in 0 until numAnchors) maxW = max(maxW, value(2, i))
        val normalized = maxW <= 2f

        val candidates = ArrayList<Detection>()
        for (i in 0 until numAnchors) {
            var best = -1; var bestScore = 0f
            for (c in 0 until labels.size) {
                val s = value(4 + c, i)
                if (s > bestScore) { bestScore = s; best = c }
            }
            if (best < 0 || bestScore < confThreshold) continue

            var cx = value(0, i); var cy = value(1, i)
            var w = value(2, i); var h = value(3, i)
            if (normalized) { cx *= inputW; w *= inputW; cy *= inputH; h *= inputH }
            // Model-input pixels -> original frame, normalized 0..1 (undo letterbox).
            val box = RectF(
                (((cx - w / 2) - lbPadX) / lbScale / frameW).coerceIn(0f, 1f),
                (((cy - h / 2) - lbPadY) / lbScale / frameH).coerceIn(0f, 1f),
                (((cx + w / 2) - lbPadX) / lbScale / frameW).coerceIn(0f, 1f),
                (((cy + h / 2) - lbPadY) / lbScale / frameH).coerceIn(0f, 1f),
            )
            candidates += Detection(box, labels[best], bestScore)
        }
        return nms(candidates)
    }

    /** Class-aware non-maximum suppression. */
    private fun nms(dets: List<Detection>): List<Detection> {
        val kept = ArrayList<Detection>()
        for (d in dets.sortedByDescending { it.score }) {
            if (kept.none { it.label == d.label && iou(it.box, d.box) > iouThreshold }) kept += d
        }
        return kept
    }

    private fun iou(a: RectF, b: RectF): Float {
        val iw = min(a.right, b.right) - max(a.left, b.left)
        val ih = min(a.bottom, b.bottom) - max(a.top, b.top)
        if (iw <= 0f || ih <= 0f) return 0f
        val inter = iw * ih
        return inter / (a.width() * a.height() + b.width() * b.height() - inter)
    }

    override fun close() {
        if (!threadOwner.isOwner()) {
            android.util.Log.w("YoloDetector", "close() called off the owning thread '${threadOwner.threadName}'")
        }
        interpreter.close()
        gpuDelegate?.close()
    }
}
