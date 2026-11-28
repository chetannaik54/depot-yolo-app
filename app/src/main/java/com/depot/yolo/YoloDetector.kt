package com.depot.yolo

import android.content.Context
import android.graphics.Bitmap
import android.graphics.RectF
import android.util.Log
import org.tensorflow.lite.Interpreter
import org.tensorflow.lite.gpu.CompatibilityList
import org.tensorflow.lite.gpu.GpuDelegate
import java.io.Closeable
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.channels.FileChannel
import kotlin.math.max
import kotlin.math.min

data class Detection(
    /** Normalized (0..1) box relative to the analysed frame. */
    val box: RectF,
    val label: String,
    val score: Float,
    /** ByteTrack ID, or -1 when the detection is untracked. */
    val trackId: Int = -1,
)

private const val TAG = "YoloDetector"

/**
 * YOLOv8/YOLO11 (COCO, detection head) TFLite wrapper.
 * Expects model output [1, 4+numClasses, numAnchors] (Ultralytics export default).
 */
class YoloDetector(
    context: Context,
    modelFile: String = "yolov8n.tflite",
    labelFile: String = "labels.txt",
    private val confThreshold: Float = 0.10f, // low: ByteTrack needs low-score boxes too,
    private val iouThreshold: Float = 0.45f,
    useGpu: Boolean = true,
) : Closeable {

    private val labels: List<String> =
        context.assets.open(labelFile).bufferedReader().readLines().filter { it.isNotBlank() }

    private var gpuDelegate: GpuDelegate? = null

    /** "GPU" or "CPU" - what the interpreter actually runs on. */
    var backend = "CPU"
        private set

    /** Time spent inside interpreter.run for the last frame (ms). */
    var lastInferMs = 0L
        private set
    private var interpreter: Interpreter

    val inputW: Int
    private val inputH: Int
    private val numChannels: Int   // 4 + classes
    private val numAnchors: Int
    private val channelsFirst: Boolean

    private val inputBuffer: ByteBuffer
    private val pixels: IntArray
    private val output: Array<Array<FloatArray>>

    init {
        val model = context.assets.openFd(modelFile).use { fd ->
            fd.createInputStream().channel.map(
                FileChannel.MapMode.READ_ONLY, fd.startOffset, fd.declaredLength
            )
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
        require(numChannels - 4 == labels.size) {
            "Model has ${numChannels - 4} classes but labels.txt has ${labels.size}"
        }

        inputBuffer = ByteBuffer.allocateDirect(4 * inputW * inputH * 3).order(ByteOrder.nativeOrder())
        pixels = IntArray(inputW * inputH)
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

    /** Runs inference on an upright (already rotated) bitmap. Not thread-safe. */
    fun detect(bitmap: Bitmap): List<Detection> {
        val resized = Bitmap.createScaledBitmap(bitmap, inputW, inputH, true)
        resized.getPixels(pixels, 0, inputW, 0, 0, inputW, inputH)
        if (resized !== bitmap) resized.recycle()

        inputBuffer.rewind()
        for (p in pixels) {
            inputBuffer.putFloat(((p shr 16) and 0xFF) / 255f)
            inputBuffer.putFloat(((p shr 8) and 0xFF) / 255f)
            inputBuffer.putFloat((p and 0xFF) / 255f)
        }
        inputBuffer.rewind()
        val t0 = System.nanoTime()
        interpreter.run(inputBuffer, output)
        lastInferMs = (System.nanoTime() - t0) / 1_000_000
        return postProcess()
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
            if (!normalized) { cx /= inputW; w /= inputW; cy /= inputH; h /= inputH }
            val box = RectF(
                (cx - w / 2).coerceIn(0f, 1f), (cy - h / 2).coerceIn(0f, 1f),
                (cx + w / 2).coerceIn(0f, 1f), (cy + h / 2).coerceIn(0f, 1f),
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
        interpreter.close()
        gpuDelegate?.close()
    }
}
