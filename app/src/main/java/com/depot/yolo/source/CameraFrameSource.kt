package com.depot.yolo.source

import android.graphics.Bitmap
import android.graphics.Matrix
import android.util.Log
import android.util.Size
import androidx.appcompat.app.AppCompatActivity
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageCapture
import androidx.camera.core.ImageCaptureException
import androidx.camera.core.ImageProxy
import androidx.camera.core.Preview
import androidx.camera.core.resolutionselector.AspectRatioStrategy
import androidx.camera.core.resolutionselector.ResolutionSelector
import androidx.camera.core.resolutionselector.ResolutionStrategy
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.core.content.ContextCompat
import java.util.concurrent.Executor
import java.util.concurrent.ExecutorService

/**
 * Live camera (CameraX) as a [FrameSource].
 *
 * The CameraX setup below is the code that used to live in MainActivity.startCamera(), moved
 * unchanged: same use cases, same 640x480 analysis resolution, same back-then-front camera choice,
 * same keep-only-latest backpressure and RGBA output. Frames are converted and handed to the consumer
 * synchronously on [executor], then the ImageProxy is closed, exactly as before.
 * Camera frames are stamped with wall-clock time.
 */
class CameraFrameSource(
    private val activity: AppCompatActivity,
    private val previewView: PreviewView,
    private val executor: ExecutorService,
) : FrameSource {

    @Volatile private var consumer: FrameConsumer? = null
    @Volatile private var provider: ProcessCameraProvider? = null
    private var frameIndex = 0L

    /**
     * Adds a high-resolution still-photo use case (ANPR). Applied by the next [start]. When false the camera
     * is bound exactly as before.
     */
    @Volatile var photosEnabled = false

    /** Non-null while photos can be taken. */
    @Volatile private var photo: ImageCapture? = null
    val photosReady: Boolean get() = photo != null

    override fun start(consumer: FrameConsumer) {
        this.consumer = consumer
        val providerFuture = ProcessCameraProvider.getInstance(activity)
        providerFuture.addListener({
            val provider = providerFuture.get()
            this.provider = provider
            photo = null

            val preview = Preview.Builder().build()
                .also { it.setSurfaceProvider(previewView.surfaceProvider) }

            val analysis = ImageAnalysis.Builder()
                .setResolutionSelector(
                    ResolutionSelector.Builder()
                        .setResolutionStrategy(
                            ResolutionStrategy(Size(640, 480), ResolutionStrategy.FALLBACK_RULE_CLOSEST_HIGHER_THEN_LOWER)
                        ).build()
                )
                .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_RGBA_8888)
                .build()
                .also { it.setAnalyzer(executor, ::analyze) }

            try {
                provider.unbindAll()
                // Many tablets only have a front camera; fall back to it.
                val selector = if (provider.hasCamera(CameraSelector.DEFAULT_BACK_CAMERA))
                    CameraSelector.DEFAULT_BACK_CAMERA else CameraSelector.DEFAULT_FRONT_CAMERA
                if (!photosEnabled || !bindWithPhotos(provider, selector, preview, analysis))
                    provider.bindToLifecycle(activity, selector, preview, analysis)
            } catch (e: Exception) {
                Log.e(TAG, "Camera bind failed", e)
            }
        }, ContextCompat.getMainExecutor(activity))
    }

    /** Binds preview + analysis + photos; false (nothing bound) if this camera cannot run all three. */
    private fun bindWithPhotos(
        provider: ProcessCameraProvider, selector: CameraSelector, preview: Preview, analysis: ImageAnalysis,
    ): Boolean = try {
        val capture = ImageCapture.Builder()
            .setCaptureMode(ImageCapture.CAPTURE_MODE_MINIMIZE_LATENCY)
            .setFlashMode(ImageCapture.FLASH_MODE_OFF)
            .setResolutionSelector(
                ResolutionSelector.Builder()
                    // 4:3 like the analysis stream, so both see the same field of view.
                    .setAspectRatioStrategy(AspectRatioStrategy.RATIO_4_3_FALLBACK_AUTO_STRATEGY)
                    .setResolutionStrategy(
                        ResolutionStrategy(Size(2560, 1920), ResolutionStrategy.FALLBACK_RULE_CLOSEST_LOWER_THEN_HIGHER)
                    ).build()
            ).build()
        provider.bindToLifecycle(activity, selector, preview, analysis, capture)
        photo = capture
        true
    } catch (e: Exception) {
        Log.w(TAG, "Camera cannot add photos; continuing without them", e)
        provider.unbindAll()
        false
    }

    /**
     * Takes one JPEG photo. [onResult] gets (jpeg bytes, clockwise rotation to upright), or null on failure,
     * on [callbackExecutor]. Returns false if photos are not available.
     */
    fun takePhoto(callbackExecutor: Executor, onResult: (ByteArray?, Int) -> Unit): Boolean {
        val capture = photo ?: return false
        capture.takePicture(callbackExecutor, object : ImageCapture.OnImageCapturedCallback() {
            override fun onCaptureSuccess(image: ImageProxy) {
                val rotation = image.imageInfo.rotationDegrees
                val bytes = image.use { img ->
                    val buf = img.planes[0].buffer
                    buf.rewind()
                    ByteArray(buf.remaining()).also { buf.get(it) }
                }
                onResult(bytes, rotation)
            }

            override fun onError(exception: ImageCaptureException) {
                Log.w(TAG, "Photo failed", exception)
                onResult(null, 0)
            }
        })
        return true
    }

    /** Releases the camera and stops delivering frames. Call [start] again to resume. */
    override fun stop() {
        consumer = null
        photo = null
        val p = provider
        if (p != null) ContextCompat.getMainExecutor(activity).execute { p.unbindAll() }
    }

    private fun analyze(image: ImageProxy) {
        val c = consumer
        try {
            if (c == null) return
            val t0 = System.nanoTime()
            val raw = image.toBitmap()
            val t1 = System.nanoTime()
            val rotation = image.imageInfo.rotationDegrees
            val upright = if (rotation == 0) raw else Bitmap.createBitmap(
                raw, 0, 0, raw.width, raw.height, Matrix().apply { postRotate(rotation.toFloat()) }, true
            )
            val t2 = System.nanoTime()
            c.onFrame(
                Frame(
                    bitmap = upright,
                    timestampMs = System.currentTimeMillis(),
                    index = frameIndex++,
                    sourceStages = listOf("toBitmap" to (t1 - t0), "rotate" to (t2 - t1)),
                )
            )
        } catch (e: Exception) {
            Log.e(TAG, "Analysis failed", e)
        } finally {
            image.close()
        }
    }

    private companion object { const val TAG = "CameraFrameSource" }
}
