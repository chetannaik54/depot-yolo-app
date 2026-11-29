package com.depot.yolo.source

import android.graphics.Bitmap
import android.graphics.Matrix
import android.util.Log
import android.util.Size
import androidx.appcompat.app.AppCompatActivity
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageProxy
import androidx.camera.core.Preview
import androidx.camera.core.resolutionselector.ResolutionSelector
import androidx.camera.core.resolutionselector.ResolutionStrategy
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.core.content.ContextCompat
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

    override fun start(consumer: FrameConsumer) {
        this.consumer = consumer
        val providerFuture = ProcessCameraProvider.getInstance(activity)
        providerFuture.addListener({
            val provider = providerFuture.get()
            this.provider = provider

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
                provider.bindToLifecycle(activity, selector, preview, analysis)
            } catch (e: Exception) {
                Log.e(TAG, "Camera bind failed", e)
            }
        }, ContextCompat.getMainExecutor(activity))
    }

    /** Releases the camera and stops delivering frames. Call [start] again to resume. */
    override fun stop() {
        consumer = null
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
