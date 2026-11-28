package com.depot.yolo

import android.Manifest
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.graphics.Matrix
import android.os.Bundle
import android.util.Log
import android.util.Size
import android.widget.Toast
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageProxy
import androidx.camera.core.Preview
import androidx.camera.core.resolutionselector.ResolutionSelector
import androidx.camera.core.resolutionselector.ResolutionStrategy
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.core.content.ContextCompat
import com.depot.yolo.databinding.ActivityMainBinding
import com.depot.yolo.track.ByteTracker
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors

class MainActivity : AppCompatActivity() {

    private lateinit var binding: ActivityMainBinding
    private lateinit var cameraExecutor: ExecutorService
    @Volatile private var detector: YoloDetector? = null
    private var detectorFailed = false
    private val tracker = ByteTracker()

    private val permissionLauncher =
        registerForActivityResult(ActivityResultContracts.RequestPermission()) { granted ->
            if (granted) startCamera() else {
                Toast.makeText(this, "Camera permission is required", Toast.LENGTH_LONG).show()
                finish()
            }
        }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        binding = ActivityMainBinding.inflate(layoutInflater)
        setContentView(binding.root)
        cameraExecutor = Executors.newSingleThreadExecutor()

        if (ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) ==
            PackageManager.PERMISSION_GRANTED
        ) startCamera() else permissionLauncher.launch(Manifest.permission.CAMERA)
    }

    private fun startCamera() {
        val providerFuture = ProcessCameraProvider.getInstance(this)
        providerFuture.addListener({
            val provider = providerFuture.get()

            val preview = Preview.Builder().build()
                .also { it.setSurfaceProvider(binding.previewView.surfaceProvider) }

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
                .also { it.setAnalyzer(cameraExecutor, ::analyze) }

            try {
                provider.unbindAll()
                // Many tablets only have a front camera; fall back to it.
                val selector = if (provider.hasCamera(CameraSelector.DEFAULT_BACK_CAMERA))
                    CameraSelector.DEFAULT_BACK_CAMERA else CameraSelector.DEFAULT_FRONT_CAMERA
                provider.bindToLifecycle(this, selector, preview, analysis)
            } catch (e: Exception) {
                Log.e(TAG, "Camera bind failed", e)
            }
        }, ContextCompat.getMainExecutor(this))
    }

    private fun analyze(image: ImageProxy) {
        // The detector is created lazily on this (analysis) thread: the TFLite GPU delegate
        // must be created and used on the same thread.
        val det = detector ?: createDetector()
        if (det == null) { image.close(); return }
        try {
            val t0 = System.nanoTime()
            val raw = image.toBitmap()
            val rotation = image.imageInfo.rotationDegrees
            val upright = if (rotation == 0) raw else Bitmap.createBitmap(
                raw, 0, 0, raw.width, raw.height, Matrix().apply { postRotate(rotation.toFloat()) }, true
            )
            val results = tracker.update(det.detect(upright))
            val ms = (System.nanoTime() - t0) / 1_000_000

            binding.overlay.update(results, upright.width, upright.height)
            runOnUiThread {
                binding.statsText.text = "${results.size} tracked · ${ms} ms (${if (ms > 0) 1000 / ms else 0} fps)\n" +
                    "${det.backend} · ${det.inputW}px · model ${det.lastInferMs} ms"
            }
        } catch (e: Exception) {
            Log.e(TAG, "Analysis failed", e)
        } finally {
            image.close()
        }
    }

    private fun createDetector(): YoloDetector? {
        if (detectorFailed) return null
        return try {
            YoloDetector(this).also { detector = it }
        } catch (e: Throwable) {
            Log.e(TAG, "Failed to load model", e)
            detectorFailed = true
            runOnUiThread {
                binding.statsText.text = "Model error: ${e.message}\nPlace yolov8n.tflite in app/src/main/assets/"
            }
            null
        }
    }

    override fun onDestroy() {
        super.onDestroy()
        // Close on the analysis thread (GPU delegate thread affinity), then stop it.
        cameraExecutor.execute { detector?.close(); detector = null }
        cameraExecutor.shutdown()
    }

    companion object { private const val TAG = "DepotYolo" }
}
