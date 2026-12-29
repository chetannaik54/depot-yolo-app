package com.depot.yolo

import android.Manifest
import android.content.Intent
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.media.AudioManager
import android.media.ToneGenerator
import android.net.Uri
import android.os.Bundle
import android.text.InputType
import android.util.Log
import android.view.View
import android.view.ViewGroup
import android.view.WindowManager
import android.widget.ArrayAdapter
import android.widget.CheckBox
import android.widget.EditText
import android.widget.ImageView
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.Spinner
import android.widget.TextView
import android.widget.Toast
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AlertDialog
import androidx.appcompat.app.AppCompatActivity
import androidx.core.content.ContextCompat
import androidx.core.content.FileProvider
import com.depot.yolo.analytics.AnalyticsEngine
import com.depot.yolo.analytics.ConfigStore
import com.depot.yolo.analytics.EventRecord
import com.depot.yolo.analytics.EventType
import com.depot.yolo.analytics.LineDef
import com.depot.yolo.analytics.LiveClassCounter
import com.depot.yolo.analytics.Pt
import com.depot.yolo.analytics.Settings
import com.depot.yolo.analytics.ZoneDef
import com.depot.yolo.analytics.ZoneType
import com.depot.yolo.anpr.AnprController
import com.depot.yolo.collect.CollectionMode
import com.depot.yolo.data.EventDb
import com.depot.yolo.data.EventUploader
import com.depot.yolo.data.Exporter
import com.depot.yolo.data.Snapshotter
import com.depot.yolo.data.formatCounts
import com.depot.yolo.databinding.ActivityMainBinding
import com.depot.yolo.pipeline.DetectionFilter
import com.depot.yolo.pipeline.FramePipeline
import com.depot.yolo.source.CameraFrameSource
import com.depot.yolo.source.DecoderBenchmark
import com.depot.yolo.source.Frame
import com.depot.yolo.track.ByteTracker
import com.depot.yolo.update.UpdateInfo
import com.depot.yolo.update.Updater
import java.io.File
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.UUID
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors

class MainActivity : AppCompatActivity() {

    private lateinit var binding: ActivityMainBinding
    private lateinit var cameraExecutor: ExecutorService
    private val ioExecutor: ExecutorService = Executors.newSingleThreadExecutor()

    // Vision pipeline (analysis thread only, except where noted).
    @Volatile private var detector: YoloDetector? = null
    private var detectorFailed = false
    private val tracker = ByteTracker()
    private val reid = AppearanceReid()
    private val engine = AnalyticsEngine()
    private val liveCounter = LiveClassCounter()
    private lateinit var pipeline: FramePipeline
    private lateinit var cameraSource: CameraFrameSource
    private lateinit var anpr: AnprController
    private lateinit var collect: CollectionMode

    // Persistence / services.
    private lateinit var store: ConfigStore
    private lateinit var db: EventDb
    private lateinit var snapshots: Snapshotter
    private lateinit var uploader: EventUploader
    private lateinit var perf: PerfMonitor

    // Config (UI thread writes, analysis thread reads).
    @Volatile private var lines: List<LineDef> = emptyList()
    @Volatile private var zones: List<ZoneDef> = emptyList()
    @Volatile private var settings: Settings = Settings()

    private var lastUiMs = 0L
    private var frameCount = 0
    private var detectorNote = ""
    private var tone: ToneGenerator? = null
    @Volatile private var activeModel: ModelSpec = ModelCatalog.default
    /** Model id -> last measured speed on this device (written on the analysis thread, read by the picker). */
    private val measured = java.util.concurrent.ConcurrentHashMap<String, String>()
    private val bundledAssets: Set<String> by lazy { assets.list("")?.toSet() ?: emptySet() }
    private var lastBeepMs = 0L

    private val customDir get() = File(filesDir, "custom")

    // ---- permissions & model import launchers ---------------------------------------------

    private val permissionLauncher =
        registerForActivityResult(ActivityResultContracts.RequestPermission()) { granted ->
            if (granted) startCamera() else {
                Toast.makeText(this, "Camera permission is required", Toast.LENGTH_LONG).show()
                finish()
            }
        }

    private val pickLabels =
        registerForActivityResult(ActivityResultContracts.OpenDocument()) { uri ->
            if (uri != null) {
                copyUri(uri, File(customDir, "labels.txt"))
                settings = settings.copy(modelId = ModelCatalog.CUSTOM_ID)
                saveConfig()
                Toast.makeText(this, "Custom model imported - restarting", Toast.LENGTH_SHORT).show()
                recreate()
            }
        }

    private val pickModel =
        registerForActivityResult(ActivityResultContracts.OpenDocument()) { uri ->
            if (uri != null) {
                customDir.mkdirs()
                copyUri(uri, File(customDir, "model.tflite"))
                Toast.makeText(this, "Now pick the matching labels.txt", Toast.LENGTH_LONG).show()
                pickLabels.launch(arrayOf("*/*"))
            }
        }

    private val saveTrainingZip =
        registerForActivityResult(ActivityResultContracts.CreateDocument("application/zip")) { uri -> if (uri != null) collect.exportTo(uri) }

    private val pickBenchmarkVideo =
        registerForActivityResult(ActivityResultContracts.OpenDocument()) { uri -> if (uri != null) runDecoderBenchmark(uri) }

    /**
     * Phase 2.1 WP2: measures how fast this tablet decodes a video. The camera is released meanwhile so it does
     * not distort the numbers. Frames go only to the detector: no tracking, events, counts or sync.
     */
    private fun runDecoderBenchmark(uri: Uri) {
        cameraSource.stop()
        val wait = AlertDialog.Builder(this).setTitle("Video decoder test").setMessage("Opening…").setCancelable(false).show()
        ioExecutor.execute {
            val report = try {
                DecoderBenchmark(this, uri).run(stepMs = 100, detect = { frame ->
                    // The detector and its GPU delegate belong to the analysis thread.
                    cameraExecutor.submit(java.util.concurrent.Callable {
                        val d = detector ?: createDetector() ?: error("No detection model")
                        val t = System.nanoTime(); d.detect(frame); (System.nanoTime() - t) / 1e6
                    }).get()
                }, progress = { text -> runOnUiThread { wait.setMessage(text) } })
            } catch (e: Exception) {
                Log.e(TAG, "Decoder test failed", e)
                DecoderBenchmark.Report("FAILED: ${e.message ?: e.javaClass.simpleName}\n\nIf this is an iPhone video, record with " +
                    "Settings > Camera > Formats > Most Compatible (H.264).", null)
            }
            Log.i(TAG, "Decoder test\n${report.text}")
            runOnUiThread {
                if (isDestroyed) return@runOnUiThread
                wait.dismiss()
                val box = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL; setPadding(dp(20), dp(8), dp(20), 0) }
                box.addView(TextView(this).apply { text = "Model: ${activeModel.title}\n${report.text}"; textSize = 13f; setTextIsSelectable(true) })
                report.firstFrame?.let { f ->
                    box.addView(TextView(this).apply { text = "First frame (must be upright):" })
                    box.addView(ImageView(this).apply { setImageBitmap(f); adjustViewBounds = true; maxHeight = dp(260) })
                }
                AlertDialog.Builder(this).setTitle("Video decoder test").setView(ScrollView(this).apply { addView(box) })
                    .setPositiveButton("Close", null).show()
                startCamera()
            }
        }
    }

    // ---- app update -----------------------------------------------------------------------

    private val updater by lazy { Updater(this) }

    private fun message(title: String, text: String) {
        if (!isFinishing && !isDestroyed) AlertDialog.Builder(this).setTitle(title).setMessage(text).setPositiveButton("OK", null).show()
    }

    /** Looks for a newer build. [quiet] = at app start: say nothing when up to date or offline. */
    private fun checkForUpdate(quiet: Boolean) = ioExecutor.execute {
        val result = runCatching { updater.check() }
        runOnUiThread {
            if (isFinishing || isDestroyed) return@runOnUiThread
            val info = result.getOrNull()
            when {
                info != null -> AlertDialog.Builder(this).setTitle("Update available: ${info.versionName}")
                    .setMessage("Installed: build ${updater.installedCode}\n\n${info.notes}\n\nCounts, events and settings are kept. The app closes while it updates; open it again afterwards.")
                    .setPositiveButton("Update now") { _, _ -> installUpdate(info) }
                    .setNegativeButton("Later", null).show()
                quiet -> result.exceptionOrNull()?.let { Log.i(TAG, "Update check: ${it.message}") }
                result.isFailure -> message("Could not check", result.exceptionOrNull()?.message ?: "No connection")
                else -> message("Up to date", "Build ${updater.installedCode} is the latest.")
            }
        }
    }

    private fun installUpdate(info: UpdateInfo) {
        if (android.os.Build.VERSION.SDK_INT >= 26 && !packageManager.canRequestPackageInstalls()) {
            AlertDialog.Builder(this).setTitle("One-time permission")
                .setMessage("Allow this app to install updates on the next screen, come back, and tap Update again (Settings > Check for updates).")
                .setPositiveButton("Open") { _, _ ->
                    startActivity(Intent(android.provider.Settings.ACTION_MANAGE_UNKNOWN_APP_SOURCES, Uri.parse("package:$packageName")))
                }.setNegativeButton("Cancel", null).show()
            return
        }
        val wait = AlertDialog.Builder(this).setTitle("Updating to ${info.versionName}").setMessage("Preparing…").setCancelable(false).show()
        ioExecutor.execute {
            val result = runCatching { updater.download(info) { p -> runOnUiThread { wait.setMessage("Downloading… $p%") } } }
            runOnUiThread {
                if (isDestroyed) return@runOnUiThread
                wait.dismiss()
                result.mapCatching { startActivity(updater.installScreen(it)) }.exceptionOrNull()?.let { Log.w(TAG, "Update failed", it) }
                // Stays behind the install screen: if that is cancelled or refused, the user has a way on.
                AlertDialog.Builder(this).setTitle(if (result.isSuccess) "Finish the update" else "Download failed")
                    .setMessage(if (result.isSuccess) "Tap Update or Install on Android's screen. If it did not appear or was refused, try again or use the browser and tell us the message it showed."
                        else result.exceptionOrNull()?.message ?: "Unknown error")
                    .setPositiveButton("Try again") { _, _ -> installUpdate(info) }
                    .setNeutralButton("Use browser") { _, _ ->
                        runCatching { startActivity(Intent(Intent.ACTION_VIEW, Uri.parse(updater.browserUrl(info)))) }
                            .onFailure { message("No browser found", updater.browserUrl(info)) }
                    }
                    .setNegativeButton("Close", null).show()
            }
        }
    }

    // ---- lifecycle ------------------------------------------------------------------------

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        binding = ActivityMainBinding.inflate(layoutInflater)
        setContentView(binding.root)
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        cameraExecutor = Executors.newSingleThreadExecutor()

        store = ConfigStore(this)
        db = EventDb(this)
        snapshots = Snapshotter(this)
        perf = PerfMonitor(this)
        uploader = EventUploader(db) { settings }
        tone = runCatching { ToneGenerator(AudioManager.STREAM_ALARM, 80) }.getOrNull()

        pipeline = FramePipeline({ detector ?: createDetector() }, tracker, reid, engine, ::currentFilter) { settings.reid }
        cameraSource = CameraFrameSource(this, binding.previewView, cameraExecutor)
        anpr = AnprController(cameraSource, cameraExecutor, ::onPlate)
        collect = CollectionMode(this, cameraSource, binding.root, ioExecutor,
            onChanged = { active ->
                if (active) runOnUiThread { stopDrawing(); binding.statsText.text = "Detection and counting are paused"; binding.countsText.text = "" }
                restartTracking()
                startCamera()
            },
            askExportTarget = { name -> saveTrainingZip.launch(name) })

        lines = store.loadLines(); zones = store.loadZones(); settings = store.loadSettings()
        applyConfig()
        setupButtons()
        savedInstanceState?.getString(KEY_COLLECT)?.let { collect.resume(it) }     // tablet was rotated
        if (savedInstanceState == null) checkForUpdate(quiet = true)
        binding.statsText.setOnClickListener { showModels() }
        // Benchmark aid: long-press the stats box to switch between bulk and the original per-float
        // conversion (identical model input) and compare the lb.* timings on the same scene.
        binding.statsText.setOnLongClickListener {
            detector?.let { d ->
                d.legacyConversion = !d.legacyConversion
                perf.resetStages()
                Toast.makeText(this, "Conversion: ${if (d.legacyConversion) "LEGACY (original loop)" else "bulk"}", Toast.LENGTH_SHORT).show()
            }
            true
        }

        if (ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) ==
            PackageManager.PERMISSION_GRANTED
        ) startCamera() else permissionLauncher.launch(Manifest.permission.CAMERA)
    }

    override fun onSaveInstanceState(outState: Bundle) {
        super.onSaveInstanceState(outState)
        outState.putString(KEY_COLLECT, collect.folder)
    }

    override fun onDestroy() {
        super.onDestroy()
        anpr.close()
        // Close on the analysis thread (GPU delegate thread affinity), then stop it.
        cameraExecutor.execute { detector?.close(); detector = null }
        cameraExecutor.shutdown()
        ioExecutor.shutdown()
        uploader.shutdown()
        tone?.release()
        db.close()
    }

    /** Pushes the current config to the engine and overlay. */
    private fun applyConfig() {
        engine.lines = lines; engine.zones = zones; engine.settings = settings
        binding.overlay.setAnalytics(lines, zones, engine.occupancy)
        if (!settings.heatmap) binding.overlay.setHeat(null)
        if (!settings.reid) reid.reset()
    }

    // Analysis thread: the filter is rebuilt only when the settings or the model changed.
    private var filter = DetectionFilter.NONE
    private var filterKey: Pair<Settings, List<String>?>? = null

    private fun currentFilter(): DetectionFilter {
        val s = settings
        val labels = detector?.labels
        val k = filterKey
        if (k == null || k.first !== s || k.second !== labels) {
            filterKey = s to labels
            filter = DetectionFilter.of(s.trackClasses, labels ?: emptyList(), s.keepPercent)
        }
        return filter
    }

    private fun filterText(): String {
        val f = filter
        val parts = listOfNotNull(
            if (f.classes.isNotEmpty()) "only " + f.classes.joinToString(", ")
            else if (settings.trackClasses.isNotEmpty()) "chosen classes not in this model: tracking all" else null,
            if (settings.keepPercent > DetectionFilter.DEFAULT_KEEP_PERCENT) "keep >= ${settings.keepPercent}%" else null,
        )
        return if (parts.isEmpty()) "" else "Filter: " + parts.joinToString(" · ") + "\n"
    }

    /** Starts tracking afresh so objects hidden by a new filter are not reported as vanished. */
    private fun restartTracking() = cameraExecutor.execute {
        pipeline.reset(); liveCounter.reset(); anpr.reset()
    }

    /** Pick list of the loaded model's classes; nothing ticked = all. */
    private fun pickClasses(current: Set<String>, onPicked: (Set<String>) -> Unit) {
        val labels = detector?.labels?.map { it.lowercase() }?.distinct()?.sorted()
        if (labels == null) { Toast.makeText(this, "The model is still loading", Toast.LENGTH_SHORT).show(); return }
        val picked = current.filter { it in labels }.toMutableSet()
        AlertDialog.Builder(this).setTitle("Classes to track (none ticked = all)")
            .setMultiChoiceItems(labels.toTypedArray(), BooleanArray(labels.size) { labels[it] in picked }) { _, i, on ->
                if (on) picked += labels[i] else picked -= labels[i]
            }
            .setPositiveButton("OK") { _, _ -> onPicked(picked) }
            .setNeutralButton("All classes") { _, _ -> onPicked(emptySet()) }
            .setNegativeButton("Cancel", null).show()
    }

    private fun saveConfig() {
        store.save(lines, zones, settings)
        applyConfig()
    }

    // ---- frame source and pipeline --------------------------------------------------------

    /** Starts the live camera as the frame source (CameraX setup lives in CameraFrameSource). */
    private fun startCamera() {
        cameraSource.photosEnabled = settings.anpr || collect.folder != null
        cameraSource.start(::onFrame)
    }

    /**
     * Called by the frame source on the single analysis thread, once per frame.
     * Runs the pipeline (detect -> track -> analytics) and then the UI/storage side effects.
     */
    private fun onFrame(frame: Frame) {
        if (collect.onFrame(frame)) {      // collecting training photos: detection and counting are paused
            binding.overlay.plates = emptyMap()
            binding.overlay.update(emptyList(), frame.bitmap.width, frame.bitmap.height)
            return
        }
        // The detector is created lazily on this (analysis) thread by the pipeline's provider: the
        // TFLite GPU delegate must be created and used on the same thread.
        val result = try {
            pipeline.process(frame)
        } catch (e: IllegalStateException) {
            // Thread-affinity violation (GPU delegate / pipeline state used off its thread).
            Log.e(TAG, "Pipeline thread violation", e)
            runOnUiThread { binding.statsText.text = "ERROR: ${e.message}" }
            return
        } ?: return
        val det = detector ?: return
        val s = settings
        val tracks = result.tracks
        val events = result.events
        val bitmap = frame.bitmap
        // Live per-class count of what is visible now (smoothed over a few frames).
        val liveText = LiveClassCounter.format(liveCounter.update(tracks.filter { it.trackId >= 0 }.map { it.label }))

        if (s.anpr) anpr.onFrame(tracks, s.vehicleClasses, bitmap.width / bitmap.height.toFloat(), frame.timestampMs)
        binding.overlay.plates = if (s.anpr) anpr.plates() else emptyMap()

        val e0 = System.nanoTime()
        if (events.isNotEmpty()) {
            // A database / snapshot failure must not drop the frame or freeze the overlay.
            try { handleEvents(events, bitmap, tracks, frame.timestampMs) }
            catch (e: Exception) { Log.e(TAG, "Event handling failed; detection continues", e) }
        }
        val e1 = System.nanoTime()

        val ms = (frame.sourceNanos + result.pipelineNanos + (e1 - e0)) / 1_000_000
        perf.onFrame(ms)
        frameCount++

        binding.overlay.setAnalytics(lines, zones, engine.occupancy)
        if (s.heatmap && frameCount % 10 == 0) {
            binding.overlay.setHeat(engine.heat.copyOf(), AnalyticsEngine.GW, AnalyticsEngine.GH)
        }
        binding.overlay.update(tracks, bitmap.width, bitmap.height)

        // Per-stage profile, sampled every frame and smoothed (EMA).
        for ((name, nanos) in frame.sourceStages) perf.stage(name, nanos)
        for ((name, nanos) in result.stageNanos) perf.stage(name, nanos)
        // Breakdown of "letterbox+fill" (draw / pixel read / float conversion).
        perf.stage("lb.draw", det.lastDrawNs)
        perf.stage("lb.pixels", det.lastPixelsNs)
        perf.stage("lb.convert", det.lastConvertNs)
        perf.stage("events", e1 - e0)
        perf.stage("overlay", System.nanoTime() - e1)

        // UI throttle uses real elapsed time: frame timestamps may be video time.
        val uiNow = android.os.SystemClock.elapsedRealtime()
        if (uiNow - lastUiMs > 500) {
            val u0 = System.nanoTime()
            lastUiMs = uiNow
            val counts = formatCounts(db.counts(s.countsSince))
            val threadTxt = if (det.threadName == pipeline.threadName) "thread ok" else "THREAD MISMATCH"
            measured[activeModel.id] = "${"%.1f".format(perf.fps())} fps, model ${det.lastInferMs} ms, ${det.backend.take(3)}"
            val stats = "${tracks.size} tracked · ${"%.1f".format(perf.fps())} fps · ${ms} ms\n" +
                "${activeModel.title} (tap to change)\n" +
                "${det.backend} · ${det.inputW}px · model ${det.lastInferMs} ms" +
                " · $threadTxt" +
                " · conv:${if (det.legacyConversion) "LEGACY" else "bulk"}\n" +
                filterText() + perf.stageSummary() + "\n" +
                perf.summary() + "\n" + uploader.lastStatus +
                (if (s.anpr) "\n" + anpr.status() else "") + detectorNote
            runOnUiThread {
                binding.statsText.text = stats
                binding.countsText.text = liveText + "\n" + counts
            }
            perf.stage("stats+db", System.nanoTime() - u0)
        }
    }

    /**
     * A plate was confirmed for a vehicle (analysis thread). [isNewVisit] is false when the same plate was
     * just seen under another track ID; the session is still linked, but nothing is logged twice.
     */
    private fun onPlate(trackId: Int, label: String, plate: String, photo: Bitmap, now: Long, isNewVisit: Boolean) {
        engine.setPlate(trackId, plate)
        if (!isNewVisit) return
        val shot = snapshots.saveImage(photo, EventType.PLATE_READ, now)
        db.insert(EventRecord(ts = now, type = EventType.PLATE_READ, trackId = trackId, label = label,
            source = "ANPR", detail = plate, snapshot = shot))
        uploader.kick()
    }

    private fun handleEvents(events: List<EventRecord>, frame: Bitmap, tracks: List<Detection>, now: Long) {
        val shot = events.firstOrNull { it.type in EventType.withSnapshot }
            ?.let { snapshots.save(frame, tracks, it.type, now) }
        var alert: EventRecord? = null
        for (e in events) {
            db.insert(if (e.type in EventType.withSnapshot) e.copy(snapshot = shot) else e)
            if (e.type in EventType.alerts) alert = e
        }
        uploader.kick()
        alert?.let { showAlert(it) }
    }

    private fun showAlert(e: EventRecord) {
        runOnUiThread {
            binding.alertBanner.text = "ALERT: ${e.type.replace('_', ' ')}\n${e.label} #${e.trackId} · ${e.source}"
            binding.alertBanner.visibility = View.VISIBLE
            binding.alertBanner.removeCallbacks(hideBanner)
            binding.alertBanner.postDelayed(hideBanner, 5000)
            val nowMs = android.os.SystemClock.elapsedRealtime()
            if (nowMs - lastBeepMs > 2000) {   // one beep per 2 s, however many alerts arrive
                lastBeepMs = nowMs
                runCatching { tone?.startTone(ToneGenerator.TONE_PROP_BEEP, 250) }
            }
        }
    }

    private val hideBanner = Runnable { binding.alertBanner.visibility = View.GONE }

    private fun hasCustomModel() = File(customDir, "model.tflite").exists() && File(customDir, "labels.txt").exists()

    private fun currentModel() = ModelCatalog.resolve(settings.modelId, bundledAssets, hasCustomModel())

    private fun openModel(spec: ModelSpec): YoloDetector =
        if (spec.asset == null) YoloDetector(
            this, customModel = File(customDir, "model.tflite"), customLabels = File(customDir, "labels.txt"),
        ) else YoloDetector(this, modelFile = spec.asset, labelFile = spec.labels)

    /** Loads the chosen model on the calling (analysis) thread; falls back to the default one. */
    private fun createDetector(): YoloDetector? {
        if (detectorFailed) return null
        val wanted = currentModel()
        detectorNote = ""
        for (spec in listOf(wanted, ModelCatalog.default).distinct()) {
            try {
                return openModel(spec).also { detector = it; activeModel = spec; tracker.setStartPercent(spec.startPercent) }
            } catch (e: Throwable) {
                Log.e(TAG, "Failed to load ${spec.id}", e)
                detectorNote = "\n${spec.title} failed (${e.message}); using ${ModelCatalog.default.title}"
                if (spec == ModelCatalog.default) {
                    detectorFailed = true
                    runOnUiThread {
                        binding.statsText.text = "Model error: ${e.message}\nPlace ${spec.asset} in app/src/main/assets/"
                    }
                }
            }
        }
        return null
    }

    /** Switches model without restarting. The swap runs on the analysis thread, between frames. */
    private fun switchModel(spec: ModelSpec) {
        settings = settings.copy(modelId = spec.id)
        saveConfig()
        Toast.makeText(this, "Loading ${spec.title}…", Toast.LENGTH_SHORT).show()
        cameraExecutor.execute {
            // GPU delegate: closed and re-created on the thread that owns it.
            runCatching { detector?.close() }.onFailure { Log.w(TAG, "Closing old model failed", it) }
            detector = null
            detectorFailed = false
            // Tracks from another model (maybe other classes) must not carry over.
            pipeline.reset()
            liveCounter.reset()
            anpr.reset()
            perf.reset()
        }
    }

    /** Model picker, with the speed each model reached on this device since the app was opened. */
    private fun showModels() {
        val models = ModelCatalog.available(bundledAssets, hasCustomModel())
        val current = models.indexOf(currentModel())
        val rows = models.map { m -> m.title + " – " + m.hint + (measured[m.id]?.let { "\n    $it" } ?: "") }
        AlertDialog.Builder(this).setTitle("Detection model")
            .setSingleChoiceItems(rows.toTypedArray(), current) { dialog, i ->
                dialog.dismiss()
                if (i != current) switchModel(models[i])
            }.setNegativeButton("Close", null).show()
    }

    // ---- UI: buttons and dialogs (main thread) --------------------------------------------

    private fun setupButtons() {
        binding.btnZones.setOnClickListener { showZonesMenu() }
        binding.btnCounts.setOnClickListener { showCounts() }
        binding.btnEvents.setOnClickListener { showEvents() }
        binding.btnExport.setOnClickListener { showExport() }
        binding.btnSettings.setOnClickListener { showSettings() }
        binding.btnCancel.setOnClickListener { stopDrawing() }
        binding.btnFinish.setOnClickListener { finishZone() }
        binding.overlay.onLineDrawn = { a, b ->
            runOnUiThread {
                stopDrawing()
                promptText("Line name", "Line ${lines.size + 1}") { name ->
                    lines = lines + LineDef(UUID.randomUUID().toString(), name, a, b)
                    saveConfig()
                }
            }
        }
        binding.overlay.onZoneProgress = { n -> runOnUiThread { binding.btnFinish.isEnabled = n >= 3 } }
    }

    private fun showZonesMenu() {
        val items = arrayOf(
            "Add counting line (tap 2 points)",
            "Add zone (tap corners)",
            "Delete line / zone",
            if (settings.heatmap) "Hide movement heatmap" else "Show movement heatmap",
            "Clear heatmap",
        )
        AlertDialog.Builder(this).setTitle("Lines & zones").setItems(items) { _, which ->
            when (which) {
                0 -> startDrawing("Tap the two ends of the line. The arrow marks the IN direction.", false) { binding.overlay.startLine() }
                1 -> startDrawing("Tap each corner of the zone, then press Finish zone.", true) { binding.overlay.startZone() }
                2 -> showDelete()
                3 -> { settings = settings.copy(heatmap = !settings.heatmap); saveConfig() }
                4 -> engine.resetHeat()
            }
        }.setNegativeButton("Close", null).show()
    }

    private fun startDrawing(hint: String, zone: Boolean, start: () -> Unit) {
        binding.drawHint.text = hint
        binding.drawHint.visibility = View.VISIBLE
        binding.drawControls.visibility = View.VISIBLE
        binding.btnFinish.visibility = if (zone) View.VISIBLE else View.GONE
        binding.btnFinish.isEnabled = false
        start()
    }

    private fun stopDrawing() {
        binding.overlay.cancelDrawing()
        binding.drawHint.visibility = View.GONE
        binding.drawControls.visibility = View.GONE
    }

    private fun finishZone() {
        val pts = binding.overlay.finishZone()
        stopDrawing()
        if (pts == null) { Toast.makeText(this, "A zone needs at least 3 corners", Toast.LENGTH_SHORT).show(); return }
        promptZone(pts)
    }

    private fun promptZone(points: List<Pt>) {
        val name = EditText(this).apply { setText("Zone ${zones.size + 1}"); setSelectAllOnFocus(true); inputType = InputType.TYPE_CLASS_TEXT }
        val type = Spinner(this).apply {
            adapter = ArrayAdapter(this@MainActivity, android.R.layout.simple_spinner_dropdown_item, ZoneType.values().map { it.name })
        }
        val box = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL; setPadding(dp(20), dp(8), dp(20), 0)
            addView(name); addView(type)
        }
        AlertDialog.Builder(this).setTitle("New zone").setView(box)
            .setPositiveButton("Save") { _, _ ->
                val n = name.text.toString().trim().ifEmpty { "Zone ${zones.size + 1}" }
                zones = zones + ZoneDef(UUID.randomUUID().toString(), n, ZoneType.values()[type.selectedItemPosition], points)
                saveConfig()
            }.setNegativeButton("Cancel", null).show()
    }

    private fun showDelete() {
        val names = lines.map { "Line: ${it.name}" } + zones.map { "Zone: ${it.name} (${it.type.name.lowercase()})" }
        if (names.isEmpty()) { Toast.makeText(this, "Nothing to delete", Toast.LENGTH_SHORT).show(); return }
        AlertDialog.Builder(this).setTitle("Delete which?").setItems(names.toTypedArray()) { _, i ->
            if (i < lines.size) lines = lines.filterIndexed { idx, _ -> idx != i }
            else zones = zones.filterIndexed { idx, _ -> idx != i - lines.size }
            saveConfig()
        }.setNegativeButton("Cancel", null).show()
    }

    private fun showCounts() {
        val since = settings.countsSince
        val sinceTxt = if (since == 0L) "all time" else fmtTime(since)
        AlertDialog.Builder(this).setTitle("Counts (since $sinceTxt)")
            .setMessage(formatCounts(db.counts(since)))
            .setPositiveButton("Close", null)
            .setNeutralButton("Correct…") { _, _ -> showCorrection() }
            .setNegativeButton("New shift") { _, _ ->
                AlertDialog.Builder(this).setTitle("Start a new shift?")
                    .setMessage("Counts restart from zero. The event log and previous counts stay in the history and exports.")
                    .setPositiveButton("Start") { _, _ -> settings = settings.copy(countsSince = System.currentTimeMillis()); saveConfig() }
                    .setNegativeButton("Cancel", null).show()
            }.show()
    }

    /** Manual count correction, stored as an auditable MANUAL event. */
    private fun showCorrection() {
        if (lines.isEmpty()) { Toast.makeText(this, "Add a counting line first", Toast.LENGTH_SHORT).show(); return }
        val lineSp = Spinner(this).apply { adapter = ArrayAdapter(this@MainActivity, android.R.layout.simple_spinner_dropdown_item, lines.map { it.name }) }
        val label = EditText(this).apply { hint = "Class (e.g. bag)"; inputType = InputType.TYPE_CLASS_TEXT }
        val dirSp = Spinner(this).apply { adapter = ArrayAdapter(this@MainActivity, android.R.layout.simple_spinner_dropdown_item, listOf("IN", "OUT")) }
        val delta = EditText(this).apply { hint = "Change (e.g. 1 or -2)"; inputType = InputType.TYPE_CLASS_NUMBER or InputType.TYPE_NUMBER_FLAG_SIGNED }
        val box = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL; setPadding(dp(20), dp(8), dp(20), 0)
            addView(lineSp); addView(label); addView(dirSp); addView(delta)
        }
        AlertDialog.Builder(this).setTitle("Correct count").setView(box)
            .setPositiveButton("Apply") { _, _ ->
                val d = delta.text.toString().toIntOrNull()
                val l = label.text.toString().trim().lowercase()
                if (d == null || d == 0 || l.isEmpty()) { Toast.makeText(this, "Enter a class and a non-zero change", Toast.LENGTH_SHORT).show(); return@setPositiveButton }
                ioExecutor.execute {
                    db.insert(EventRecord(ts = System.currentTimeMillis(), type = EventType.MANUAL, trackId = -1, label = l,
                        source = lines[lineSp.selectedItemPosition].name, detail = dirSp.selectedItem.toString(), delta = d))
                    uploader.kick()
                }
            }.setNegativeButton("Cancel", null).show()
    }

    private fun showEvents() {
        val events = db.recent(100)
        if (events.isEmpty()) { Toast.makeText(this, "No events yet", Toast.LENGTH_SHORT).show(); return }
        val rows = events.map {
            val cam = if (it.snapshot != null) " 📷" else ""
            "${SimpleDateFormat("HH:mm:ss", Locale.US).format(Date(it.ts))}  ${it.type}  ${if (it.trackId >= 0) "${it.label}#${it.trackId}" else it.label}  ${it.source}  ${it.detail}$cam"
        }
        AlertDialog.Builder(this).setTitle("Latest events (tap 📷 rows for the snapshot)")
            .setItems(rows.toTypedArray()) { _, i -> events[i].snapshot?.let { showSnapshot(it) } }
            .setPositiveButton("Close", null)
            .setNegativeButton("Clear log…") { _, _ ->
                AlertDialog.Builder(this).setTitle("Delete the whole event log?")
                    .setMessage("This removes all events, counts history and snapshots from this device. Export first if you need them.")
                    .setPositiveButton("Delete") { _, _ -> ioExecutor.execute { db.clearAll(); snapshots.clear() } }
                    .setNegativeButton("Cancel", null).show()
            }.show()
    }

    private fun showSnapshot(path: String) {
        val bmp = BitmapFactory.decodeFile(path)
        if (bmp == null) { Toast.makeText(this, "Snapshot no longer available", Toast.LENGTH_SHORT).show(); return }
        val iv = ImageView(this).apply { setImageBitmap(bmp); adjustViewBounds = true }
        AlertDialog.Builder(this).setView(iv).setPositiveButton("Close", null).show()
    }

    private fun showExport() {
        val items = arrayOf("Events CSV (full history)", "Shift report PDF", "Shift report JSON")
        AlertDialog.Builder(this).setTitle("Export").setItems(items) { _, which ->
            val s = settings; val l = lines; val z = zones
            ioExecutor.execute {
                try {
                    when (which) {
                        0 -> share(Exporter.csv(this, db, 0L), "text/csv")
                        1 -> share(Exporter.pdf(this, db, s, l, z, s.countsSince), "application/pdf")
                        else -> share(Exporter.json(this, db, s, l, z, s.countsSince), "application/json")
                    }
                } catch (e: Exception) {
                    Log.e(TAG, "Export failed", e)
                    runOnUiThread { Toast.makeText(this, "Export failed: ${e.message}", Toast.LENGTH_LONG).show() }
                }
            }
        }.setNegativeButton("Close", null).show()
    }

    private fun share(file: File, mime: String) {
        val uri = FileProvider.getUriForFile(this, "$packageName.fileprovider", file)
        val send = Intent(Intent.ACTION_SEND).apply {
            type = mime; putExtra(Intent.EXTRA_STREAM, uri); addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
        }
        runOnUiThread { startActivity(Intent.createChooser(send, "Share ${file.name}")) }
    }

    private fun showSettings() {
        val s = settings
        var dialog: AlertDialog? = null
        val form = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL; setPadding(dp(20), dp(8), dp(20), dp(8)) }
        fun field(label: String, value: String, type: Int = InputType.TYPE_CLASS_TEXT): EditText {
            form.addView(TextView(this).apply { text = label; textSize = 12f })
            return EditText(this).apply { setText(value); inputType = type; form.addView(this) }
        }
        val device = field("Device name", s.deviceName)
        val url = field("Server URL (blank = offline only)", s.serverUrl, InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_VARIATION_URI)
        val token = field("API token", s.token)
        val vehicles = field("Vehicle classes (comma separated)", s.vehicleClasses.joinToString(", "))
        val forklifts = field("Forklift classes", s.forkliftClasses.joinToString(", "))
        val people = field("Person classes", s.personClasses.joinToString(", "))
        val dwell = field("Dwell alert (seconds)", s.dwellAlertSec.toString(), InputType.TYPE_CLASS_NUMBER)
        val idle = field("Forklift idle after (seconds)", s.idleSec.toString(), InputType.TYPE_CLASS_NUMBER)
        var chosen = s.trackClasses
        fun chosenText() = "Classes to track: " + if (chosen.isEmpty()) "all" else chosen.sorted().joinToString(", ")
        val classesButton = android.widget.Button(this).apply { text = chosenText(); form.addView(this) }
        classesButton.setOnClickListener { pickClasses(chosen) { chosen = it; classesButton.text = chosenText() } }
        val keep = field("Minimum confidence to keep a track, 10-90 % (10 = off; try 40 if you see false objects)",
            s.keepPercent.toString(), InputType.TYPE_CLASS_NUMBER)
        val reidBox = CheckBox(this).apply { text = "Experimental: appearance re-identification"; isChecked = s.reid; form.addView(this) }
        val anprBox = CheckBox(this).apply { text = "Read number plates (Indian plates, fixed gate camera)"; isChecked = s.anpr; form.addView(this) }
        form.addView(TextView(this).apply {
            text = "Everything that is not a vehicle, forklift or person is counted as an inventory item."; textSize = 11f
        })
        form.addView(android.widget.Button(this).apply {
            text = "Check for updates (build ${updater.installedCode})"
            setOnClickListener { checkForUpdate(quiet = false) }
        })
        form.addView(android.widget.Button(this).apply {
            text = "Collect training photos"
            setOnClickListener { dialog?.dismiss(); collect.choose() }
        })
        form.addView(android.widget.Button(this).apply {
            text = "Choose detection model"
            setOnClickListener { showModels() }
        })
        form.addView(android.widget.Button(this).apply {
            text = "Import custom model (.tflite + labels.txt)"
            setOnClickListener { pickModel.launch(arrayOf("*/*")) }
        })
        form.addView(android.widget.Button(this).apply {
            text = "Video decoder speed test"
            setOnClickListener { pickBenchmarkVideo.launch(arrayOf("video/*")) }
        })
        form.addView(android.widget.Button(this).apply {
            text = "Delete custom model"
            setOnClickListener {
                val wasActive = currentModel() == ModelCatalog.custom
                customDir.deleteRecursively()
                Toast.makeText(this@MainActivity, "Custom model deleted", Toast.LENGTH_SHORT).show()
                if (wasActive) switchModel(ModelCatalog.default)
            }
        })
        dialog = AlertDialog.Builder(this).setTitle("Settings").setView(ScrollView(this).apply { addView(form, ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT) })
            .setPositiveButton("Save") { _, _ ->
                settings = settings.copy(
                    deviceName = device.text.toString().trim().ifEmpty { "tablet-1" },
                    serverUrl = url.text.toString().trim(),
                    token = token.text.toString().trim(),
                    vehicleClasses = ConfigStore.set(vehicles.text.toString()),
                    forkliftClasses = ConfigStore.set(forklifts.text.toString()),
                    personClasses = ConfigStore.set(people.text.toString()),
                    dwellAlertSec = dwell.text.toString().toIntOrNull()?.coerceAtLeast(1) ?: s.dwellAlertSec,
                    idleSec = idle.text.toString().toIntOrNull()?.coerceAtLeast(1) ?: s.idleSec,
                    reid = reidBox.isChecked,
                    anpr = anprBox.isChecked,
                    trackClasses = chosen,
                    keepPercent = keep.text.toString().toIntOrNull()?.coerceIn(10, 90) ?: s.keepPercent,
                )
                saveConfig()
                if (settings.trackClasses != s.trackClasses || settings.keepPercent != s.keepPercent) restartTracking()
                if (settings.anpr && chosen.isNotEmpty() && chosen.none { it in setOf("car", "truck", "bus") || it in settings.vehicleClasses })
                    Toast.makeText(this, "Number plates need car, truck or bus in the classes to track", Toast.LENGTH_LONG).show()
                if (settings.anpr != s.anpr) startCamera()   // rebind with or without the photo use case
                uploader.kick()
            }.setNegativeButton("Cancel", null).show()
    }

    // ---- small helpers --------------------------------------------------------------------

    private fun promptText(title: String, default: String, onOk: (String) -> Unit) {
        val et = EditText(this).apply { setText(default); setSelectAllOnFocus(true); inputType = InputType.TYPE_CLASS_TEXT }
        val box = LinearLayout(this).apply { setPadding(dp(20), dp(8), dp(20), 0); addView(et, LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT) }
        AlertDialog.Builder(this).setTitle(title).setView(box)
            .setPositiveButton("OK") { _, _ -> et.text.toString().trim().takeIf { it.isNotEmpty() }?.let(onOk) }
            .setNegativeButton("Cancel", null).show()
    }

    private fun copyUri(uri: Uri, dest: File) {
        dest.parentFile?.mkdirs()
        contentResolver.openInputStream(uri)?.use { input -> dest.outputStream().use { input.copyTo(it) } }
    }

    private fun fmtTime(ts: Long) = SimpleDateFormat("dd MMM HH:mm", Locale.US).format(Date(ts))
    private fun dp(v: Int) = (v * resources.displayMetrics.density).toInt()

    companion object { private const val TAG = "DepotYolo"; private const val KEY_COLLECT = "collect" }
}
