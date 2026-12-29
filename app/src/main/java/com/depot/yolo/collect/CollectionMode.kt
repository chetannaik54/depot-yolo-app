package com.depot.yolo.collect

import android.annotation.SuppressLint
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Color
import android.graphics.Matrix
import android.net.Uri
import android.text.InputType
import android.util.Log
import android.view.Gravity
import android.view.ViewGroup
import android.widget.Button
import android.widget.EditText
import android.widget.FrameLayout
import android.widget.LinearLayout
import android.widget.TextView
import androidx.appcompat.app.AlertDialog
import androidx.appcompat.app.AppCompatActivity
import com.depot.yolo.source.CameraFrameSource
import com.depot.yolo.source.Frame
import java.io.File
import java.util.concurrent.Executor
import java.util.concurrent.ExecutorService

/**
 * "Collect training photos": saves clean photos (no boxes) sorted by object, privately in the app's storage.
 * While it is on, detection, counting, alerts and number plates are paused by the caller.
 *
 * UI calls run on the main thread, [onFrame] on the analysis thread, saving on [worker].
 */
class CollectionMode(
    private val activity: AppCompatActivity,
    private val camera: CameraFrameSource,
    private val root: FrameLayout,
    private val worker: ExecutorService,
    /** Collection started or ended: rebind the camera and pause or resume detection. */
    private val onChanged: (active: Boolean) -> Unit,
    /** Asks the user where to save the zip; the answer goes to [exportTo]. */
    private val askExportTarget: (suggestedName: String) -> Unit,
) {
    private val store = PhotoStore(File(activity.filesDir, "training"))
    private val safeWorker = Executor { r -> runCatching { worker.execute(r) } }

    /** Folder of the object being photographed; null = mode off. */
    @Volatile var folder: String? = null
        private set
    @Volatile private var auto = false
    @Volatile private var wanted = false
    @Volatile private var busy = false
    private val scene = SceneChange()          // analysis thread
    private var lastMs = 0L                    // analysis thread
    private var saved = ArrayList<File>()      // main thread, this session, for Undo

    private var bar: LinearLayout? = null
    private lateinit var status: TextView
    private lateinit var autoButton: Button

    // ---- choosing what to photograph ------------------------------------------------------

    fun choose() {
        val counts = store.counts()
        val folders = (counts.keys - PhotoStore.BACKGROUND).toList() + PhotoStore.BACKGROUND
        val rows = folders.map { f ->
            (if (f == PhotoStore.BACKGROUND) "Background (places without any object)" else f.replace('_', ' ')) + ": ${counts[f] ?: 0} photos"
        }
        AlertDialog.Builder(activity).setTitle("What will you photograph?")
            .setItems(rows.toTypedArray()) { _, i -> enter(folders[i]) }
            .setPositiveButton("New object") { _, _ -> askName() }
            .setNeutralButton("Export zip") { _, _ -> export() }
            .setNegativeButton("Delete…") { _, _ -> chooseDelete() }
            .show()
    }

    private fun askName() {
        val input = EditText(activity).apply { hint = "e.g. paper reel"; inputType = InputType.TYPE_CLASS_TEXT }
        val box = LinearLayout(activity).apply { setPadding(dp(20), dp(8), dp(20), 0); addView(input, ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT) }
        AlertDialog.Builder(activity).setTitle("Name of the object").setView(box)
            .setMessage("Use one name for all its colours and sizes, unless you need to count them separately.")
            .setPositiveButton("Start") { _, _ ->
                val f = PhotoStore.folderFor(input.text.toString())
                if (f == null) say("Please enter a name") else enter(f)
            }.setNegativeButton("Cancel", null).show()
    }

    // ---- the mode itself ------------------------------------------------------------------

    fun enter(name: String) {
        val first = folder == null
        folder = name; saved = ArrayList(); auto = false; wanted = false; busy = false
        showBar(); refresh(null)
        if (first) onChanged(true)
    }

    /** Continues after the activity was recreated; the caller starts the camera itself. */
    fun resume(name: String) { folder = name; showBar(); refresh(null) }

    private fun leave() {
        val name = folder ?: return
        folder = null; auto = false; wanted = false
        bar?.let { root.removeView(it) }; bar = null
        say("${store.count(name)} photos of ${name.replace('_', ' ')}. Export them in Settings > Collect training photos.")
        onChanged(false)
    }

    /** Analysis thread. Returns true while collecting; the frame must then not be used for detection. */
    fun onFrame(frame: Frame): Boolean {
        val name = folder ?: return false
        val now = android.os.SystemClock.elapsedRealtime()
        if (busy && now - lastMs > PHOTO_TIMEOUT_MS) busy = false      // the camera never answered
        if (busy) return true
        val manual = wanted
        if (!manual && !auto) return true
        val grid = brightness(frame.bitmap)
        if (!manual && (now - lastMs < AUTO_INTERVAL_MS || !scene.isNew(grid))) return true
        wanted = false; busy = true; lastMs = now
        scene.remember(grid)
        val upright = frame.bitmap
        // High-resolution photo when the camera offers it, otherwise the analysis frame.
        val taken = camera.takePhoto(safeWorker) { jpeg, rotation -> save(name) { if (jpeg == null) upright else decode(jpeg, rotation) } }
        if (!taken) safeWorker.execute { save(name) { upright } }
        return true
    }

    private fun save(name: String, image: () -> Bitmap) {
        val result = runCatching {
            check(activity.filesDir.usableSpace > MIN_FREE_BYTES) { "Storage is nearly full. Export and delete photos first." }
            val bmp = image()
            val file = store.newFile(name, System.currentTimeMillis())
            // Re-encoded upright: no rotation flag to misread later, and no location or camera data in the file.
            val ok = runCatching { file.outputStream().use { bmp.compress(Bitmap.CompressFormat.JPEG, 92, it) } }.getOrDefault(false)
            if (!ok) { file.delete(); error("The photo could not be saved") }
            file to "${bmp.width}x${bmp.height}"
        }
        activity.runOnUiThread {
            busy = false
            if (activity.isDestroyed || bar == null) return@runOnUiThread
            result.onSuccess { (file, size) -> saved += file; refresh("Saved $size") }
                .onFailure { Log.w(TAG, "Saving failed", it); auto = false; refresh(it.message ?: "Saving failed") }
        }
    }

    private fun decode(jpeg: ByteArray, rotation: Int): Bitmap {
        val raw = BitmapFactory.decodeByteArray(jpeg, 0, jpeg.size) ?: error("The camera returned an unreadable photo")
        val scale = minOf(1f, MAX_SIDE / maxOf(raw.width, raw.height).toFloat())
        if (rotation == 0 && scale == 1f) return raw
        return Bitmap.createBitmap(raw, 0, 0, raw.width, raw.height, Matrix().apply { postScale(scale, scale); postRotate(rotation.toFloat()) }, true)
    }

    private fun brightness(b: Bitmap): FloatArray {
        val small = Bitmap.createScaledBitmap(b, SceneChange.W, SceneChange.H, true)
        val px = IntArray(SceneChange.W * SceneChange.H)
        small.getPixels(px, 0, SceneChange.W, 0, 0, SceneChange.W, SceneChange.H)
        return FloatArray(px.size) { 0.3f * Color.red(px[it]) + 0.59f * Color.green(px[it]) + 0.11f * Color.blue(px[it]) }
    }

    @SuppressLint("SetTextI18n")
    private fun showBar() {
        if (bar != null) return
        status = TextView(activity).apply { setTextColor(Color.WHITE); textSize = 15f; gravity = Gravity.CENTER }
        fun button(text: String, action: () -> Unit) = Button(activity).apply { this.text = text; setOnClickListener { action() } }
        autoButton = button("Auto") { auto = !auto; refresh(null) }
        val row = LinearLayout(activity).apply {
            gravity = Gravity.CENTER
            addView(button("Photo") { wanted = true })
            addView(autoButton)
            addView(button("Undo") { undo() })
            addView(button("Object") { choose() })
            addView(button("Done") { leave() })
        }
        bar = LinearLayout(activity).apply {
            orientation = LinearLayout.VERTICAL
            setBackgroundColor(Color.argb(230, 11, 23, 48)); setPadding(dp(8), dp(8), dp(8), dp(4))
            isClickable = true                      // covers the normal buttons
            addView(status); addView(row)
            root.addView(this, FrameLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT, Gravity.BOTTOM))
        }
    }

    @SuppressLint("SetTextI18n")
    private fun refresh(note: String?) {
        val name = folder ?: return
        autoButton.text = if (auto) "Auto: ON" else "Auto"
        status.text = "Collecting: ${name.replace('_', ' ')} · ${store.count(name)} photos" +
            (note?.let { " · $it" } ?: "") + (if (auto) "\nMove around: a photo is taken when the view changes" else "")
    }

    private fun undo() {
        val f = saved.removeLastOrNull()
        if (f == null) refresh("Nothing to undo") else { f.delete(); refresh("Last photo deleted") }
    }

    // ---- export and delete ----------------------------------------------------------------

    private fun export() {
        if (store.counts().values.sum() == 0) { say("No photos yet"); return }
        val day = java.text.SimpleDateFormat("yyyy-MM-dd", java.util.Locale.US).format(java.util.Date())
        askExportTarget("training-photos-$day.zip")
    }

    fun exportTo(target: Uri) {
        val wait = AlertDialog.Builder(activity).setTitle("Exporting").setMessage("Preparing…").setCancelable(false).show()
        safeWorker.execute {
            val result = runCatching {
                val out = activity.contentResolver.openOutputStream(target, "w") ?: error("Cannot write there")
                store.zip(out) { i, n -> if (i % 5 == 0 || i == n) activity.runOnUiThread { wait.setMessage("Photo $i of $n") } }
            }
            activity.runOnUiThread {
                if (activity.isDestroyed) return@runOnUiThread
                wait.dismiss()
                result.onSuccess { say("$it photos exported. They also stay on this tablet until you delete them.") }
                    .onFailure { Log.w(TAG, "Export failed", it); say("Export failed, the zip is incomplete: ${it.message}") }
            }
        }
    }

    private fun chooseDelete() {
        val counts = store.counts()
        if (counts.isEmpty()) { say("No photos yet"); return }
        val folders = counts.keys.toList()
        val rows = folders.map { "${it.replace('_', ' ')}: ${counts[it]} photos" } + "Everything: ${counts.values.sum()} photos"
        AlertDialog.Builder(activity).setTitle("Delete which photos?").setItems(rows.toTypedArray()) { _, i ->
            val f = folders.getOrNull(i)
            AlertDialog.Builder(activity).setTitle("Delete ${rows[i]}?").setMessage("This cannot be undone. Export them first if you still need them.")
                .setPositiveButton("Delete") { _, _ -> store.delete(f); folder?.let { refresh(null) }; say("Deleted") }
                .setNegativeButton("Cancel", null).show()
        }.setNegativeButton("Cancel", null).show()
    }

    private fun say(text: String) = android.widget.Toast.makeText(activity, text, android.widget.Toast.LENGTH_LONG).show()
    private fun dp(v: Int) = (v * activity.resources.displayMetrics.density).toInt()

    private companion object {
        const val TAG = "Collect"
        const val AUTO_INTERVAL_MS = 1_500L
        const val PHOTO_TIMEOUT_MS = 8_000L
        const val MAX_SIDE = 1920
        const val MIN_FREE_BYTES = 300L * 1024 * 1024
    }
}
