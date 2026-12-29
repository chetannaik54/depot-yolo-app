package com.depot.yolo

import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.os.BatteryManager
import android.os.Build
import android.os.PowerManager
import android.os.SystemClock

/** Smoothed fps / latency plus memory, battery temperature and thermal state. */
class PerfMonitor(private val ctx: Context) {
    private var fps = 0f
    private var latency = 0f
    private var lastFrame = 0L

    fun onFrame(latencyMs: Long) {
        val now = SystemClock.elapsedRealtime()
        if (lastFrame > 0) {
            val inst = 1000f / (now - lastFrame).coerceAtLeast(1)
            fps = if (fps == 0f) inst else fps * 0.9f + inst * 0.1f
        }
        lastFrame = now
        latency = if (latency == 0f) latencyMs.toFloat() else latency * 0.9f + latencyMs * 0.1f
    }

    private val stages = LinkedHashMap<String, Float>()

    /** Records one stage duration; smoothed (EMA) so the on-screen numbers are readable. */
    fun stage(name: String, nanos: Long) {
        if (resetRequested) { resetRequested = false; stages.clear() }
        val ms = nanos / 1_000_000f
        val prev = stages[name]
        stages[name] = if (prev == null) ms else prev * 0.9f + ms * 0.1f
    }

    @Volatile private var resetRequested = false

    /** Asks for the smoothed stage values to restart (applied on the camera thread, which owns the map). */
    fun resetStages() { resetRequested = true }

    /** Restarts fps, latency and stage averages (model switched). Camera thread only. */
    fun reset() { fps = 0f; latency = 0f; lastFrame = 0L; stages.clear() }

    /** e.g. "toBitmap 8.1 · rotate 3.0 · prep 4.2 · model 16.0 (ms)". Camera thread only. */
    fun stageSummary(): String =
        stages.entries.joinToString(" · ") { "${it.key} ${"%.1f".format(it.value)}" } + " (ms)"

    fun fps() = fps
    fun latencyMs() = latency

    fun summary(): String {
        val rt = Runtime.getRuntime()
        val memMb = (rt.totalMemory() - rt.freeMemory()) / (1024 * 1024)
        val temp = runCatching {
            val i = ctx.registerReceiver(null, IntentFilter(Intent.ACTION_BATTERY_CHANGED))
            val t = i?.getIntExtra(BatteryManager.EXTRA_TEMPERATURE, -1) ?: -1
            if (t > 0) "%.1f°C".format(t / 10f) else "?"
        }.getOrDefault("?")
        val thermal = if (Build.VERSION.SDK_INT >= 29) {
            runCatching {
                when (ctx.getSystemService(PowerManager::class.java).currentThermalStatus) {
                    PowerManager.THERMAL_STATUS_NONE -> "ok"
                    PowerManager.THERMAL_STATUS_LIGHT -> "light"
                    PowerManager.THERMAL_STATUS_MODERATE -> "moderate"
                    PowerManager.THERMAL_STATUS_SEVERE -> "SEVERE"
                    else -> "CRITICAL"
                }
            }.getOrDefault("?")
        } else "n/a"
        return "mem ${memMb}MB · temp $temp · thermal $thermal"
    }
}
