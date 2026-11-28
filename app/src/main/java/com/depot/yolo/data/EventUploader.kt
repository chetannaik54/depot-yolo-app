package com.depot.yolo.data

import android.util.Log
import com.depot.yolo.analytics.Settings
import org.json.JSONArray
import org.json.JSONObject
import java.net.HttpURLConnection
import java.net.URL
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean

/**
 * Optional sync of the local event log to a server (e.g. the Laravel API in docs/laravel).
 * Offline-first: events stay in SQLite and are retried until the server accepts them.
 */
class EventUploader(private val db: EventDb, private val settings: () -> Settings) {
    private val exec = Executors.newSingleThreadScheduledExecutor()
    private val queued = AtomicBoolean(false)

    @Volatile var lastStatus: String = "Sync off"
        private set

    init { exec.scheduleWithFixedDelay({ flush() }, 30, 30, TimeUnit.SECONDS) }

    /** Request a flush soon (coalesces bursts of events). */
    fun kick() {
        if (settings().serverUrl.isBlank()) return
        if (queued.compareAndSet(false, true)) exec.schedule(Runnable { queued.set(false); flush() }, 2, TimeUnit.SECONDS)
    }

    private fun flush() {
        val s = settings()
        if (s.serverUrl.isBlank()) { lastStatus = "Sync off"; return }
        try {
            while (true) {
                val batch = db.unsynced(100)
                if (batch.isEmpty()) { lastStatus = "Synced"; return }
                val arr = JSONArray()
                batch.forEach { e ->
                    arr.put(
                        JSONObject().put("event_uid", "${s.deviceName}-${e.id}").put("ts", e.ts)
                            .put("type", e.type).put("track_id", e.trackId).put("label", e.label)
                            .put("source", e.source).put("detail", e.detail).put("delta", e.delta)
                            .put("snapshot", e.snapshot?.substringAfterLast('/'))
                    )
                }
                val body = JSONObject().put("device", s.deviceName).put("events", arr).toString()
                val code = post(s, body)
                if (code in 200..299) db.markSynced(batch.map { it.id })
                else { lastStatus = "Sync failed (HTTP $code)"; return }
            }
        } catch (e: Exception) {
            Log.w(TAG, "Upload failed", e)
            lastStatus = "Offline (will retry)"
        }
    }

    private fun post(s: Settings, body: String): Int {
        val conn = URL(s.serverUrl).openConnection() as HttpURLConnection
        try {
            conn.requestMethod = "POST"
            conn.connectTimeout = 10_000; conn.readTimeout = 15_000
            conn.doOutput = true
            conn.setRequestProperty("Content-Type", "application/json")
            conn.setRequestProperty("Accept", "application/json")
            if (s.token.isNotBlank()) conn.setRequestProperty("Authorization", "Bearer ${s.token}")
            conn.outputStream.use { it.write(body.toByteArray()) }
            return conn.responseCode
        } finally { conn.disconnect() }
    }

    fun shutdown() { exec.shutdownNow() }

    private companion object { const val TAG = "EventUploader" }
}
