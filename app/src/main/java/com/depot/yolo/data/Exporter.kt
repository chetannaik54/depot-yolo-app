package com.depot.yolo.data

import android.content.Context
import android.graphics.Paint
import android.graphics.pdf.PdfDocument
import com.depot.yolo.analytics.EventRecord
import com.depot.yolo.analytics.EventType
import com.depot.yolo.analytics.LineDef
import com.depot.yolo.analytics.Settings
import com.depot.yolo.analytics.ZoneDef
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

/** CSV / JSON / PDF reports written to cache/exports (shared through a FileProvider). */
object Exporter {
    private fun dir(ctx: Context) = File(ctx.cacheDir, "exports").apply { mkdirs() }
    private fun stamp() = SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(Date())
    private fun iso(ts: Long) = SimpleDateFormat("yyyy-MM-dd HH:mm:ss", Locale.US).format(Date(ts))

    fun csv(ctx: Context, db: EventDb, since: Long): File {
        val f = File(dir(ctx), "depot_events_${stamp()}.csv")
        f.bufferedWriter().use { w ->
            w.appendLine("id,time,type,track_id,label,source,detail,delta,snapshot")
            db.all(since).forEach { e ->
                w.appendLine(
                    listOf(e.id.toString(), iso(e.ts), e.type, e.trackId.toString(), e.label, e.source,
                        e.detail, e.delta.toString(), e.snapshot?.substringAfterLast('/') ?: "")
                        .joinToString(",") { esc(it) }
                )
            }
        }
        return f
    }

    fun json(ctx: Context, db: EventDb, s: Settings, lines: List<LineDef>, zones: List<ZoneDef>, since: Long): File {
        val f = File(dir(ctx), "depot_report_${stamp()}.json")
        val counts = JSONArray()
        db.counts(since).forEach { counts.put(JSONObject().put("line", it.line).put("label", it.label).put("dir", it.dir).put("total", it.total)) }
        val events = JSONArray()
        db.all(since).forEach { e -> events.put(event(e)) }
        val root = JSONObject()
            .put("device", s.deviceName).put("generated", iso(System.currentTimeMillis()))
            .put("since", iso(since))
            .put("lines", JSONArray(lines.map { it.name })).put("zones", JSONArray(zones.map { "${it.name} (${it.type})" }))
            .put("counts", counts).put("event_totals", JSONObject(db.typeTotals(since) as Map<*, *>))
            .put("events", events)
        f.writeText(root.toString(2))
        return f
    }

    fun pdf(ctx: Context, db: EventDb, s: Settings, lines: List<LineDef>, zones: List<ZoneDef>, since: Long): File {
        val f = File(dir(ctx), "depot_report_${stamp()}.pdf")
        val doc = PdfDocument()
        val title = Paint().apply { textSize = 20f; isFakeBoldText = true }
        val head = Paint().apply { textSize = 14f; isFakeBoldText = true }
        val body = Paint().apply { textSize = 11f }
        var page = doc.startPage(PdfDocument.PageInfo.Builder(595, 842, 1).create())
        var canvas = page.canvas
        var y = 50f
        var pageNo = 1

        fun line(text: String, p: Paint = body, gap: Float = 16f) {
            if (y > 800f) {
                doc.finishPage(page)
                page = doc.startPage(PdfDocument.PageInfo.Builder(595, 842, ++pageNo).create())
                canvas = page.canvas; y = 50f
            }
            canvas.drawText(text.take(95), 40f, y, p); y += gap
        }

        line("Depot Vision report", title, 28f)
        line("Device: ${s.deviceName}    Generated: ${iso(System.currentTimeMillis())}")
        line("Period: ${iso(since)} to now", gap = 24f)

        line("Counts (lines)", head, 20f)
        val counts = db.counts(since)
        if (counts.isEmpty()) line("None")
        counts.forEach { line("${it.line}  ${it.dir}  ${it.label}: ${it.total}") }

        y += 8f; line("Event totals", head, 20f)
        db.typeTotals(since).forEach { (t, n) -> line("$t: $n") }

        y += 8f; line("Loading / unloading sessions", head, 20f)
        val sessions = db.all(since).filter { it.type == EventType.SESSION_END }
        if (sessions.isEmpty()) line("None")
        sessions.takeLast(40).forEach { line("${iso(it.ts)}  ${it.source}  ${it.label}  ${it.detail}") }

        y += 8f; line("Alerts", head, 20f)
        val alerts = db.all(since).filter { it.type in EventType.alerts }
        if (alerts.isEmpty()) line("None")
        alerts.takeLast(60).forEach { line("${iso(it.ts)}  ${it.type}  ${it.label} #${it.trackId}  ${it.source}") }

        y += 8f; line("Configuration", head, 20f)
        line("Lines: " + lines.joinToString { it.name }.ifEmpty { "-" })
        line("Zones: " + zones.joinToString { "${it.name} (${it.type})" }.ifEmpty { "-" })

        doc.finishPage(page)
        f.outputStream().use { doc.writeTo(it) }
        doc.close()
        return f
    }

    private fun event(e: EventRecord) = JSONObject()
        .put("id", e.id).put("time", iso(e.ts)).put("ts", e.ts).put("type", e.type).put("track_id", e.trackId)
        .put("label", e.label).put("source", e.source).put("detail", e.detail).put("delta", e.delta)
        .put("snapshot", e.snapshot?.substringAfterLast('/'))

    private fun esc(v: String) =
        if (v.any { it == ',' || it == '"' || it == '\n' }) "\"" + v.replace("\"", "\"\"") + "\"" else v
}
