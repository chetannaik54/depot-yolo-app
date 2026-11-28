package com.depot.yolo.data

import android.content.ContentValues
import android.content.Context
import android.database.Cursor
import android.database.sqlite.SQLiteDatabase
import android.database.sqlite.SQLiteOpenHelper
import com.depot.yolo.analytics.EventRecord
import com.depot.yolo.analytics.EventType

data class CountRow(val line: String, val label: String, val dir: String, val total: Int)

/** Local, offline event log (audit trail). Counts are derived from it, never stored separately. */
class EventDb(context: Context) : SQLiteOpenHelper(context, "events.db", null, 1) {

    override fun onCreate(db: SQLiteDatabase) {
        db.execSQL(
            "CREATE TABLE events(id INTEGER PRIMARY KEY AUTOINCREMENT, ts INTEGER NOT NULL, " +
                "type TEXT NOT NULL, track_id INTEGER, label TEXT, source TEXT, detail TEXT, " +
                "delta INTEGER NOT NULL DEFAULT 1, snapshot TEXT, synced INTEGER NOT NULL DEFAULT 0)"
        )
        db.execSQL("CREATE INDEX idx_events_ts ON events(ts)")
        db.execSQL("CREATE INDEX idx_events_synced ON events(synced)")
    }

    override fun onUpgrade(db: SQLiteDatabase, oldVersion: Int, newVersion: Int) {}

    fun insert(e: EventRecord): Long {
        val cv = ContentValues().apply {
            put("ts", e.ts); put("type", e.type); put("track_id", e.trackId)
            put("label", e.label); put("source", e.source); put("detail", e.detail)
            put("delta", e.delta); put("snapshot", e.snapshot); put("synced", if (e.synced) 1 else 0)
        }
        return writableDatabase.insert("events", null, cv)
    }

    fun recent(limit: Int): List<EventRecord> =
        query("SELECT * FROM events ORDER BY id DESC LIMIT ?", arrayOf(limit.toString()))

    fun all(since: Long = 0L): List<EventRecord> =
        query("SELECT * FROM events WHERE ts >= ? ORDER BY id ASC", arrayOf(since.toString()))

    fun unsynced(limit: Int): List<EventRecord> =
        query("SELECT * FROM events WHERE synced = 0 ORDER BY id ASC LIMIT ?", arrayOf(limit.toString()))

    fun markSynced(ids: List<Long>) {
        if (ids.isEmpty()) return
        val db = writableDatabase
        db.beginTransaction()
        try {
            ids.chunked(500).forEach { chunk ->
                db.execSQL("UPDATE events SET synced = 1 WHERE id IN (${chunk.joinToString(",")})")
            }
            db.setTransactionSuccessful()
        } finally { db.endTransaction() }
    }

    /** Line-crossing totals per line/class/direction, including manual corrections. */
    fun counts(since: Long): List<CountRow> {
        val out = ArrayList<CountRow>()
        readableDatabase.rawQuery(
            "SELECT source, label, detail, SUM(delta) FROM events " +
                "WHERE type IN ('${EventType.LINE_CROSS}','${EventType.MANUAL}') AND ts >= ? " +
                "GROUP BY source, label, detail ORDER BY source, label, detail",
            arrayOf(since.toString()),
        ).use { c ->
            while (c.moveToNext()) out += CountRow(c.getString(0), c.getString(1), c.getString(2), c.getInt(3))
        }
        return out
    }

    fun typeTotals(since: Long): Map<String, Int> {
        val out = LinkedHashMap<String, Int>()
        readableDatabase.rawQuery(
            "SELECT type, COUNT(*) FROM events WHERE ts >= ? GROUP BY type ORDER BY type",
            arrayOf(since.toString()),
        ).use { c -> while (c.moveToNext()) out[c.getString(0)] = c.getInt(1) }
        return out
    }

    fun clearAll() { writableDatabase.execSQL("DELETE FROM events") }

    private fun query(sql: String, args: Array<String>): List<EventRecord> {
        val out = ArrayList<EventRecord>()
        readableDatabase.rawQuery(sql, args).use { c -> while (c.moveToNext()) out += read(c) }
        return out
    }

    private fun read(c: Cursor) = EventRecord(
        id = c.getLong(c.getColumnIndexOrThrow("id")),
        ts = c.getLong(c.getColumnIndexOrThrow("ts")),
        type = c.getString(c.getColumnIndexOrThrow("type")),
        trackId = c.getInt(c.getColumnIndexOrThrow("track_id")),
        label = c.getString(c.getColumnIndexOrThrow("label")) ?: "",
        source = c.getString(c.getColumnIndexOrThrow("source")) ?: "",
        detail = c.getString(c.getColumnIndexOrThrow("detail")) ?: "",
        delta = c.getInt(c.getColumnIndexOrThrow("delta")),
        snapshot = c.getString(c.getColumnIndexOrThrow("snapshot")),
        synced = c.getInt(c.getColumnIndexOrThrow("synced")) == 1,
    )
}

/** Compact multi-line summary: one line per counting line, e.g. "Gate: IN 5 (box 3, bag 2) · OUT 1 (box 1)". */
fun formatCounts(rows: List<CountRow>): String {
    if (rows.isEmpty()) return "No counts yet"
    return rows.groupBy { it.line }.entries.joinToString("\n") { (line, rs) ->
        val parts = listOf("IN", "OUT").mapNotNull { dir ->
            val d = rs.filter { it.dir == dir }
            val total = d.sumOf { it.total }
            if (d.isEmpty()) null
            else "$dir $total (" + d.filter { it.total != 0 }.joinToString(", ") { "${it.label} ${it.total}" } + ")"
        }
        "$line: " + parts.joinToString(" · ")
    }
}
