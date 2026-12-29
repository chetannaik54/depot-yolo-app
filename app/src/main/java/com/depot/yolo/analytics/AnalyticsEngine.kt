package com.depot.yolo.analytics

import kotlin.math.hypot

/**
 * Turns per-frame tracks into warehouse events: line crossings (with direction), zone
 * enter/exit/dwell, restricted-zone alerts, loading/unloading sessions, forklift idle time,
 * pickup/drop (heuristic: item starts/stops moving next to a forklift), unexpected movement
 * and unaccounted (vanished while stationary) items. Also accumulates a movement heatmap.
 *
 * Pure Kotlin (no Android types) so it can be unit-tested on the JVM.
 * Call [process] once per frame from a single thread; config fields may be replaced from
 * any thread. All times are epoch milliseconds from the same clock.
 */
class AnalyticsEngine {
    @Volatile var lines: List<LineDef> = emptyList()
    @Volatile var zones: List<ZoneDef> = emptyList()
    @Volatile var settings: Settings = Settings()

    /** Objects currently inside each zone (zone id -> count); refreshed every frame. */
    @Volatile var occupancy: Map<String, Int> = emptyMap()
        private set

    /** Movement heatmap, row-major GH x GW. Written by [process], read for display. */
    val heat = FloatArray(GW * GH)

    private class TS(val id: Int, var label: String, now: Long) {
        var plate: String? = null
        var prev: Pt? = null
        var cur = Pt(0f, 0f)
        var left = 0f; var top = 0f; var right = 0f; var bottom = 0f
        var frames = 0
        var lastMs = now
        val zoneEnter = HashMap<String, Long>()
        val outsideSince = HashMap<String, Long>()   // zone id -> first frame seen outside (exit debounce)
        val dwellAlerted = HashSet<String>()
        val lastCross = HashMap<String, Long>()
        var anchor = Pt(0f, 0f)
        var anchorMs = now
        var stillSince = -1L
        var hasMoved = false
        var idleReported = false
    }

    private class Session(val startMs: Long, val vehicleId: Int, val vehicleLabel: String) {
        var lastVehicleMs = startMs
        var plate: String? = null
        val inCounts = HashMap<String, Int>()
        val outCounts = HashMap<String, Int>()
    }

    private val states = HashMap<Int, TS>()
    private val sessions = HashMap<String, Session>()

    fun resetHeat() = heat.fill(0f)

    /** Records the number plate read for a track. Call from the thread that calls [process]. */
    fun setPlate(trackId: Int, plate: String) { states[trackId]?.plate = plate }

    /**
     * Forgets all per-track state, open sessions and the heatmap so a replay can start from
     * scratch. Configuration (lines, zones, settings) is kept. Call from the thread that calls [process].
     */
    fun reset() {
        states.clear()
        sessions.clear()
        resetHeat()
        occupancy = emptyMap()
    }

    fun process(tracks: List<TrackInput>, now: Long): List<EventRecord> {
        val out = ArrayList<EventRecord>()
        val s = settings
        val ls = lines
        val zs = zones

        // Pass 1: update positions.
        val seen = HashSet<Int>()
        for (d in tracks) {
            if (d.id < 0) continue
            seen += d.id
            val t = states.getOrPut(d.id) { TS(d.id, d.label, now) }
            t.label = d.label
            t.prev = if (t.frames > 0) t.cur else null
            // Bottom-centre of the box = where the object touches the floor.
            t.cur = Pt((d.left + d.right) / 2f, d.bottom)
            t.left = d.left; t.top = d.top; t.right = d.right; t.bottom = d.bottom
            t.frames++
            t.lastMs = now
            if (t.frames == 1) { t.anchor = t.cur; t.anchorMs = now }
            val gx = (t.cur.x * GW).toInt().coerceIn(0, GW - 1)
            val gy = (t.cur.y * GH).toInt().coerceIn(0, GH - 1)
            heat[gy * GW + gx] += 1f
        }

        // Pass 2: per-track rules.
        val live = states.values.filter { it.id in seen }
        for (t in live) {
            checkLines(t, now, ls, s, out)
            checkZones(t, now, zs, s, out)
            checkMotion(t, now, zs, s, live, out)
        }

        checkSessions(now, zs, s, live, out)
        dropGone(now, zs, s, seen, out)

        occupancy = zs.associate { z -> z.id to live.count { z.id in it.zoneEnter } }
        return out
    }

    // ---- line crossing -------------------------------------------------------------------

    private fun checkLines(t: TS, now: Long, ls: List<LineDef>, s: Settings, out: MutableList<EventRecord>) {
        val p = t.prev ?: return
        if (t.frames < 3) return
        for (ln in ls) {
            if (!Geo.segmentsCross(p, t.cur, ln.a, ln.b)) continue
            val last = t.lastCross[ln.id]
            if (last != null && now - last < CROSS_DEBOUNCE_MS) continue   // jitter / double count
            t.lastCross[ln.id] = now
            // IN = moving towards the line's normal (the arrow drawn on screen).
            val dir = if (Geo.side(ln.a, ln.b, p) < 0f) "IN" else "OUT"
            out += ev(now, EventType.LINE_CROSS, t, ln.name, dir)
            if (s.isItem(t.label)) {
                for (sess in sessions.values) {
                    val m = if (dir == "IN") sess.inCounts else sess.outCounts
                    m[t.label] = (m[t.label] ?: 0) + 1
                }
            }
        }
    }

    // ---- zones ---------------------------------------------------------------------------

    private fun checkZones(t: TS, now: Long, zs: List<ZoneDef>, s: Settings, out: MutableList<EventRecord>) {
        for (z in zs) {
            val inside = Geo.inPolygon(t.cur, z.points)
            val entered = t.zoneEnter[z.id]
            if (inside) t.outsideSince.remove(z.id)
            if (inside && entered == null && t.frames >= 2) {
                t.zoneEnter[z.id] = now
                out += ev(now, EventType.ZONE_ENTER, t, z.name, z.type.name)
                if (z.type == ZoneType.RESTRICTED) {
                    out += ev(now, EventType.RESTRICTED_ALERT, t, z.name, "${t.label} entered restricted zone")
                }
            } else if (!inside && entered != null) {
                // Debounce: only leave the zone after staying outside for a moment, so an object
                // jittering on the boundary doesn't produce enter/exit storms or repeated alerts.
                val since = t.outsideSince.getOrPut(z.id) { now }
                if (now - since >= ZONE_EXIT_DEBOUNCE_MS) {
                    out += ev(now, EventType.ZONE_EXIT, t, z.name, "dwell=${(since - entered) / 1000}s")
                    t.zoneEnter.remove(z.id)
                    t.dwellAlerted.remove(z.id)
                    t.outsideSince.remove(z.id)
                }
            } else if (inside && entered != null && z.type != ZoneType.STORAGE &&
                now - entered > s.dwellAlertSec * 1000L && t.dwellAlerted.add(z.id)
            ) {
                out += ev(now, EventType.DWELL_ALERT, t, z.name, "in zone > ${s.dwellAlertSec}s")
            }
        }
    }

    // ---- loading / unloading sessions ----------------------------------------------------

    private fun checkSessions(
        now: Long, zs: List<ZoneDef>, s: Settings, live: List<TS>, out: MutableList<EventRecord>,
    ) {
        sessions.keys.retainAll(zs.map { it.id }.toSet())
        for (z in zs) {
            if (z.type != ZoneType.LOADING && z.type != ZoneType.UNLOADING) continue
            val veh = live.firstOrNull { it.label in s.vehicleClasses && z.id in it.zoneEnter }
            val sess = sessions[z.id]
            if (veh != null) {
                if (sess == null) {
                    sessions[z.id] = Session(now, veh.id, veh.label).also { it.lastVehicleMs = now }
                    out += ev(now, EventType.SESSION_START, veh, z.name, "${veh.label} arrived")
                } else {
                    sess.lastVehicleMs = now
                }
                // Any vehicle in the bay whose plate is known identifies the session.
                live.firstOrNull { it.plate != null && it.label in s.vehicleClasses && z.id in it.zoneEnter }
                    ?.let { sessions[z.id]?.plate = it.plate }
            } else if (sess != null && now - sess.lastVehicleMs > SESSION_END_GAP_MS) {
                out += EventRecord(
                    ts = now, type = EventType.SESSION_END, trackId = sess.vehicleId,
                    label = sess.vehicleLabel, source = z.name,
                    detail = "duration=${(now - sess.startMs) / 1000}s; in=${fmt(sess.inCounts)}; out=${fmt(sess.outCounts)}" +
                        (sess.plate?.let { "; plate=$it" } ?: ""),
                )
                sessions.remove(z.id)
            }
        }
    }

    private fun fmt(m: Map<String, Int>) =
        if (m.isEmpty()) "-" else m.entries.sortedBy { it.key }.joinToString(",") { "${it.key}:${it.value}" }

    // ---- motion: idle, pickup/drop, unexpected movement ----------------------------------

    private fun checkMotion(
        t: TS, now: Long, zs: List<ZoneDef>, s: Settings, live: List<TS>, out: MutableList<EventRecord>,
    ) {
        val dist = hypot(t.cur.x - t.anchor.x, t.cur.y - t.anchor.y)
        if (dist > MOVE_EPS) {
            if (t.stillSince >= 0) {
                val stillFor = now - t.stillSince
                t.stillSince = -1L
                t.idleReported = false
                if (s.isItem(t.label) && stillFor >= PICKUP_MIN_STILL_MS) {
                    val fk = nearby(t, live) { it.label in s.forkliftClasses }
                    if (fk != null) {
                        out += ev(now, EventType.PICKUP, t, "forklift #${fk.id}", "was still ${stillFor / 1000}s")
                    } else if (stillFor >= UNEXPECTED_MIN_STILL_MS &&
                        nearby(t, live) { it.label in s.personClasses } == null
                    ) {
                        out += ev(now, EventType.UNEXPECTED_MOVE, t, zoneNames(t, zs),
                            "moved after ${stillFor / 1000}s stationary, nobody nearby")
                    }
                }
            }
            t.anchor = t.cur; t.anchorMs = now; t.hasMoved = true
        } else if (t.stillSince < 0 && now - t.anchorMs >= STILL_MS) {
            t.stillSince = t.anchorMs
            if (s.isItem(t.label) && t.hasMoved) {
                val fk = nearby(t, live) { it.label in s.forkliftClasses }
                if (fk != null) out += ev(now, EventType.DROP, t, "forklift #${fk.id}", zoneNames(t, zs))
            }
        }

        if (t.label in s.forkliftClasses && t.stillSince >= 0 && !t.idleReported &&
            now - t.stillSince >= s.idleSec * 1000L
        ) {
            t.idleReported = true
            out += ev(now, EventType.FORKLIFT_IDLE, t, zoneNames(t, zs), "idle >= ${s.idleSec}s")
        }
    }

    /** Another live track matching [pred] whose (slightly enlarged) box touches [t]'s box. */
    private fun nearby(t: TS, live: List<TS>, pred: (TS) -> Boolean): TS? {
        for (o in live) {
            if (o === t || !pred(o)) continue
            val mx = (o.right - o.left) * 0.2f
            val my = (o.bottom - o.top) * 0.2f
            val overlaps = t.left < o.right + mx && t.right > o.left - mx &&
                t.top < o.bottom + my && t.bottom > o.top - my
            if (overlaps) return o
        }
        return null
    }

    private fun zoneNames(t: TS, zs: List<ZoneDef>): String =
        zs.filter { it.id in t.zoneEnter }.joinToString("/") { it.name }.ifEmpty { "-" }

    // ---- tracks that disappeared ---------------------------------------------------------

    private fun dropGone(
        now: Long, zs: List<ZoneDef>, s: Settings, seen: Set<Int>, out: MutableList<EventRecord>,
    ) {
        val iter = states.entries.iterator()
        while (iter.hasNext()) {
            val t = iter.next().value
            if (t.id in seen || now - t.lastMs <= GONE_MS) continue
            val names = zoneNames(t, zs)
            for (zid in t.zoneEnter.keys) {
                val z = zs.firstOrNull { it.id == zid } ?: continue
                out += ev(now, EventType.ZONE_EXIT, t, z.name, "lost")
            }
            // A long-stationary item that vanishes in the middle of the view (not at an edge)
            // is suspicious: it may have been removed unseen.
            if (s.isItem(t.label) && t.stillSince >= 0 && t.lastMs - t.stillSince >= UNACCOUNTED_MIN_STILL_MS &&
                t.cur.x in EDGE..(1f - EDGE) && t.cur.y in EDGE..(1f - EDGE)
            ) {
                out += ev(now, EventType.UNACCOUNTED, t, names,
                    "vanished after ${(t.lastMs - t.stillSince) / 1000}s stationary at (%.2f, %.2f)".format(t.cur.x, t.cur.y))
            }
            iter.remove()
        }
    }

    private fun ev(now: Long, type: String, t: TS, source: String, detail: String) =
        EventRecord(ts = now, type = type, trackId = t.id, label = t.label, source = source, detail = detail)

    companion object {
        const val GW = 32
        const val GH = 18
        const val MOVE_EPS = 0.03f                  // normalized displacement that counts as moving
        const val STILL_MS = 1500L                  // time without moving before "stationary"
        const val GONE_MS = 6000L                   // track absent this long = gone (> tracker's 4 s)
        const val CROSS_DEBOUNCE_MS = 2000L
        const val ZONE_EXIT_DEBOUNCE_MS = 1000L
        const val SESSION_END_GAP_MS = 5000L
        const val PICKUP_MIN_STILL_MS = 3000L
        const val UNEXPECTED_MIN_STILL_MS = 10_000L
        const val UNACCOUNTED_MIN_STILL_MS = 30_000L
        const val EDGE = 0.06f
    }
}
