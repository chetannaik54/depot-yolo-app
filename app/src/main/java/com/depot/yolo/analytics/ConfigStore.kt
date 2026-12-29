package com.depot.yolo.analytics

import android.content.Context
import org.json.JSONArray
import org.json.JSONObject

/** Persists lines, zones and settings as JSON in SharedPreferences. */
class ConfigStore(context: Context) {
    private val prefs = context.getSharedPreferences("depot_config", Context.MODE_PRIVATE)

    fun loadLines(): List<LineDef> = runCatching {
        val arr = JSONArray(prefs.getString(KEY_LINES, "[]"))
        (0 until arr.length()).map { i ->
            val o = arr.getJSONObject(i)
            LineDef(o.getString("id"), o.getString("name"), pt(o.getJSONArray("a")), pt(o.getJSONArray("b")))
        }
    }.getOrDefault(emptyList())

    fun loadZones(): List<ZoneDef> = runCatching {
        val arr = JSONArray(prefs.getString(KEY_ZONES, "[]"))
        (0 until arr.length()).map { i ->
            val o = arr.getJSONObject(i)
            val pts = o.getJSONArray("points")
            ZoneDef(
                o.getString("id"), o.getString("name"),
                runCatching { ZoneType.valueOf(o.getString("type")) }.getOrDefault(ZoneType.STORAGE),
                (0 until pts.length()).map { pt(pts.getJSONArray(it)) },
            )
        }
    }.getOrDefault(emptyList())

    fun loadSettings(): Settings = runCatching {
        val o = JSONObject(prefs.getString(KEY_SETTINGS, "{}"))
        val d = Settings()
        Settings(
            deviceName = o.optString("deviceName", d.deviceName),
            serverUrl = o.optString("serverUrl", d.serverUrl),
            token = o.optString("token", d.token),
            vehicleClasses = set(o.optString("vehicleClasses", d.vehicleClasses.joinToString(","))),
            forkliftClasses = set(o.optString("forkliftClasses", d.forkliftClasses.joinToString(","))),
            personClasses = set(o.optString("personClasses", d.personClasses.joinToString(","))),
            dwellAlertSec = o.optInt("dwellAlertSec", d.dwellAlertSec),
            idleSec = o.optInt("idleSec", d.idleSec),
            reid = o.optBoolean("reid", d.reid),
            heatmap = o.optBoolean("heatmap", d.heatmap),
            countsSince = o.optLong("countsSince", d.countsSince),
            modelId = o.optString("modelId", d.modelId),
            anpr = o.optBoolean("anpr", d.anpr),
            trackClasses = set(o.optString("trackClasses", "")),
            keepPercent = o.optInt("keepPercent", d.keepPercent),
        )
    }.getOrDefault(Settings())

    fun save(lines: List<LineDef>, zones: List<ZoneDef>, s: Settings) {
        val la = JSONArray()
        lines.forEach {
            la.put(JSONObject().put("id", it.id).put("name", it.name).put("a", arr(it.a)).put("b", arr(it.b)))
        }
        val za = JSONArray()
        zones.forEach {
            za.put(
                JSONObject().put("id", it.id).put("name", it.name).put("type", it.type.name)
                    .put("points", JSONArray().also { pa -> it.points.forEach { p -> pa.put(arr(p)) } })
            )
        }
        val so = JSONObject()
            .put("deviceName", s.deviceName).put("serverUrl", s.serverUrl).put("token", s.token)
            .put("vehicleClasses", s.vehicleClasses.joinToString(","))
            .put("forkliftClasses", s.forkliftClasses.joinToString(","))
            .put("personClasses", s.personClasses.joinToString(","))
            .put("dwellAlertSec", s.dwellAlertSec).put("idleSec", s.idleSec)
            .put("reid", s.reid).put("heatmap", s.heatmap).put("countsSince", s.countsSince)
            .put("modelId", s.modelId).put("anpr", s.anpr)
            .put("trackClasses", s.trackClasses.joinToString(",")).put("keepPercent", s.keepPercent)
        prefs.edit().putString(KEY_LINES, la.toString()).putString(KEY_ZONES, za.toString())
            .putString(KEY_SETTINGS, so.toString()).apply()
    }

    private fun arr(p: Pt) = JSONArray().put(p.x.toDouble()).put(p.y.toDouble())
    private fun pt(a: JSONArray) = Pt(a.getDouble(0).toFloat(), a.getDouble(1).toFloat())

    companion object {
        private const val KEY_LINES = "lines"
        private const val KEY_ZONES = "zones"
        private const val KEY_SETTINGS = "settings"

        fun set(csv: String): Set<String> =
            csv.split(",").map { it.trim().lowercase() }.filter { it.isNotEmpty() }.toSet()
    }
}
