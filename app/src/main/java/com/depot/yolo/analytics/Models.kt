package com.depot.yolo.analytics

data class LineDef(val id: String, val name: String, val a: Pt, val b: Pt)

enum class ZoneType { STORAGE, LOADING, UNLOADING, DISPATCH, RESTRICTED }

data class ZoneDef(val id: String, val name: String, val type: ZoneType, val points: List<Pt>)

/** User-editable settings. Class names must match the model's labels.txt. */
data class Settings(
    val deviceName: String = "tablet-1",
    val serverUrl: String = "",
    val token: String = "",
    val vehicleClasses: Set<String> = setOf("truck"),
    val forkliftClasses: Set<String> = setOf("forklift"),
    val personClasses: Set<String> = setOf("person"),
    val dwellAlertSec: Int = 120,
    val idleSec: Int = 30,
    /** Experimental colour-histogram re-identification (off by default). */
    val reid: Boolean = false,
    val heatmap: Boolean = false,
    /** Counts are summed from events newer than this (set by "new shift"). */
    val countsSince: Long = 0L,
    /** Chosen detection model (ModelCatalog id); empty = never chosen. */
    val modelId: String = "",
    /** Read number plates (adds a high-resolution photo use case to the camera). */
    val anpr: Boolean = false,
    /** Classes to track (lower case); empty = all. */
    val trackClasses: Set<String> = emptySet(),
    /** Detections below this confidence are ignored; 10 = the detector's own floor, i.e. off. */
    val keepPercent: Int = 10,
) {
    /** Anything that is not a person, vehicle or forklift counts as an inventory item. */
    fun isItem(label: String) =
        label !in vehicleClasses && label !in forkliftClasses && label !in personClasses
}

object EventType {
    const val LINE_CROSS = "LINE_CROSS"
    const val ZONE_ENTER = "ZONE_ENTER"
    const val ZONE_EXIT = "ZONE_EXIT"
    const val RESTRICTED_ALERT = "RESTRICTED_ALERT"
    const val DWELL_ALERT = "DWELL_ALERT"
    const val SESSION_START = "SESSION_START"
    const val SESSION_END = "SESSION_END"
    const val FORKLIFT_IDLE = "FORKLIFT_IDLE"
    const val PICKUP = "PICKUP"
    const val DROP = "DROP"
    const val UNEXPECTED_MOVE = "UNEXPECTED_MOVE"
    const val UNACCOUNTED = "UNACCOUNTED"
    const val MANUAL = "MANUAL"
    /** Number plate confirmed for a vehicle; detail = the plate, e.g. KA01AB1234. */
    const val PLATE_READ = "PLATE_READ"

    /** Events worth saving an annotated snapshot for. */
    val withSnapshot = setOf(
        LINE_CROSS, RESTRICTED_ALERT, DWELL_ALERT, SESSION_START, SESSION_END,
        FORKLIFT_IDLE, PICKUP, DROP, UNEXPECTED_MOVE, UNACCOUNTED,
    )

    /** Events that should raise an on-screen/audible alert. */
    val alerts = setOf(RESTRICTED_ALERT, DWELL_ALERT, UNEXPECTED_MOVE, UNACCOUNTED)
}

data class EventRecord(
    val id: Long = 0,
    val ts: Long,
    val type: String,
    val trackId: Int,
    val label: String,
    /** Line, zone or forklift the event relates to. */
    val source: String,
    /** IN/OUT for line crossings, free text otherwise. */
    val detail: String,
    /** Count contribution (1 for crossings; +/- for manual corrections). */
    val delta: Int = 1,
    val snapshot: String? = null,
    val synced: Boolean = false,
)

/** One tracked object in one frame, in normalized coordinates. */
data class TrackInput(
    val id: Int,
    val label: String,
    val left: Float, val top: Float, val right: Float, val bottom: Float,
)
