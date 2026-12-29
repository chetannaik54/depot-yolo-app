package com.depot.yolo.pipeline

import com.depot.yolo.Detection

/**
 * Drops unwanted detections before they reach the tracker.
 *
 * @param classes lower-case class names to keep; empty = every class.
 * @param minScore detections below this are ignored, so a track whose confidence falls under it is dropped.
 */
class DetectionFilter private constructor(val classes: Set<String>, val minScore: Float) {

    fun apply(dets: List<Detection>): List<Detection> =
        dets.filter { it.score >= minScore && (classes.isEmpty() || it.label.lowercase() in classes) }

    companion object {
        /** The detector's own floor: at this value nothing is filtered by confidence. */
        const val DEFAULT_KEEP_PERCENT = 10

        val NONE = DetectionFilter(emptySet(), 0f)

        /**
         * Only chosen classes the loaded model really has are used. If it has none of them (a different
         * model was loaded) all classes are kept, because silently seeing nothing would be worse.
         */
        fun of(chosen: Set<String>, modelLabels: List<String>, keepPercent: Int): DetectionFilter {
            val known = modelLabels.mapTo(HashSet()) { it.lowercase() }
            return DetectionFilter(chosen.map { it.lowercase() }.filter { it in known }.toSortedSet(), keepPercent / 100f)
        }
    }
}
