package com.depot.yolo.analytics

/**
 * "How many of each class are visible right now", e.g. `keyboard 2 · person 1`.
 *
 * Counts the tracked objects in each frame, then reports the **median over the last [window] frames**
 * per class. That keeps one missed detection from flipping "2 keyboards" to "1" and back, while a real
 * change (a keyboard removed) shows up after about half a window (~3 frames, a fraction of a second).
 *
 * It counts *tracked* objects only: an object must have been confirmed by the tracker (detected
 * confidently for two frames) to be counted. Pure Kotlin; call from one thread (the analysis thread).
 */
class LiveClassCounter(private val window: Int = 5) {
    private val history = ArrayDeque<Map<String, Int>>()

    /** [labels] = one entry per tracked object in this frame. Returns (class, count) sorted by count then name. */
    fun update(labels: List<String>): List<Pair<String, Int>> {
        history.addLast(labels.groupingBy { it }.eachCount())
        if (history.size > window) history.removeFirst()

        val classes = HashSet<String>()
        history.forEach { classes.addAll(it.keys) }
        return classes
            .map { c -> c to median(history.map { it[c] ?: 0 }) }
            .filter { it.second > 0 }
            .sortedWith(compareByDescending<Pair<String, Int>> { it.second }.thenBy { it.first })
    }

    fun reset() = history.clear()

    private fun median(values: List<Int>): Int = values.sorted()[values.size / 2]

    companion object {
        /** `LIVE  keyboard 2 · person 1` (at most [max] classes, then `+N more`), or `LIVE  none`. */
        fun format(counts: List<Pair<String, Int>>, max: Int = 6): String {
            if (counts.isEmpty()) return "LIVE  none"
            val shown = counts.take(max).joinToString(" · ") { "${it.first} ${it.second}" }
            val more = counts.size - max
            return "LIVE  $shown" + if (more > 0) " · +$more more" else ""
        }
    }
}
