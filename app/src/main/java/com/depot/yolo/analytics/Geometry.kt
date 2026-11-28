package com.depot.yolo.analytics

/** Point in normalized frame coordinates (0..1, origin top-left). */
data class Pt(val x: Float, val y: Float)

object Geo {
    /**
     * Signed side of point [p] relative to the directed line a->b. Positive when [p] lies in
     * the direction of the line's normal n = (-dy, dx) (what the overlay draws as the IN arrow).
     */
    fun side(a: Pt, b: Pt, p: Pt): Float = (b.x - a.x) * (p.y - a.y) - (b.y - a.y) * (p.x - a.x)

    /**
     * True when segment p1-p2 crosses segment q1-q2. A point lying exactly on a line counts
     * as being on its positive side, so a track that lands exactly on the line is still
     * counted once (the step onto it is not a crossing, the step off it is).
     */
    fun segmentsCross(p1: Pt, p2: Pt, q1: Pt, q2: Pt): Boolean {
        val d1 = side(q1, q2, p1); val d2 = side(q1, q2, p2)
        val d3 = side(p1, p2, q1); val d4 = side(p1, p2, q2)
        return (d1 >= 0f) != (d2 >= 0f) && (d3 >= 0f) != (d4 >= 0f)
    }

    /** Ray-casting point-in-polygon. */
    fun inPolygon(p: Pt, poly: List<Pt>): Boolean {
        if (poly.size < 3) return false
        var inside = false
        var j = poly.size - 1
        for (i in poly.indices) {
            val a = poly[i]; val b = poly[j]
            if ((a.y > p.y) != (b.y > p.y) &&
                p.x < (b.x - a.x) * (p.y - a.y) / (b.y - a.y) + a.x
            ) inside = !inside
            j = i
        }
        return inside
    }
}
