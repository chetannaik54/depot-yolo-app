package com.depot.yolo.anpr

/** One line of recognised text with its box (any consistent unit, y down). */
data class OcrLine(val text: String, val left: Float, val top: Float, val right: Float, val bottom: Float) {
    val height get() = bottom - top
}

/** A validated plate, e.g. KA01AB1234. [corrections] = characters changed to fit the format. */
data class PlateRead(val plate: String, val corrections: Int)

/**
 * Turns noisy OCR text into Indian registration numbers, or nothing.
 *
 * Formats: `SS DD LLL NNNN` (state, 1-2 digit RTO, 0-3 letter series, 4 digit number) and the BH series
 * `YY BH NNNN LL`. Look-alike characters (O/0, I/1, B/8 ...) are corrected only where the format says
 * a letter or a digit must be, at most [MAX_CORRECTIONS] per plate. The whole line must fit: text painted on
 * trucks (phone numbers, "GOODS CARRIER") must not turn into a plate.
 */
object IndianPlate {
    const val MAX_CORRECTIONS = 2

    private val STATES = ("AN AP AR AS BR CG CH DD DL DN GA GJ HP HR JH JK KA KL LA LD MH ML MN MP MZ NL " +
        "OD OR PB PY RJ SK TG TN TR TS UA UK UP WB").split(" ").toSet()
    private val TO_DIGIT = mapOf('O' to '0', 'Q' to '0', 'D' to '0', 'I' to '1', 'L' to '1', 'Z' to '2',
        'A' to '4', 'S' to '5', 'G' to '6', 'T' to '7', 'B' to '8')
    private val TO_LETTER = mapOf('0' to 'O', '1' to 'I', '2' to 'Z', '4' to 'A', '5' to 'S', '6' to 'G', '8' to 'B')

    fun parse(raw: String): PlateRead? {
        val s = raw.uppercase().filter { it in 'A'..'Z' || it in '0'..'9' }
        // High-security plates carry "IND" beside the number and OCR often glues it on.
        return listOf(s, s.removePrefix("IND")).distinct().mapNotNull { parseExact(it) }.minByOrNull { it.corrections }
    }

    private fun parseExact(s: String): PlateRead? {
        val found = ArrayList<PlateRead>()
        for (rto in 1..2) for (series in 0..3) {
            if (s.length != 2 + rto + series + 4) continue
            // The number must start with a real digit. Otherwise a cut-off read (KA01AB123) would be
            // "corrected" into a different valid plate (KA01A8123).
            if (!s[s.length - 4].isDigit()) continue
            val r = fit(s, "L".repeat(2) + "D".repeat(rto) + "L".repeat(series) + "DDDD") ?: continue
            val state = r.plate.substring(0, 2)
            val district = r.plate.substring(2, 2 + rto).toInt()
            val letters = r.plate.substring(2 + rto, 2 + rto + series)
            if (state !in STATES || district == 0 || r.plate.endsWith("0000")) continue
            if (letters.any { it == 'I' || it == 'O' }) continue       // never issued in a series
            if (series == 0 && r.corrections > 0) continue             // old short format: exact reads only
            // One spelling per vehicle: KA1 = KA01, but Delhi is written DL1.
            val rtoText = if (state == "DL") district.toString() else district.toString().padStart(2, '0')
            found += PlateRead(state + rtoText + letters + r.plate.takeLast(4), r.corrections)
        }
        for (tail in 1..2) {
            if (s.length != 8 + tail) continue
            val r = fit(s, "DDLLDDDD" + "L".repeat(tail)) ?: continue
            val year = r.plate.substring(0, 2).toInt()
            if (r.plate.substring(2, 4) == "BH" && year >= 21 && r.plate.substring(4, 8) != "0000") found += r
        }
        return found.minByOrNull { it.corrections }
    }

    /** Fits [s] to a pattern of L(etter)/D(igit), correcting look-alikes; null if it cannot fit. */
    private fun fit(s: String, pattern: String): PlateRead? {
        var fixes = 0
        val out = StringBuilder()
        for (i in s.indices) {
            val c = s[i]
            val ok = if (pattern[i] == 'D') c.isDigit() else c.isLetter()
            val v = if (ok) c else (if (pattern[i] == 'D') TO_DIGIT[c] else TO_LETTER[c]) ?: return null
            if (!ok && ++fixes > MAX_CORRECTIONS) return null
            out.append(v)
        }
        return PlateRead(out.toString(), fixes)
    }

    /**
     * Best plate among all text lines of one vehicle photo. Also tries neighbouring lines joined, because
     * trucks usually carry two-row plates (KA 01 AB / 1234) and OCR may split one row into pieces.
     */
    fun find(lines: List<OcrLine>): PlateRead? {
        val texts = lines.map { it.text }.toMutableList()
        for (a in lines) for (b in lines) {
            if (a === b) continue
            val h = maxOf(a.height, b.height)
            if (h <= 0f || minOf(a.height, b.height) < h * 0.5f) continue     // one plate = similar letter size
            val overlapX = minOf(a.right, b.right) - maxOf(a.left, b.left)
            val overlapY = minOf(a.bottom, b.bottom) - maxOf(a.top, b.top)
            val stacked = b.top > a.top && overlapX > 0 && b.top - a.bottom in (-0.5f * h)..(0.8f * h)
            val sideBySide = b.left > a.left && overlapY > 0.5f * h && b.left - a.right in (-0.5f * h)..(1.5f * h)
            if (stacked || sideBySide) texts += a.text + b.text
        }
        return texts.mapNotNull { parse(it) }.minByOrNull { it.corrections }
    }
}
