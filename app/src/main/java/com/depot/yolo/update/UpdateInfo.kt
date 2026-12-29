package com.depot.yolo.update

/** Contents of version.txt, published next to the APK by the CI build. */
data class UpdateInfo(val versionCode: Long, val versionName: String, val apk: String, val sha256: String, val notes: String) {
    companion object {
        /** Parses `key=value` lines; null unless every field is present and well-formed. */
        fun parse(text: String): UpdateInfo? {
            val m = text.lines().mapNotNull { l ->
                l.indexOf('=').takeIf { it > 0 }?.let { l.substring(0, it).trim() to l.substring(it + 1).trim() }
            }.toMap()
            val code = m["versionCode"]?.toLongOrNull()?.takeIf { it > 0 } ?: return null
            // A plain file name only, so version.txt can never point the download somewhere else.
            val apk = m["apk"]?.takeIf { it.matches(Regex("[A-Za-z0-9_-]+\\.apk")) } ?: return null
            val sha = m["sha256"]?.lowercase()?.takeIf { it.matches(Regex("[0-9a-f]{64}")) } ?: return null
            return UpdateInfo(code, m["versionName"].orEmpty().ifEmpty { code.toString() }, apk, sha, m["notes"].orEmpty())
        }
    }
}
