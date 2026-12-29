package com.depot.yolo.update

import android.content.Context
import android.content.Intent
import androidx.core.content.FileProvider
import androidx.core.content.pm.PackageInfoCompat
import java.io.File
import java.net.HttpURLConnection
import java.net.URL
import java.security.MessageDigest

/**
 * Updates the app from this repository's GitHub release "latest-build". All calls block; use a background
 * thread. Android itself refuses the update unless it is signed with the same key as the installed app.
 */
class Updater(private val context: Context) {
    val installedCode: Long = PackageInfoCompat.getLongVersionCode(context.packageManager.getPackageInfo(context.packageName, 0))

    /** The published version if it is newer than the installed one, else null. Throws when offline. */
    fun check(): UpdateInfo? {
        val text = open("version.txt").run { try { inputStream.bufferedReader().readText() } finally { disconnect() } }
        val info = UpdateInfo.parse(text) ?: throw IllegalStateException("Unreadable version file")
        return info.takeIf { it.versionCode > installedCode }
    }

    private fun apkFile(info: UpdateInfo) = File(File(context.cacheDir, "updates"), info.apk)

    /** True when this version is already downloaded and intact, so retrying needs no second download. */
    fun isDownloaded(info: UpdateInfo): Boolean {
        val f = apkFile(info)
        if (!f.exists()) return false
        val digest = MessageDigest.getInstance("SHA-256")
        f.inputStream().use { input ->
            val buf = ByteArray(1 shl 16)
            while (true) { val n = input.read(buf); if (n < 0) break; digest.update(buf, 0, n) }
        }
        return hex(digest) == info.sha256
    }

    /** Downloads the APK (unless it is already here) and verifies its checksum. [progress] gets 0..100. */
    fun download(info: UpdateInfo, progress: (Int) -> Unit): File {
        val file = apkFile(info)
        if (isDownloaded(info)) return file
        file.parentFile!!.apply { deleteRecursively(); mkdirs() }
        val digest = MessageDigest.getInstance("SHA-256")
        val conn = open(info.apk)
        try {
            val size = conn.contentLength.toLong()
            var done = 0L; var shown = -1
            conn.inputStream.use { input -> file.outputStream().use { out ->
                val buf = ByteArray(1 shl 16)
                while (true) {
                    val n = input.read(buf); if (n < 0) break
                    out.write(buf, 0, n); digest.update(buf, 0, n); done += n
                    val p = if (size > 0) (done * 100 / size).toInt() else 0
                    if (p != shown) { shown = p; progress(p) }
                }
            } }
        } finally { conn.disconnect() }
        if (hex(digest) != info.sha256) { file.delete(); throw IllegalStateException("Download is damaged, please try again") }
        return file
    }

    /**
     * Android's own install screen for this APK. It works the same on every manufacturer's system and shows its
     * own error messages, unlike a background PackageInstaller session, which failed without a word on the tablet.
     */
    fun installScreen(apk: File): Intent = Intent(Intent.ACTION_VIEW)
        .setDataAndType(FileProvider.getUriForFile(context, "${context.packageName}.fileprovider", apk), "application/vnd.android.package-archive")
        .addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)

    /** Direct download address, for installing through the browser instead. */
    fun browserUrl(info: UpdateInfo) = "$BASE/${info.apk}"

    private fun hex(d: MessageDigest) = d.digest().joinToString("") { "%02x".format(it) }

    private fun open(name: String): HttpURLConnection {
        val c = URL("$BASE/$name").openConnection() as HttpURLConnection
        c.connectTimeout = 10_000; c.readTimeout = 30_000; c.useCaches = false
        if (c.responseCode != 200) {
            val code = c.responseCode; c.disconnect()
            throw IllegalStateException(if (code == 404) "No published version yet" else "Server answered $code")
        }
        return c
    }

    companion object {
        private const val BASE = "https://github.com/chetannaik54/depot-yolo-app/releases/download/latest-build"
    }
}
