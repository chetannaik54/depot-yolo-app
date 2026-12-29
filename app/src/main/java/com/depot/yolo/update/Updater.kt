package com.depot.yolo.update

import android.app.PendingIntent
import android.content.Context
import android.content.Intent
import android.content.pm.PackageInstaller
import android.os.Build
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

    /** Downloads the APK and verifies its checksum. [progress] gets 0..100. */
    fun download(info: UpdateInfo, progress: (Int) -> Unit): File {
        val dir = File(context.cacheDir, "updates").apply { deleteRecursively(); mkdirs() }
        val file = File(dir, info.apk)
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
        val actual = digest.digest().joinToString("") { "%02x".format(it) }
        if (actual != info.sha256) { file.delete(); throw IllegalStateException("Download is damaged, please try again") }
        return file
    }

    /**
     * Hands the APK to Android. The result arrives as broadcast [ACTION_STATUS]. From Android 12, once the app has
     * been updated this way, later updates can install without the system's confirmation screen.
     */
    fun install(apk: File) {
        val installer = context.packageManager.packageInstaller
        val params = PackageInstaller.SessionParams(PackageInstaller.SessionParams.MODE_FULL_INSTALL)
        params.setAppPackageName(context.packageName)
        if (Build.VERSION.SDK_INT >= 31) params.setRequireUserAction(PackageInstaller.SessionParams.USER_ACTION_NOT_REQUIRED)
        val id = installer.createSession(params)
        installer.openSession(id).use { session ->
            session.openWrite("app", 0, apk.length()).use { out ->
                apk.inputStream().use { it.copyTo(out) }
                session.fsync(out)
            }
            val flags = PendingIntent.FLAG_UPDATE_CURRENT or (if (Build.VERSION.SDK_INT >= 31) PendingIntent.FLAG_MUTABLE else 0)
            val status = PendingIntent.getBroadcast(context, id, Intent(ACTION_STATUS).setPackage(context.packageName), flags)
            session.commit(status.intentSender)
        }
    }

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
        const val ACTION_STATUS = "com.depot.yolo.UPDATE_STATUS"
        private const val BASE = "https://github.com/chetannaik54/depot-yolo-app/releases/download/latest-build"
    }
}
