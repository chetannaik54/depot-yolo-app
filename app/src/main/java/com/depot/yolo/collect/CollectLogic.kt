package com.depot.yolo.collect

import java.io.File
import java.io.OutputStream
import java.util.zip.Deflater
import java.util.zip.ZipEntry
import java.util.zip.ZipOutputStream
import kotlin.math.abs

/** Training photos on disk: one folder per object, plain JPEG files. */
class PhotoStore(private val root: File) {

    /** Object folder -> number of photos, by name. */
    fun counts(): Map<String, Int> = (root.listFiles { f -> f.isDirectory } ?: emptyArray())
        .associate { it.name to photos(it).size }.toSortedMap()

    fun count(folder: String) = photos(File(root, folder)).size

    /** A new file name that never overwrites an existing photo, even when two are taken in the same millisecond. */
    fun newFile(folder: String, nowMs: Long): File {
        val dir = File(root, folder).apply { mkdirs() }
        var n = nowMs
        while (File(dir, "${folder}_$n.jpg").exists()) n++
        return File(dir, "${folder}_$n.jpg")
    }

    fun delete(folder: String?) { (if (folder == null) root else File(root, folder)).deleteRecursively() }

    /** Writes every photo as `folder/file.jpg` and returns how many. JPEGs are stored uncompressed (they would not shrink). */
    fun zip(out: OutputStream, progress: (Int, Int) -> Unit): Int {
        val files = (root.listFiles { f -> f.isDirectory } ?: emptyArray()).sortedBy { it.name }.flatMap { photos(it) }
        ZipOutputStream(out.buffered(1 shl 16)).use { zip ->
            zip.setLevel(Deflater.NO_COMPRESSION)
            files.forEachIndexed { i, f ->
                zip.putNextEntry(ZipEntry("${f.parentFile!!.name}/${f.name}"))
                f.inputStream().use { it.copyTo(zip) }
                zip.closeEntry()
                progress(i + 1, files.size)
            }
        }
        return files.size
    }

    private fun photos(dir: File) = (dir.listFiles { f -> f.name.endsWith(".jpg") } ?: emptyArray()).sortedBy { it.name }

    companion object {
        /** Photos without any object to detect. They teach the model what to ignore. */
        const val BACKGROUND = "background"

        /** "Paper Reel (big)" -> "paper_reel_big": safe as a folder and class name; null if nothing usable is left. */
        fun folderFor(name: String): String? = name.lowercase()
            .map { if (it.isLetterOrDigit()) it else '_' }.joinToString("")
            .split('_').filter { it.isNotEmpty() }.joinToString("_").take(40).trim('_').ifEmpty { null }
    }
}

/**
 * Tells whether the view changed enough to be worth another photo, so standing still does not fill the set
 * with copies. Compares small brightness grids; overall brightness shifts (auto exposure) are ignored.
 */
class SceneChange(private val threshold: Float = 9f) {
    private var last: FloatArray? = null

    /** [grid] = brightness 0..255. The first view always counts as changed. */
    fun isNew(grid: FloatArray): Boolean {
        val ref = last ?: return true
        val shift = (grid.average() - ref.average()).toFloat()
        return grid.indices.sumOf { abs(grid[it] - ref[it] - shift).toDouble() } / grid.size >= threshold
    }

    fun remember(grid: FloatArray) { last = grid }
    fun reset() { last = null }

    companion object { const val W = 16; const val H = 12 }
}
