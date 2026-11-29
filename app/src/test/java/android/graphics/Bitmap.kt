package android.graphics

/**
 * Test-only stand-in for android.graphics.Bitmap (see RectF.kt for why). Frames in unit tests
 * carry a blank image; only the size and a pixel read are ever needed.
 */
class Bitmap(val width: Int = 640, val height: Int = 480) {
    fun getPixel(x: Int, y: Int): Int = 0
}
