package android.graphics

/**
 * Test-only stand-in for android.graphics.RectF.
 *
 * The Android unit-test classpath ships stub framework classes whose methods return defaults
 * (or throw), which would make tracker tests meaningless. Classes in the test source set take
 * precedence over that stub jar, so this real, minimal implementation is used on the JVM.
 * Production code and the APK are unaffected (this file is not packaged).
 */
class RectF(
    @JvmField var left: Float = 0f,
    @JvmField var top: Float = 0f,
    @JvmField var right: Float = 0f,
    @JvmField var bottom: Float = 0f,
) {
    constructor(o: RectF) : this(o.left, o.top, o.right, o.bottom)

    fun width() = right - left
    fun height() = bottom - top
    fun centerX() = (left + right) / 2
    fun centerY() = (top + bottom) / 2
}
