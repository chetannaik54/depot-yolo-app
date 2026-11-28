package com.depot.yolo.track

/**
 * Constant-velocity Kalman filter over state [cx, cy, aspect, h, vcx, vcy, va, vh]
 * (same model as ByteTrack / DeepSORT). Works in any consistent coordinate unit;
 * noise is scaled by box height, so normalized coordinates are fine.
 */
object KalmanFilter {
    private const val STD_POS = 1.0 / 20
    private const val STD_VEL = 1.0 / 160

    class State(val mean: DoubleArray, val cov: Array<DoubleArray>)

    fun initiate(z: DoubleArray): State {
        val h = z[3]
        val mean = DoubleArray(8).also { z.copyInto(it) }
        val std = doubleArrayOf(
            2 * STD_POS * h, 2 * STD_POS * h, 1e-2, 2 * STD_POS * h,
            10 * STD_VEL * h, 10 * STD_VEL * h, 1e-5, 10 * STD_VEL * h,
        )
        return State(mean, diag(std.map { it * it }))
    }

    fun predict(s: State): State {
        val h = s.mean[3]
        val std = doubleArrayOf(
            STD_POS * h, STD_POS * h, 1e-2, STD_POS * h,
            STD_VEL * h, STD_VEL * h, 1e-5, STD_VEL * h,
        )
        val f = Mat.identity(8).also { for (i in 0 until 4) it[i][i + 4] = 1.0 }
        val mean = Mat.mulVec(f, s.mean)
        val cov = Mat.add(Mat.mul(Mat.mul(f, s.cov), Mat.transpose(f)), diag(std.map { it * it }))
        return State(mean, cov)
    }

    fun update(s: State, z: DoubleArray): State {
        val h = s.mean[3]
        val std = doubleArrayOf(STD_POS * h, STD_POS * h, 1e-1, STD_POS * h)
        // H = [I4 | 0] -> projection is just the top-left 4x4 block.
        val projMean = s.mean.copyOf(4)
        val ph = Array(8) { i -> DoubleArray(4) { j -> s.cov[i][j] } }                    // P H^T
        val innov = Array(4) { i -> DoubleArray(4) { j -> s.cov[i][j] + if (i == j) std[i] * std[i] else 0.0 } }
        val gain = Mat.mul(ph, Mat.inverse(innov))                                        // 8x4
        val diff = DoubleArray(4) { z[it] - projMean[it] }
        val newMean = DoubleArray(8) { i -> s.mean[i] + (0 until 4).sumOf { j -> gain[i][j] * diff[j] } }
        val newCov = Mat.sub(s.cov, Mat.mul(Mat.mul(gain, innov), Mat.transpose(gain)))
        return State(newMean, newCov)
    }

    private fun diag(v: List<Double>) = Array(v.size) { i -> DoubleArray(v.size).also { it[i] = v[i] } }
}

/** Minimal dense-matrix helpers (matrices are at most 8x8). */
internal object Mat {
    fun identity(n: Int) = Array(n) { i -> DoubleArray(n).also { it[i] = 1.0 } }

    fun transpose(a: Array<DoubleArray>) = Array(a[0].size) { j -> DoubleArray(a.size) { i -> a[i][j] } }

    fun mul(a: Array<DoubleArray>, b: Array<DoubleArray>) =
        Array(a.size) { i -> DoubleArray(b[0].size) { j -> a[i].indices.sumOf { k -> a[i][k] * b[k][j] } } }

    fun mulVec(a: Array<DoubleArray>, v: DoubleArray) =
        DoubleArray(a.size) { i -> v.indices.sumOf { k -> a[i][k] * v[k] } }

    fun add(a: Array<DoubleArray>, b: Array<DoubleArray>) =
        Array(a.size) { i -> DoubleArray(a[0].size) { j -> a[i][j] + b[i][j] } }

    fun sub(a: Array<DoubleArray>, b: Array<DoubleArray>) =
        Array(a.size) { i -> DoubleArray(a[0].size) { j -> a[i][j] - b[i][j] } }

    /** Gauss-Jordan inverse with partial pivoting. */
    fun inverse(m: Array<DoubleArray>): Array<DoubleArray> {
        val n = m.size
        val a = Array(n) { i -> DoubleArray(2 * n) { j -> if (j < n) m[i][j] else if (j - n == i) 1.0 else 0.0 } }
        for (c in 0 until n) {
            var p = c
            for (r in c + 1 until n) if (kotlin.math.abs(a[r][c]) > kotlin.math.abs(a[p][c])) p = r
            val tmp = a[c]; a[c] = a[p]; a[p] = tmp
            val piv = a[c][c]
            require(kotlin.math.abs(piv) > 1e-12) { "Singular matrix" }
            for (j in 0 until 2 * n) a[c][j] /= piv
            for (r in 0 until n) if (r != c) {
                val f = a[r][c]
                if (f != 0.0) for (j in 0 until 2 * n) a[r][j] -= f * a[c][j]
            }
        }
        return Array(n) { i -> DoubleArray(n) { j -> a[i][n + j] } }
    }
}
