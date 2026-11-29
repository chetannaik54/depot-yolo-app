package com.depot.yolo.util

/**
 * Binds an object to the first thread that touches it and fails fast if any other thread
 * does later. Used for the TFLite GPU delegate (must be created *and* used on one thread) and
 * for the single-threaded vision pipeline state (tracker, re-ID, analytics engine).
 */
class ThreadOwner(private val what: String) {
    @Volatile private var owner: Thread? = null

    /** Binds to the calling thread on first use; throws if called from a different thread later. */
    fun check() {
        val me = Thread.currentThread()
        val o = owner ?: synchronized(this) {
            owner ?: me.also { owner = it }
        }
        if (o !== me) {
            throw IllegalStateException(
                "$what is bound to thread '${o.name}' but was used on thread '${me.name}' " +
                    "(GPU delegate / pipeline state must stay on one thread)"
            )
        }
    }

    /** True when unbound or when called on the owning thread. Never throws. */
    fun isOwner(): Boolean {
        val o = owner
        return o == null || o === Thread.currentThread()
    }

    /** Name of the owning thread, or null if not yet bound. */
    val threadName: String? get() = owner?.name
}
