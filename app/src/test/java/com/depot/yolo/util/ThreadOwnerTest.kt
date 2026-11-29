package com.depot.yolo.util

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class ThreadOwnerTest {

    private fun onThread(name: String, block: () -> Unit): Throwable? {
        var error: Throwable? = null
        val t = Thread({ try { block() } catch (e: Throwable) { error = e } }, name)
        t.start(); t.join()
        return error
    }

    @Test fun bindsToFirstThreadAndAllowsRepeatedUse() {
        val o = ThreadOwner("X")
        assertNull(o.threadName)
        assertTrue(o.isOwner())
        assertNull(onThread("owner") { o.check(); o.check() })
        assertEquals("owner", o.threadName)
    }

    @Test fun otherThreadIsRejectedWithClearMessage() {
        val o = ThreadOwner("YoloDetector")
        assertNull(onThread("gpu-thread") { o.check() })
        val err = onThread("ui") { o.check() }
        assertNotNull(err)
        assertTrue(err is IllegalStateException)
        assertTrue(err!!.message!!, err.message!!.contains("gpu-thread") && err.message!!.contains("ui"))
        assertFalse(o.isOwner())
    }
}
