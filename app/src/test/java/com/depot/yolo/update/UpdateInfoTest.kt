package com.depot.yolo.update

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Test

class UpdateInfoTest {
    private val sha = "a".repeat(64)
    private val good = "versionCode=42\nversionName=1.0.42\napk=depot-yolo-42.apk\nsha256=$sha\nnotes=Fix a=b case\n"

    @Test fun parsesWhatCiPublishes() =
        assertEquals(UpdateInfo(42, "1.0.42", "depot-yolo-42.apk", sha, "Fix a=b case"), UpdateInfo.parse(good))

    @Test fun rejectsIncompleteOrSuspiciousFiles() {
        assertNull(UpdateInfo.parse(""))
        assertNull(UpdateInfo.parse("<html>Not Found</html>"))
        assertNull(UpdateInfo.parse(good.replace("versionCode=42", "versionCode=x")))
        assertNull(UpdateInfo.parse(good.replace(sha, "abc")))
        for (bad in listOf("../x.apk", "https://evil.example/x.apk", "x.zip", ""))
            assertNull(bad, UpdateInfo.parse(good.replace("depot-yolo-42.apk", bad)))
    }
}
