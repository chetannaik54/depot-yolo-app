package com.depot.yolo

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class ModelCatalogTest {
    private val all = ModelCatalog.builtIn.map { it.asset!! }.toSet()

    @Test fun defaultIsStillTheOriginalModel() {
        assertEquals("yolov8n.tflite", ModelCatalog.default.asset)
        assertEquals(ModelCatalog.default, ModelCatalog.resolve("", all, hasCustom = false))
    }

    @Test fun existingCustomInstallKeepsUsingItsModel() {
        assertEquals(ModelCatalog.custom, ModelCatalog.resolve("", all, hasCustom = true))
    }

    @Test fun savedChoiceWinsEvenWhenACustomModelExists() {
        assertEquals("yolo26n-320", ModelCatalog.resolve("yolo26n-320", all, hasCustom = true).id)
        assertEquals(ModelCatalog.custom, ModelCatalog.resolve("custom", all, hasCustom = true))
    }

    @Test fun unavailableChoicesFallBackToDefault() {
        assertEquals(ModelCatalog.default, ModelCatalog.resolve("custom", all, hasCustom = false))
        assertEquals(ModelCatalog.default, ModelCatalog.resolve("no-such-model", all, hasCustom = false))
        assertEquals(ModelCatalog.default, ModelCatalog.resolve("yolo26s-320", all - "yolo26s_320.tflite", hasCustom = false))
    }

    @Test fun pickerListsOnlyWhatIsInTheApk() {
        val some = setOf("yolov8n.tflite", "yolo26n_320.tflite", "labels.txt")
        assertEquals(listOf("yolov8n-320", "yolo26n-320"), ModelCatalog.available(some, false).map { it.id })
        assertEquals("custom", ModelCatalog.available(some, true).last().id)
    }

    @Test fun onlyTheTypedWordsModelDiffersFromTheDefaults() {
        val odd = ModelCatalog.builtIn.filter { it.labels != "labels.txt" || it.startPercent != 60 }
        assertEquals(listOf("yoloe26n-words"), odd.map { it.id })
    }

    @Test fun idsAndAssetsAreUnique() {
        assertEquals(ModelCatalog.builtIn.size, ModelCatalog.builtIn.map { it.id }.toSet().size)
        assertEquals(ModelCatalog.builtIn.size, all.size)
        assertTrue(ModelCatalog.builtIn.none { it.id == ModelCatalog.CUSTOM_ID })
    }
}
