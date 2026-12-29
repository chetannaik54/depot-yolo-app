package com.depot.yolo

/** A detection model the user can pick. [asset] is null for the user-imported model. */
data class ModelSpec(
    val id: String, val title: String, val asset: String?, val hint: String,
    val labels: String = "labels.txt",
    /** Confidence (%) an object must reach once before it is tracked. */
    val startPercent: Int = 60,
)

/**
 * The models bundled in the APK plus the optional imported one. All are exported with the classic
 * [1, 4+classes, anchors] output, so they share one decoder. All but the typed-words model are COCO detectors.
 * Keep the assets in sync with tools/export_models.py. Pure Kotlin (unit-tested).
 */
object ModelCatalog {
    const val CUSTOM_ID = "custom"

    /** The original model stays first and is the default, so existing installs behave as before. */
    val builtIn = listOf(
        ModelSpec("yolov8n-320", "YOLOv8n 320", "yolov8n.tflite", "original default"),
        ModelSpec("yolo11n-320", "YOLO11n 320", "yolo11n_320.tflite", "nano, previous generation"),
        ModelSpec("yolo26n-320", "YOLO26n 320", "yolo26n_320.tflite", "nano, latest"),
        ModelSpec("yolo26s-320", "YOLO26s 320", "yolo26s_320.tflite", "small: more accurate, slower"),
        ModelSpec("yolo26n-640", "YOLO26n 640", "yolo26n_640.tflite", "nano, for small/distant objects, slowest"),
        // Finds the objects listed in tools/words.txt without training. Its scores run lower, so tracks start at 40 %.
        ModelSpec("yoloe26n-words", "Typed words 640", "yoloe26n_words_640.tflite",
            "experimental: shoe, paper reel, gunny bag, forklift, person, truck", "labels_words.txt", startPercent = 40),
    )
    val default = builtIn.first()
    val custom = ModelSpec(CUSTOM_ID, "Custom (imported)", null, "your .tflite + labels.txt")

    /** What the picker offers: bundled models whose asset is really in the APK, then the imported one. */
    fun available(assets: Set<String>, hasCustom: Boolean): List<ModelSpec> =
        builtIn.filter { it.asset in assets } + if (hasCustom) listOf(custom) else emptyList()

    /**
     * Resolves the saved choice. An empty id means "never chosen": use the imported model if there is
     * one (the behaviour before models were selectable). Anything unavailable falls back to the default.
     */
    fun resolve(savedId: String, assets: Set<String>, hasCustom: Boolean): ModelSpec {
        if (savedId.isEmpty() && hasCustom) return custom
        return available(assets, hasCustom).firstOrNull { it.id == savedId } ?: default
    }
}
