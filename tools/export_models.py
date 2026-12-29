"""Export the app's bundled YOLO models to TFLite and verify each one.

Usage: python tools/export_models.py app/src/main/assets

Needs the pinned packages in tools/requirements-export.txt. Every model is exported with the classic
[1, 4 + classes, anchors] output the app decodes. YOLO26 also has a one-to-one (NMS-free) head; it is
removed before export because its TopK/Gather/Cast ops are a poor fit for the TFLite GPU delegate and its
[1, 300, 6] output is a different format. The app's own NMS handles the one-to-many output.
"""
import glob
import os
import shutil
import sys
import tempfile

import numpy as np
import tensorflow as tf
from ultralytics import YOLO

# (weights, input size, asset name) - keep in sync with ModelCatalog.kt
MODELS = [
    ("yolov8n", 320, "yolov8n.tflite"),
    ("yolo11n", 320, "yolo11n_320.tflite"),
    ("yolo26n", 320, "yolo26n_320.tflite"),
    ("yolo26s", 320, "yolo26s_320.tflite"),
    ("yolo26n", 640, "yolo26n_640.tflite"),
]


def verify(path, imgsz):
    it = tf.lite.Interpreter(path)
    it.allocate_tensors()
    inp, out = it.get_input_details()[0], it.get_output_details()[0]
    anchors = sum((imgsz // s) ** 2 for s in (8, 16, 32))
    assert list(inp["shape"]) == [1, imgsz, imgsz, 3] and inp["dtype"] == np.float32, inp
    assert list(out["shape"]) == [1, 84, anchors], out["shape"]
    it.set_tensor(inp["index"], np.full(inp["shape"], 114 / 255, np.float32))
    it.invoke()
    y = it.get_tensor(out["index"])[0]
    assert np.isfinite(y).all() and y[2:4].max() <= 2 and 0 <= y[4:].min() and y[4:].max() <= 1


def main(dest):
    dest = os.path.abspath(dest)
    for weights, imgsz, asset in MODELS:
        with tempfile.TemporaryDirectory() as tmp:
            os.chdir(tmp)
            model = YOLO(f"{weights}.pt")
            head = model.model.model[-1]
            if getattr(head, "end2end", False):
                del head.one2one_cv2, head.one2one_cv3
                assert not head.end2end
            model.export(format="tflite", imgsz=imgsz)
            built = glob.glob("*_saved_model/*_float32.tflite")
            assert len(built) == 1, built
            verify(built[0], imgsz)
            shutil.copy(built[0], os.path.join(dest, asset))
            print(f"OK {asset}", flush=True)
            os.chdir(dest)


if __name__ == "__main__":
    main(sys.argv[1])
