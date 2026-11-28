# Depot YOLO

Android app (Kotlin, CameraX, TensorFlow Lite) that runs YOLOv8 object detection on the live camera feed.

## 1. Export the model (once)

```bash
pip install ultralytics
yolo export model=yolov8n.pt format=tflite imgsz=640   # outputs yolov8n_saved_model/yolov8n_float32.tflite
cp yolov8n_saved_model/yolov8n_float32.tflite app/src/main/assets/yolov8n.tflite
```

- Use `imgsz=320` for ~3x faster inference on weak devices.
- Custom model: replace `app/src/main/assets/labels.txt` with your class names (one per line, same order as training).
- Model file is git-ignored (`*.tflite`).

## 2. Build & run

Open in Android Studio (Koala+), let it sync (it generates the Gradle wrapper), plug in a device, press Run.
Needs JDK 17, minSdk 24.

## Structure

| File | Role |
|---|---|
| `MainActivity.kt` | Permission, CameraX preview + analysis loop |
| `YoloDetector.kt` | TFLite load (GPU delegate with CPU fallback), preprocessing, decode, NMS |
| `OverlayView.kt` | Draws boxes aligned with the preview |

## Notes / known limits

- Assumes Ultralytics detection export, output `[1, 4+classes, anchors]`. Segmentation/pose/OBB heads need different decoding.
- Plain resize (no letterbox) to the model input; slight accuracy loss on non-square frames, simpler box mapping.
- Portrait only. Preview uses FILL_CENTER; overlay maths in `OverlayView` assumes that.
- Not yet tested on a device.
