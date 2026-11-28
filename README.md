# Depot YOLO

Android app (Kotlin, CameraX, TensorFlow Lite) that runs YOLOv8 object detection with ByteTrack multi-object tracking on the live camera feed.

## 1. Export the model (once)

```bash
pip install ultralytics
yolo export model=yolov8n.pt format=tflite imgsz=320   # outputs yolov8n_saved_model/yolov8n_float32.tflite
cp yolov8n_saved_model/yolov8n_float32.tflite app/src/main/assets/yolov8n.tflite
```

- Default is `imgsz=320` (~4x fewer FLOPs than 640; 640 gave ~2 fps on a tablet CPU). Use 416/480 if small objects are missed.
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
| `track/ByteTracker.kt` | ByteTrack: two-stage association (high then low score), Hungarian matching, lost-track recovery |
| `track/KalmanFilter.kt` | Constant-velocity Kalman filter + small matrix helpers |
| `OverlayView.kt` | Draws boxes and track IDs aligned with the preview |

## Notes / known limits

- Assumes Ultralytics detection export, output `[1, 4+classes, anchors]`. Segmentation/pose/OBB heads need different decoding.
- Plain resize (no letterbox) to the model input; slight accuracy loss on non-square frames, simpler box mapping.
- Preview uses FILL_CENTER; overlay maths in `OverlayView` assumes that. Works in portrait and landscape.
- Tracker defaults (`ByteTracker(...)`): high 0.5, low 0.1, new-track 0.6, match 0.8, 30 lost frames. Tune `maxLostFrames` to your fps.
- Tracking is class-agnostic (as in the reference ByteTrack); a track takes its latest detection's label.
- New tracks appear after 2 consecutive frames (ByteTrack's unconfirmed stage).
- Not yet compiled or tested on a device.
