# Depot YOLO

Android warehouse-vision app (Kotlin, CameraX, TensorFlow Lite): YOLOv8 detection → ByteTrack
tracking → warehouse analytics (counting lines, zones, loading sessions, forklift activity,
alerts) → local audit log → CSV/JSON/PDF export and optional sync to a Laravel API.

Works fully offline. A debug APK is built by GitHub Actions on every push
(Actions → latest run → artifact `depot-yolo-debug-apk`).

## Updating the app

The app checks for a newer build when it starts, and in Settings → *Check for updates*. Tap *Update now*; data is kept.
CI publishes each build to the `latest-build` release. This needs the repository secret `SIGNING_KEY` (base64 of a
PKCS12 keystore, alias `depot`). Keep a private backup: without that key installed apps cannot be updated, and
anyone who has it can sign an APK your tablet would accept. If the repository becomes private, in-app updates stop working.

## Collecting training photos

Settings → *Collect training photos*: pick or name an object, then *Photo*, or *Auto* while walking around it (a photo is
taken when the view changes). Detection, counting and alerts are paused. Photos are saved without boxes, one folder per
object, in the app's private storage; *Export zip* saves them where you choose. Uninstalling the app deletes them.
Use *Background* for places without any object. To turn photos into a model, see [`training/`](training/README.md). Keep the photos out of this public repository.

## Validation status (read this first)

What "working" means in this README. Nothing is called working because it compiles.

| Level | Meaning |
|---|---|
| **Device** | Seen working on the Android tablet (screenshots) |
| **Unit** | Covered by automated unit tests that run in CI (`./gradlew testDebugUnitTest`) |
| **Compiles** | Builds in CI; never run, so it may be broken |

| Area | Level |
|---|---|
| Camera preview, YOLO detection (320px), letterbox alignment, GPU delegate (and CPU fallback), ByteTrack IDs, overlay, performance readout | **Device** |
| Tracker logic (occlusion, expiry, class-awareness, low-score recovery) | **Unit** (10 tests) |
| Analytics logic: line crossing, direction, debounce, zones, restricted alerts, sessions, idle, pickup/drop, unaccounted | **Unit** (16 tests) |
| Zones / Counts / Events / Export / Settings screens, drawing lines and zones, snapshots, alerts, heatmap, sync, custom-model import, re-ID | **Compiles** only. Step-by-step tablet checks are in [`docs/device-validation.md`](docs/device-validation.md) |
| Laravel receiver in `docs/laravel/` | Syntax-checked only |

Phase 1 work plan: [`docs/PHASE1.md`](docs/PHASE1.md). Pipeline profiling: [`docs/performance.md`](docs/performance.md).

## Features

| Area | What it does |
|---|---|
| Models | Pick YOLOv8n, YOLO11n, YOLO26n, YOLO26s (320px) or YOLO26n 640px, or your imported model, without restarting. The picker shows the speed each reached on this device. **Compiles** (exports verified on a PC; switching not yet run on the tablet) |
| Detection | YOLO (TFLite), letterbox preprocessing, GPU delegate with verified CPU fallback, NMS |
| Number plates (ANPR) | Off by default. For tracked cars, trucks and buses at a fixed gate: high-resolution photo, on-device OCR, Indian plate format check, 3 agreeing reads. Logs `PLATE_READ` with a photo and adds the plate to the loading session. Plate rules **Unit**; camera and OCR **Compiles** only |
| False-detection filters | Settings → *Classes to track* (pick list) and *Minimum confidence to keep a track*. Off by default; the stats box shows an active filter. **Unit**; screens **Compiles** only |
| Tracking | ByteTrack (Kalman + Hungarian, two-stage association), class-aware, 4 s occlusion memory, duplicate pruning |
| Live class count | Top-right box shows what is visible now, per class (e.g. `LIVE  keyboard 2 · person 1`), smoothed over 5 frames. Counts tracked objects only. **Compiles + Unit** (not yet seen on the tablet) |
| Counting lines | Draw a line on the live view; counts IN/OUT per class, per-track debounce (no double counts) |
| Zones | Polygon zones: storage, loading, unloading, dispatch, restricted; enter/exit/dwell, live occupancy |
| Alerts | Restricted-zone entry, dwell overrun, unexpected movement, unaccounted item: banner + beep + snapshot |
| Sessions | Truck arrives in a loading/unloading zone → session with duration and items counted in/out |
| Forklift | Idle detection; pickup/drop heuristic (item starts/stops moving next to a forklift) |
| Audit trail | SQLite event log with timestamps and annotated snapshots; manual count corrections are logged |
| Counts | Per line/class/direction; "New shift" resets the running total without losing history |
| Heatmap | Movement heatmap overlay (toggle in Zones menu) |
| Export | Events CSV, shift report PDF, JSON; share via any Android app |
| Sync | Optional POST of events to a server (Laravel receiver in `docs/laravel`), retried until accepted |
| Custom model | Import your own `.tflite` + `labels.txt` (e.g. paper reels, gunny bags) in Settings |
| Monitoring | fps, latency, GPU/CPU, memory, battery temperature and thermal state on screen |
| Re-ID (experimental) | Colour-histogram re-identification to keep IDs across long disappearances (off by default) |

## Using it

Bottom bar:

- **Zones**: *Add counting line* (tap two points; the arrow marks the IN direction), *Add zone* (tap corners, *Finish zone*, name + type), delete, heatmap.
- **Counts**: running totals; *Correct…* adds a signed manual adjustment (logged); *New shift* restarts counting.
- **Events**: latest 100 events; rows with 📷 open the snapshot.
- **Export**: CSV (all history), PDF / JSON (current shift).
- **Settings**: device name, server URL + token, class names for vehicles / forklifts / people (must match `labels.txt`), dwell and idle thresholds, model choice, custom model import.
- **Stats box** (top left): tap to change model; long-press for the conversion benchmark.

Everything that is not a person, vehicle or forklift counts as an **inventory item**.

### Important: model classes

All built-in models are COCO (80 everyday classes: person, truck, bottle…). They have **no "paper reel" or
"gunny bag" class**. For reel/bag counting, train a custom YOLO model on your own labelled
warehouse images, export it (below), and import it in Settings → *Import custom model*. Set
the forklift/vehicle class names in Settings to match your labels.

## Model export (once, done automatically in CI)

```bash
pip install -r tools/requirements-export.txt        # Python 3.11; versions are pinned for a reason
python tools/export_models.py app/src/main/assets   # exports and verifies all bundled models
```

- YOLOv8n 320 stays the default. To add or remove a model, edit `tools/export_models.py` and `ModelCatalog.kt`.
- YOLO26 is exported with its classic head (`[1, 84, N]`), not its NMS-free `[1, 300, 6]` head, whose extra ops
  suit the GPU delegate poorly. **A custom YOLO26 model must be exported the same way**; the app rejects `[1, 300, 6]`.
- For a custom model, import the `.tflite` plus a `labels.txt` (one class per line, training order).
- Ultralytics YOLO code and weights are AGPL-3.0; a closed-source commercial product needs their Enterprise licence.
- The model file is git-ignored (`*.tflite`).

## Build

CI builds on every push. Locally: open in Android Studio (JDK 17, minSdk 24), add the model to
`app/src/main/assets/` (see above), Run. Unit tests: `./gradlew testDebugUnitTest`.

## Structure

| Path | Role |
|---|---|
| `MainActivity.kt` | Camera loop, UI, dialogs, wiring |
| `YoloDetector.kt`, `Detection.kt` | TFLite inference (GPU/CPU), letterbox, decode, NMS, custom model loading |
| `track/ByteTracker.kt`, `track/KalmanFilter.kt` | Multi-object tracking |
| `analytics/AnalyticsEngine.kt` | Lines, zones, sessions, idle, pickup/drop, alerts, heatmap (pure Kotlin, unit-tested) |
| `analytics/Geometry.kt`, `Models.kt`, `ConfigStore.kt` | Geometry, data types, persisted config |
| `data/EventDb.kt`, `Snapshotter.kt`, `Exporter.kt`, `EventUploader.kt` | Audit log, evidence images, reports, sync |
| `OverlayView.kt` | Boxes, IDs, lines, zones, heatmap, touch drawing |
| `AppearanceReid.kt`, `PerfMonitor.kt` | Experimental Re-ID; performance/thermal readout |
| `anpr/` | Plate rules, voting, photo cropping (pure Kotlin, unit-tested) and the camera/OCR controller |
| `docs/laravel/` | Laravel migration, model, controller, middleware for the sync API |
| `docs/device-validation.md`, `docs/PHASE1.md`, `docs/performance.md` | Tablet test script, Phase 1 checklist, profiling notes |
| `app/src/test/` | JUnit tests (`analytics/`, `track/`); `android/graphics/RectF.kt` is a test-only stand-in for the Android class |

## Test videos and privacy

This repository is **public**. Do not commit warehouse or personal videos/photos (they can contain
people). Keep test footage on the tablet or in private storage.

## Number plates (ANPR)

Turn on in Settings → *Read number plates*. The app then adds a photo use case (up to 2560×1920) to the camera;
with it off, the camera is bound exactly as before. Detection keeps running on the 640×480 stream.

- **Placement:** fixed tablet, 3–5 m from where vehicles stop, facing the plate as squarely as possible, plate well lit.
- A plate is logged after 3 agreeing reads for the same vehicle, and once per visit (2-minute window).
- Formats: `KA01AB1234` style (one or two rows) and the BH series. Other plates and hand-painted Hindi/regional numerals are not read.
- Session linking needs a LOADING/UNLOADING zone and the vehicle's class in Settings → *Vehicle classes* (default `truck`).
- **Accuracy is unmeasured.** Check logged plates against their photos before relying on them.
- Plates and vehicle photos are personal data: agree a retention period and gate signage. If sync is on, the plate text
  is sent to your server; photos stay on the tablet. OCR runs on the device, but Google ML Kit may send usage metrics to Google.

## Known limits (read before relying on counts)

- **Test coverage**: tracker (10 unit tests) and analytics engine (16 unit tests) only. The detector decode/letterbox, database, exporter, config store, uploader and overlay have **no automated tests**. The Zones/Counts/Events/Export/Settings screens have **not been validated on a device** (see the Validation status table).
- Counting accuracy depends on the detector: with the COCO model it counts COCO classes only; real reel/bag accuracy needs a custom model and a **fixed camera** with a line placed where objects cross cleanly.
- Pickup/drop, unexpected-movement and unaccounted-item events are **heuristics** (stationary/moving + proximity). Expect false positives; review the snapshots.
- A session counts every item crossing any line while a vehicle is in the zone; it does not tie items to a specific truck load.
- Re-ID by colour cannot tell identical items apart (e.g. a row of the same gunny bags). It is off by default.
- **Not implemented**: multi-camera tracking (needs several cameras, a real Re-ID model and camera calibration), inventory reconciliation against an ERP/stock record, video clips (snapshots only), snapshot upload to the server.
- Detection runs on a single analysis thread; accuracy and fps depend on the device (320 px float model).
- Network sync allows plain HTTP (`usesCleartextTraffic`) for on-prem servers; use HTTPS elsewhere.
- Landscape has been seen working on the tablet; **portrait is unverified**. The overlay assumes the preview's FILL_CENTER crop.
