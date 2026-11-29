# Pipeline profiling (Phase 1)

**Status: instrumented, not yet measured.** Reference measurement from the tablet screenshot
(320px model, GPU): ~17 fps, **53 ms total per frame, of which the model is 16 ms**, so ~37 ms is
everything else. The on-screen stage line (new in this phase) splits that 37 ms. The
hypotheses below come from reading the code; none is confirmed until the tablet shows the numbers.

## How to read it

Stats box, line 3 (smoothed per-stage milliseconds, camera thread):

| Stage | What it covers | Code |
|---|---|---|
| `toBitmap` | `ImageProxy.toBitmap()` (RGBA copy into a new Bitmap) | `MainActivity.analyze` |
| `rotate` | `Bitmap.createBitmap(..., Matrix)` when the sensor is rotated; ~0 if no rotation | `MainActivity.analyze` |
| `letterbox+fill` | Canvas letterbox draw, `getPixels`, float conversion into the input buffer | `YoloDetector.detect` |
| `model` | `interpreter.run` (GPU or CPU) | `YoloDetector.detect` |
| `decode+nms` | Output decode over all anchors + class-aware NMS | `YoloDetector.postProcess` |
| `track` | ByteTrack (Kalman + Hungarian) | `ByteTracker.update` |
| `reid` | Colour re-ID (only when enabled) | `AppearanceReid.apply` |
| `analytics` | `AnalyticsEngine.process` | |
| `events` | DB insert + snapshot JPEG; **0 except in frames with events** (spikes are hidden by smoothing, so watch fps during alerts) | `handleEvents` |
| `overlay` | Handing results to the overlay (draw itself runs on the UI thread) | |
| `stats+db` | Counts SQL query, battery/memory lookup, string building; every 500 ms | |

## Hypotheses (ranked by expected gain, all unconfirmed)

| # | Suspect | Evidence in code | Check with | Candidate fix (NOT implemented) |
|---|---|---|---|---|
| 1 | Output decode is cache-unfriendly | `postProcess` reads `output[0][c][i]` through `value()` for every anchor × 80 classes (~170k calls/frame at 320px), channel-major array read anchor-first | `decode+nms` | Scan class rows sequentially / flat arrays; skip anchors early |
| 2 | Float conversion loop | `detect()` does 3 × `putFloat` for each of 102,400 pixels, plus a Canvas draw and `getPixels` on a CPU bitmap | `letterbox+fill` | Bulk conversion into a `FloatBuffer`; fold rotation/scale into one draw |
| 3 | Per-frame bitmap churn | `toBitmap` allocates ~1.2 MB each frame; `rotate` allocates another when rotated (~40 MB/s garbage at 17 fps) → GC pauses | `toBitmap`, `rotate`, irregular fps | Reuse bitmaps; apply rotation in the letterbox draw |
| 4 | Event work on the camera thread | `handleEvents` does `Bitmap.copy` + JPEG compress + SQLite insert synchronously (`MainActivity.kt` `handleEvents`) | fps dips during alerts; `events` | Hand snapshot/DB writes to the IO executor |
| 5 | Counts query on the camera thread | `db.counts()` every 500 ms scans events since the shift start; cost grows with log size | `stats+db` growing over time | Run on IO thread or cache incrementally |
| 6 | Kalman allocations | `KalmanFilter` builds new 8×8 `Array<DoubleArray>` matrices per track per frame; `ByteTracker.associate` calls `currentBox()` (allocating a `RectF`) for every track×detection pair | `track` with many objects | Fixed-structure Kalman update; cache each track's box per frame |
| 7 | Many low-score detections | Detector keeps everything ≥0.10; all of it feeds NMS, the tracker's second association and Hungarian (padded square matrices) | `decode+nms` + `track` in cluttered scenes | Cap candidates before NMS |
| 8 | Sequential single-thread pipeline | Convert → detect → track → analytics all in series on one thread | sum of stages vs. frame time | Pipeline conversion of frame N+1 with inference of frame N (architectural; later) |
| 9 | Analysis resolution | Fixed 640×480 (`MainActivity.kt`, `ResolutionStrategy(Size(640, 480))`) while the model input is 320 | `toBitmap`, `rotate` | Lower analysis resolution (trade-off: snapshot quality) |
| 10 | CSV export memory | `Exporter.csv` loads the whole history with `db.all()` | export on a very large log | Stream rows with a cursor |

## Known measurement limits

- Memory in the readout is **JVM heap only** (`Runtime`), not native/GPU memory.
- Stage timers are smoothed (EMA 0.9), so one-off spikes are hidden; use fps dips as the spike signal.
- First-frame numbers include GPU kernel compile (done during detector init) and JIT warm-up; read after ~10 s.
- Temperature is the battery sensor, not the SoC.

## Procedure to profile on the tablet

1. Idle scene, 20 s → screenshot the stats box (baseline).
2. 3+ people moving → screenshot (tracking/NMS load).
3. Trigger several alerts (restricted zone) → watch fps and `events`.
4. 10 minutes busy → note `thermal` and whether fps drops (throttling).
5. Send the screenshots; the numbers decide which fix above is worth doing.
