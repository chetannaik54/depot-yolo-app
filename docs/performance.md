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

---

# WP1.5 – image-preparation conversion (before / after)

**Scope:** replace the per-float conversion loop in `YoloDetector.detect()` with a bulk conversion. Nothing else
in preprocessing, the model input, resolution, GPU thread affinity or detection changed
(`git diff` of `YoloDetector.kt` touches only the removed loop, its replacement and timers).

## Baseline (measured on the tablet, WP1 APK = CI run #15, 320px model, GPU)

Screenshot of the stats box: `15.3 fps · 56 ms`, `model 15 ms`, stage line
`toBitmap 0.9 · rotate 0.0 · letterbox+fill 46.9 · model 14.9 · decode+nms 1.4 · track 0.3 · analytics 0.1 · events 0.0 · overlay 0.1 · stats+db 1.8`.
`letterbox+fill` (46.9 ms) was ~75 % of the frame; the model was ~15 ms.

## What changed

| | Before | After |
|---|---|---|
| Conversion | `for (p in pixels)` → 3 × `ByteBuffer.putFloat` per pixel (307,200 calls at 320px) | one pass into a reusable `FloatArray` using a 256-entry lookup table, then **one** bulk `FloatBuffer.put` |
| Code | inline in `detect()` | `pipeline/InputConverter.kt` (pure Kotlin, JVM-tested). The original loop is kept as `InputConverter.legacyFill` |

## Equivalence evidence (JVM unit tests, `InputConverterTest`, 8 tests, all pass)

The test oracle is a verbatim copy of the old loop. Output bytes are compared with `assertArrayEquals`:
all 256 values in each of R/G/B, extremes and negative ints (alpha ≥ 0x80), all 256 alpha values (alpha ignored),
random images at 320², 416² and 640² pixels, sizes 0–1023 (odd/tiny), the letterbox grey (114), exact float bit
patterns for every 0–255 value, and buffer reuse/position reset. **Mutation check:** changing the lookup to the
plausible-looking `v * (1f/255f)` makes all 8 tests fail, so a numerically different result cannot slip through.
All 36 earlier tests still pass (44 total).

## Why the effect on the tablet is a hypothesis, not a result

A desktop-JVM micro-benchmark (HotSpot, **not** ART, indicative only) shows the old loop is cheap there:
`legacy 0.31–0.52 ms` vs `bulk 0.27 ms` per 320×320 frame. So the loop is not inherently slow. The hypothesis for the
tablet is that on Android each `putFloat` on a *direct* ByteBuffer is a native call, making ~307k of them expensive,
while the bulk `put` is a single native copy. It could equally be that the dominant cost is the Canvas draw
(`lb.draw`) or `Bitmap.getPixels` (`lb.pixels`), in which case this change will help little. **The timers below decide.**

## How to measure before/after on the tablet (same scene, same session)

New APK: stats line 2 ends with `conv:bulk` (default). Stage line now includes `lb.draw`, `lb.pixels`, `lb.convert`
(they add up to `letterbox+fill`).

1. Point the tablet at a fixed, static scene; wait ~15 s; screenshot the stats box (**bulk**).
2. **Long-press the stats box** → toast "Conversion: LEGACY (original loop)", line 2 shows `conv:LEGACY`.
   Wait ~15 s; screenshot (**legacy = the "before"**, byte-identical model input).
3. Long-press again to return to bulk. Optionally repeat once more to rule out thermal drift.

Please also note the `thermal`/`temp` values; a warm tablet slows everything.

| Run | fps | total ms | lb.draw | lb.pixels | lb.convert | letterbox+fill | model |
|---|---|---|---|---|---|---|---|
| WP1 APK baseline (screenshot) | 15.3 | 56 | n/a | n/a | n/a | 46.9 | 14.9 |
| **legacy** (same scene, new APK) | | | | | | | |
| **bulk** (same scene, new APK) | | | | | | | |

*(To be filled from the tablet. No tablet numbers for the new code exist yet.)*

## Camera regression checks to repeat on the tablet after WP1.5

1. Boxes still align with objects (letterbox mapping unchanged); same objects detected as before in `legacy` vs `bulk`.
2. `GPU …`, `thread ok`, no `ERROR:` / `THREAD MISMATCH`.
3. Track IDs stable on a moving object.
4. Draw a counting line and cross it: IN/OUT counted (device-validation T1, T3, T5).
5. Rotate the tablet: no crash (T20).
6. Switching `conv:` legacy ↔ bulk several times does not crash or change what is detected.
