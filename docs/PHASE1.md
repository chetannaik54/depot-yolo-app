# Phase 1 – Verification, test hardening, documentation, profiling

Scope rules: no YOLO model-resolution change (stays 320px), no architectural rewrites, all
currently working behaviour (detection, GPU, tracking, overlay, analytics engine) preserved.
Each item is a separate, commit-ready increment. "Compiles" is never reported as "validated":
anything that needs the tablet is listed under *Needs physical validation*.

## Checklist

| # | Task | Files affected | Verify with | Status |
|---|---|---|---|---|
| 1 | Static review of Zones/Counts/Events/Export/Settings integration; fix defects found | `MainActivity.kt` | Code review + CI build; **tablet** for behaviour | Reviewed; defects fixed (1a–1c). **Behaviour needs tablet** |
| 1a | Isolate event-handling failures so a DB/snapshot error cannot drop the frame | `MainActivity.kt` | CI build; tablet | Code done, CI green. **Needs tablet** |
| 1b | Events list: no `#-1` for manual corrections | `MainActivity.kt` | CI build; tablet | Code done, CI green. **Needs tablet** |
| 1c | Throttle alert beeps | `MainActivity.kt` | CI build; tablet | Code done, CI green. **Needs tablet** |
| 1d | Written tablet validation script (every flow, expected result, pass/fail) | `docs/device-validation.md` (new) | Run on tablet | Written (25 tests). **Not run yet** |
| 2 | Move tracker scenarios into repo unit tests | `app/src/test/.../track/ByteTrackerTest.kt` (new), `app/src/test/java/android/graphics/RectF.kt` (test-only stub) | `./gradlew testDebugUnitTest` (CI) + standalone run | **Done**: 10 tracker tests in repo, passing in CI (run #14) |
| 3 | Fix README inaccuracies; add an honest status legend | `README.md` | Re-read vs. code | **Done** |
| 4 | Profile full pipeline: per-stage timers on screen + documented static findings | `PerfMonitor.kt`, `YoloDetector.kt`, `MainActivity.kt`, `docs/performance.md` (new) | Tablet readings | Instrumented + documented. **Numbers need tablet** |
| 5 | Run all unit tests, build debug APK, report | CI | Green run | **Done**: CI run #14 green (unit tests + debug APK) |

## Explicit non-goals (Phase 1)

Model resolution change, optimisation *implementation* (only identified/measured), new
features, MainActivity split, RTSP/video-file input, security hardening.

## Needs physical tablet validation (cannot be claimed from compilation)

Everything in `docs/device-validation.md`; plus the new per-stage timing line (values are only
meaningful on the tablet).
