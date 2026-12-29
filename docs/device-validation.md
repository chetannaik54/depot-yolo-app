# Tablet validation script

Nothing below has been run yet. Each test says what to do and what should happen. Tick **Pass** only if
the *observed* result matches; otherwise write what you saw (a screenshot helps) and send it back.

**Setup**: install the APK from the latest successful GitHub Actions run (artifact `depot-yolo-debug-apk`),
open the app, grant camera permission. Use a **fixed** view if you can (tablet on a stand). Note the commit
shown in the run title.

| # | Test | Steps | Expected | Pass |
|---|---|---|---|---|
| T0 | Baseline readout | Open the app, wait 10 s | Stats box shows tracked count, fps, `GPU`/`CPU`, a **stage timing line** (toBitmap, rotate, letterbox+fill, model, decode+nms, track, analytics, events, overlay, stats+db), mem/temp/thermal. Screenshot it. | ☐ |
| T1 | Draw a counting line | Zones → *Add counting line* → tap two points → name it | Hint appears while drawing; after the 2nd tap a name dialog; the cyan line shows with an **IN arrow** and its name | ☐ |
| T2 | Line persists | Force-close the app, reopen | The line is still there | ☐ |
| T3 | Counting accuracy | Cross the line 5× in one direction and 5× the other (a person walking is fine) | Counts (top-right and Counts dialog) show IN and OUT matching your real crossings. Write down actual vs. expected | ☐ |
| T4 | No double counts | Stand still on the line, or sway across it, for 5 s | At most 1 extra count per real crossing, not one per jitter | ☐ |
| T5 | Direction | Cross *with* the arrow, then *against* it | With the arrow = IN, against = OUT | ☐ |
| T6 | Add zone | Zones → *Add zone*, tap 4 corners, *Finish zone*, name it, type **RESTRICTED** | Yellow outline while drawing; *Finish zone* enabled only from 3 corners; zone shows translucent red with name and occupancy | ☐ |
| T7 | Restricted alert | Walk into the restricted zone | Red banner + one beep; Events shows `ZONE_ENTER` and `RESTRICTED_ALERT` with a 📷 | ☐ |
| T8 | Zone exit | Walk out, wait 2 s | `ZONE_EXIT` with `dwell=…s`; no repeated enter/exit while standing on the edge | ☐ |
| T9 | Alert beep throttle | Trigger several alerts quickly | At most one beep per ~2 s | ☐ |
| T10 | Events screen | Events | Latest events listed, newest first; tapping a 📷 row opens the snapshot with boxes drawn | ☐ |
| T11 | Manual correction | Counts → *Correct…*, line, class `person`, IN, `+2` → Apply | Counts increase by 2; Events shows a `MANUAL` row **without** `#-1` | ☐ |
| T12 | New shift | Counts → *New shift* → Start | Counts go to "No counts yet"; Events history is unchanged | ☐ |
| T13 | Delete | Zones → *Delete line / zone* → pick one | Item removed immediately and stays removed after restart | ☐ |
| T14 | Export CSV | Export → *Events CSV* | Share sheet opens; file opens in a spreadsheet/text app; rows match Events | ☐ |
| T15 | Export PDF | Export → *Shift report PDF* | Opens; shows counts, event totals, sessions, alerts, config | ☐ |
| T16 | Export JSON | Export → *Shift report JSON* | Valid JSON with `counts`, `events` | ☐ |
| T17 | Settings persist | Settings → change device name, dwell alert to 5 s → Save; reopen Settings | Values kept after restart | ☐ |
| T18 | Dwell alert | In a non-storage zone, stand still > dwell seconds | `DWELL_ALERT` once | ☐ |
| T19 | Heatmap | Zones → *Show movement heatmap*, move around; *Clear heatmap* | Colour grid follows movement; clears; hide works | ☐ |
| T20 | Orientation | Rotate the tablet portrait ↔ landscape | No crash; boxes stay on objects; lines/zones stay on the same scene spots. **Portrait has never been checked.** | ☐ |
| T21 | Lifecycle | Home, back; screen off/on | Camera resumes, config intact, no crash | ☐ |
| T22 | Sync (optional) | Needs a server; set URL + token; generate events | Stats line shows `Synced`; with Wi-Fi off shows `Offline (will retry)` and catches up later | ☐ |
| T23 | Custom model (optional) | Settings → *Import custom model*, pick `.tflite` then `labels.txt` | App restarts, stats line shows `Custom (imported)`; *Delete custom model* reverts | ☐ |
| T24 | Performance run | 10 min with 3+ people in view | fps stable; `thermal` stays `ok`/`light`; note the stage line at idle, busy and during an event burst | ☐ |
| T25 | Live per-class count | Put 2 keyboards (or 2 of any COCO object) in view, wait 2 s; then remove one; then bring it back; also cover/uncover one briefly | Top-right shows `LIVE  keyboard 2`; after removing one it drops to `keyboard 1` within ~0.5 s; returns to 2 after re-adding; a brief hand-cover does **not** flip the count. Note: objects the model scores below 60 % never start a track and are not counted | ☐ |
| T26 | Switch models | Tap the stats box, pick each model in turn; wait 15 s on the same scene; reopen the picker | Line 2 shows the new model name; detection continues without a restart; the picker lists fps and model ms per model; after an app restart the last choice is kept; no `THREAD MISMATCH` or `failed` line. Track IDs restart at 1 (expected) | ☐ |
| T27 | ANPR on/off | Settings → *Read number plates* → Save | Preview continues; last stats line shows `ANPR: 0 photos …`, not `cannot take photos`. Note fps with it on and off. Turning it off removes the line | ☐ |
| T28 | ANPR reading | Stop a vehicle 3–5 m away, plate visible, 10 s. Repeat with 10 vehicles, incl. two-row truck plates | Plate appears beside the box label; Events has one `PLATE_READ` with a photo per vehicle. Write down correct / wrong / missed | ☐ |
| T29 | ANPR duplicates | Leave one vehicle parked 5 min, walk in front of it a few times | Still one `PLATE_READ` | ☐ |
| T30 | ANPR + session | LOADING zone; truck enters, plate is read, truck leaves for 6 s | `SESSION_END` detail ends with `plate=…` | ☐ |
| T31 | Classes to track | Settings → *Classes to track* → tick `person` → OK → Save | Stats box shows `Filter: only person`; other objects get no box, count or alert; *All classes* restores them; kept after restart | ☐ |
| T32 | Minimum confidence | Same scene as a false detection; set 40, Save | Stats box shows `keep >= 40%`; objects under 40 % disappear at once; real objects stay | ☐ |
| T33 | Collect photos | Settings → *Collect training photos* → *New object* → take 3 photos, *Undo* once, *Auto* and walk around, then stand still | Count goes 3 → 2 → up while moving, stops when still; note the size shown (`Saved 1920x…` = high resolution); no events are logged; *Done* resumes detection | ☐ |
| T34 | Export photos | *Collect training photos* → *Export zip* → Downloads | Zip opens on a PC: one folder per object, photos upright, no boxes on them | ☐ |

## Testing with video (e.g. iPhone clips)

The app only reads the tablet camera, not video files. Until a video-input mode exists, a
reasonable smoke test is to **play the clip on another screen and point the tablet at it**: good for
detection/tracking/counting logic, but it adds screen glare, moiré and perspective error, so do not use it
to judge accuracy. iPhone clips are usually HEVC/`.mov`. **Do not commit videos to this public repository.**

## What to send back

For each failed test: the test number, what happened, and a screenshot. For T0/T24: the stats box.
