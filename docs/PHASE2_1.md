# Phase 2.1 – Video file input and replay testing

| WP | Content | Status |
|---|---|---|
| 1 | Frame, FrameSource, FramePipeline, CameraFrameSource, engine reset | Done, CI green |
| 1.5 | Bulk float conversion | Done, CI green; tablet A/B timing not reported yet |
| 2 | Video decoder, replay source and clock, decoder speed test | Code done. **Stopped at the decision gate: needs tablet numbers** |
| 3 | Isolated replay storage | Not started |
| 4 | UI: source switch, transport bar, fit-mode overlay | Not started |
| 5–8 | Stats, report, expected counts, docs | Not started |

## WP2 design

- **Original timestamps.** `MediaMetadataRetriever` does not say which frame it returned. `AndroidVideoDecoder` therefore
  lists every frame's presentation time with `MediaExtractor` and requests frames by exactly those times.
- **Sampling.** `FrameSampler` picks the first real frame at or after each 100 ms of video time. The choice depends only
  on the file, never on speed or device.
- **Max speed** = no waiting. Each frame must finish on the analysis thread before the next is delivered, so none is dropped.
  Frames the decoder cannot deliver are counted (`failed`), not hidden.
- **Threads.** Decoding has its own thread; the detector, tracker and analytics stay on the analysis thread.
- **Isolation.** Replay is not reachable from the UI yet. The speed test only calls the detector: it writes no events,
  counts, snapshots or sync data.

## Decision gate (fill in from the tablet)

Settings → *Video decoder speed test* → pick a video. Screenshot the result.
Pass = retriever median ≤ 100 ms with 0 failed frames, and the first frame is upright.

| Video | Codec / size | Retriever median / p95 | MediaCodec per frame | Upright? | Gate |
|---|---|---|---|---|---|
| | | | | | |
