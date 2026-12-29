"""Count objects in recorded videos and compare with your own count.

  python video_test.py WORK [name of one video] [--fps 10] [--model model.pt]

Put clips in WORK/videos. The first run writes videos/results/CLIP/frame.jpg; open it in lines.html, draw counting
lines and zones, and save the CLIP.json it gives you next to the clip. The next run then counts, and writes:
  result.mp4    the clip with boxes, lines and running counts
  events.csv    every crossing and zone visit, with its time in the clip
  summary.txt   counted versus expected

Rules are those of the tablet app (AnalyticsEngine.kt): the bottom centre of a box is where the object stands, and all
times come from the video itself, so the same clip always gives the same result however fast the computer is.
"""
import argparse
import csv
import json
import sys
import time
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pipeline

CROSS_DEBOUNCE_MS, ZONE_EXIT_DEBOUNCE_MS, KEEP_LOST_S = 2000, 1000, 4


# ---- counting rules, as in the app -------------------------------------------------------------

def side(a, b, p):
    return (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])


def cross(p1, p2, a, b):
    return (side(a, b, p1) >= 0) != (side(a, b, p2) >= 0) and (side(p1, p2, a) >= 0) != (side(p1, p2, b) >= 0)


def inside(p, poly):
    hit, j = False, len(poly) - 1
    for i in range(len(poly)):
        a, b = poly[i], poly[j]
        if (a[1] > p[1]) != (b[1] > p[1]) and p[0] < (b[0] - a[0]) * (p[1] - a[1]) / (b[1] - a[1]) + a[0]:
            hit = not hit
        j = i
    return hit


class Counter2D:
    """Feeds on tracks [(id, name, (x1, y1, x2, y2))] with fractions of the picture; collects events and counts."""

    def __init__(self, scene):
        self.lines, self.zones = scene.get("lines", []), scene.get("zones", [])
        self.tracks, self.events = {}, []
        self.counts = [{"IN": Counter(), "OUT": Counter()} for _ in self.lines]
        self.stays = [[] for _ in self.zones]
        self.most = [0] * len(self.zones)
        self.visible = Counter()

    def _event(self, ms, kind, tid, name, place, detail):
        self.events.append((ms, kind, tid, name, place, detail))

    def step(self, tracks, ms):
        for name, n in Counter(t[1] for t in tracks).items():
            self.visible[name] = max(self.visible[name], n)
        for tid, name, (x1, _, x2, y2) in tracks:
            t = self.tracks.setdefault(tid, {"n": 0, "at": None, "crossed": {}, "in": {}, "out": {}})
            before, t["at"] = t["at"], ((x1 + x2) / 2, y2)
            t["n"] += 1
            t["name"], t["seen"] = name, ms
            if t["n"] >= 3:
                self._lines(t, tid, name, before, ms)
            if t["n"] >= 2:
                self._zones(t, tid, name, ms)
        live = {t[0] for t in tracks}
        for tid, t in list(self.tracks.items()):         # lost for good: the visit ended when it was last seen
            if tid not in live and ms - t["seen"] > KEEP_LOST_S * 1000:
                self._leave_all(t, tid, t["seen"])
                del self.tracks[tid]                     # a live camera runs for months
        for i in range(len(self.zones)):
            self.most[i] = max(self.most[i], sum(i in self.tracks[tid]["in"] for tid in live))

    def _lines(self, t, tid, name, before, ms):
        for i, ln in enumerate(self.lines):
            if ln.get("object") and ln["object"] != name or not cross(before, t["at"], ln["a"], ln["b"]):
                continue
            if ms - t["crossed"].get(i, -1e9) < CROSS_DEBOUNCE_MS:
                continue
            t["crossed"][i] = ms
            way = "IN" if side(ln["a"], ln["b"], before) < 0 else "OUT"
            self.counts[i][way][name] += 1
            self._event(ms, "line", tid, name, ln["name"], way)

    def _zones(self, t, tid, name, ms):
        for i, z in enumerate(self.zones):
            if inside(t["at"], z["points"]):
                t["out"].pop(i, None)
                if i not in t["in"]:
                    t["in"][i] = ms
                    self._event(ms, "zone", tid, name, z["name"], "enter")
            elif i in t["in"]:
                since = t["out"].setdefault(i, ms)
                if ms - since >= ZONE_EXIT_DEBOUNCE_MS:
                    self._leave(t, tid, i, since)

    def _leave(self, t, tid, i, ms):
        stay = (ms - t["in"].pop(i)) / 1000
        t["out"].pop(i, None)
        self.stays[i].append(stay)
        self._event(ms, "zone", tid, t["name"], self.zones[i]["name"], f"leave after {stay:.1f} s")

    def _leave_all(self, t, tid, ms):
        for i in list(t["in"]):
            self._leave(t, tid, i, t["out"].get(i, ms))

    def finish(self):
        for tid, t in self.tracks.items():
            self._leave_all(t, tid, t["seen"])
        self.events.sort(key=lambda e: e[0])


def clock(ms):
    tenths = round(ms / 100)
    return f"{tenths // 600}:{tenths % 600 / 10:04.1f}"


def summary(name, scene, c, seconds):
    out, ok = [f"{name}: {clock(seconds * 1000)} of video"], True
    for ln, n in zip(scene.get("lines", []), c.counts):
        out += ["", f"Line \"{ln['name']}\"" + (f", counting only: {ln['object']}" if ln.get("object") else "")]
        for way in ("IN", "OUT"):
            total, want = sum(n[way].values()), ln.get("expect_" + way.lower())
            parts = ", ".join(f"{k} {v}" for k, v in sorted(n[way].items()))
            verdict = "" if want is None else "   CORRECT" if want == total else f"   WRONG: you counted {want}"
            ok &= want is None or want == total
            out.append(f"  {way:3s} {total}" + (f"  ({parts})" if parts else "") + verdict)
    for z, stays, most in zip(scene.get("zones", []), c.stays, c.most):
        out += ["", f"Zone \"{z['name']}\"", f"  visits {len(stays)}, most at once {most}, average stay {sum(stays) / len(stays):.1f} s" if stays else "  no visits"]
    out += ["", "Most seen at the same moment: " + (", ".join(f"{k} {v}" for k, v in sorted(c.visible.items())) or "nothing found")]
    return "\n".join(out) + "\n", ok


# ---- video, detection, tracking ----------------------------------------------------------------

def read(path, fps):
    """Yields (time in ms, frame) about `fps` times per second of video, using the video's own timestamps."""
    cap = cv2.VideoCapture(str(path))
    native, i, due, last = cap.get(cv2.CAP_PROP_FPS) or 25, 0, 0.0, -1.0
    try:
        while cap.grab():
            ms = cap.get(cv2.CAP_PROP_POS_MSEC)
            if ms <= last:                                 # some recorders write no usable times
                ms = max(i * 1000 / native, last + 1)
            last, i = ms, i + 1
            if ms + 1 < due:
                continue
            due = max(due + 1000 / fps, ms + 500 / fps)
            ok, frame = cap.retrieve()
            if ok:
                yield ms, frame
    finally:
        cap.release()


class Tracks:
    """ByteTrack with one tracker per object type, so an ID never jumps from a person to a forklift."""

    def __init__(self, names, fps, start):
        from ultralytics.trackers.byte_tracker import BYTETracker
        args = SimpleNamespace(track_high_thresh=min(0.5, start), track_low_thresh=0.1, new_track_thresh=start, match_thresh=0.8,
                               track_buffer=round(KEEP_LOST_S * fps), fuse_score=False)
        self.names = names
        self.by_class = [BYTETracker(args, frame_rate=30) for _ in names]    # 30: the buffer is in analysed frames

    def __call__(self, dets, shape):
        from ultralytics.engine.results import Boxes
        h, w = shape[:2]
        out = []
        for c, tracker in enumerate(self.by_class):
            mine = [[*b, s, 0] for k, s, b in dets if k == c]
            for r in tracker.update(Boxes(np.array(mine, np.float32).reshape(-1, 6), (h, w))):
                x1, y1, x2, y2 = (float(v) for v in r[:4])
                out.append((int(r[4]), self.names[c], (x1 / w, y1 / h, x2 / w, y2 / h)))
        return out


def detector(work, model):
    """(names, function image -> [(class, score, box)], confidence needed to start a track, description)"""
    if not model:
        trained = sorted((work / "models").glob("*/model.pt"))
        model = str(trained[-1]) if trained else None
    if not model:
        objects = pipeline.read_objects()
        return [n for n, _, _ in objects], pipeline.Labeller(objects, work=work), 0.4, "the labelling AI (no trained model yet)"
    from ultralytics import YOLO
    yolo = YOLO(model)

    def detect(img):
        r = yolo.predict(img, conf=0.1, verbose=False)[0].boxes
        return [(int(c), float(s), tuple(map(float, b))) for c, s, b in zip(r.cls, r.conf, r.xyxy)]
    return [yolo.names[i] for i in range(len(yolo.names))], detect, 0.6, f"your model {model}"


def color(i):
    return tuple(int(v) for v in cv2.cvtColor(np.uint8([[[(i * 47) % 180, 210, 255]]]), cv2.COLOR_HSV2BGR)[0, 0])


def text(img, s, x, y, col):
    (w, h), _ = cv2.getTextSize(s, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
    x, y = max(0, min(int(x), img.shape[1] - w - 6)), max(h + 6, int(y))
    cv2.rectangle(img, (x, y - h - 6), (x + w + 6, y + 2), (20, 20, 20), -1)
    cv2.putText(img, s, (x + 3, y - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 1, cv2.LINE_AA)


def paint(frame, tracks, scene, c, ms, stamp=None):
    s = min(1, 1280 / max(frame.shape[:2]))
    img = cv2.resize(frame, (int(frame.shape[1] * s) // 2 * 2, int(frame.shape[0] * s) // 2 * 2))
    h, w = img.shape[:2]
    px = lambda p: (int(p[0] * w), int(p[1] * h))
    for z in scene.get("zones", []):
        cv2.polylines(img, [np.array([px(p) for p in z["points"]])], True, (0, 200, 255), 2)
        text(img, z["name"], *px(z["points"][0]), (0, 200, 255))
    for tid, name, b in tracks:
        cv2.rectangle(img, px(b[:2]), px(b[2:]), color(tid), 2)
        text(img, f"{name} {tid}", px(b)[0], px(b)[1], color(tid))
    for ln, n in zip(scene.get("lines", []), c.counts):
        a, b = px(ln["a"]), px(ln["b"])
        mid, d = np.add(a, b) / 2, np.subtract(b, a)
        tip = mid + np.array([-d[1], d[0]]) / max(1, np.hypot(*d)) * 40
        cv2.line(img, a, b, (80, 255, 80), 3)
        cv2.arrowedLine(img, tuple(int(v) for v in mid), tuple(int(v) for v in tip), (80, 255, 80), 3, tipLength=0.4)
        text(img, f"{ln['name']}: IN {sum(n['IN'].values())}  OUT {sum(n['OUT'].values())}", *a, (80, 255, 80))
    text(img, stamp or clock(ms), 4, h - 6, (255, 255, 255))
    return img


def check_scene(scene, names, file):
    for ln in scene.get("lines", []):
        if ln.get("object") and ln["object"] not in names:
            raise SystemExit(f"{file.name}: line \"{ln['name']}\" counts \"{ln['object']}\", but this model only knows: {', '.join(names)}")
    return scene


def run(video, out, names, detect, start, fps):
    """Processes one clip. Returns (summary, True if every expected count was met, True if there is anything to count)."""
    file = video.with_suffix(".json")
    scene = check_scene(json.loads(file.read_text(encoding="utf-8")) if file.exists() else {}, names, file)
    out.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video))
    fps = min(fps, cap.get(cv2.CAP_PROP_FPS) or fps)        # a 5 fps recording has no 10 frames to analyse
    cap.release()
    tracker, count, writer, ms, began, told = Tracks(names, fps, start), Counter2D(scene), None, 0, time.time(), time.time()
    for n, (ms, frame) in enumerate(read(video, fps)):
        if n == 0:
            cv2.imwrite(str(out / "frame.jpg"), frame)
        tracks = tracker(detect(frame), frame.shape)
        count.step(tracks, ms)
        img = paint(frame, tracks, scene, count, ms)
        if writer is None:
            writer = cv2.VideoWriter(str(out / "result.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (img.shape[1], img.shape[0]))
        writer.write(img)
        if time.time() - told > 10:
            told = time.time()
            print(f"  {clock(ms)} done, {(n + 1) / (told - began):.0f} frames per second", flush=True)
    if writer is None:
        raise ValueError("no frames could be read; is it a complete video?")
    writer.release()
    count.finish()
    with open(out / "events.csv", "w", newline="", encoding="utf-8-sig") as f:
        csv.writer(f).writerows([("time", "type", "track", "object", "place", "what"), *((clock(e[0]), *e[1:]) for e in count.events)])
    s, ok = summary(video.name, scene, count, ms / 1000)
    (out / "summary.txt").write_text(s, encoding="utf-8")
    return s, ok, bool(scene.get("lines") or scene.get("zones"))


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("work", type=Path)
    a.add_argument("name", nargs="?", help="only this video")
    a.add_argument("--fps", type=float, default=10, help="frames analysed per second of video")
    a.add_argument("--model", help="a .pt model; normally the newest one in WORK/models")
    o = a.parse_args()
    folder = o.work / "videos"
    folder.mkdir(parents=True, exist_ok=True)
    clips = sorted(p for p in folder.iterdir() if p.suffix.lower() in pipeline.VIDEOS and (not o.name or o.name in (p.name, p.stem)))
    if not clips:
        raise SystemExit(f"No {'video called ' + o.name if o.name else 'videos'} in {folder}")
    names, detect, start, what = detector(o.work, o.model)
    print(f"Using {what}\nObjects it knows: {', '.join(names[:20])}{' ...' if len(names) > 20 else ''}", flush=True)
    draw = []
    for v in clips:
        print(f"\n{v.name}", flush=True)
        try:
            s, _, counted = run(v, folder / "results" / v.stem, names, detect, start, o.fps)
        except ValueError as e:
            print(f"  ! skipped: {e}")
            continue
        print("\n" + s)
        if not counted:
            draw.append(v)
    print(f"Results are in {folder / 'results'}")
    for v in draw:
        print(f"To count in {v.name}: open results/{v.stem}/frame.jpg in lines.html, draw a line, and save {v.stem}.json next to the video.")


if __name__ == "__main__":
    main()
