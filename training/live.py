"""Watches live cameras: counts, alerts, camera health and truck loading, with a dashboard on this computer.

  python live.py WORK [--port 8090]

  WORK/cameras/cameras.txt     one camera per line:  name = rtsp://user:password@address/stream   (or a video file)
  WORK/cameras/settings.txt    everything else, explained in the file
  WORK/cameras/NAME.json       lines and zones, drawn on the dashboard
  WORK/cameras/events.db       every event; pictures/ has the pictures
  WORK/orders/                 optional: dispatch orders (.xlsx or .csv) for the truck loading check

Nothing leaves this computer unless a server address is filled in, and pictures never do.
"""
import argparse
import csv
import datetime as dt
import io
import json
import os
import queue
import re
import shutil
import sqlite3
import sys
import threading
import time
import urllib.parse
import urllib.request
from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp")
os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")
os.environ.setdefault("OPENCV_FFMPEG_LOGLEVEL", "-8")          # its messages can contain camera passwords
import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import live_rules as rules
import loading
import pipeline
import second_look
import stock_check
import video_test as vt

OFFLINE_S = 15
ALERTS = {"RESTRICTED_ALERT", "FORKLIFT_NEAR", "BLOCKED_ALERT", "CAMERA_OFFLINE", "CAMERA_DARK", "CAMERA_COVERED", "CAMERA_MOVED", "CAMERA_FROZEN", "LOADING_MISMATCH"}
CAMERAS_TXT = """# One camera per line:   name = address
# The address is in the camera's or recorder's manual, usually like this (channel 1, main stream):
#   Gate = rtsp://user:password@192.168.1.64:554/Streaming/Channels/101
# If the password contains @ : / # ? or %, write it as %40 %3A %2F %23 %3F %25.
# To try it without a camera, use a video file. It is played again and again:
#   Test = videos/clip.mp4
"""
SETTINGS = {
    "fps": (5, "Pictures per second to analyse on each camera"),
    "model": ("", "A .pt model. Empty = your newest trained model, or the labelling AI if there is none"),
    "near_m": (2.0, "Warn when a person is closer than this many metres (estimated) to a moving forklift"),
    "clear_s": (60, "Seconds something may stand in a 'keep clear' zone"),
    "plates": ("", "Cameras that read number plates, with commas between them, for example: Gate, Dock 1"),
    "blur_people": ("yes", "Blur the upper part of every detected person in saved pictures: yes or no"),
    "keep_days": (30, "Events and pictures older than this are deleted"),
    "keep_gb": (10.0, "The oldest pictures are deleted when they take more space than this"),
    "second_look": ("", "A second AI checks alert pictures. Fill in: qwen3-vl:4b-instruct   (first run: bash training/server.sh second-look)"),
    "device": ("laptop-1", "Name of this computer in your own system"),
    "server": ("", "Send events (no pictures) to your own system, for example: https://your-host/api/vision/events"),
    "token": ("", "The API token of that system"),
}


def pairs(path):
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        if line.strip() and not line.lstrip().startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            yield k.strip(), v.strip()


def private(path, text):
    """Writes a file that only this user can read, because it may hold passwords."""
    with open(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "w", encoding="utf-8") as f:
        f.write(text)


def read_settings(folder):
    file = folder / "settings.txt"
    if not file.exists():
        private(file, "\n\n".join(f"# {why}\n{k} = {v}" for k, (v, why) in SETTINGS.items()) + "\n")
    given, out = dict(pairs(file)), {}
    for k, (default, _) in SETTINGS.items():
        v = given.get(k, "")
        try:
            out[k] = type(default)(v) if v or isinstance(default, str) else default
        except ValueError:
            raise SystemExit(f"settings.txt: '{k} = {v}' should be a number.")
    out["fps"] = min(30, max(1, out["fps"]))
    return out


def read_cameras(work):
    file = work / "cameras/cameras.txt"
    if not file.exists():
        private(file, CAMERAS_TXT)
    out = {}
    for name, address in pairs(file):
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9 -]{0,39}", name):
            raise SystemExit(f"cameras.txt: use only letters, digits, spaces and - in the name '{name}'.")
        if pipeline.safe(name).lower() in (pipeline.safe(n).lower() for n in out):
            raise SystemExit(f"cameras.txt: the name '{name}' is used twice.")
        if "://" not in address:
            path = next((p for p in (work / address, Path(address)) if p.is_file()), None)
            if not path:
                raise SystemExit(f"cameras.txt: {name} is neither a camera address (rtsp://...) nor a video in {work}.")
            address = str(path)
        out[name] = address
    return out


# ---- camera --------------------------------------------------------------------------------------

class Reader(threading.Thread):
    """Keeps only the newest picture of one camera, and connects again by itself when it drops."""

    def __init__(self, address, fps):
        super().__init__(daemon=True)
        self.address, self.gap = address, 0.9 / fps
        self.frame, self.at, self.stop, self.lock = None, 0.0, threading.Event(), threading.Lock()

    def take(self):
        with self.lock:
            f, self.frame = self.frame, None
            return f, self.at

    def run(self):
        wait = 2
        while not self.stop.is_set():
            began = time.time()
            try:
                self.play()
            except cv2.error:
                pass
            wait = 2 if time.time() - began > 60 else min(60, wait * 2)
            if "://" in self.address:
                self.stop.wait(wait)

    def play(self):
        live = "://" in self.address
        cap = cv2.VideoCapture(self.address, cv2.CAP_FFMPEG, [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 10_000, cv2.CAP_PROP_READ_TIMEOUT_MSEC, 10_000]) if live else cv2.VideoCapture(self.address)
        try:
            began, last = time.time(), 0.0
            if not cap.isOpened():
                self.stop.wait(1)
            while not self.stop.is_set() and cap.grab():
                if not live:                                       # a file plays at its own speed
                    self.stop.wait(max(0, began + cap.get(cv2.CAP_PROP_POS_MSEC) / 1000 - time.time()))
                now = time.time()
                if now - last < self.gap:
                    continue
                ok, frame = cap.retrieve()
                if ok:
                    last = now
                    with self.lock:
                        self.frame, self.at = frame, now
        finally:
            cap.release()


# ---- events --------------------------------------------------------------------------------------

class Store:
    def __init__(self, folder):
        self.folder, self.lock = folder, threading.RLock()
        (folder / "pictures").mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(folder / "events.db", check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        with self.lock, self.db:
            self.db.execute("PRAGMA journal_mode=WAL")
            self.db.execute("CREATE TABLE IF NOT EXISTS events(id INTEGER PRIMARY KEY AUTOINCREMENT, ts INTEGER, camera TEXT, type TEXT, track INTEGER, label TEXT, source TEXT, detail TEXT, "
                            "picture TEXT, second TEXT, synced INTEGER DEFAULT 0)")
            self.db.execute("CREATE INDEX IF NOT EXISTS by_time ON events(ts)")
            self.db.execute("CREATE TABLE IF NOT EXISTS loads(id INTEGER PRIMARY KEY AUTOINCREMENT, camera TEXT, bay TEXT, start INTEGER, end INTEGER, plate TEXT, goods TEXT, verdict TEXT, detail TEXT, picture TEXT)")

    def rows(self, sql, *args):
        with self.lock:
            return [dict(r) for r in self.db.execute(sql, args)]

    def change(self, sql, *args):
        with self.lock, self.db:
            return self.db.execute(sql, args).lastrowid

    def add(self, ts, camera, kind, track=None, label="", source="", detail="", picture=None):
        name = None
        if picture is not None:
            name = f"{dt.datetime.fromtimestamp(ts / 1000):%Y%m%d-%H%M%S}-{int(ts) % 1000:03d}-{pipeline.safe(camera)}-{kind.lower()}.jpg"
            ok, jpg = cv2.imencode(".jpg", picture, [cv2.IMWRITE_JPEG_QUALITY, 80])
            (self.folder / "pictures" / name).write_bytes(jpg.tobytes())
        return self.change("INSERT INTO events(ts, camera, type, track, label, source, detail, picture) VALUES(?,?,?,?,?,?,?,?)", int(ts), camera, kind, track, label, source, detail, name)

    def tidy(self, days, gb, now):
        old = int(now - days * 86_400_000)
        self.change("DELETE FROM events WHERE ts < ?", old)
        self.change("DELETE FROM loads WHERE start < ?", old)
        files = sorted((p.stat().st_mtime, p.stat().st_size, p) for p in (self.folder / "pictures").glob("*.jpg"))
        size = sum(f[1] for f in files)
        for t, s, p in files:
            if t * 1000 < old or size > gb * 1e9:
                p.unlink(missing_ok=True)
                size -= s


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *a):                                # a redirect could carry the token to another address
        return None


def sync(store, s):
    """Sends waiting events to the user's own system, in the format of the tablet app. Returns a status text."""
    opener = urllib.request.build_opener(NoRedirect)
    while rows := store.rows("SELECT * FROM events WHERE synced = 0 ORDER BY id LIMIT 100"):
        events = [{"event_uid": f"{s['device']}-{r['ts']}-{r['id']}", "ts": r["ts"], "type": r["type"], "track_id": r["track"], "label": r["label"] or None, "source": f"{r['camera']}: {r['source']}" if r["source"] else r["camera"],
                   "detail": r["detail"] or None, "delta": 1, "snapshot": r["picture"]} for r in rows]
        req = urllib.request.Request(s["server"], json.dumps({"device": s["device"], "events": events}).encode(), {"Content-Type": "application/json", "Accept": "application/json", "Authorization": f"Bearer {s['token']}"})
        try:
            opener.open(req, timeout=15).close()
        except urllib.error.HTTPError as e:
            return f"your system answered with error {e.code}; trying again later"
        except (OSError, ValueError):
            return "your system cannot be reached; trying again later"
        store.change(f"UPDATE events SET synced = 1 WHERE id IN ({','.join(str(r['id']) for r in rows)})")
    return "all events sent"


# ---- one camera ----------------------------------------------------------------------------------

class Camera:
    def __init__(self, name, address, folder, tracker, settings):
        self.name, self.folder, self.tracker, self.s = name, folder, tracker, settings
        self.key = pipeline.safe(name)
        self.reader = Reader(address, settings["fps"])
        view = folder / f"{self.key}.view.png"
        ref = cv2.imread(str(view), cv2.IMREAD_GRAYSCALE) if view.exists() else None
        self.health = rules.Health(ref)
        self.near = rules.Near(settings["near_m"])
        self.votes = loading.Votes()
        self.lock = threading.Lock()
        self.frame, self.tracks, self.at, self.due, self.checked, self.judged = None, [], 0.0, 0.0, 0.0, 0.0
        self.started, self.online, self.speed = time.time(), None, 0.0
        self.scene_time = None
        self.load_scene()

    def load_scene(self):
        file = self.folder / f"{self.key}.json"
        t = file.stat().st_mtime_ns if file.exists() else 0
        if t == self.scene_time:
            return
        self.scene_time = t
        try:
            scene = json.loads(file.read_text(encoding="utf-8")) if t else {}
        except ValueError:
            scene = {}
        with self.lock:
            self.scene = scene
            self.counter = vt.Counter2D(scene)
            self.areas = rules.Areas(scene.get("zones", []), self.s["clear_s"])
            self.bays = rules.Bays(scene.get("zones", []))

    def forget_tracks(self):
        """After a gap the old positions mean nothing. The trackers are kept: making new ones would restart the IDs of all cameras."""
        for t in self.tracker.by_class:
            t.tracked_stracks, t.lost_stracks, t.removed_stracks = [], [], []

    def picture(self, blur):
        with self.lock:
            if self.frame is None:
                return None
            f = blurred(self.frame, self.tracks) if blur else self.frame
            return vt.paint(f, self.tracks, self.scene, self.counter, 0, time.strftime("%d-%m-%Y %H:%M:%S", time.localtime(self.at)))


def blurred(frame, tracks):
    """Hides the faces of the people that were detected."""
    out, (h, w) = frame.copy(), frame.shape[:2]
    for _, name, (x1, y1, x2, y2) in tracks:
        if name == "person":
            a, b, c, d = max(0, int(x1 * w)), max(0, int(y1 * h)), int(x2 * w), int((y1 + 0.3 * (y2 - y1)) * h)
            if c - a > 2 and d - b > 2:
                part = out[b:d, a:c]
                out[b:d, a:c] = cv2.resize(cv2.resize(part, (max(1, (c - a) // max(4, (c - a) // 5)), max(1, (d - b) // max(4, (c - a) // 5))), interpolation=cv2.INTER_AREA), (part.shape[1], part.shape[0]))
    return out


# ---- everything together -------------------------------------------------------------------------

class Live:
    def __init__(self, work, names, detect, tracker, settings, cameras, ocr=None):
        self.work, self.names, self.detect, self.s = work, names, detect, settings
        self.store = Store(work / "cameras")
        self.cams = {n: Camera(n, a, work / "cameras", tracker(), settings) for n, a in cameras.items()}
        plates = {p.strip().lower() for p in settings["plates"].split(",") if p.strip()}
        unknown = plates - {n.lower() for n in self.cams}
        if unknown:
            raise SystemExit(f"settings.txt: plates names a camera that is not in cameras.txt: {', '.join(unknown)}")
        self.plate_cams = {n for n in self.cams if n.lower() in plates}
        self.ocr, self.to_read, self.reading = ocr, queue.Queue(maxsize=1), None
        self.to_ask = queue.Queue(maxsize=50)
        self.orders, self.orders_mark, self.order_problem = [], None, ""
        self.sync_status = "off"
        self.stopping = threading.Event()
        self.plates_seen = []                          # (time, plate, camera), newest last

    # -- events
    def event(self, cam, ms, kind, track=None, label="", source="", detail="", picture=True):
        img = cam.picture(self.s["blur_people"].lower() != "no") if picture is True else picture
        n = self.store.add(ms, cam.name, kind, track, label, source, detail, img)
        if kind in ALERTS:
            print(f"{time.strftime('%H:%M:%S')}  ALERT  {cam.name}: {kind.replace('_', ' ').lower()} {source} {detail}".rstrip(), flush=True)
        if self.s["second_look"] and kind in second_look.ASK:
            clear = cam.picture(False)                 # not blurred, and only in memory
            try:
                self.to_ask.put_nowait((n, kind, detail, cv2.imencode(".jpg", clear)[1].tobytes()))
            except queue.Full:
                pass
        return n

    # -- pictures of one camera
    def process(self, cam, frame, at):
        ms = at * 1000
        if at - cam.at > vt.KEEP_LOST_S and cam.at:
            cam.forget_tracks()
        tracks = cam.tracker(self.detect(frame), frame.shape)
        h, w = frame.shape[:2]
        with cam.lock:
            cam.speed = 0.9 * cam.speed + 0.1 / max(0.02, at - cam.at) if cam.at else 0
            cam.frame, cam.tracks, cam.at = frame, tracks, at
            cam.counter.step(tracks, ms)
            events, cam.counter.events = cam.counter.events, []
            alerts = cam.areas.step(cam.counter, events, ms)
            bays = cam.bays.step(cam.counter, events, ms)
            for s in cam.bays.open.values():               # keep the plate: the truck's track is gone before the visit ends
                s["plate"] = s.get("plate") or next((cam.votes.plate[t] for t in list(s["trucks"]) if t in cam.votes.plate), None)
        for _, kind, tid, name, place, what in events:
            if kind == "line":
                self.event(cam, ms, "LINE_CROSS", tid, name, place, what)
            else:
                self.event(cam, ms, "ZONE_ENTER" if what == "enter" else "ZONE_EXIT", tid, name, place, what, picture=None)
        for kind, tid, name, place, detail in alerts:
            self.event(cam, ms, kind, tid, name, place, detail)
        for p, f, d in cam.near.step(tracks, ms, w / h):
            self.event(cam, ms, "FORKLIFT_NEAR", p, "person", f"forklift {f}", f"person about {d:.1f} m from a moving forklift")
        for what, s in bays:
            self.load(cam, what, s, ms)
        if cam.name in self.plate_cams:
            self.plate_photo(cam, frame, tracks)

    # -- number plates
    def plate_photo(self, cam, frame, tracks):
        """Hands the largest vehicle without a plate to the reader, one at a time."""
        cam.votes.forget({t[0] for t in tracks} | set(cam.counter.tracks))
        if self.to_read.full() or self.reading:
            return
        h, w = frame.shape[:2]
        area = lambda b: (b[2] - b[0]) * (b[3] - b[1])
        # A plate that cannot be read is tried less often, so it does not keep the reader from the others.
        todo = [(cam.votes.tries[tid] // 15, -area(b), tid, b) for tid, n, b in tracks if n in rules.VEHICLES and tid not in cam.votes.plate and area(b) > 0.02]
        if todo:
            _, _, tid, b = min(todo, key=lambda t: t[:3])
            crop = frame[int(b[1] * h):int(b[3] * h) + 1, int(b[0] * w):int(b[2] * w) + 1].copy()
            self.to_read.put((cam, tid, crop))

    def read_plates(self):
        while not self.stopping.is_set():
            try:
                self.reading = self.to_read.get(timeout=0.5)
            except queue.Empty:
                continue
            cam, tid, crop = self.reading
            try:
                s = min(2.0, 1280 / max(crop.shape[:2]))
                plate = loading.find_plate(self.ocr(cv2.resize(crop, None, fx=s, fy=s, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)))
                if (p := cam.votes.add(tid, plate)):
                    now = time.time()
                    if not any(q == p and n == cam.name and now - t < 120 for t, q, n in self.plates_seen):       # the same parked truck
                        name = next((t["name"] for i, t in list(cam.counter.tracks.items()) if i == tid), "truck")
                        self.event(cam, now * 1000, "PLATE_READ", tid, name, "", p, picture=crop)
                    self.plates_seen = [e for e in self.plates_seen if now - e[0] < 7200 and e[1:] != (p, cam.name)] + [(now, p, cam.name)]
            except Exception as e:
                print(f"! {cam.name}: a number plate could not be read ({type(e).__name__}: {e})", flush=True)
            finally:
                self.reading = None

    # -- loading
    def read_orders(self):
        file = stock_check.newest_list(self.work / "orders")
        mark = file and (file.name, file.stat().st_mtime_ns)
        if mark == self.orders_mark:
            return
        self.orders_mark = mark
        try:
            self.orders, self.order_problem = loading.read_orders(file) if file else [], ""
        except Exception as e:                         # half copied, open in Excel, wrong columns
            self.orders, self.order_problem = [], str(e)
        print(f"Orders: {self.order_problem or str(len(self.orders)) + ' lines'}", flush=True)

    def load(self, cam, what, s, ms):
        if what == "start":
            s["row"] = self.store.change("INSERT INTO loads(camera, bay, start, goods, verdict) VALUES(?,?,?,'{}','LOADING')", cam.name, s["bay"], int(s["start"]))
            self.event(cam, ms, "SESSION_START", s["track"], "truck", s["bay"], "truck arrived")
            return
        plate = s.get("plate")
        goods = {k: s["in"][k] - s["out"][k] for k in s["in"] | s["out"]}
        today = Counter(goods)
        if plate:                                      # one order may be loaded in several visits to the bay
            for r in self.store.rows("SELECT goods FROM loads WHERE plate = ? AND start >= ? AND id != ?", plate, int(loading.day_start(dt.datetime.fromtimestamp(ms / 1000))), s["row"]):
                today.update(json.loads(r["goods"]))
        self.read_orders()
        verdict, text = loading.verdict(plate, today, self.orders, self.names, dt.datetime.fromtimestamp(ms / 1000).date(), bool(cam.scene.get("lines")))
        if verdict == "PLATE NOT READ" and self.plates_seen:
            text += "; plates seen in the last 2 hours: " + ", ".join(dict.fromkeys(p for _, p, _ in reversed(self.plates_seen)))
        elif verdict == "NO ORDER" and self.order_problem:
            text += f"; {self.order_problem}"
        fmt = lambda c: ",".join(f"{k}:{v}" for k, v in sorted(c.items())) or "-"
        detail = f"duration={round((s['end'] - s['start']) / 1000)}s; in={fmt(s['in'])}; out={fmt(s['out'])}" + (f"; plate={plate}" if plate else "")
        self.event(cam, ms, "SESSION_END", s["track"], "truck", s["bay"], detail)
        if verdict in ("SHORT", "EXTRA"):
            self.event(cam, ms, "LOADING_MISMATCH", s["track"], "truck", s["bay"], text)
        picture = self.store.rows("SELECT picture FROM events WHERE camera = ? AND type = 'LINE_CROSS' AND ts BETWEEN ? AND ? ORDER BY id DESC LIMIT 1", cam.name, int(s["start"]), int(ms))
        self.store.change("UPDATE loads SET end=?, plate=?, goods=?, verdict=?, detail=?, picture=? WHERE id=?", int(s["end"]), plate, json.dumps(goods), verdict, text, picture[0]["picture"] if picture else None, s["row"])

    # -- camera health
    def check(self, cam, now):
        if cam.at > cam.judged:
            cam.judged, frame = cam.at, cam.frame
            had = cam.health.reference is not None
            for problem, began in cam.health.step(rules.Health.small(frame), now * 1000):
                kind = f"CAMERA_{problem.upper()}"
                self.event(cam, now * 1000, kind if began else "CAMERA_OK", source="", detail="" if began else f"no longer {problem}")
            if not had and cam.health.reference is not None:
                cv2.imwrite(str(cam.folder / f"{cam.key}.view.png"), cam.health.reference)
        online = now - cam.at < OFFLINE_S
        if not online and cam.online is None and now - cam.started < 2 * OFFLINE_S:
            return                                     # still connecting for the first time
        if online != cam.online:
            if not online:
                self.event(cam, now * 1000, "CAMERA_OFFLINE", detail="no picture. Check its power, network, address and password", picture=None)
            elif cam.online is False:
                self.event(cam, now * 1000, "CAMERA_OK", detail="the camera is back")
            cam.online = online

    # -- threads
    def ask_second(self):
        while not self.stopping.is_set():
            try:
                n, kind, detail, jpg = self.to_ask.get(timeout=0.5)
            except queue.Empty:
                continue
            try:
                answer = ": ".join(second_look.ask(jpg, kind, detail, self.s["second_look"]))
            except Exception as e:
                answer = f"not available ({type(e).__name__})"
            self.store.change("UPDATE events SET second = ? WHERE id = ?", answer, n)

    def housekeeping(self):
        tidied = 0
        while not self.stopping.wait(5):
            try:
                self.read_orders()
                for cam in self.cams.values():
                    cam.load_scene()
                if self.s["server"]:
                    self.sync_status = sync(self.store, self.s)
                (self.work / "cameras/summary.txt").write_text(self.summary(), encoding="utf-8")
                if time.time() - tidied > 3600:
                    tidied = time.time()
                    self.store.tidy(self.s["keep_days"], self.s["keep_gb"], tidied * 1000)
            except Exception as e:
                print(f"! {type(e).__name__}: {e}", flush=True)

    def summary(self):
        """Numbers only, for the report: no camera names, plates or places."""
        rows = self.store.rows("SELECT type, COUNT(*) n FROM events WHERE ts > ? GROUP BY type ORDER BY type", int((time.time() - 86400) * 1000))
        loads = self.store.rows("SELECT verdict, COUNT(*) n FROM loads WHERE start > ? GROUP BY verdict", int((time.time() - 86400) * 1000))
        second = Counter((r["second"] or "").split(":")[0] for r in self.store.rows("SELECT second FROM events WHERE second IS NOT NULL AND ts > ?", int((time.time() - 86400) * 1000)))
        return "\n".join([f"  Cameras: {len(self.cams)}, working: {sum(c.online is True and not c.health.problems for c in self.cams.values())}",
                          "  Pictures per second: " + ", ".join(f"{c.speed:.1f}" for c in self.cams.values()),
                          "  Events in 24 hours: " + (", ".join(f"{r['type'].lower()} {r['n']}" for r in rows) or "none"),
                          *(["  Trucks: " + ", ".join(f"{r['verdict'].lower()} {r['n']}" for r in loads)] if loads else []),
                          *(["  Second look: " + ", ".join(f"{k} {n}" for k, n in second.items())] if second else [])]) + "\n"

    def run(self):
        for work in (self.housekeeping, *([self.read_plates] if self.plate_cams else []), *([self.ask_second] if self.s["second_look"] else [])):
            threading.Thread(target=work, daemon=True).start()
        for cam in self.cams.values():
            cam.reader.start()
        self.store.change("UPDATE loads SET verdict = 'INTERRUPTED' WHERE verdict = 'LOADING'")
        failed = {}
        while not self.stopping.is_set():
            idle = True
            for cam in self.cams.values():
                now, frame, at = time.time(), None, 0
                try:
                    if now >= cam.due:
                        frame, at = cam.reader.take()
                        if frame is not None:
                            idle = False
                            cam.due = max(cam.due + 1 / self.s["fps"], now)
                            self.process(cam, frame, at)
                    if now - cam.checked >= 1:
                        cam.checked = now
                        self.check(cam, now)
                except Exception as e:                 # one camera's trouble must not stop the others
                    if now - failed.get(cam.name, 0) > 60:
                        failed[cam.name] = now
                        print(f"! {cam.name}: {type(e).__name__}: {e}", flush=True)
            if idle:
                time.sleep(0.01)

    def close(self):
        self.stopping.set()
        for cam in self.cams.values():
            cam.reader.stop.set()

    # -- for the dashboard
    def status(self):
        today = int(loading.day_start())
        counts = self.store.rows("SELECT camera, source, label, detail way, COUNT(*) n FROM events WHERE type='LINE_CROSS' AND ts >= ? GROUP BY camera, source, label, detail ORDER BY source, label", today)
        alerts = {r["camera"]: r["n"] for r in self.store.rows(f"SELECT camera, COUNT(*) n FROM events WHERE ts >= ? AND type IN ({','.join('?' * len(ALERTS))}) GROUP BY camera", today, *ALERTS)}
        cams = []
        for c in self.cams.values():
            seen = Counter(t[1] for t in c.tracks) if c.online else {}
            cams.append({"name": c.name, "online": c.online, "problems": sorted(c.health.problems), "fps": round(c.speed, 1), "seen": dict(seen), "alerts": alerts.get(c.name, 0),
                         "drawn": len(c.scene.get("lines", [])) + len(c.scene.get("zones", [])), "counts": [r for r in counts if r["camera"] == c.name]})
        return {"cameras": cams, "sync": self.sync_status, "orders": self.order_problem or f"{len(self.orders)} order lines", "second": bool(self.s["second_look"])}


def allowed_scene(j):
    """Only the known fields of lines and zones, with sensible values."""
    pt = lambda p: [min(1.0, max(0.0, float(p[0]))), min(1.0, max(0.0, float(p[1])))]
    name = lambda o: str(o.get("name", ""))[:60] or "Unnamed"
    obj = lambda o: str(o.get("object") or "")[:60]
    return {"lines": [{"name": name(o), "a": pt(o["a"]), "b": pt(o["b"]), "object": obj(o), "expect_in": None, "expect_out": None} for o in j.get("lines", [])[:50]],
            "zones": [{"name": name(o), "points": [pt(p) for p in o["points"][:50]], "type": o.get("type") if o.get("type") in ("restricted", "clear", "bay") else "", "object": obj(o)} for o in j.get("zones", [])[:50] if len(o["points"]) >= 3]}


def handler(live, port):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *a):
            pass

        def reply(self, body, kind="application/json", code=200, **headers):
            body = json.dumps(body).encode() if kind == "application/json" else body.encode() if isinstance(body, str) else body
            self.send_response(code)
            for k, v in {"Content-Type": kind, "Content-Length": len(body), "Cache-Control": "no-store", "X-Content-Type-Options": "nosniff", "X-Frame-Options": "DENY", "Referrer-Policy": "no-referrer", **headers}.items():
                self.send_header(k.replace("_", "-"), str(v))
            self.end_headers()
            self.wfile.write(body)

        def here(self):
            """Only pages of this dashboard may talk to it, not any website open in the same browser."""
            hosts = (f"localhost:{port}", f"127.0.0.1:{port}")
            ok = self.headers.get("Host") in hosts and (self.command == "GET" or self.headers.get("Origin") in [f"http://{h}" for h in hosts])
            if not ok:
                self.close_connection = True
                self.reply({"error": "open the dashboard at http://localhost"}, code=403)
            return ok

        def camera(self, name):
            return live.cams.get(name.removesuffix(".jpg"))

        def do_GET(self):
            if not self.here():
                return
            url = urllib.parse.urlsplit(self.path)
            q = {k: v[0] for k, v in urllib.parse.parse_qs(url.query).items()}
            what, _, rest = urllib.parse.unquote(url.path).lstrip("/").partition("/")
            blur = live.s["blur_people"].lower() != "no"
            if what in ("", "lines") and not rest:
                return self.reply((HERE / ("lines.html" if what else "live.html")).read_bytes(), "text/html; charset=utf-8")
            if what == "status":
                return self.reply(live.status())
            if what == "loads":
                return self.reply(live.store.rows("SELECT * FROM loads ORDER BY id DESC LIMIT 100"))
            if what in ("events", "events.csv"):
                return self.events(q, what.endswith("csv"))
            if what in ("live", "frame") and (cam := self.camera(rest)):
                img = cam.picture(blur) if what == "live" else cam.frame
                if img is not None:
                    return self.reply(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes(), "image/jpeg")
            if what == "scene" and (cam := self.camera(rest)):
                return self.reply({**cam.scene, "objects": live.names})
            if what == "picture" and re.fullmatch(r"[\w-]+\.jpg", rest) and (p := live.store.folder / "pictures" / rest).is_file():
                return self.reply(p.read_bytes(), "image/jpeg")
            self.reply({"error": "not found"}, code=404)

        def events(self, q, table):
            where, args = ["1"], []
            for field in ("camera", "type"):
                if q.get(field):
                    where.append(f"{field} = ?")
                    args.append(q[field])
            if q.get("alerts"):
                where.append(f"type IN ({','.join('?' * len(ALERTS))})")
                args += ALERTS
            if q.get("text"):
                where.append("(label || ' ' || source || ' ' || detail) LIKE ? ESCAPE '\\'")
                args.append("%" + re.sub(r"([%_\\])", r"\\\1", q["text"]) + "%")
            try:
                if q.get("day"):
                    d = dt.datetime.strptime(q["day"], "%Y-%m-%d")
                    where.append("ts >= ? AND ts < ?")
                    args += [int(d.timestamp() * 1000), int((d + dt.timedelta(days=1)).timestamp() * 1000)]
                if q.get("before"):
                    where.append("id < ?")
                    args.append(int(q["before"]))
            except ValueError:
                return self.reply({"error": "not a valid date"}, code=400)
            rows = live.store.rows(f"SELECT id, ts, camera, type, track, label, source, detail, picture, second FROM events WHERE {' AND '.join(where)} ORDER BY id DESC LIMIT {100_000 if table else 60}", *args)
            if not table:
                return self.reply(rows)
            f = io.StringIO()
            safe = lambda v: "'" + v if isinstance(v, str) and v[:1] in "=+-@" and v else v              # never a formula in Excel
            csv.writer(f).writerows([("time", "camera", "event", "track", "object", "place", "what", "second look", "picture"), *([dt.datetime.fromtimestamp(r["ts"] / 1000).strftime("%Y-%m-%d %H:%M:%S")] + [safe(r[k]) for k in ("camera", "type", "track", "label", "source", "detail", "second", "picture")] for r in rows)])
            self.reply("\ufeff" + f.getvalue(), "text/csv; charset=utf-8", Content_Disposition='attachment; filename="events.csv"')

        def do_POST(self):
            if not self.here():
                return
            what, _, rest = urllib.parse.unquote(self.path).lstrip("/").partition("/")
            size, cam = int(self.headers.get("Content-Length") or 0), self.camera(rest)
            if size > 200_000 or not cam:
                self.close_connection = True
                return self.reply({"error": "not found"}, code=404)
            body = self.rfile.read(size)
            if what == "scene":
                try:
                    scene = allowed_scene(json.loads(body))
                except (ValueError, TypeError, KeyError, IndexError, AttributeError):
                    return self.reply({"error": "not a valid drawing"}, code=400)
                file = cam.folder / f"{cam.key}.json"
                file.with_suffix(".new").write_text(json.dumps(scene, indent=1), encoding="utf-8")
                file.with_suffix(".new").replace(file)
                cam.load_scene()
                return self.reply({"ok": True})
            if what == "view":                         # "the camera is meant to look like this now"
                (cam.folder / f"{cam.key}.view.png").unlink(missing_ok=True)
                cam.health = rules.Health()
                return self.reply({"ok": True})
            self.reply({"error": "not found"}, code=404)
    return Handler


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("work", type=Path)
    a.add_argument("--port", type=int, default=8090)
    o = a.parse_args()
    folder = o.work / "cameras"
    for f in (folder, o.work / "orders"):
        f.mkdir(parents=True, exist_ok=True)
    settings, cameras = read_settings(folder), read_cameras(o.work)
    if not cameras:
        raise SystemExit(f"Add your cameras first: open {folder / 'cameras.txt'} and write one per line, for example\n  Gate = rtsp://user:password@192.168.1.64:554/Streaming/Channels/101")
    ocr = None
    if settings["plates"]:
        from tag_reader import Reader as Text
        ocr = Text().lines
    names, detect, start, what = vt.detector(o.work, settings["model"] or None)
    live = Live(o.work, names, detect, lambda: vt.Tracks(names, settings["fps"], start), settings, cameras, ocr)
    try:
        server = ThreadingHTTPServer(("127.0.0.1", o.port), handler(live, o.port))
    except OSError:
        raise SystemExit(f"Port {o.port} is in use. Is this program already running in another window?")
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    print(f"Using {what}\nWatching: {', '.join(cameras)}\nDashboard: http://localhost:{o.port}\nPress Ctrl+C to stop.", flush=True)
    if settings["server"].startswith("http://"):
        print("! The server address starts with http://, so the token travels unprotected. Use https:// outside your own network.", flush=True)
    try:
        live.run()
    except KeyboardInterrupt:
        print("Stopped.")
    finally:
        live.close()


if __name__ == "__main__":
    main()
