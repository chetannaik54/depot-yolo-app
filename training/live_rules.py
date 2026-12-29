"""Rules for live cameras: camera health, forklift near a person, blocked areas, loading bays.

Everything here is plain arithmetic on boxes and times, so it can be tested without a camera or a GPU.
Tracks are [(id, name, (x1, y1, x2, y2))] with fractions of the picture; times are milliseconds.
"""
from collections import Counter, deque

import cv2
import numpy as np

FORKLIFTS = {"forklift", "reach truck", "stacker"}
TRUCKS = {"truck", "tractor trolley"}
VEHICLES = TRUCKS | {"car", "bus", "two-wheeler", "motorcycle", "bicycle"}
NOT_GOODS = VEHICLES | FORKLIFTS | {"person", "pallet jack", "hand trolley"}


class Health:
    """Notices a dark, covered, moved or frozen camera. A problem must last a while before it is reported."""
    HOLD = {"dark": 10_000, "covered": 10_000, "moved": 60_000, "frozen": 60_000}
    CLEAR = 5_000

    def __init__(self, reference=None):
        self.reference = reference                 # small grey picture of the right view
        self.problems, self.since, self.fine = set(), {}, {}
        self.last = None

    @staticmethod
    def small(frame):
        return cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (320, 180), interpolation=cv2.INTER_AREA)

    @staticmethod
    def edges(grey):
        g = cv2.GaussianBlur(grey, (5, 5), 0).astype(np.float32)
        return cv2.magnitude(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1))

    def in_place(self, grey):
        """How many parts of the picture still show what they showed, or None if there is too little to compare.
        Looking at parts means that a truck filling half the view does not count as a moved camera."""
        ref, now = self.edges(self.reference), self.edges(grey)
        parts = good = 0
        for y in range(0, 180, 45):
            for x in range(0, 320, 64):
                tile = ref[y + 4:y + 41, x + 4:x + 60]
                if tile.std() < 12:
                    continue
                parts += 1
                good += cv2.matchTemplate(now[y:y + 45, x:x + 64], tile, cv2.TM_CCOEFF_NORMED).max() > 0.5
        return good if parts >= 8 else None

    def step(self, grey, ms):
        """Returns [(problem, True if it began / False if it is over)]."""
        dark = grey.mean() < 18
        seen = {"dark": dark, "covered": False, "moved": False, "frozen": self.last is not None and np.array_equal(grey, self.last)}
        self.last = grey
        sharp = cv2.Laplacian(grey, cv2.CV_32F).var()
        if self.reference is None:
            if not dark and sharp > 20:
                self.reference = grey
        elif not dark:
            seen["covered"] = bool(sharp < 0.15 * cv2.Laplacian(self.reference, cv2.CV_32F).var())
            if not seen["covered"]:
                n = self.in_place(grey)
                seen["moved"] = n is not None and n < 4          # on test photos: 15+ unmoved, 8+ behind a truck, 0-2 after a turn
        out = []
        for p, bad in seen.items():
            if bad:
                self.fine.pop(p, None)
                if ms - self.since.setdefault(p, ms) >= self.HOLD[p] and p not in self.problems:
                    self.problems.add(p)
                    out.append((p, True))
            else:
                self.since.pop(p, None)
                if p in self.problems and ms - self.fine.setdefault(p, ms) >= self.CLEAR:
                    self.problems.discard(p)
                    out.append((p, False))
        return out


class Near:
    """A person on foot close to a moving forklift.

    Distance is an estimate: a standing person is taken as 1.7 m tall, and distance away from the camera is doubled
    because it looks shorter in a picture taken from above. Good enough to warn, not to measure.
    """
    HOLD, REPEAT = 400, 20_000

    def __init__(self, metres=2.0):
        self.metres = metres
        self.path, self.close, self.told = {}, {}, -1e12

    @staticmethod
    def driver(p, f):
        """Mostly inside the forklift's box, with the feet clearly above its wheels."""
        w, h = min(p[2], f[2]) - max(p[0], f[0]), min(p[3], f[3]) - max(p[1], f[1])
        area = (p[2] - p[0]) * (p[3] - p[1])
        return w > 0 and h > 0 and w * h > 0.5 * area and f[3] - p[3] > 0.08 * (f[3] - f[1])

    @staticmethod
    def distance(p, f):
        """Metres from the person's feet to the nearest point where the forklift stands."""
        x, h = (p[0] + p[2]) / 2, max(1e-6, p[3] - p[1])
        dx, dy = max(f[0] - x, 0, x - f[2]), abs(p[3] - f[3])
        return 1.7 / h * float(np.hypot(dx, 2 * dy))

    def moving(self, tid, b, ms):
        q = self.path.setdefault(tid, deque())
        q.append((ms, (b[0] + b[2]) / 2, (b[1] + b[3]) / 2, b[3] - b[1]))
        while q[0][0] < ms - 2000:
            q.popleft()
        h = b[3] - b[1]
        return any(np.hypot(q[-1][1] - x, q[-1][2] - y) > 0.15 * h or abs(h - g) > 0.12 * h for _, x, y, g in q)

    def step(self, tracks, ms, wide=16 / 9):
        """Returns [(person id, forklift id, metres)] when a warning is due."""
        px = lambda b: (b[0] * wide, b[1], b[2] * wide, b[3])
        people = [(t, px(b)) for t, n, b in tracks if n == "person"]
        lifts = [(t, px(b)) for t, n, b in tracks if n in FORKLIFTS]
        self.path = {t: q for t, q in self.path.items() if q[-1][0] > ms - 4000}
        lifts = [(t, b) for t, b in lifts if self.moving(t, b, ms)]
        near = {(p, f): d for f, fb in lifts for p, pb in people if not self.driver(pb, fb) and (d := self.distance(pb, fb)) <= self.metres}
        self.close = {k: self.close.get(k, ms) for k in near}
        due = [(p, f, d) for (p, f), d in near.items() if ms - self.close[p, f] >= self.HOLD]
        if not due or ms - self.told < self.REPEAT:
            return []
        self.told = ms
        return [min(due, key=lambda e: e[2])]


class Areas:
    """Alerts for zones of type "restricted" (somebody went in) and "clear" (something was left standing)."""
    REPEAT, GAP = 20_000, 5_000

    def __init__(self, zones, clear_s=60):
        self.zones, self.clear = zones, clear_s * 1000
        self.told, self.blocked = {}, {}

    def step(self, counter, events, ms):
        """counter: video_test.Counter2D after its step; events: what that step added."""
        out = []
        for i, z in enumerate(self.zones):
            if z.get("type") == "restricted":
                want = z.get("object") or "person"
                for _, _, tid, name, place, what in events:
                    if place == z["name"] and what == "enter" and name == want and ms - self.told.get(i, -1e12) >= self.REPEAT:
                        self.told[i] = ms
                        out.append(("RESTRICTED_ALERT", tid, name, z["name"], f"{name} entered"))
            elif z.get("type") == "clear":
                things = [(tid, t["name"]) for tid, t in counter.tracks.items() if i in t["in"] and t["name"] != "person" and t["seen"] == ms and (not z.get("object") or z["object"] == t["name"])]
                b = self.blocked.get(i)
                if things:
                    b = self.blocked.setdefault(i, {"since": ms, "told": False})
                    b["seen"] = ms
                    if ms - b["since"] >= self.clear and not b["told"]:
                        b["told"] = True
                        out.append(("BLOCKED_ALERT", *things[0], z["name"], f"{things[0][1]} standing there for {round((ms - b['since']) / 1000)} s"))
                elif b and ms - b["seen"] > self.GAP:
                    del self.blocked[i]
        return out


class Bays:
    """One loading session per visit of a truck to a zone of type "bay". Goods crossing any line are counted to it."""
    ARRIVE, LEAVE = 3_000, 15_000

    def __init__(self, zones):
        self.zones = zones
        self.open, self.waiting = {}, {}

    def step(self, counter, events, ms):
        """Returns [("start" or "end", session)]."""
        out = []
        for i, z in enumerate(self.zones):
            if z.get("type") != "bay":
                continue
            here = [tid for tid, t in counter.tracks.items() if i in t["in"] and t["name"] in TRUCKS and t["seen"] == ms]
            s = self.open.get(i)
            if here:
                if s is None:
                    if ms - self.waiting.setdefault(i, ms) < self.ARRIVE:
                        continue
                    s = self.open[i] = {"bay": z["name"], "start": ms, "trucks": set(), "in": Counter(), "out": Counter(), "track": here[0]}
                    out.append(("start", s))
                s["trucks"].update(here)
                s["last"] = ms
            else:
                self.waiting.pop(i, None)
                if s and ms - s["last"] > self.LEAVE:
                    s["end"] = s["last"]
                    del self.open[i]
                    out.append(("end", s))
        for _, kind, _, name, _, way in events:
            if kind == "line" and name not in NOT_GOODS:
                for s in self.open.values():
                    s["in" if way == "IN" else "out"][name] += 1
        return out
