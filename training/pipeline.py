"""Teach the detector new objects: pre-label -> review -> train -> export.

  python pipeline.py prelabel WORK            raw photos/videos -> WORK/batches/NAME + a zip to review
  python pipeline.py next WORK                photos not reviewed yet, labelled again with the trained model
  python pipeline.py train WORK [--epochs N]  reviewed labels   -> WORK/models/NAME with a test report

WORK is a private folder (e.g. on Google Drive), never this repository. It contains:
  raw/        what you put in: photos and videos, one sub-folder per camera or place
  batches/    made by prelabel; to-review-*.zip goes into review.html
  reviewed/   the reviewed-*.zip files that review.html gives back
"""
import argparse
import csv
import json
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

os.environ["MPLBACKEND"] = "Agg"        # Colab sets one that only works inside its own Python

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
IPHONE = {".heic", ".heif"}
IMAGES = {".jpg", ".jpeg", ".png", ".webp", ".bmp"} | IPHONE
VIDEOS = {".mp4", ".mov", ".avi", ".mkv", ".m4v", ".webm", ".3gp"}
MAX_SIDE = 1920
ASSETS = "https://github.com/ultralytics/assets/releases/download/v8.4.0"


def fetch(name, work=None):
    """Gets a ready-made model into the current folder. Survives bad connections: retries, and resumes where it stopped."""
    if Path(name).exists():
        return name
    if work and (Path(work) / name).exists():              # downloaded by hand
        shutil.move(Path(work) / name, name)
        return name
    print(f"Downloading {name} (once)", flush=True)
    part = Path(name + ".part")
    for attempt in range(8):
        if attempt:
            print(f"  connection lost, trying again ({attempt} of 7)", flush=True)
            time.sleep(min(2 ** attempt, 20))
        if subprocess.run(["curl", "-fL", "--progress-bar", "--connect-timeout", "20", "--speed-limit", "1000", "--speed-time", "30",
                           "-C", "-", "-o", str(part), f"{ASSETS}/{name}"]).returncode == 0:
            part.rename(name)
            return name
    raise SystemExit(f"""
STOP: {name} could not be downloaded. Run the same command again to continue where it stopped.
If it keeps failing, this network may block it. Try another one, such as a phone hotspot, or download it in your browser:
  {ASSETS}/{name}
and put the file in {work or Path.cwd()}, then run the same command again.""")


def read_objects(path=HERE / "objects.txt"):
    """[(name, phrases, coco class names)] in model order."""
    out = []
    for line in Path(path).read_text().splitlines():
        if "=" not in line or line.lstrip().startswith("#"):
            continue
        name, rest = (p.strip() for p in line.split("=", 1))
        coco = rest.startswith("@coco:")
        words = [w.strip() for w in rest.removeprefix("@coco:").split(",") if w.strip()]
        if rest == "@hand":
            words = []
        out.append((name, [] if coco else words, words if coco else []))
    assert out and len({n for n, _, _ in out}) == len(out), "objects.txt: names must be unique"
    return out


# ---- collecting frames -----------------------------------------------------------------------

def shrink(img):
    s = MAX_SIDE / max(img.shape[:2])
    return cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else img


def read_photo(path):
    """The photo the right way up, or None if it cannot be read."""
    if path.suffix.lower() not in IPHONE:
        return cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
    try:
        import pillow_heif
        from PIL import Image, ImageOps
        pillow_heif.register_heif_opener()
        return cv2.cvtColor(np.asarray(ImageOps.exif_transpose(Image.open(path)).convert("RGB")), cv2.COLOR_RGB2BGR)
    except ImportError:
        print("  ! iPhone HEIC photos need: pip install pillow-heif")
    except Exception as e:
        print(f"  ! {e}")
    return None


def unpack(raw):
    """Unpacks zips put in raw/ (such as the app's export) once, each into a folder of its own name."""
    for z in sorted(raw.rglob("*.zip")):
        to = z.with_suffix("")
        if to.exists():
            continue
        tmp = to.with_name(to.name + ".part")
        shutil.rmtree(tmp, ignore_errors=True)
        try:
            with zipfile.ZipFile(z) as f:
                f.extractall(tmp)
        except zipfile.BadZipFile:
            print(f"  ! damaged or incomplete zip, skipped: {z.name}")
            shutil.rmtree(tmp, ignore_errors=True)
            continue
        tmp.rename(to)
        print(f"Unpacked {z.name}")


def view(img):
    """Tiny brightness map without overall brightness, to recognise near-identical frames."""
    g = cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (32, 24), interpolation=cv2.INTER_AREA).astype(np.float32)
    return g - g.mean()


def safe(text):
    return re.sub(r"[^A-Za-z0-9-]+", "_", text).strip("_") or "x"


def scene_of(rel):
    """Photos taken together must stay together when the data is split (see split_groups)."""
    folder = safe(str(rel.parent)) if str(rel.parent) != "." else "root"
    m = re.search(r"(\d{13})$", rel.stem)          # the app names photos object_<milliseconds>
    return f"{folder}@{int(m.group(1)) // 120_000}" if m else f"{folder}@{safe(re.sub(r'[ _-]?[(]?[0-9]+[)]?$', '', rel.stem))}"


def frames(raw, done, every_s, min_change, copies):
    """Yields (source, name, scene, image) for new material, skipping frames that barely differ."""
    everything = [p for p in raw.rglob("*") if p.is_file() and not p.name.startswith(".") and "__MACOSX" not in p.parts]
    files = sorted(p for p in everything if p.suffix.lower() in IMAGES | VIDEOS)
    other = sorted({p.suffix.lower() or "no extension" for p in everything} - IMAGES - VIDEOS - {".zip", ".aae", ".identifier"})      # notes added by iPhones and Windows
    if other:
        print(f"  ! ignored, not photos or videos: {', '.join(other)}")
    last = {}
    for p in files:
        rel = p.relative_to(raw)
        if rel.as_posix() in done:
            continue
        base = safe(rel.with_suffix("").as_posix())
        if p.suffix.lower() in IMAGES:
            img = read_photo(p)
            if img is None:
                print(f"  ! unreadable, skipped: {rel}")
                continue
            v, key = view(img), rel.parent
            if key in last and np.abs(v - last[key]).mean() < min_change:
                copies.append(rel.as_posix())
                continue
            last[key] = v
            yield rel.as_posix(), base, scene_of(rel), shrink(img)
        else:
            cap = cv2.VideoCapture(str(p))
            fps = cap.get(cv2.CAP_PROP_FPS) or 25
            step, i, prev, found = max(1, round(fps * every_s)), 0, None, 0
            while cap.grab():
                if i % step == 0:
                    ok, img = cap.retrieve()
                    if ok:
                        v = view(img)
                        if prev is None or np.abs(v - prev).mean() >= min_change:
                            prev, found = v, found + 1
                            # A long recording is cut into 2-minute scenes.
                            yield rel.as_posix(), f"{base}_f{i:07d}", f"{base}@{int(i / fps // 120)}", shrink(img)
                i += 1
            cap.release()
            if not found:
                print(f"  ! no frames could be read: {rel}")


# ---- pre-labelling ---------------------------------------------------------------------------

def iou(a, b):
    w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    return w * h / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - w * h)


def without_groups(dets):
    """Drops a box around a whole pile (a column of reels) when single objects of the same kind were found inside it."""
    def within(a, b):
        w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
        return w > 0 and h > 0 and w * h > 0.8 * (a[2] - a[0]) * (a[3] - a[1])
    return [d for d in dets if sum(o is not d and o[0] == d[0] and within(o[2], d[2]) for o in dets) < 2]


def merge(special, common, vehicles):
    """Joins both models' boxes [(class, score, xyxy)]. One box per object: the best score wins among special
    objects, and a special object beats the standard model's guess (it calls forklifts and tractors "truck")."""
    kept = []
    for d in sorted(special, key=lambda d: -d[1]):
        if all(iou(d[2], k[2]) < 0.6 for k in kept):
            kept.append(d)
    kept = without_groups(kept)
    machines = list(kept)
    for d in sorted(common, key=lambda d: -d[1]):
        if d[0] in vehicles and any(iou(d[2], m[2]) > 0.5 for m in machines):
            continue
        if all(k[0] != d[0] or iou(d[2], k[2]) < 0.6 for k in kept):
            kept.append(d)
    return kept


class Labeller:
    def __init__(self, objects, word_model="yoloe-26l-seg.pt", coco_model="yolo26x.pt", imgsz=1280, work=None):
        from ultralytics import YOLO, YOLOE
        self.imgsz = imgsz
        self.phrase_class = [i for i, (_, ph, _) in enumerate(objects) for _ in ph]
        phrases = [p for _, ph, _ in objects for p in ph]
        self.words = None
        if phrases:
            fetch("mobileclip2_b.ts", work)                 # Ultralytics 8.4.0 does not fetch it by itself
            self.words = YOLOE(fetch(word_model, work))
            self.words.set_classes(phrases, self.words.get_text_pe(phrases))
        self.coco = YOLO(fetch(coco_model, work))
        by_name = {n: i for i, n in self.coco.names.items()}
        self.coco_class = {by_name[w]: i for i, (_, _, ws) in enumerate(objects) for w in ws}
        self.vehicles = {i for c, i in self.coco_class.items() if self.coco.names[c] != "person"}
        self.own, self.trusted = self.own_model([n for n, _, _ in objects], work)

    @staticmethod
    def own_model(names, work):
        """The newest model trained here, and the objects it is good enough at to be asked alone."""
        for folder in sorted((Path(work) / "models").glob("*"), reverse=True) if work else []:
            if (folder / "scores.json").exists() and (folder / "labels.txt").read_text().split("\n")[:-1] == names[: len((folder / "labels.txt").read_text().split("\n")) - 1]:
                from ultralytics import YOLO
                scores = json.loads((folder / "scores.json").read_text())
                good = {i for i, n in enumerate(names) if (s := scores.get(n)) and s["tested"] >= 30 and min(s["found"], s["correct"]) >= 0.75}
                print(f"Using your model {folder.name}" + (f"; trusted for: {', '.join(names[i] for i in sorted(good))}" if good else " together with the labelling AI"), flush=True)
                return YOLO(folder / "model.pt"), good
        return None, set()

    def __call__(self, img):
        def boxes(model, conf, to_class, **kw):
            r = model.predict(img, imgsz=self.imgsz, conf=conf, verbose=False, **kw)[0].boxes
            return [(to_class(int(c)), float(s), tuple(map(float, b))) for c, s, b in zip(r.cls, r.conf, r.xyxy)]
        special = boxes(self.words, 0.15, lambda c: self.phrase_class[c]) if self.words else []
        common = boxes(self.coco, 0.3, self.coco_class.get, classes=list(self.coco_class))
        if self.own:
            r = self.own.predict(img, conf=0.25, verbose=False)[0].boxes
            mine = [(int(c), float(s), tuple(map(float, b))) for c, s, b in zip(r.cls, r.conf, r.xyxy)]
            usual = set(self.coco_class.values())
            special = [d for d in special if d[0] not in self.trusted] + [d for d in mine if d[0] not in usual]
            common = [d for d in common if d[0] not in self.trusted] + [d for d in mine if d[0] in usual]
        return merge(special, common, self.vehicles)


def sample_sheet(samples, names, path):
    """One picture with up to 9 labelled photos, to judge the AI at a glance."""
    tiles = []
    for img, dets in samples:
        s = min(640 / img.shape[1], 480 / img.shape[0])
        small = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        for c, score, b in dets:
            col = tuple(int(v) for v in cv2.cvtColor(np.uint8([[[(c * 37) % 180, 220, 255]]]), cv2.COLOR_HSV2BGR)[0, 0])
            x1, y1, x2, y2 = (int(v * s) for v in b)
            cv2.rectangle(small, (x1, y1), (x2, y2), col, 2)
            cv2.putText(small, f"{names[c]} {score:.0%}", (x1 + 2, max(14, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1, cv2.LINE_AA)
        tile = np.zeros((480, 640, 3), np.uint8)
        tile[: small.shape[0], : small.shape[1]] = small
        tiles.append(tile)
    cols = min(3, len(tiles))
    tiles += [np.zeros_like(tiles[0])] * (-len(tiles) % cols)
    cv2.imwrite(str(path), np.vstack([np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)]), [cv2.IMWRITE_JPEG_QUALITY, 85])


def to_yolo(dets, w, h):
    return "".join(f"{c} {(b[0] + b[2]) / 2 / w:.6f} {(b[1] + b[3]) / 2 / h:.6f} {(b[2] - b[0]) / w:.6f} {(b[3] - b[1]) / h:.6f}\n"
                   for c, _, b in dets)


def read_manifests(work):
    rows = []
    for m in sorted((work / "batches").glob("*/manifest.csv")):
        with open(m, newline="") as f:
            rows += [dict(r, batch=m.parent) for r in csv.DictReader(f)]
    return rows


def forget_unreviewed(work):
    """Removes earlier AI labels (never raw/ or reviewed/), so everything not reviewed yet is labelled again."""
    reviewed = set()
    for z in (work / "reviewed").glob("*.zip"):
        with zipfile.ZipFile(z) as f:
            reviewed |= {Path(n).stem for n in f.namelist() if n.startswith("labels/")}
    (work / "batches/near-copies.txt").unlink(missing_ok=True)
    for m in list((work / "batches").glob("2*/manifest.csv")):
        with open(m, newline="") as f:
            names = {r["name"] for r in csv.DictReader(f)}
        if names & reviewed:
            print(f"Kept {m.parent.name}: it has reviewed photos")
        else:
            shutil.rmtree(m.parent)
            (work / "batches" / f"to-review-{m.parent.name}.zip").unlink(missing_ok=True)


def prelabel(work, every_s=2.0, min_change=4.0, limit=1000, labeller=None, again=False):
    objects = read_objects()
    if again:
        forget_unreviewed(work)
    raw = work / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    unpack(raw)
    known = read_manifests(work)
    done, taken = {r["source"] for r in known}, {r["name"] for r in known}
    copies, copies_file = [], work / "batches/near-copies.txt"      # left out on purpose; not new next time
    if copies_file.exists():
        done |= set(copies_file.read_text(encoding="utf-8").splitlines())
    todo = frames(raw, done, every_s, min_change, copies)
    first = next(todo, None)
    if first is None:
        print(f"Nothing new in {raw}. Add photos or videos there first." if not known else "Nothing new: everything in raw/ has been labelled already.")
        return None
    labeller = labeller or Labeller(objects, work=work)
    batch = time.strftime("%Y%m%d-%H%M%S")
    stamp, n = batch, 1
    while (work / "batches" / batch).exists():
        n += 1
        batch = f"{stamp}-{n}"
    tmp = work / "batches" / f".{batch}"
    (tmp / "images").mkdir(parents=True)
    samples, rng = [], random.Random(0)
    count, rows, zbytes = Counter(), [], work / "batches" / f"to-review-{batch}.zip"
    part = zbytes.with_suffix(".part")
    with zipfile.ZipFile(part, "w", zipfile.ZIP_STORED) as z:
        z.writestr("classes.txt", "\n".join(n for n, _, _ in objects) + "\n")
        item = first
        while item is not None:
            source, name, scene, img = item
            while name in taken:
                name += "_"
            taken.add(name)
            ok, jpg = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 92])
            assert ok
            dets = labeller(img)
            count.update(objects[c][0] for c, _, _ in dets)
            (tmp / "images" / f"{name}.jpg").write_bytes(jpg.tobytes())
            z.writestr(f"images/{name}.jpg", jpg.tobytes())
            z.writestr(f"labels/{name}.txt", to_yolo(dets, img.shape[1], img.shape[0]))
            rows.append((source, name, scene))
            if len(samples) < 9:                             # a random choice from the whole batch
                samples.append((img, dets))
            elif (k := rng.randrange(len(rows))) < 9:
                samples[k] = (img, dets)
            if len(rows) % 25 == 0:
                print(f"  {len(rows)} images…", flush=True)
            item = next(todo, None)
            # Stop between files, so a video is never half processed.
            if item is not None and len(rows) >= limit and item[0] != source:
                print(f"Stopped at {len(rows)} images; run again for the rest.")
                break
    with open(tmp / "manifest.csv", "w", newline="") as f:
        csv.writer(f).writerows([("source", "name", "scene"), *rows])
    sample_sheet(samples, [n for n, _, _ in objects], tmp / "samples.jpg")
    with open(copies_file, "a", encoding="utf-8") as f:
        f.writelines(c + "\n" for c in copies)
    part.rename(zbytes)
    tmp.rename(tmp.with_name(batch))
    print(f"\n{len(rows)} images ready: {zbytes}\nFound by the AI (check them!):")
    for n, _, _ in objects:
        print(f"  {n:16s} {count[n]}")
    return zbytes


def pick_next(scenes, doubt, limit):
    """Up to `limit` photos: scenes take turns, so all places are covered; within a scene, those the AI doubts most come first."""
    by = defaultdict(list)
    for n in sorted(scenes, key=lambda n: (-doubt[n], n)):
        by[scenes[n]].append(n)
    out, turn = [], 0
    while len(out) < min(limit, len(scenes)):
        out += [by[s][turn] for s in sorted(by) if len(by[s]) > turn]
        turn += 1
    return out[:limit]


def next_review(work, limit=100, labeller=None):
    """A new zip with photos that nobody has reviewed or skipped, labelled again with the best models there are now."""
    objects = read_objects()
    seen = set()
    for z in (work / "reviewed").glob("*.zip"):
        with zipfile.ZipFile(z) as f:
            seen |= {Path(n).stem for n in f.namelist() if n.startswith("labels/")}
            if "skipped.txt" in f.namelist():
                seen |= set(f.read("skipped.txt").decode().split())
    rows = {r["name"]: r for r in read_manifests(work) if r["name"] not in seen}
    if not rows:
        print("Every photo has been reviewed. Add new ones to raw/ to go on improving.")
        return None
    labeller = labeller or Labeller(objects, work=work)
    dets, size, doubt = {}, {}, {}
    for i, (n, r) in enumerate(rows.items(), 1):
        img = cv2.imread(str(r["batch"] / "images" / f"{n}.jpg"))
        dets[n], size[n] = labeller(img), (img.shape[1], img.shape[0])
        doubt[n] = sum(s < 0.5 for _, s, _ in dets[n])
        if i % 25 == 0:
            print(f"  {i} of {len(rows)} images…", flush=True)
    chosen = pick_next({n: r["scene"] for n, r in rows.items()}, doubt, limit)
    out = work / "batches" / f"to-review-{time.strftime('%Y%m%d-%H%M%S')}.zip"
    part = out.with_suffix(".part")
    with zipfile.ZipFile(part, "w", zipfile.ZIP_STORED) as z:
        z.writestr("classes.txt", "\n".join(n for n, _, _ in objects) + "\n")
        for n in chosen:
            z.write(rows[n]["batch"] / "images" / f"{n}.jpg", f"images/{n}.jpg")
            z.writestr(f"labels/{n}.txt", to_yolo(dets[n], *size[n]))
    part.rename(out)
    print(f"\n{len(chosen)} photos to review next: {out}\n{len(rows) - len(chosen)} more are left after these.")
    return out


# ---- training --------------------------------------------------------------------------------

def read_reviews(work, n_classes):
    """image name -> label text, from every reviewed zip; the newest review of an image wins."""
    out = {}
    names = [n for n, _, _ in read_objects()]
    for z in sorted((work / "reviewed").glob("*.zip"), key=lambda p: p.stat().st_mtime):
        with zipfile.ZipFile(z) as f:
            classes = f.read("classes.txt").decode().split("\n")[:-1]
            assert classes == names[: len(classes)], f"{z.name} was made with a different objects.txt"
            for n in f.namelist():
                if n.startswith("labels/") and n.endswith(".txt"):
                    text = f.read(n).decode()
                    for line in text.splitlines():
                        c, *xywh = line.split()
                        assert 0 <= int(c) < n_classes and len(xywh) == 4 and all(0 <= float(v) <= 1 for v in xywh), f"{z.name}:{n}: {line}"
                    out[Path(n).stem] = text
    return out


def corrections(work):
    """(photos changed, photos reviewed, boxes added or moved, boxes removed or moved) compared with what the AI had drawn."""
    first, last = {}, {}
    for z in sorted((work / "reviewed").glob("*.zip"), key=lambda p: p.stat().st_mtime):
        m = re.match(r"reviewed-(\d{8}-\d{6}(?:-\d+)?)", z.name)
        original = work / "batches" / f"to-review-{m[1]}.zip" if m else None
        if not original or not original.exists():
            continue
        def boxes(f, n):
            return Counter((int(c), *(round(float(v), 2) for v in xywh)) for c, *xywh in map(str.split, f.read(n).decode().splitlines()))
        with zipfile.ZipFile(z) as a, zipfile.ZipFile(original) as b:
            known = set(b.namelist())
            for n in a.namelist():
                if n.startswith("labels/") and n in known:
                    last[n] = boxes(a, n)
                    first.setdefault(n, boxes(b, n))
    added = {n: sum((last[n] - first[n]).values()) for n in last}
    gone = {n: sum((first[n] - last[n]).values()) for n in last}
    return sum(1 for n in last if added[n] or gone[n]), len(last), sum(added.values()), sum(gone.values())


def split_groups(scenes, classes_in, seed=0, tries=400):
    """Splits images into train/val/test (70/15/15) by whole scenes.

    Neighbouring frames look almost the same. If one is trained on and the other tested, the score only shows
    memory. Among many random splits, the one that puts every object in all three parts is chosen.
    """
    groups = defaultdict(list)
    for name, scene in scenes.items():
        groups[scene].append(name)
    assert len(groups) >= 3, "At least 3 different scenes (places, videos or times) are needed for an honest test"
    total, want = len(scenes), {"test": 0.15, "val": 0.15}
    everything = set().union(*classes_in.values()) if classes_in else set()
    best, rng = None, random.Random(seed)
    for _ in range(tries):
        order = sorted(groups)
        rng.shuffle(order)
        parts = {"test": [], "val": [], "train": []}
        for g in order:
            part = next((p for p in ("test", "val") if len(parts[p]) < want[p] * total), "train")
            parts[part] += groups[g]
        if not all(parts.values()):
            continue
        missing = sum(len(everything - set().union(*(classes_in[n] for n in p))) * (3 if k == "train" else 1) for k, p in parts.items())
        off = sum(abs(len(parts[p]) / total - f) for p, f in want.items())
        if best is None or (missing, off) < best[0]:
            best = ((missing, off), parts)
    return best[1]


def build_dataset(work, out, seed=0):
    objects = read_objects()
    labels = read_reviews(work, len(objects))
    where = {r["name"]: r for r in read_manifests(work)}
    lost = [n for n in labels if n not in where]
    assert not lost, f"{len(lost)} reviewed images are missing from batches/, e.g. {lost[:3]}"
    assert labels, "No reviewed labels yet: put the reviewed-*.zip files into reviewed/"
    classes_in = {n: {int(line.split()[0]) for line in t.splitlines()} for n, t in labels.items()}
    parts = split_groups({n: where[n]["scene"] for n in labels}, classes_in, seed)
    shutil.rmtree(out, ignore_errors=True)
    for part, names in parts.items():
        for sub in ("images", "labels"):
            (out / sub / part).mkdir(parents=True)
        for n in names:
            shutil.copy(where[n]["batch"] / "images" / f"{n}.jpg", out / "images" / part)
            (out / "labels" / part / f"{n}.txt").write_text(labels[n])
    names = [n for n, _, _ in objects]
    (out / "data.yaml").write_text(f"path: {out.resolve()}\ntrain: images/train\nval: images/val\ntest: images/test\n"
                                   "names:\n" + "".join(f"  {i}: {n}\n" for i, n in enumerate(names)))
    counts = {p: Counter(names[int(line.split()[0])] for n in ns for line in labels[n].splitlines()) for p, ns in parts.items()}
    return names, parts, counts


def score_table(names, counts, metrics):
    row = {int(c): i for i, c in enumerate(metrics.box.ap_class_index)}
    return {n: {"found": float(metrics.box.r[row[i]]), "correct": float(metrics.box.p[row[i]]), "tested": counts["test"][n]}
            for i, n in enumerate(names) if i in row and counts["test"][n]}


def report_text(names, parts, counts, metrics, seconds):
    """Plain-language results on the test scenes, which training never saw."""
    row = {int(c): i for i, c in enumerate(metrics.box.ap_class_index)} if metrics is not None else {}
    lines = [f"Trained on {len(parts['train'])} images, tuned on {len(parts['val'])}, tested on {len(parts['test'])} from scenes it never saw "
             f"({seconds / 60:.0f} min).", "",
             "Found = share of real objects it finds. Correct = share of its detections that are right.", "",
             f"{'object':16s} {'trained on':>10s} {'tested on':>10s} {'found':>7s} {'correct':>8s}  verdict"]
    for i, n in enumerate(names):
        tr, te = counts["train"][n], counts["test"][n]
        if i in row and te:
            p, r = float(metrics.box.p[row[i]]), float(metrics.box.r[row[i]])
            verdict = ("too few test examples to trust" if te < 30 else "good" if min(p, r) >= 0.9 else
                       "usable, collect more" if min(p, r) >= 0.75 else "weak, needs more varied photos")
            lines.append(f"{n:16s} {tr:10d} {te:10d} {r:7.0%} {p:8.0%}  {verdict}")
        else:
            lines.append(f"{n:16s} {tr:10d} {te:10d} {'-':>7s} {'-':>8s}  {'no examples yet' if not tr else 'not tested: only in the training scenes'}")
    return "\n".join(lines) + "\n"


def export(weights, imgsz, out):
    """TFLite for the app (same boxes-only format as its built-in models) and ONNX for a server."""
    from ultralytics import YOLO
    sys.path.insert(0, str(HERE.parent / "tools"))
    from export_models import verify
    model = YOLO(weights)
    head = model.model.model[-1]
    n = head.nc
    if getattr(head, "end2end", False):
        del head.one2one_cv2, head.one2one_cv3
    model.export(format="tflite", imgsz=imgsz)
    folder = Path(weights).parent
    built = list(folder.glob("*_saved_model/*_float32.tflite"))
    assert len(built) == 1, built
    verify(str(built[0]), imgsz, n)
    shutil.copy(built[0], out / "model.tflite")
    shutil.copy(next(folder.glob("*.onnx")), out / "model.onnx")


def loaders(memory_gb, cpus):
    """How many helper processes load photos during training: each takes memory, and a laptop may have only 8 GB."""
    return max(1, min(8, cpus or 1, int(memory_gb // 3)))


def fit(work, out, epochs=100, imgsz=640, base="yolo26n.pt", batch=16, scratch=None):
    """Trains, tests, and puts the model with its scores in the folder `out`."""
    import torch
    from ultralytics import YOLO
    start = time.time()
    scratch = Path(scratch or "run").resolve()
    names, parts, counts = build_dataset(work, scratch / "data")
    print({p: len(n) for p, n in parts.items()}, "images; objects in training:", dict(counts["train"]), flush=True)
    if not torch.cuda.is_available():
        print("! No GPU found: this will be very slow. In Colab choose Runtime > Change runtime type > T4 GPU.")
    memory = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9
    fetch("yolo26n.pt", work)                              # Ultralytics tests the GPU with it
    model = YOLO(fetch(base, work) if re.fullmatch(r"yolo26[nsmlx]\.pt", base) else base)
    model.train(workers=loaders(memory, os.cpu_count()), data=str(scratch / "data/data.yaml"), epochs=epochs, imgsz=imgsz, batch=batch, patience=30,
                project=str(scratch), name="train", exist_ok=True, plots=True, seed=0)
    weights = scratch / "train/weights/best.pt"
    metrics = YOLO(weights).val(data=str(scratch / "data/data.yaml"), split="test", imgsz=imgsz, project=str(scratch), name="test", exist_ok=True)
    out.mkdir(parents=True)
    text = report_text(names, parts, counts, metrics, time.time() - start)
    (out / "report.txt").write_text(text)
    (out / "labels.txt").write_text("\n".join(names) + "\n")
    (out / "scores.json").write_text(json.dumps(score_table(names, counts, metrics), indent=1))
    shutil.copy(weights, out / "model.pt")
    for pic in (scratch / "test").glob("*_pred.jpg"):       # test photos with its boxes drawn on them
        shutil.copy(pic, out)
    print("\n" + text, flush=True)


def train(work, options, run=subprocess.run):
    """Training and conversion, each in a program of its own. The converter silently goes wrong when TensorFlow cannot get
    memory on a graphics card that training still holds, so it starts after training has ended, and without the card."""
    out = work / "models" / time.strftime("%Y%m%d-%H%M%S")
    me = [sys.executable, str(Path(__file__).resolve())]
    if run([*me, "fit", str(work), str(out), *options]).returncode:
        raise SystemExit("Training failed, see above.")
    imgsz = options[options.index("--imgsz") + 1]
    if run([*me, "convert", str(out), "--imgsz", imgsz], env={**os.environ, "CUDA_VISIBLE_DEVICES": ""}).returncode:
        note = "The files for the tablet and for other software could not be made. The model itself (model.pt) is fine."
        with open(out / "report.txt", "a", encoding="utf-8") as f:
            f.write("\n" + note + "\n")
        print(note)
    else:
        print("Tablet: import model.tflite and labels.txt. Server: model.pt or model.onnx.")
    print(f"Saved to {out}")
    return out


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    s = a.add_subparsers(dest="step", required=True)
    p = s.add_parser("prelabel")
    p.add_argument("work", type=Path)
    p.add_argument("--every", type=float, default=2.0, help="seconds between video frames")
    p.add_argument("--limit", type=int, default=1000)
    p.add_argument("--again", action="store_true", help="replace earlier AI labels that were not reviewed")
    x = s.add_parser("next")
    x.add_argument("work", type=Path)
    x.add_argument("--limit", type=int, default=100)
    for name in ("train", "fit"):                           # fit and convert are the two halves of train
        t = s.add_parser(name)
        t.add_argument("work", type=Path)
        if name == "fit":
            t.add_argument("out", type=Path)
        t.add_argument("--epochs", type=int, default=100)
        t.add_argument("--imgsz", type=int, default=640)
        t.add_argument("--base", default="yolo26n.pt")
        t.add_argument("--batch", type=int, default=16)
    c = s.add_parser("convert")
    c.add_argument("out", type=Path)
    c.add_argument("--imgsz", type=int, default=640)
    o = a.parse_args()
    if o.step == "prelabel":
        prelabel(o.work, o.every, limit=o.limit, again=o.again)
    elif o.step == "next":
        next_review(o.work, o.limit)
    elif o.step == "fit":
        fit(o.work, o.out, o.epochs, o.imgsz, o.base, o.batch)
    elif o.step == "convert":
        with tempfile.TemporaryDirectory() as tmp:          # the converter leaves many files behind
            shutil.copy(o.out / "model.pt", Path(tmp) / "best.pt")
            export(str(Path(tmp) / "best.pt"), o.imgsz, o.out)
    else:
        train(o.work, ["--epochs", str(o.epochs), "--imgsz", str(o.imgsz), "--base", o.base, "--batch", str(o.batch)])
