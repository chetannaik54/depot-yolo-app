"""Read the printed tags on paper reels: reel number, size, weight and so on.

  python tag_reader.py WORK          photos and videos in WORK/tags
  python tag_reader.py WORK raw      searches everything in WORK/raw for tags (slower)

Writes WORK/tags/results/tags.csv (opens in Excel) and tags.html (each tag's picture beside what was read).
Works offline. A tag is trusted only if its own numbers agree, GSM x size x length = weight, and its reel number was
read the same way at least twice; everything else is marked for a person to check. Nothing is ever guessed or filled in.
"""
import argparse
import csv
import html
import math
import re
import shutil
import sys
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pipeline

# field: (printed names, kind). Another tag layout only needs its names added here.
FIELDS = {
    "reel_no": (["REELNO", "REELNUMBER", "ROLLNO"], "code"), "gsm": (["GSM"], "number"), "size_mm": (["SIZE", "SIZEINMM", "DECKLE"], "number"),
    "kgs": (["KGS", "WEIGHT", "NETWEIGHT"], "number"), "length_m": (["LENGTH"], "number"), "bf": (["BF"], "number"),
    "shade": (["SHADE"], "text"), "grade": (["GRADE"], "text"), "date": (["DOCUMENTDATE", "DATE"], "date"),
    "mill": (["MILLNAME"], "text"), "mill_no": (["MILLNO"], "code"),
}
LOOKALIKE = str.maketrans("OQILSBZ", "0011582")


def plain(s):
    return re.sub(r"[^A-Z0-9]", "", s.upper())


def label_of(text):
    """(field, rest of the line) if this line is a printed field name, allowing for a misread letter or two."""
    t, best = plain(text), (0, None)
    for field, (names, _) in FIELDS.items():
        for n in names:
            score = 1 if t == n else SequenceMatcher(None, t, n).ratio() if len(t) > 2 and abs(len(t) - len(n)) <= 2 else 0
            if score > best[0]:
                best = (score, field)
    if best[0] >= (0.8 if len(t) > 4 else 0.66):
        return best[1], ""
    for field, (names, _) in FIELDS.items():              # "REEL NO. A123456" read as one line
        for n in names:
            if len(n) >= 5 and t.startswith(n):
                m = re.match(r"\W*".join(n) + r"\W*(.+)", text.upper())
                if m:
                    return field, m.group(1)
    return None, ""


def clean(field, text):
    """The value in standard form, or None if it cannot be a value of this field."""
    kind, t = FIELDS[field][1], text.strip().upper()
    if kind == "number":
        t = re.sub(r"[ ,]", "", t)
        if sum(c.isdigit() for c in t) * 2 < len(t):
            return None
        m = re.fullmatch(r"\d+(\.\d+)?", t.translate(LOOKALIKE))
        return float(m.group()) if m and float(m.group()) > 0 else None
    if kind == "code":
        t = plain(t)
        return t if 4 <= len(t) <= 14 and sum(c.isdigit() for c in t) >= 3 else None
    if kind == "date":
        m = re.search(r"(\d{1,2})[-/. ](\d{1,2})[-/. ](\d{4})", t)
        return f"{m[3]}-{int(m[2]):02d}-{int(m[1]):02d}" if m and int(m[2]) <= 12 and int(m[1]) <= 31 else None
    return re.sub(r"\s+", " ", t) if re.search(r"[A-Z0-9]", t) else None


def parse(lines):
    """lines: [(text, confidence, 4 corner points)] -> [(fields, box)], one per tag in the picture."""
    if not lines:
        return []
    quads = np.array([q for _, _, q in lines], float)
    along = quads[:, 1] - quads[:, 0]
    a = -float(np.median(np.arctan2(along[:, 1], along[:, 0])))          # straighten a tilted tag
    turned = quads @ np.array([[math.cos(a), math.sin(a)], [-math.sin(a), math.cos(a)]])
    items = []
    for (text, conf, _), q, t in zip(lines, quads, turned):
        items.append(SimpleLine(text, conf, q, t))
    labels = [(f, rest, i) for i in items for f, rest in [label_of(i.text)] if f]
    taken = {id(i) for _, _, i in labels}
    tags = []
    for _, _, anchor in [x for x in labels if x[0] == "reel_no"]:
        fields, used, open_labels = {}, [anchor], []
        for f in FIELDS:
            near = [(math.hypot(i.x1 - anchor.x1, i.y - anchor.y) / anchor.h, rest, i) for g, rest, i in labels if g == f]
            if not near:
                continue
            far, rest, lab = min(near, key=lambda n: n[0])
            if far > 25:
                continue
            value = clean(f, rest) if rest else None
            if value is not None:
                fields[f] = value
                used.append(lab)
            else:
                open_labels.append((f, lab))
        # On a round reel the lines bend, so a value can sit nearly level with the wrong name: best matches choose first,
        # and every value is used once. Photographed from the side, lines are not parallel: then each line's own slope
        # shows where its value is. The way that makes the tag's weight agree is the right one.
        ways = []
        for follow in (0, 1):
            got, parts, gone = dict(fields), list(used), set()
            pairs = [(abs(i.y - lab.y - follow * (lab.slope * lab.w + i.slope * i.w) / (lab.w + i.w) * (i.x - lab.x)) / max(lab.h, i.h), i.x1, f, lab, i)
                     for f, lab in open_labels for i in items
                     if id(i) not in taken and i.x1 > lab.x2 - lab.h and i.x1 - lab.x2 < 25 * lab.h]
            for off, _, f, lab, i in sorted(pairs, key=lambda x: x[:2]):
                if off < 1.0 and f not in got and id(i) not in gone and (value := clean(f, i.text)) is not None:
                    got[f] = value
                    gone.add(id(i))
                    parts += [lab, i]
            ways.append((got, parts))
        fields, used = max(ways, key=lambda w: (weight_check(w[0]) is True, len(w[0])))
        if len(fields) >= 3 and sum(isinstance(v, float) for v in fields.values()) >= 2:
            pts = np.concatenate([i.quad for i in used])
            tags.append((fields, (*pts.min(0), *pts.max(0)), float(np.median([i.h for i in used]))))
    return tags


class SimpleLine:
    def __init__(self, text, conf, quad, turned):
        self.text, self.conf, self.quad = text, conf, quad
        self.x1, self.x2 = turned[[0, 3], 0].min(), turned[[1, 2], 0].max()
        self.x, self.w = turned[:, 0].mean(), max(1.0, self.x2 - self.x1)
        run = turned[1] - turned[0]
        self.slope = float(np.clip(run[1] / run[0], -0.5, 0.5)) if run[0] > 0 else 0.0
        self.y, self.h = turned[:, 1].mean(), max(1.0, float(turned[[2, 3], 1].mean() - turned[[0, 1], 1].mean()))


def weight_check(f):
    """True or False if GSM x size x length does or does not give the printed weight; None if a number is missing."""
    if not all(f.get(k) for k in ("gsm", "size_mm", "length_m", "kgs")):
        return None
    calculated = f["gsm"] * f["size_mm"] * f["length_m"] / 1e6
    return abs(calculated - f["kgs"]) <= max(1.5, 0.01 * f["kgs"])


def combine(reads):
    """One result from several reads of the same tag: the majority per field, with the numbers that agree preferred."""
    out = {}
    for f in FIELDS:
        votes = Counter(r[f] for r in reads if f in r)
        if votes:
            out[f] = votes.most_common(1)[0][0]
    if weight_check(out) is not True:
        good = [r for r in reads if weight_check(r)]
        if good:
            out.update({k: good[0][k] for k in ("gsm", "size_mm", "length_m", "kgs")})
    same = sum(r.get("reel_no") == out.get("reel_no") for r in reads)
    other = sum(r.get("reel_no") not in (None, out.get("reel_no")) for r in reads)
    problems = []
    if not out.get("reel_no"):
        problems.append("reel number not read")
    elif same < 2 or other >= same:
        problems.append("reel number uncertain")
    check = weight_check(out)
    if check is not True:
        problems.append("a number is missing" if check is None else "weight does not match GSM x size x length")
    return out, problems


class Reader:
    def __init__(self):
        from rapidocr_onnxruntime import RapidOCR
        self.ocr = RapidOCR()

    def lines(self, img):
        found, _ = self.ocr(img)
        return [(t, float(c), q) for q, t, c in found or []]

    def __call__(self, img):
        """[(list of reads, picture of the tag)] for every tag in a picture."""
        s = min(1, 2200 / max(img.shape[:2]))
        first = self.lines(cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else img)
        tags = parse(first)
        if len(first) >= 4:                                 # lying on its side, or upside down
            q = np.array([q for _, _, q in first], float)
            wide, high = np.ptp(q[:, :, 0], axis=1), np.ptp(q[:, :, 1], axis=1)
            turns = (cv2.ROTATE_90_CLOCKWISE, cv2.ROTATE_90_COUNTERCLOCKWISE) if (high > wide).mean() > 0.5 else () if tags else (cv2.ROTATE_180,)
            original, best = img, sum(len(t[0]) for t in tags)
            for r in turns:
                img2 = cv2.rotate(original, r)
                tags2 = parse(self.lines(cv2.resize(img2, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else img2))
                if sum(len(t[0]) for t in tags2) > best:
                    img, tags, best = img2, tags2, sum(len(t[0]) for t in tags2)
        out = []
        for fields, box, h in tags:
            x1, y1, x2, y2 = (v / s for v in box)
            m = 3 * h / s
            crop = img[max(0, int(y1 - m)):int(y2 + m), max(0, int(x1 - m)):int(x2 + m)]
            reads = [fields]
            for want in (14, 24):                          # read again from close by, at two sizes
                k = want / (h / s)
                near = parse(self.lines(cv2.resize(crop, None, fx=k, fy=k, interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_CUBIC)))
                if near:
                    reads.append(max(near, key=lambda t: len(t[0]))[0])
            out.append((reads, crop))
        return out


def pictures(folder, skip, every_s=1.0):
    pipeline.unpack(folder)
    for p in sorted(p for p in folder.rglob("*") if p.is_file() and skip not in p.parents):
        if p.suffix.lower() in pipeline.IMAGES:
            img = pipeline.read_photo(p)
            if img is not None:
                yield p.relative_to(folder).as_posix(), img
        elif p.suffix.lower() in pipeline.VIDEOS:
            cap = cv2.VideoCapture(str(p))
            step, i = max(1, round((cap.get(cv2.CAP_PROP_FPS) or 25) * every_s)), 0
            while cap.grab():
                if i % step == 0:
                    ok, img = cap.retrieve()
                    if ok:
                        yield f"{p.relative_to(folder).as_posix()} at {i // step * every_s:.0f} s", img
                i += 1
            cap.release()


def group(seen):
    """seen: [(reads, crop, source)] -> one entry per reel. The same weight, length and size with a reel number that differs
    in one character is the same tag misread, not another reel."""
    groups = []
    for reads, crop, source in seen:
        f, _ = combine(reads)
        for g in groups:
            o = g["fields"]
            same_no = f.get("reel_no") and f.get("reel_no") == o.get("reel_no")
            a, b = f.get("reel_no") or "", o.get("reel_no") or ""
            near_no = len(a) == len(b) and sum(x != y for x, y in zip(a, b)) == 1
            if same_no or near_no and weight_check(f) and all(f.get(k) == o.get(k) for k in ("kgs", "length_m", "size_mm")):
                g["reads"] += reads
                g["sources"].append(source)
                if crop.size > g["crop"].size:
                    g["crop"] = crop
                g["fields"], g["problems"] = combine(g["reads"])
                break
        else:
            fields, problems = combine(reads)
            groups.append({"reads": list(reads), "sources": [source], "crop": crop, "fields": fields, "problems": problems})
    return groups


def show(v):
    return "" if v is None else f"{v:g}" if isinstance(v, float) and v < 1e5 else str(v)


def write(groups, out):
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    head = ["status", *FIELDS, "seen", "first seen in", "picture"]
    rows = []
    for i, g in enumerate(sorted(groups, key=lambda g: (not g["problems"], g["fields"].get("reel_no", ""))), 1):
        pic = f"tag_{i:03d}.jpg"
        cv2.imwrite(str(out / pic), g["crop"])
        status = "OK" if not g["problems"] else "CHECK: " + ", ".join(g["problems"])
        rows.append([status, *(show(g["fields"].get(f)) for f in FIELDS), len(g["sources"]), g["sources"][0], pic])
    with open(out / "tags.csv", "w", newline="", encoding="utf-8-sig") as f:
        csv.writer(f).writerows([head, *rows])
    e = html.escape
    body = "".join(f"<section class={'ok' if r[0] == 'OK' else 'check'}><img src='{e(r[-1])}'><div><h2>{e(r[1]) or 'No reel number'}</h2><p>{e(r[0])}</p><table>"
                   + "".join(f"<tr><th>{e(h)}<td>{e(str(v)) or '-'}" for h, v in zip(head[1:-1], r[1:-1])) + "</table></div></section>" for r in rows)
    (out / "tags.html").write_text("<!doctype html><meta charset=utf-8><title>Reel tags</title><style>body{font:15px system-ui;margin:20px;background:#f4f5f7;color:#1b2333}"
                                   "section{display:flex;flex-wrap:wrap;gap:20px;background:#fff;border-left:6px solid #1a9c6b;padding:14px;margin:0 0 14px;border-radius:6px}.check{border-color:#d9822b}"
                                   "img{max-width:420px;max-height:460px;object-fit:contain}h2{margin:0}p{margin:4px 0 10px}th{text-align:left;padding-right:18px;color:#5b6577;font-weight:500}</style>"
                                   f"<h1>{len(rows)} reel tags</h1>{body}", encoding="utf-8")
    return rows


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("work", type=Path)
    a.add_argument("folder", nargs="?", default="tags", choices=["tags", "raw"])
    o = a.parse_args()
    folder, out = o.work / o.folder, o.work / "tags/results"
    folder.mkdir(parents=True, exist_ok=True)
    reader, seen, n = Reader(), [], 0
    for source, img in pictures(folder, out):
        n += 1
        found = reader(img)
        seen += [(reads, crop, source) for reads, crop in found]
        if found or n % 25 == 0:
            print(f"  {source}: " + (", ".join(combine(r)[0].get("reel_no", "tag without readable reel number") for r, _ in found) if found else f"{n} pictures searched"), flush=True)
    if not n:
        raise SystemExit(f"Nothing in {folder}. Put photos of reel tags there first.")
    rows = write(group(seen), out)
    ok = sum(r[0] == "OK" for r in rows)
    print(f"\n{n} pictures, {len(rows)} different reels: {ok} OK, {len(rows) - ok} to check by eye\nOpen {out}/tags.html to compare, or tags.csv in Excel.")


if __name__ == "__main__":
    main()
