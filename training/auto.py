"""Runs the whole training process by itself; started by: bash server.sh auto

Watches the work folder and does whatever is next:
  new files in raw/                      -> the AI draws boxes, then it is your turn in review.html
  a reviewed-*.zip (reviewed/ or the Windows Downloads folder)
                                         -> trains, tests, then prepares the next photos with the better model
  new files in tags/ or videos/          -> reads the tags, counts the objects
  a new stock list in stock/, or new tags -> compares the two
After each step it writes send-to-claude/report.txt, which holds results as numbers: no reel numbers and no
file names, except inside an error message.
"""
import csv
import fcntl
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pipeline

HERE = Path(__file__).resolve().parent
FIRST, MORE = 50, 20            # reviewed photos needed for the first training, and extra ones for each next


def signature(folder, skip=None, kinds=pipeline.IMAGES | pipeline.VIDEOS | {".zip", ".json"}):
    """Changes when files are added, removed or changed. '' for an empty folder."""
    files = [p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in kinds and not p.name.startswith("~$")
             and (skip is None or skip not in p.parents)] if folder.exists() else []
    rows = sorted(f"{p.relative_to(folder)}|{p.stat().st_size}|{p.stat().st_mtime_ns}" for p in files)
    return hashlib.sha1("\n".join(rows).encode()).hexdigest() if rows else ""


def fingerprints(reviews):
    return {n: hashlib.sha1(t.encode()).hexdigest()[:12] for n, t in reviews.items()}


def still_needed(now, last):
    """How many more photos must be reviewed, or corrected again, before training is worth it. 0 or less: train now."""
    return MORE - sum(last.get(n) != h for n, h in now.items()) if last else FIRST - len(now)


def from_downloads(downloads, work):
    """Copies what the two web pages saved in the Windows Downloads folder to where it belongs. The originals stay."""
    copied = []
    if not downloads or not downloads.is_dir():
        return copied
    videos = {p.stem for p in (work / "videos").glob("*") if p.suffix.lower() in pipeline.VIDEOS}
    for p in downloads.iterdir():
        if re.fullmatch(r"reviewed-\d{8}-\d{6}(-\d+)?( ?\(\d+\))?\.zip", p.name):
            to = work / "reviewed" / p.name
        elif p.suffix == ".json" and (m := re.fullmatch(r"(.+?)(?: ?\(\d+\))?", p.stem)) and (p.stem in videos or m[1] in videos):
            to = work / "videos" / f"{p.stem if p.stem in videos else m[1]}.json"
        else:
            continue
        s = p.stat()
        if s.st_size and (not to.exists() or to.stat().st_mtime < s.st_mtime - 2):
            tmp = to.with_suffix(".part")
            shutil.copy2(p, tmp)
            tmp.replace(to)
            copied.append(to.name)
    return copied


def added_since_labelling(work):
    """True if files were put in raw/ after the AI last drew boxes. ctime, because Windows keeps a photo's old date when copying."""
    last = max((p.stat().st_mtime for p in (work / "batches").glob("2*/manifest.csv")), default=0)
    return any(p.stat().st_ctime > last for p in (work / "raw").rglob("*") if p.is_file())


def cameras_running(work):
    """server.sh holds this lock while live cameras use the graphics card."""
    file = work / ".system/live.lock"
    if not file.exists():
        return False
    with open(file) as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return False
        except OSError:
            return True


def newest(folder, pattern):
    found = sorted(folder.glob(pattern)) if folder.exists() else []
    return found[-1] if found else None


def report(work, problems):
    """Everything needed to judge the state of the work, without anything that identifies people, places or reels."""
    names = [n for n, _, _ in pipeline.read_objects()]
    version = subprocess.run(["git", "-C", str(HERE), "log", "-1", "--format=%h %cd", "--date=short"], capture_output=True, text=True).stdout.strip()
    rows = pipeline.read_manifests(work)
    out = [f"DEPOT TRAINING REPORT  {time.strftime('%Y-%m-%d %H:%M')}  version {version}",
           f"Photos labelled by the AI: {len(rows)}, from {len({r['scene'] for r in rows})} scenes"]
    try:
        reviews = pipeline.read_reviews(work, len(names))
        count = Counter(names[int(line.split()[0])] for t in reviews.values() for line in t.splitlines())
        out.append(f"Photos reviewed: {len(reviews)}, from {len({r['scene'] for r in rows if r['name'] in reviews})} scenes")
        out.append("Reviewed boxes: " + (", ".join(f"{n} {count[n]}" for n in names if count[n]) or "none"))
        changed, compared, added, gone = pipeline.corrections(work)
        if compared:
            out.append(f"Corrections: {changed} of {compared} photos changed, {added} boxes added or moved, {gone} removed or moved")
    except Exception as e:
        out.append(f"Reviewed photos could not be read: {e}")
    if t := newest(work / "models", "*/report.txt"):
        out += ["", f"NEWEST MODEL ({t.parent.name})", t.read_text(encoding="utf-8").strip()]
    if (t := work / "tags/results/tags.csv").exists():
        with open(t, newline="", encoding="utf-8-sig") as f:
            status = [r["status"] for r in csv.DictReader(f)]
        why = Counter(w for s in status if s != "OK" for w in s.removeprefix("CHECK: ").split(", "))
        out += ["", f"REEL TAGS: {len(status)} reels, {status.count('OK')} OK", *(f"  {n} x {w}" for w, n in why.most_common())]
    if (t := work / "stock/results/summary.txt").exists():
        out += ["", "STOCK CHECK", t.read_text(encoding="utf-8").rstrip()]
    if (t := work / "cameras/summary.txt").exists():
        out += ["", "LIVE CAMERAS, last seen " + time.strftime("%Y-%m-%d %H:%M", time.localtime(t.stat().st_mtime)), t.read_text(encoding="utf-8").rstrip()]
    for i, s in enumerate(sorted((work / "videos/results").glob("*/summary.txt")), 1):
        out += ["", f"VIDEO {i}: " + s.read_text(encoding="utf-8").strip().split(": ", 1)[-1]]
    for step, text in problems.items():
        out += ["", f"PROBLEM in {step}:", text]
    folder = work / "send-to-claude"
    folder.mkdir(exist_ok=True)
    text = "\n".join(out) + "\n"
    (folder / "report.txt").write_text(text, encoding="utf-8")
    pictures = {"ai_boxes.jpg": newest(work / "batches", "2*/samples.jpg"), "model_test.jpg": newest(work / "models", "*/*_pred.jpg")}
    for name, p in pictures.items():
        if p:
            shutil.copy(p, folder / name)
    return text


class Auto:
    def __init__(self, work, downloads=None, windows=False):
        self.work, self.downloads, self.windows = work, downloads, windows
        self.file = work / ".system/auto.json"
        self.done = json.loads(self.file.read_text()) if self.file.exists() else {}
        self.done = {k: v for k, v in self.done.items() if not isinstance(v, int)}     # an earlier version stored a count here
        self.failed, self.problems, self.seen, self.told = {}, {}, {}, None

    def say(self, text):
        if text != self.told:
            print(f"{time.strftime('%H:%M')}  {text}", flush=True)
        self.told = text

    def finish(self, step, mark):
        self.done[step] = mark
        self.file.write_text(json.dumps(self.done))
        self.problems.pop(step, None)

    def run(self, step, *command):
        """One server.sh command, shown on screen. Its last lines are kept for the report if it fails."""
        p = subprocess.Popen(["bash", str(HERE / "server.sh"), *command], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
        tail = []
        for line in p.stdout:
            print("       " + line, end="", flush=True)
            tail = (tail + [line.rstrip()])[-12:]
        if p.wait() == 0:
            return True
        # The user's home folder is written as ~ in the report.
        self.problems[step] = "\n".join(tail).replace(str(Path.home()), "~")
        return False

    def tell(self, open_folder=True):
        text = report(self.work, self.problems)
        copied = sent = False
        if (self.work / ".system/results/.git").exists():
            p = subprocess.run(["bash", str(HERE / "server.sh"), "send"], capture_output=True, text=True)
            sent = p.returncode == 0
            if not sent:
                self.say((p.stderr.strip().splitlines() or ["The report could not be sent."])[-1])
        if self.windows and not sent:
            try:
                copied = subprocess.run(["clip.exe"], input=text.encode("utf-16"), timeout=20).returncode == 0
                if open_folder:
                    subprocess.run(["explorer.exe", "."], cwd=self.work / "send-to-claude", timeout=20)
            except (OSError, subprocess.TimeoutExpired):
                pass
        print("\a", end="")
        self.say("Report sent to your private GitHub repository." if sent else "Report ready" + (": press Ctrl+V in the Claude chat to send it." if copied else f": {self.work}/send-to-claude/report.txt"))

    def is_new(self, step, mark):
        """True once a folder has changed and then stayed the same between two looks, so copying has finished."""
        steady, self.seen[step] = self.seen.get(step) == mark, mark
        return bool(mark) and steady and mark not in (self.done.get(step), self.failed.get(step))

    def simple(self, step, mark, *command):
        ok = self.run(step, *command)
        if ok:
            self.finish(step, mark)
        else:
            self.failed[step] = mark
        return ok

    def again_next_start(self):
        """Not again and again now, but once more when the program is next started."""
        self.failed["reviewed"] = self.done.pop("reviewed", None)
        self.file.write_text(json.dumps(self.done))

    def your_turn(self):
        z = newest(self.work / "batches", "to-review-*.zip")
        if z:
            self.say(f"YOUR TURN: in another Ubuntu window, run  bash {HERE}/server.sh review  and check the boxes ({z.name}). After Save reviewed zip I continue by myself.")

    def training(self):
        """'running', 'finished' or 'stopped', from server.sh."""
        out = subprocess.run(["bash", str(HERE / "server.sh"), "status"], capture_output=True, text=True).stdout
        state = "running" if out.startswith("Training is running") else "finished" if out.startswith("Training is finished") else "stopped"
        return state, out.strip()

    def step(self):
        """Does the next thing, if any. Returns True if something was done."""
        for name in from_downloads(self.downloads, self.work):
            self.say(f"Took {name} from Downloads")
        if self.done.get("busy"):                          # a training this program started, perhaps before a restart
            state, out = self.training()
            if state == "running":
                self.say(" ".join(out.splitlines()[:2]))
                return False
            count = self.done.pop("busy")
            if state == "finished":
                self.finish("train", count)
                self.say("Training finished. Preparing the next photos with the new model")
                self.run("next photos", "next")
            else:
                self.problems["training"] = out.replace(str(Path.home()), "~")
                self.again_next_start()
                self.say("Training stopped before it was finished. It starts again the next time you start this program.")
            self.tell()
            if state == "finished":
                self.your_turn()
            return True
        if cameras_running(self.work):
            self.say("Live cameras are running. The rest waits until you stop them.")
            return False
        mark = signature(self.work / "raw")
        if self.is_new("label", mark):
            self.say("New photos or videos: the AI is drawing boxes")
            ok = self.simple("label", mark, "label")
            self.tell()
            if ok:
                self.your_turn()
            return True
        mark = signature(self.work / "reviewed")
        if self.is_new("reviewed", mark):
            self.finish("reviewed", mark)
            try:
                count = fingerprints(pipeline.read_reviews(self.work, len(pipeline.read_objects())))
            except Exception as e:                         # a damaged zip, or one made with another object list
                self.problems["reviewed photos"] = str(e) or type(e).__name__
                self.say(f"A reviewed zip cannot be used: {self.problems['reviewed photos']}")
                self.again_next_start()
                self.tell()
                return True
            self.problems.pop("reviewed photos", None)
            missing = still_needed(count, self.done.get("train"))
            if missing > 0:
                self.say(f"{len(count)} photos reviewed. Training starts by itself after {missing} more, or after correcting that many again.")
            elif self.run("training", "train"):
                self.problems.pop("training", None)
                self.done["busy"] = count
                self.file.write_text(json.dumps(self.done))
            else:
                self.again_next_start()
                self.tell()
            return True
        for step, folder, skip in (("tags", "tags", "tags/results"), ("video", "videos", "videos/results")):
            mark = signature(self.work / folder, self.work / skip)
            if self.is_new(step, mark):
                self.say(f"New files in {folder}")
                self.simple(step, mark, step)
                self.tell()
                return True
        listed, tags = signature(self.work / "stock", self.work / "stock/results", {".xlsx", ".xlsm", ".csv"}), self.work / "tags/results/tags.csv"
        mark = listed + hashlib.sha1(tags.read_bytes()).hexdigest() if listed and tags.exists() else ""
        if self.is_new("stock", mark):
            self.say("Comparing the reel tags with the stock list")
            if self.simple("stock", mark, "stock"):
                self.say("Open stock/results/stock_check.xlsx to see every reel.")
            self.tell()
            return True
        return False


def main():
    if sys.argv[1] == "--report":
        print(report(Path(sys.argv[2]), {}))
        return
    work = Path(sys.argv[1])
    auto = Auto(work, Path(sys.argv[2]) if len(sys.argv) > 2 and sys.argv[2] else None, windows=len(sys.argv) > 2)
    print(f"Watching {work}. Leave this window open; press Ctrl+C to stop.\nPut photos and videos in raw, one folder per place.\n", flush=True)
    if "label" not in auto.done and any((work / "batches").glob("2*/manifest.csv")) and not added_since_labelling(work):
        auto.finish("label", signature(work / "raw"))      # labelled before this program existed
        auto.your_turn()
    while True:
        if not auto.step():
            time.sleep(5 if not auto.done.get("busy") else 30)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nStopped. Start it again at any time; it continues where it was.")
