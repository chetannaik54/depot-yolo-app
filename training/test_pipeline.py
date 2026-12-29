"""python -m unittest training/test_pipeline.py   (needs only numpy and opencv)"""
import datetime as dt
import os
import subprocess
import sys
import time
import tempfile
import unittest
import zipfile
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import pipeline as p
import auto
import speed_test
import stock_check as sc
import tag_reader as tr
import video_test as v

BOX = (10, 10, 110, 110)


class Pipeline(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.work = Path(self.dir.name)
        self.addCleanup(self.dir.cleanup)

    def photo(self, rel, seed):
        f = self.work / "raw" / rel
        f.parent.mkdir(parents=True, exist_ok=True)
        small = np.random.default_rng(seed).integers(0, 255, (12, 16, 3), np.uint8)
        cv2.imwrite(str(f), cv2.resize(small, (320, 240), interpolation=cv2.INTER_NEAREST))

    def review(self, name, labels, classes=None):
        (self.work / "reviewed").mkdir(exist_ok=True)
        with zipfile.ZipFile(self.work / "reviewed" / name, "w") as z:
            z.writestr("classes.txt", "\n".join(classes or [n for n, _, _ in p.read_objects()]) + "\n")
            for n, t in labels.items():
                z.writestr(f"labels/{n}.txt", t)

    def test_objects_file(self):
        o = p.read_objects()
        self.assertEqual(o[0], ("person", [], ["person"]))
        self.assertIn("forklift", [n for n, ph, _ in o if ph])

    def test_forklift_beats_truck_but_not_the_person_driving_it(self):
        inside = (30, 20, 70, 100)
        got = p.merge([(5, .4, BOX)], [(4, .9, (12, 12, 112, 112)), (0, .8, inside), (4, .7, (300, 0, 400, 100))], {2, 3, 4})
        self.assertEqual(sorted(c for c, _, _ in got), [0, 4, 5])
        self.assertIn((4, .7, (300, 0, 400, 100)), got)

    def test_a_box_around_a_column_of_reels_is_dropped(self):
        top, bottom, column, other = (0, 0, 50, 100), (0, 100, 50, 200), (0, 0, 52, 202), (80, 0, 130, 200)
        got = p.merge([(3, .3, top), (3, .3, bottom), (3, .7, column), (3, .4, other)], [], set())
        self.assertEqual({d[2] for d in got}, {top, bottom, other})

    def test_label_again_keeps_reviewed_photos(self):
        self.photo("cam1/a.jpg", 1)
        p.prelabel(self.work, labeller=lambda i: [(1, .9, BOX)])
        self.photo("cam2/b.jpg", 2)
        p.prelabel(self.work, labeller=lambda i: [(1, .9, BOX)])
        self.review("reviewed-1.zip", {"cam1_a": ""})
        z = p.prelabel(self.work, labeller=lambda i: [(3, .9, BOX)], again=True)
        with zipfile.ZipFile(z) as f:
            self.assertEqual([n for n in f.namelist() if n.startswith("labels/")], ["labels/cam2_b.txt"])
            self.assertTrue(f.read("labels/cam2_b.txt").startswith(b"3 "))
        self.assertEqual(sorted(r["name"] for r in p.read_manifests(self.work)), ["cam1_a", "cam2_b"])

    def test_one_box_when_two_special_names_match(self):
        self.assertEqual(p.merge([(5, .4, BOX), (6, .6, (11, 11, 111, 111))], [], set()), [(6, .6, (11, 11, 111, 111))])

    def test_prelabel_skips_copies_and_finished_material(self):
        self.photo("cam1/a.jpg", 1)
        self.photo("cam1/b.jpg", 1)       # same picture again
        self.photo("cam2/a.jpg", 2)       # same file name, other camera
        ai = lambda img: [(5, .9, BOX)]
        z = p.prelabel(self.work, labeller=ai)
        with zipfile.ZipFile(z) as f:
            self.assertEqual(sorted(n for n in f.namelist() if n.startswith("images/")), ["images/cam1_a.jpg", "images/cam2_a.jpg"])
            self.assertEqual(f.read("labels/cam1_a.txt").decode(), "5 0.187500 0.250000 0.312500 0.416667\n")
        self.assertIsNone(p.prelabel(self.work, labeller=ai), "a skipped copy must not come back as new")
        self.photo("cam1/c.jpg", 3)
        with zipfile.ZipFile(p.prelabel(self.work, labeller=ai)) as f:
            self.assertIn("images/cam1_c.jpg", f.namelist())
            self.assertNotIn("images/cam2_a.jpg", f.namelist())

    def test_zips_are_unpacked_once_and_odd_files_ignored(self):
        self.photo("x.jpg", 1)
        raw = self.work / "raw"
        with zipfile.ZipFile(raw / "phone.zip", "w") as z:
            z.write(raw / "x.jpg", "pallet/a.jpg")
        (raw / "x.jpg").unlink()
        (raw / "bad.zip").write_bytes(b"cut off")
        (raw / "notes.txt").write_text("hi")
        p.prelabel(self.work, labeller=lambda img: [(5, .9, BOX)])
        self.assertEqual([r["source"] for r in p.read_manifests(self.work)], ["phone/pallet/a.jpg"])
        self.assertTrue(next(self.work.glob("batches/2*/samples.jpg")).stat().st_size > 1000)
        self.assertIsNone(p.prelabel(self.work, labeller=lambda img: []))

    def test_a_model_downloaded_by_hand_is_used(self):
        import os
        (self.work / "yolo26x.pt").write_text("model")
        here = os.getcwd()
        (self.work / "run").mkdir()
        os.chdir(self.work / "run")
        self.addCleanup(os.chdir, here)
        self.assertEqual(p.fetch("yolo26x.pt", self.work), "yolo26x.pt")
        self.assertEqual(Path("yolo26x.pt").read_text(), "model")

    def test_scenes_never_cross_the_split(self):
        scenes = {f"s{s}_{i}": f"s{s}" for s in range(20) for i in range(5)}
        cls = {n: {0, 1} if int(n[1:].split("_")[0]) % 4 == 0 else {0} for n in scenes}
        parts = p.split_groups(scenes, cls)
        self.assertEqual(sorted(sum(parts.values(), [])), sorted(scenes))
        used = [{scenes[n] for n in ns} for ns in parts.values()]
        self.assertFalse(used[0] & used[1] or used[0] & used[2] or used[1] & used[2])
        for k, ns in parts.items():
            self.assertTrue(any(1 in cls[n] for n in ns), f"object 1 missing from {k}")
        self.assertGreater(len(parts["train"]), 60)

    def test_app_photos_taken_together_are_one_scene(self):
        a, b, c = (p.scene_of(Path(f"pallet/pallet_{ms}.jpg")) for ms in (1798520400000, 1798520430000, 1798529400000))
        self.assertEqual(a, b)
        self.assertNotEqual(a, c)

    def test_small_memory_uses_few_loaders(self):
        self.assertEqual([p.loaders(8.2, 20), p.loaders(64, 20), p.loaders(2, 4), p.loaders(64, 2)], [2, 8, 1, 2])

    def test_reviews_are_checked(self):
        import os
        self.review("reviewed-1.zip", {"a": "0 0.5 0.5 0.1 0.1\n", "b": ""})
        self.review("reviewed-2.zip", {"a": "1 0.5 0.5 0.1 0.1\n"})
        os.utime(self.work / "reviewed/reviewed-1.zip", (1, 1))
        self.assertEqual(p.read_reviews(self.work, 13), {"a": "1 0.5 0.5 0.1 0.1\n", "b": ""})
        self.review("reviewed-3.zip", {"a": "13 0.5 0.5 0.1 0.1\n"})
        with self.assertRaises(AssertionError):
            p.read_reviews(self.work, 13)
        self.review("reviewed-3.zip", {}, classes=["person", "truck"])
        with self.assertRaises(AssertionError):
            p.read_reviews(self.work, 13)



class VideoCounting(unittest.TestCase):
    """The same rules as the tablet app; the line runs down the middle, IN is towards the left."""
    LINE = {"name": "Gate", "a": [0.5, 0], "b": [0.5, 1]}

    def walk(self, scene, xs, name="carton", step=100):
        c = v.Counter2D(scene)
        for i, x in enumerate(xs):
            c.step([] if x is None else [(1, name, (x - .05, .3, x + .05, .5))], i * step)
        c.finish()
        return c

    def total(self, c):
        return sum(c.counts[0]["IN"].values()), sum(c.counts[0]["OUT"].values())

    def test_directions(self):
        right = [.2, .3, .4, .6, .7]
        self.assertEqual(self.total(self.walk({"lines": [self.LINE]}, right)), (0, 1))
        self.assertEqual(self.total(self.walk({"lines": [self.LINE]}, right[::-1])), (1, 0))

    def test_jitter_on_the_line_counts_once(self):
        self.assertEqual(sum(self.total(self.walk({"lines": [self.LINE]}, [.3, .4, .45, .51, .49, .51, .49, .51, .6]))), 1)

    def test_only_the_chosen_object(self):
        line = dict(self.LINE, object="pallet")
        self.assertEqual(self.total(self.walk({"lines": [line]}, [.2, .3, .4, .6])), (0, 0))

    def test_zone_stay_uses_video_time(self):
        zone = {"name": "Dock", "points": [[.4, 0], [.9, 0], [.9, 1], [.4, 1]]}
        c = self.walk({"zones": [zone]}, [.1, .2] + [.6] * 30 + [.1] * 15)
        self.assertEqual(c.stays, [[3.0]])
        self.assertEqual([e[5] for e in c.events], ["enter", "leave after 3.0 s"])
        self.assertEqual(self.walk({"zones": [zone]}, [.1, .2] + [.6] * 30 + [None] * 60).stays, [[2.9]])

    def test_summary_compares_with_your_count(self):
        scene = {"lines": [dict(self.LINE, expect_in=0, expect_out=2)]}
        text, ok = v.summary("a.mp4", scene, self.walk(scene, [.2, .3, .4, .6]), 1)
        self.assertFalse(ok)
        self.assertIn("IN  0   CORRECT", text)
        self.assertIn("OUT 1  (carton 1)   WRONG: you counted 2", text)

    def test_clock(self):
        self.assertEqual([v.clock(0), v.clock(59960), v.clock(125300)], ["0:00.0", "1:00.0", "2:05.3"])

    def test_frames_follow_video_time(self):
        with tempfile.TemporaryDirectory() as d:
            f = str(Path(d) / "a.mp4")
            w = cv2.VideoWriter(f, cv2.VideoWriter_fourcc(*"mp4v"), 30, (64, 48))
            for _ in range(90):
                w.write(np.zeros((48, 64, 3), np.uint8))
            w.release()
            times = [ms for ms, _ in v.read(f, 10)]
        self.assertTrue(29 <= len(times) <= 31, len(times))
        self.assertAlmostEqual(times[-1], 2900, delta=70)


class Automation(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.work = Path(self.dir.name) / "work"
        self.down = Path(self.dir.name) / "Downloads"
        for d in (self.work / "videos", self.work / "reviewed", self.work / "raw", self.work / ".system", self.down):
            d.mkdir(parents=True)

    def test_only_our_files_are_taken_from_downloads(self):
        (self.work / "videos/IMG_1.mp4").write_text("v")
        for n in ("reviewed-20261229-080931.zip", "reviewed-20261229-080931 (1).zip", "salary.zip", "reviewed-notes.zip", "IMG_1 (2).json", "other.json", "reviewed-20261229-090000.zip.crdownload"):
            (self.down / n).write_text("x")
        self.assertEqual(sorted(auto.from_downloads(self.down, self.work)), ["IMG_1.json", "reviewed-20261229-080931 (1).zip", "reviewed-20261229-080931.zip"])
        self.assertEqual(auto.from_downloads(self.down, self.work), [])
        self.assertEqual(len(list(self.down.iterdir())), 7)

    def test_waits_until_copying_has_finished(self):
        a = auto.Auto(self.work)
        self.assertFalse(a.is_new("label", ""))
        self.assertEqual([a.is_new("label", m) for m in ("1", "2", "2")], [False, False, True])
        a.finish("label", "2")
        self.assertFalse(a.is_new("label", "2"))
        self.assertFalse(auto.Auto(self.work).is_new("label", "2"), "remembered after a restart")

    def test_interrupted_training_starts_again_next_time_only(self):
        a = auto.Auto(self.work)
        a.done.update(busy=60, reviewed="m")
        a.training, a.tell = lambda: ("stopped", "Killed"), lambda: None
        a.step()
        self.assertNotIn("busy", a.done)
        self.assertEqual([a.is_new("reviewed", "m") for _ in range(3)], [False] * 3)
        b = auto.Auto(self.work)
        self.assertEqual([b.is_new("reviewed", "m") for _ in range(2)], [False, True])

    def test_unusable_review_is_reported(self):
        (self.work / "reviewed/reviewed-1.zip").write_text("not a zip")
        a = auto.Auto(self.work)
        a.tell = lambda: None
        a.step(), a.step()
        self.assertIn("zip", a.problems["reviewed photos"])

    def test_photos_added_before_the_first_start_are_noticed(self):
        (self.work / "raw/a.jpg").write_text("x")
        (self.work / "batches/20260101-000000").mkdir(parents=True)
        m = self.work / "batches/20260101-000000/manifest.csv"
        m.write_text("")
        os.utime(m, (time.time() + 60,) * 2)
        self.assertFalse(auto.added_since_labelling(self.work))
        os.utime(m, (1e9, 1e9))
        self.assertTrue(auto.added_since_labelling(self.work))

    def test_when_to_train(self):
        some = lambda n, text="0 .5 .5 .1 .1": auto.fingerprints({f"p{i}": text for i in range(n)})
        self.assertEqual([auto.still_needed(some(n), None) for n in (0, 49, 50)], [50, 1, 0])
        self.assertEqual([auto.still_needed(some(n), some(100)) for n in (100, 119, 120)], [20, 1, 0])
        self.assertEqual(auto.still_needed({**some(100), **some(20, "corrected")}, some(100)), 0)

    def test_corrections_are_counted(self):
        (self.work / "batches").mkdir()
        def put(path, labels):
            with zipfile.ZipFile(self.work / path, "w") as z:
                for n, t in labels.items():
                    z.writestr(f"labels/{n}.txt", t)
        put("batches/to-review-20261229-080931.zip", {"a": "0 0.5 0.5 0.1 0.1\n", "b": "3 0.2 0.2 0.1 0.1\n3 0.8 0.8 0.1 0.1\n", "c": ""})
        put("reviewed/reviewed-20261229-080931.zip", {"a": "0 0.500001 0.5 0.1 0.1\n", "b": "3 0.2 0.2 0.1 0.1\n1 0.8 0.8 0.1 0.1\n1 0.4 0.4 0.1 0.1\n"})
        self.assertEqual(p.corrections(self.work), (1, 2, 2, 1))

    def test_failed_conversion_does_not_spoil_the_training(self):
        def run(cmd, env=None):
            if cmd[2] == "fit":
                Path(cmd[4]).mkdir(parents=True)
                (Path(cmd[4]) / "report.txt").write_text("scores\n")
            else:
                self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "")
            return subprocess.CompletedProcess(cmd, cmd[2] == "convert")
        out = p.train(self.work, ["--imgsz", "640"], run=run)
        self.assertIn("model.pt) is fine", (out / "report.txt").read_text())
        with self.assertRaises(SystemExit):
            p.train(self.work, ["--imgsz", "640"], run=lambda cmd, env=None: subprocess.CompletedProcess(cmd, 1))

    def test_report_has_no_reel_numbers_or_file_names(self):
        (self.work / "tags/results").mkdir(parents=True)
        (self.work / "tags/results/tags.csv").write_text("status,reel_no,first seen in\nOK,B301777,secret.jpg\n\"CHECK: a number is missing\",B301778,x.jpg\n")
        text = auto.report(self.work, {})
        self.assertIn("2 reels, 1 OK", text)
        self.assertIn("1 x a number is missing", text)
        self.assertNotIn("B30177", text)
        self.assertNotIn("secret", text)

    def test_next_photos_cover_scenes_and_doubts(self):
        scenes = {f"{s}{i}": s for s in "abc" for i in range(4)}
        self.assertEqual(p.pick_next(scenes, {n: int(n[1]) for n in scenes}, 4), ["a3", "b3", "c3", "a2"])


class ReelTags(unittest.TestCase):
    ROWS = [("BF", "18"), ("GSM", "120"), ("SIZE", "1650"), ("KCS", "812"), ("LENGTH", "4,100.00"), ("SHADE", "NATURAL"), ("GRADE", "AG"),
            ("BEELNO", "B301777"), ("DoeumentDate", "03-12-2026"), ("MILLNAME", "EXAMPLE"), ("MILLNO.", "363111")]
    WANT = {"bf": 18, "gsm": 120, "size_mm": 1650, "kgs": 812, "length_m": 4100, "shade": "NATURAL", "grade": "AG", "reel_no": "B301777",
            "date": "2026-12-03", "mill": "EXAMPLE", "mill_no": "363111"}

    def lines(self, rows=None, degrees=0, lift=0, x0=0):
        a = np.radians(degrees)
        turn = np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])
        box = lambda x, y, w: (np.array([[x, y], [x + w, y], [x + w, y + 20], [x, y + 20]], float) + [x0, 0]) @ turn
        return [q for i, (k, v) in enumerate(rows or self.ROWS) for q in ((k, .9, box(0, i * 32, 90)), (v, .9, box(300, i * 32 - lift, 70)))]

    def test_misspelt_names_and_tilt(self):
        for degrees in (0, 12, -15):
            (fields, _, _), = tr.parse(self.lines(degrees=degrees))
            self.assertEqual(fields, self.WANT)

    def test_values_that_bend_upwards_stay_on_their_line(self):
        (fields, _, _), = tr.parse(self.lines(lift=14))
        self.assertEqual(fields, self.WANT)

    def test_photographed_from_the_side(self):
        """Lines fan out: level at the top, steep at the bottom, by more than a whole row at the values."""
        fan = [(t, c, np.array([[x, y + x * y * 0.0004] for x, y in q])) for t, c, q in self.lines()]
        (fields, _, _), = tr.parse(fan)
        self.assertEqual(fields, self.WANT)

    def test_two_tags_side_by_side(self):
        other = [(k, {"BEELNO": "C410002", "KCS": "550"}.get(k, val)) for k, val in self.ROWS]
        got = tr.parse(self.lines() + self.lines(other, x0=700))
        self.assertEqual([(t[0]["reel_no"], t[0]["kgs"]) for t in got], [("B301777", 812), ("C410002", 550)])

    def test_name_and_value_in_one_line(self):
        self.assertEqual(tr.label_of("REEL NO. B301777"), ("reel_no", "B301777"))
        self.assertEqual(tr.label_of("NATURAL"), (None, ""))

    def test_status_needs_matching_weight_and_two_equal_reads(self):
        self.assertEqual(tr.combine([self.WANT, self.WANT])[1], [])
        self.assertEqual(tr.combine([self.WANT])[1], ["reel number uncertain"])
        wrong = dict(self.WANT, kgs=594)
        self.assertEqual(tr.combine([wrong, wrong])[1], ["weight does not match GSM x size x length"])
        self.assertEqual(tr.combine([wrong, wrong, self.WANT])[0]["kgs"], 812)
        self.assertEqual(tr.combine([dict(self.WANT, reel_no="B301777"), dict(self.WANT, reel_no="8301777")])[1], ["reel number uncertain"])

    def test_same_tag_misread_is_not_a_second_reel(self):
        pic = np.zeros((5, 5, 3), np.uint8)
        a, b = [self.WANT] * 3, [dict(self.WANT, reel_no="8301777")]
        self.assertEqual(len(tr.group([(a, pic, "1"), (b, pic, "2")])), 1)
        self.assertEqual(len(tr.group([(a, pic, "1"), ([dict(b[0], kgs=700.0)], pic, "2")])), 2)


class StockCheck(unittest.TestCase):
    TODAY = dt.date(2026, 12, 29)

    def tag(self, no, **kw):
        return {"reel_no": no, "kgs": 812.0, "gsm": 120.0, "size": 1650.0, "bf": 18.0, "date": dt.date(2026, 12, 3), "sure": True, "weight_ok": True, "source": "a.jpg", "picture": "t.jpg", **kw}

    def reel(self, no, **kw):
        return {"reel_no": no, "kgs": 812.0, "balance": None, "gsm": 120.0, "size": 1650.0, "bf": 18.0, "date": None, "place": "", **kw}

    def status(self, reels, tags):
        return {r["reel_no"]: (r["status"], r["why"]) for r in sc.check(reels, tags, self.TODAY)}

    def test_each_status(self):
        got = self.status([self.reel("A1001"), self.reel("A1002", kgs=700.0), self.reel("A1003"), self.reel("A1004", balance=0.0), self.reel("A1005", balance=0.0), self.reel("A1006", balance=300.0)],
                          [self.tag("A1001"), self.tag("A1002"), self.tag("X7777"), self.tag("A1005"), self.tag("A1006"), self.tag("Y88", sure=False), self.tag("", sure=False)])
        self.assertEqual(got["A1001"], ("OK", ""))
        self.assertEqual(got["A1002"], ("DIFFERENT", "weight: list 700, tag 812 (part used?)"))
        self.assertEqual(got["A1003"][0], "NOT SEEN")
        self.assertNotIn("A1004", got)
        self.assertEqual(got["A1005"], ("DIFFERENT", "the list says it is used up"))
        self.assertEqual(got["A1006"][0], "OK")
        self.assertIn("300 of 812 kg left", got["A1006"][1])
        self.assertEqual(got["X7777"][0], "NOT IN LIST")
        self.assertEqual((got["Y88"][0], got[""][0]), ("CHECK TAG", "CHECK TAG"))

    def test_equal_weight_and_balance_give_one_reason_and_strangers_are_not_old_stock(self):
        rows = sc.check([self.reel("A1001", kgs=700.0, balance=700.0)], [self.tag("A1001"), self.tag("X7777", date=dt.date(2025, 1, 1))], self.TODAY)
        self.assertEqual([r["why"] for r in rows if r["listed"]], ["weight: list 700, tag 812"])
        self.assertEqual(dict(sc.summary(rows, [self.reel("A1001")]))["Older than 90 days"], 0)

    def test_misread_number_needs_other_numbers_to_agree(self):
        self.assertEqual(self.status([self.reel("B301777")], [self.tag("8301777")]), {"B301777": ("CHECK TAG", "tag was read as 8301777")})
        self.assertEqual(self.status([self.reel("301777")], [self.tag("B301777")])["301777"][0], "CHECK TAG")
        other = self.status([self.reel("B301777", kgs=500.0)], [self.tag("B301778")])
        self.assertEqual((other["B301777"][0], other["B301778"][0]), ("NOT SEEN", "NOT IN LIST"))
        two = self.status([self.reel("B301777"), self.reel("B301779")], [self.tag("B301778")])
        self.assertEqual((two["B301777"][0], two["B301779"][0], two["B301778"][0]), ("NOT SEEN", "NOT SEEN", "NOT IN LIST"))

    def test_units_places_and_unreliable_tags(self):
        for size, kgs in ((165, 812), (65, 0.812), (1650, 811)):
            self.assertEqual(self.status([self.reel("A1001", size=float(size), kgs=float(kgs))], [self.tag("A1001")])["A1001"][0], "OK", size)
        reels = [self.reel("A1001", place="Bay 1"), self.reel("A1002", place="Bay-2")]
        got = self.status(reels, [self.tag("A1001", source="bay2/x.jpg"), self.tag("A1002", source="Bay 2/x.jpg")])
        self.assertEqual((got["A1001"], got["A1002"][0]), (("DIFFERENT", "place: list Bay 1, seen in bay2"), "OK"))
        self.assertEqual(self.status([self.reel("A1001", kgs=700.0)], [self.tag("A1001", weight_ok=False)])["A1001"][0], "CHECK TAG")
        self.assertIn("2 times", self.status([self.reel("A1001")] * 2, [self.tag("A1001")])["A1001"][1])

    def test_dates_and_numbers_as_written(self):
        for t in ("03-12-2026", "3/12/26", "03.12.2026", "2026-12-03", "3 Dec 2026", "03-Dec-26", "2026-12-03 10:15:00"):
            self.assertEqual(sc.day(t), dt.date(2026, 12, 3), t)
        self.assertEqual([sc.number(v) for v in ("1,24,500.50", "812 kg", '55.1"', "", "n/a", 7)], [124500.5, 812, 55.1, None, None, 7])

    def test_whole_run_with_excel_and_csv(self):
        import openpyxl
        with tempfile.TemporaryDirectory() as d:
            w = Path(d)
            (w / "stock").mkdir(), (w / "tags/results").mkdir(parents=True)
            (w / "tags/results/tags.csv").write_text("status,reel_no,gsm,size_mm,kgs,length_m,bf,date,first seen in,picture\nOK,B301777,120,1650,812,4100,18,2026-12-03,a.jpg,tag_001.jpg\n")
            b = openpyxl.Workbook()
            b.active.append(["some notes"])
            s = b.create_sheet("Reels")
            for row in (["Company stock report"], [], ["Sr", "Reel No.", "Mill Name", "GSM", "Deckle (in cm)", "Net Wt", "Balance Kgs", "GRN Date"], [1, "B301777", "X", 120, 165, 812, 400, dt.datetime(2026, 5, 1)],
                        [2, 256234.0, "=1+1", 120, 165, 812, 812, "01/12/2026"], ["Total", None, None, None, None, 1624]):
                s.append(row)
            b.save(w / "stock/list.xlsx")
            (w / "stock/~$list.xlsx").write_text("lock")
            old, sys.argv = sys.argv, ["x", d]
            try:
                sc.main()
            finally:
                sys.argv = old
            out = openpyxl.load_workbook(w / "stock/results/stock_check.xlsx")
            rows = [[c.value for c in r] for r in out["All reels"].iter_rows(min_row=2)]
            self.assertEqual([(r[0], r[1]) for r in rows], [("NOT SEEN", "256234"), ("OK", "B301777")])
            self.assertEqual(out["Use first"]["B2"].value, "B301777")
            self.assertIn("NOT SEEN: 1", (w / "stock/results/summary.txt").read_text())
            (w / "l.csv").write_text("Batch;Qty\nB301777;812\n")
            self.assertEqual(sc.read_stock(w / "l.csv")[0][0]["kgs"], 812)
            (w / "m.csv").write_text("Item,Amount\nB301777,812\n")
            with self.assertRaisesRegex(SystemExit, "Item, Amount"):
                sc.read_stock(w / "m.csv")

    def test_text_from_a_list_never_becomes_a_formula(self):
        import openpyxl
        with tempfile.TemporaryDirectory() as d:
            reels = [self.reel('=HYPERLINK("http://x1")', place="=1+1")]
            sc.write(sc.check(reels, [], self.TODAY), reels, Path(d) / "o.xlsx", "l", self.TODAY)
            s = openpyxl.load_workbook(Path(d) / "o.xlsx")["All reels"]
            self.assertEqual((s["B2"].data_type, s["D2"].data_type), ("s", "s"))


class SpeedTest(unittest.TestCase):
    def test_camera_count_keeps_a_margin(self):
        self.assertEqual(speed_test.cameras_for(300, 5), 42)
        self.assertEqual(speed_test.cameras_for(257, 5), 35)
        self.assertEqual(speed_test.cameras_for(0.5, 5), 0)

    def test_picks_the_heaviest_model_that_keeps_up(self):
        rows = [("n", 640, 16, 900, 126), ("s", 960, 16, 300, 42), ("m", 1280, 8, 90, 12)]
        self.assertEqual(speed_test.recommend(rows, 36)[0], "s")
        self.assertIsNone(speed_test.recommend(rows, 500))


if __name__ == "__main__":
    unittest.main()
