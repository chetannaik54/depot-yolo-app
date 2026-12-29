"""python -m unittest training/test_pipeline.py   (needs only numpy and opencv)"""
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import pipeline as p
import speed_test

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
        self.review("reviewed-3.zip", {}, classes=["person", "forklift"])
        with self.assertRaises(AssertionError):
            p.read_reviews(self.work, 13)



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
