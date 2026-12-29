"""How many cameras can this server handle?

  pip install "ultralytics>=8.4.0"            (ideally in its own virtual environment)
  python speed_test.py --cameras 36 --fps 5 --video clip.mp4

Tries several model and image sizes for a few seconds each (2-5 minutes in total) and says which ones keep up.
Times the whole job per frame: resizing, detection and clean-up of the boxes. --video also measures reading
video, which often runs out before the GPU does; use a real recording from one of your cameras.

It uses the GPU fully while it runs. On a live server, run it at a quiet time: other work slows down, and the
result is lower than on an idle machine. It changes nothing except writing speed_report.txt and downloading
the standard test models to the current folder. To test your own: --models model.pt model.onnx
"""
import argparse
import os
import platform
import subprocess
import threading
import time
from pathlib import Path

HEADROOM = 0.7          # plan with 70 % of the measured speed: busy scenes, other software, hot days


def cameras_for(frames_per_s, fps):
    return int(frames_per_s * HEADROOM / fps + 1e-9)


def recommend(rows, cameras):
    """rows: (model, size, batch, frames/s, cameras). Largest work per frame that still keeps up; None if nothing does."""
    good = [r for r in rows if r[4] >= cameras]
    return min(good, key=lambda r: r[3]) if good else None


def gpu_status():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=index,name,utilization.gpu,memory.used,memory.total,driver_version",
                              "--format=csv,noheader"], capture_output=True, text=True, timeout=10)
        return out.stdout.strip().splitlines() if out.returncode == 0 else []
    except (OSError, subprocess.TimeoutExpired):
        return []


def test_frames(video, n):
    """n different 1080p frames, from the video or from the test photo that comes with Ultralytics."""
    import cv2
    import numpy as np
    out = []
    if video:
        cap = cv2.VideoCapture(video)
        while len(out) < n:
            ok, f = cap.read()
            if not ok:
                break
            out.append(f)
        cap.release()
        if not out:
            raise SystemExit(f"Cannot read any frame from {video}")
    else:
        from ultralytics.utils import ASSETS
        bus = cv2.imread(str(ASSETS / "bus.jpg"))
        s = 1080 / bus.shape[0]
        wide = np.tile(cv2.resize(bus, None, fx=s, fy=s), (1, 3, 1))[:, :1920]
        out = [np.roll(wide, i * 40, axis=1) for i in range(n)]
    return [out[i % len(out)] for i in range(n)]


def measure(model, frames, size, batch, device, half, seconds):
    """Frames per second for the full job at this batch size."""
    group = frames[:batch]
    args = dict(imgsz=size, device=device, half=half, conf=0.25, verbose=False)
    for _ in range(3):
        model.predict(group, **args)
    done, start = 0, time.perf_counter()
    while (took := time.perf_counter() - start) < seconds or done < 3 * batch:
        model.predict(group, **args)
        done += batch
    return done / (time.perf_counter() - start)


def decode_speed(video, analysed_fps, seconds=6, readers=4):
    """(total frames/s read by several readers at once, native fps, size). Every frame must be decoded even if only
    some are analysed; those are also converted to images, as a real system does."""
    import cv2
    cap = cv2.VideoCapture(video)
    native, size = cap.get(cv2.CAP_PROP_FPS) or 25, f"{int(cap.get(3))}x{int(cap.get(4))}"
    cap.release()
    every = max(1, round(native / analysed_fps))
    counts, stop = [0] * readers, time.perf_counter() + seconds

    def read(i):
        c = cv2.VideoCapture(video)
        while time.perf_counter() < stop:
            if c.grab():
                counts[i] += 1
                if counts[i] % every == 0:
                    c.retrieve()
            else:
                c.release()
                c = cv2.VideoCapture(video)
        c.release()

    start = time.perf_counter()
    threads = [threading.Thread(target=read, args=(i,)) for i in range(readers)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    return sum(counts) / (time.perf_counter() - start), native, size


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--cameras", type=int, default=36)
    a.add_argument("--fps", type=float, default=5, help="frames analysed per second, per camera")
    a.add_argument("--video", help="a real camera recording")
    a.add_argument("--models", nargs="+")
    a.add_argument("--sizes", nargs="+", type=int, default=[640, 960, 1280])
    a.add_argument("--batches", nargs="+", type=int)
    a.add_argument("--device", default=None, help="GPU number, or cpu")
    a.add_argument("--seconds", type=float, default=2.0, help="measuring time per combination")
    a.add_argument("--yes", action="store_true", help="do not ask before starting")
    o = a.parse_args()

    import torch
    import ultralytics
    from ultralytics import YOLO
    cuda = torch.cuda.is_available() and o.device != "cpu"
    device = (int(o.device) if o.device else 0) if cuda else "cpu"
    models = o.models or [f"yolo26{s}.pt" for s in ("nsml" if cuda else "ns")]
    batches = o.batches or ([1, 8, 16] if cuda else [1, 4])
    lines = []

    def say(text=""):
        print(text, flush=True)
        lines.append(text)

    say(f"Server speed test: {o.cameras} cameras at {o.fps:g} frames per second = {o.cameras * o.fps:g} frames per second needed")
    say(f"CPU: {platform.processor() or platform.machine()}, {os.cpu_count()} threads. torch {torch.__version__}, ultralytics {ultralytics.__version__}")
    status = gpu_status()
    for g in status:
        say(f"GPU (number, name, busy now, memory used, total, driver): {g}")
    if status and not cuda and o.device != "cpu":
        say("! There is an NVIDIA GPU, but this PyTorch cannot use it. Install the CUDA build of PyTorch and run again.")
    elif not cuda:
        say("! No GPU in use: these are CPU speeds, far below what a GPU does.")
    if any(int(g.split(",")[2].strip().split()[0]) > 10 for g in status if g.split(",")[2].strip().split()[0].isdigit()):
        say("! The GPU is already busy. Results will be low, and this test will slow that work down.")
        if not o.yes and input("Continue? [y/N] ").strip().lower() != "y":
            return
    say()

    if cuda and any(m.endswith(".onnx") for m in models):
        try:
            import onnxruntime
            on_gpu = "CUDAExecutionProvider" in onnxruntime.get_available_providers()
        except ImportError:
            on_gpu = False
        if not on_gpu:
            say("! ONNX models will run on the CPU here. Install onnxruntime-gpu for a fair result.")

    frames = test_frames(o.video, max(batches))
    rows = []
    say(f"{'model':18s} {'image size':>10s} {'best batch':>10s} {'frames/s':>9s} {'cameras*':>9s}")
    for name in models:
        portable = Path(name).suffix != ".pt"          # exported models have a fixed image and batch size
        for size in o.sizes:
            best, problem = None, ""
            for b in batches:
                try:
                    rate = measure(YOLO(name, task="detect"), frames, size, b, device, cuda and not portable, o.seconds)
                    best = max(best or (0, 0), (rate, b))
                except Exception as e:                   # e.g. out of memory, or a fixed size: keep what worked
                    problem = str(e).strip().splitlines()[0][:70] if str(e).strip() else type(e).__name__
                    if cuda:
                        torch.cuda.empty_cache()
                    break
            if best:
                rows.append((Path(name).stem + Path(name).suffix.replace(".pt", ""), size, best[1], best[0], cameras_for(best[0], o.fps)))
                m, s, b, r, c = rows[-1]
                say(f"{m:18s} {s:10d} {b:10d} {r:9.0f} {c:9d}  {'keeps up' if c >= o.cameras else ''}")
            else:
                say(f"{Path(name).name:18s} {size:10d}   not possible: {problem}")
    say("* per GPU, using 70 % of the measured speed as a safety margin")
    say()
    pick = recommend(rows, o.cameras)
    if pick:
        say(f"RESULT: the heaviest model that keeps up is {pick[0]} at {pick[1]} px (room for {pick[4]} cameras). Larger images help with small, distant objects.")
    elif rows:
        top = max(rows, key=lambda r: r[4])
        say(f"RESULT: nothing here handles {o.cameras} cameras. The fastest, {top[0]} at {top[1]} px, handles {top[4]}. Use fewer frames per second, smaller images or more GPUs.")
    if o.video:
        total, native, size = decode_speed(o.video, o.fps)
        can = int(total * HEADROOM / native)
        say(f"READING VIDEO ({size}, {native:.0f} fps, on the CPU): {total:.0f} frames per second in total, enough for about {can} cameras"
            + ("" if can >= o.cameras else ". TOO FEW: read the video on the GPU (NVDEC), or use the cameras' smaller second stream."))
    else:
        say("READING VIDEO: not measured. Run again with --video and a real recording: this is often the real limit.")
    Path("speed_report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\nSaved as speed_report.txt")


if __name__ == "__main__":
    main()
