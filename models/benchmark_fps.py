"""Speed test (Week 7, Vision): how fast is each step, and which plate model to ship?

    python models/benchmark_fps.py --images test_images/ --video traffic.mp4
    python models/benchmark_fps.py --images test_images/ --plate-weights models/plate_v1.pt models/plate_best.pt

Prints a markdown table (ms per image for every step, FPS) for docs/experiments.md.
Run it where the demo runs (laptop CPU) and on Colab GPU to compare.
"""
import argparse
import glob
import os
import platform
import sys
import time

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "app"))
sys.path.insert(0, os.path.join(ROOT, "models"))
sys.path.insert(0, os.path.join(ROOT, "ocr"))


def device_name():
    try:
        import torch
        if torch.cuda.is_available():
            return "GPU " + torch.cuda.get_device_name(0)
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return f"Apple {platform.machine()} (CPU/MPS)"
    except Exception:
        pass
    return f"CPU {platform.machine()} · {os.cpu_count()} cores"


def timed(fn, *a):
    t = time.perf_counter()
    out = fn(*a)
    return out, (time.perf_counter() - t) * 1000


def bench_images(pipe, paths, warmup=2):
    from crop_plates import plate_boxes
    imgs = [cv2.imread(p) for p in paths]
    imgs = [im for im in imgs if im is not None]
    for im in imgs[:warmup]:                       # first calls load / compile -> not counted
        pipe.run(im)
    t = {"vehicle": [], "type": [], "plate": [], "ocr": [], "total": []}
    n_plates = 0
    for im in imgs:
        t0 = time.perf_counter()
        vehicles, ms = timed(pipe.find_vehicles, im); t["vehicle"].append(ms)
        ms = 0
        for v in vehicles:
            _, m = timed(pipe.classify_type, im, v); ms += m
        t["type"].append(ms)
        plates, ms = (timed(plate_boxes, pipe.plate_model, im, pipe.conf) if pipe.plate_model else ([], 0))
        t["plate"].append(ms)
        ms = 0
        if pipe.reader is not None:
            for p in plates:
                _, m = timed(pipe.read_plate, im, p); ms += m
        n_plates += len(plates)
        t["ocr"].append(ms)
        t["total"].append((time.perf_counter() - t0) * 1000)
    return {k: float(np.mean(v)) for k, v in t.items()}, len(imgs), n_plates


def bench_plate_models(weights, paths, conf=0.25):
    from ultralytics import YOLO
    from crop_plates import plate_boxes
    imgs = [im for im in (cv2.imread(p) for p in paths) if im is not None]
    rows = []
    for w in weights:
        m = YOLO(w)
        for im in imgs[:2]:
            m.predict(im, verbose=False)
        ms = [timed(plate_boxes, m, im, conf)[1] for im in imgs]
        rows.append((os.path.basename(w), float(np.mean(ms))))
    return rows


def bench_video(pipe, path, stride):
    from video_pipeline import VideoANPR
    cap = cv2.VideoCapture(path)
    fps_src, n = cap.get(cv2.CAP_PROP_FPS) or 25, int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    t0 = time.perf_counter()
    rows = VideoANPR(pipe, stride=stride).process(path)
    secs = time.perf_counter() - t0
    return {"video_s": n / fps_src, "process_s": secs, "frames": n, "processed": n // stride,
            "fps_processed": (n // stride) / secs, "cars": len(rows)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images", help="folder of test photos")
    ap.add_argument("--video")
    ap.add_argument("--stride", type=int, default=3)
    ap.add_argument("--plate-weights", nargs="*", help="compare the speed of several plate models")
    ap.add_argument("--no-ocr", action="store_true")
    a = ap.parse_args()

    from pipeline import ANPRPipeline
    pipe = ANPRPipeline(use_ocr=not a.no_ocr)
    print(f"Device: {device_name()}")
    for w in pipe.warnings:
        print("note:", w)
    if a.images:
        paths = sorted(glob.glob(os.path.join(a.images, "*.*")))
        t, n, n_pl = bench_images(pipe, paths)
        print(f"\n{n} images, {n_pl} plates found")
        print("| Step | ms per image |\n|---|---|")
        for k in ["vehicle", "type", "plate", "ocr", "total"]:
            print(f"| {k} | {t[k]:.0f} |")
        print(f"| **images per second** | **{1000 / t['total']:.2f}** |")
        if a.plate_weights:
            print("\n| Plate model | ms per image | FPS |\n|---|---|---|")
            for name, ms in bench_plate_models(a.plate_weights, paths, pipe.conf):
                print(f"| {name} | {ms:.0f} | {1000 / ms:.1f} |")
    if a.video:
        v = bench_video(pipe, a.video, a.stride)
        print(f"\nVideo {v['video_s']:.0f} s ({v['frames']} frames), every {a.stride}. frame -> {v['processed']} frames "
              f"in {v['process_s']:.0f} s = {v['fps_processed']:.1f} processed FPS "
              f"({v['video_s'] / v['process_s']:.2f}x real time), {v['cars']} cars")
