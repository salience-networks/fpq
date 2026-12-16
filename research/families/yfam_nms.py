"""YOLO-family study (2026-12-14): the cost of non-maximum suppression (NMS), which five of the seven generations need
after the network (YOLOv5u, YOLOv8, YOLOv9, YOLO11, YOLO12: output [1, 84, 8400]) and which the timed libraries leave
out; YOLOv10 and YOLO26 select their detections inside the network (end-to-end top-k).

Per model: the FPQ int8 library's raw outputs on the first --n letterboxed COCO val images
(research/results/band_inputs200.npz), then Ultralytics' own non_max_suppression (ultralytics.utils.nms, 8.4.234) on
one thread, pinned to a P-core, with the predictor's defaults (conf 0.25, IoU 0.7, max_det 300, one label per box)
and the validator's settings (conf 0.001, IoU 0.7, max_det 300, multi_label=True). Per image the minimum of --reps
runs, then the mean and median over the images; also the mean number of candidate boxes above the confidence, and
the outside load during each model's runs (busy cores of other processes, sampled every second).

Writes research/families/results/yfam_nms.json.

  python research/families/yfam_nms.py [--stems ...] [--n 100] [--reps 5]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time

import numpy as np
import psutil
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..")))
import common  # noqa: E402
from band_inputs import to_float  # noqa: E402
from qnative import NativeModel  # noqa: E402
from yfam_pipeline import stems  # noqa: E402

OUT = os.path.join(common.ROOT, "research", "families", "results", "yfam_nms.json")
INPUTS = os.path.join(common.ROOT, "research", "results", "band_inputs200.npz")
NMS_STEMS = [s for s in stems("nsm") if not (s.startswith("yolov10") or s.startswith("yolo26"))]
SETTINGS = {"predict": dict(conf_thres=0.25, iou_thres=0.7, max_det=300, multi_label=False),
            "val": dict(conf_thres=0.001, iou_thres=0.7, max_det=300, multi_label=True)}


class OutsideLoad:
    """busy cores of other processes (all cores' busy share minus this process's own), sampled every second"""

    def __init__(self):
        self.n, self.me, self.samples, self.stop = psutil.cpu_count(), psutil.Process(), [], threading.Event()
        psutil.cpu_percent(None), self.me.cpu_percent(None)
        self.t = threading.Thread(target=self._run, daemon=True)
        self.t.start()

    def _run(self):
        while not self.stop.wait(1.0):
            self.samples.append(max(0.0, psutil.cpu_percent(None) / 100 * self.n - self.me.cpu_percent(None) / 100))

    def done(self):
        self.stop.set()
        self.t.join()
        x = self.samples or [float("nan")]
        return {"outside_cores_median": float(np.median(x)), "outside_cores_max": float(np.max(x)),
                "outside_samples": len(self.samples)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stems", default=",".join(NMS_STEMS))
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--cpu", type=int, default=int(os.environ.get("FPQ_SINGLE_CORE", "10")))  # docs/GUIDE.md, "Timing"
    a = ap.parse_args()
    from ultralytics.utils.nms import non_max_suppression
    psutil.Process().cpu_affinity([a.cpu])
    torch.set_num_threads(1)
    imgs = np.load(INPUTS)["u8"][:a.n]
    res = json.load(open(OUT, encoding="utf-8")) if os.path.exists(OUT) else {}
    for st in [s for s in a.stems.split(",") if s]:
        lib = os.path.join(common.ROOT, "artifacts", "families", f"{st}_q8", f"{st}_q8.dll")
        load = OutsideLoad()
        nm = NativeModel(lib, threads=1)
        preds = [torch.from_numpy(nm.run(to_float(imgs[i:i + 1]))[0].copy()) for i in range(imgs.shape[0])]
        rec = {"images": len(preds), "reps": a.reps, "cpu": a.cpu, "time": time.strftime("%Y-%m-%dT%H:%M:%S")}
        for name, kw in SETTINGS.items():
            best, cand, kept = [], [], []
            for p in preds:
                non_max_suppression(p, **kw)  # warm
                ts = []
                for _ in range(a.reps):
                    t0 = time.perf_counter()
                    out = non_max_suppression(p, **kw)
                    ts.append(time.perf_counter() - t0)
                best.append(1e3 * min(ts))
                cand.append(int((p[0, 4:].amax(0) > kw["conf_thres"]).sum()))
                kept.append(int(out[0].shape[0]))
            rec[name] = {"mean_ms": float(np.mean(best)), "median_ms": float(np.median(best)),
                         "p90_ms": float(np.percentile(best, 90)), "candidates_mean": float(np.mean(cand)),
                         "kept_mean": float(np.mean(kept)), **{k: v for k, v in kw.items()}}
        rec.update(load.done())
        res[st] = rec
        with open(OUT, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=1)
        print(f"[nms] {st}: predict {rec['predict']['mean_ms']:.3f} ms ({rec['predict']['candidates_mean']:.0f} "
              f"candidates), val {rec['val']['mean_ms']:.3f} ms ({rec['val']['candidates_mean']:.0f} candidates), "
              f"outside load median {rec['outside_cores_median']:.1f} cores",
              flush=True)


if __name__ == "__main__":
    main()
