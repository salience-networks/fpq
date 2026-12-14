"""Latency of compiled qnative/pt2native libraries, one process per (library, threads), optionally pinned.

  python research/qbench.py artifacts/qnative/yolo26n_q8rtn/yolo26n_q8rtn.dll artifacts/yolo/yolo26n/yolo26n.dll \
      --threads 1,8 --pin
"""
import argparse
import json
import os
import statistics
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
P_CORES = [int(c) for c in os.environ.get("FPQ_P_CORES", "1,10,11,12,13,22,23,0").split(",")]  # CPU 0 last: it takes OS interrupts
SINGLE_CORE = int(os.environ.get("FPQ_SINGLE_CORE", "10"))  # FPQ_P_CORES / FPQ_SINGLE_CORE override (docs/GUIDE.md, "Timing")


def worker(path: str, threads: int, iters: int, warmup: int, min_s: float, pin: bool) -> dict:
    if pin and threads <= len(P_CORES):
        import psutil
        psutil.Process().cpu_affinity(P_CORES[:threads] if threads > 1 else [SINGLE_CORE])
    sys.path.insert(0, HERE)
    from qnative import NativeModel
    nm = NativeModel(path, threads=threads)
    x = np.random.default_rng(0).random((1, 3, 640, 640), dtype=np.float32)
    for _ in range(warmup):
        nm.run(x, copy=False)
    ts = []
    t_start = time.perf_counter()
    while len(ts) < iters or time.perf_counter() - t_start < min_s:
        t0 = time.perf_counter()
        nm.run(x, copy=False)
        ts.append((time.perf_counter() - t0) * 1e3)
    ts.sort()
    return {"lib": os.path.basename(path), "threads": threads, "median_ms": statistics.median(ts), "min_ms": ts[0],
            "p90_ms": ts[int(0.9 * (len(ts) - 1))], "n": len(ts)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("libs", nargs="*")
    ap.add_argument("--threads", default="1,8")
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--min-s", type=float, default=2.0)
    ap.add_argument("--pin", action="store_true")
    ap.add_argument("--worker", nargs=2)
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    if a.worker:
        print(json.dumps(worker(a.worker[0], int(a.worker[1]), a.iters, a.warmup, a.min_s, a.pin)))
        return
    rows = []
    for t in [int(v) for v in a.threads.split(",")]:
        for lib in a.libs:
            cmd = [sys.executable, __file__, "--worker", lib, str(t), "--iters", str(a.iters), "--warmup",
                   str(a.warmup), "--min-s", str(a.min_s)] + (["--pin"] if a.pin else [])
            r = json.loads(subprocess.run(cmd, capture_output=True, text=True, check=True).stdout.strip().splitlines()[-1])
            rows.append(r)
            print(f"{r['lib']:28s} T={t:2d}  median {r['median_ms']:7.2f} ms  min {r['min_ms']:7.2f}  p90 {r['p90_ms']:7.2f}",
                  flush=True)
    if a.json:
        with open(a.json, "a") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    main()
