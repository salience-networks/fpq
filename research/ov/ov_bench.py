"""Latency of OpenVINO models, measured like research/qbench.py: one process per (model, threads), the same P-core
pinning (`--pin`: 1 thread on CPU 10, 8 threads on the 8 P-cores; 16 threads unpinned), random input, 10 warm-up
runs, then at least 30 runs and 2 s, median. OpenVINO is configured for latency: one stream, the given number of
inference threads, P-cores only when pinned.

usage: toolchain/ov/Scripts/python.exe research/ov/ov_bench.py artifacts/ov/yolo26n_int8/model.xml --threads 1,8,16 --pin
"""
import argparse
import os
import json
import statistics
import subprocess
import sys
import time

import numpy as np

P_CORES = [int(c) for c in os.environ.get("FPQ_P_CORES", "1,10,11,12,13,22,23,0").split(",")]  # as in research/qbench.py
SINGLE_CORE = int(os.environ.get("FPQ_SINGLE_CORE", "10"))  # FPQ_P_CORES / FPQ_SINGLE_CORE override (docs/GUIDE.md, "Timing")


def worker(path, threads, iters, warmup, min_s, pin, hint=""):
    pinned = pin and 0 < threads <= len(P_CORES)
    if pinned:
        import psutil
        psutil.Process().cpu_affinity(P_CORES[:threads] if threads > 1 else [SINGLE_CORE])
    import openvino as ov
    core = ov.Core()
    cfg = {"INFERENCE_NUM_THREADS": threads, "PERFORMANCE_HINT": "LATENCY", "NUM_STREAMS": 1,
           "SCHEDULING_CORE_TYPE": "PCORE_ONLY" if pinned else "ANY_CORE"}
    if threads == 0:  # OpenVINO's own latency defaults: it picks the threads and core types itself
        cfg = {"PERFORMANCE_HINT": "LATENCY"}
    if hint:  # e.g. bf16 or f16 for the layers NNCF left in float (an OpenVINO speed option)
        cfg["INFERENCE_PRECISION_HINT"] = hint
    cm = core.compile_model(path, "CPU", cfg)
    req = cm.create_infer_request()
    x = np.random.default_rng(0).random((1, 3, 640, 640), dtype=np.float32)
    req.set_input_tensor(ov.Tensor(x))
    for _ in range(warmup):
        req.infer()
    ts = []
    t_start = time.perf_counter()
    while len(ts) < iters or time.perf_counter() - t_start < min_s:
        t0 = time.perf_counter()
        req.infer()
        ts.append((time.perf_counter() - t0) * 1e3)
    ts.sort()
    got = {k: str(cm.get_property(k)) for k in ("INFERENCE_NUM_THREADS", "NUM_STREAMS", "INFERENCE_PRECISION_HINT")}
    return {"model": path, "threads": threads, "median_ms": statistics.median(ts), "min_ms": ts[0],
            "p90_ms": ts[int(0.9 * (len(ts) - 1))], "n": len(ts), "ov": got}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="*")
    ap.add_argument("--threads", default="1,8")
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--min-s", type=float, default=2.0)
    ap.add_argument("--pin", action="store_true")
    ap.add_argument("--worker", nargs=2)
    ap.add_argument("--json", default=None)
    ap.add_argument("--hint", default="")
    a = ap.parse_args()
    if a.worker:
        print(json.dumps(worker(a.worker[0], int(a.worker[1]), a.iters, a.warmup, a.min_s, a.pin, a.hint)))
        return
    rows = []
    for t in [int(v) for v in a.threads.split(",")]:
        for m in a.models:
            cmd = [sys.executable, __file__, "--worker", m, str(t), "--iters", str(a.iters), "--warmup",
                   str(a.warmup), "--min-s", str(a.min_s), "--hint", a.hint] + (["--pin"] if a.pin else [])
            r = json.loads(subprocess.run(cmd, capture_output=True, text=True, check=True).stdout.strip().splitlines()[-1])
            rows.append(r)
            print(f"{m:40s} T={t:2d}  median {r['median_ms']:7.2f} ms  min {r['min_ms']:7.2f}  p90 {r['p90_ms']:7.2f}"
                  f"  {r['ov']}", flush=True)
    if a.json:
        with open(a.json, "a") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    main()
