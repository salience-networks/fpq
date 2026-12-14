"""Head-to-head latency benchmark: pt2native vs ONNX Runtime (CPU EP), one process per configuration."""
import argparse
import json
import os
import statistics
import subprocess
import sys
import time

import numpy as np


def time_fn(fn, iters: int, warmup: int, min_seconds: float = 2.0) -> dict:
    for _ in range(warmup):
        fn()
    ts = []
    t_start = time.perf_counter()
    while len(ts) < iters or time.perf_counter() - t_start < min_seconds:
        t0 = time.perf_counter()
        fn()
        ts.append((time.perf_counter() - t0) * 1e3)
    ts.sort()
    return {"median_ms": statistics.median(ts), "min_ms": ts[0], "p90_ms": ts[int(0.9 * (len(ts) - 1))],
            "mean_ms": sum(ts) / len(ts), "n": len(ts)}


def worker(engine: str, path: str, threads: int, iters: int, warmup: int, affinity: str = "") -> dict:
    if affinity:
        import psutil
        psutil.Process().cpu_affinity([int(c) for c in affinity.split(",")])
    x = np.random.default_rng(0).random((1, 3, 640, 640), dtype=np.float32)
    if engine == "ort":
        import onnxruntime as ort
        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        so.intra_op_num_threads = threads
        sess = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
        name = sess.get_inputs()[0].name
        fn = lambda: sess.run(None, {name: x})  # noqa: E731
    else:
        sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
        from pt2native import NativeModel
        nm = NativeModel(path, threads=threads)
        fn = lambda: nm.run(x, copy=False)  # noqa: E731
    r = time_fn(fn, iters, warmup)
    r.update(engine=engine, threads=threads)
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", nargs=3, metavar=("ENGINE", "PATH", "THREADS"))
    ap.add_argument("--onnx", default="models/yolo26n.onnx")
    ap.add_argument("--native", default="artifacts/yolo/yolo26n/yolo26n.dll")
    ap.add_argument("--threads", default="1,4,8,16,24")
    ap.add_argument("--iters", type=int, default=50)
    ap.add_argument("--warmup", type=int, default=15)
    ap.add_argument("--json", default=None)
    ap.add_argument("--affinity", default="", help="(worker) comma-separated logical CPUs")
    ap.add_argument("--pin", action="store_true",
                    help="for <= #P-core threads, restrict BOTH engines to the same set of P-cores")
    a = ap.parse_args()
    if a.worker:
        e, p, t = a.worker
        print(json.dumps(worker(e, p, int(t), a.iters, a.warmup, a.affinity)))
        return
    sys.path.insert(0, os.path.dirname(__file__))
    from cpuinfo import p_cores
    pcs = p_cores()
    rows = []
    for t in [int(s) for s in a.threads.split(",")]:
        res = {}
        aff = ",".join(map(str, pcs[:t])) if (a.pin and pcs and t <= len(pcs)) else ""
        for engine, path in (("ort", a.onnx), ("native", a.native)):
            cmd = [sys.executable, __file__, "--worker", engine, path, str(t), "--iters", str(a.iters),
                   "--warmup", str(a.warmup), "--affinity", aff]
            out = subprocess.run(cmd, capture_output=True, text=True)
            if out.returncode != 0:
                print(out.stderr)
                raise SystemExit(1)
            res[engine] = json.loads(out.stdout.strip().splitlines()[-1])
        sp = res["ort"]["median_ms"] / res["native"]["median_ms"]
        rows.append({"threads": t, "pinned": bool(aff),
                     **{f"{k}_{m}": v[m] for k, v in res.items() for m in ("median_ms", "min_ms", "p90_ms")},
                     "speedup": sp})
        print(f"threads={t:3d}{' (P-cores)' if aff else '          '}  ORT {res['ort']['median_ms']:7.2f} ms (min {res['ort']['min_ms']:6.2f})   "
              f"native {res['native']['median_ms']:7.2f} ms (min {res['native']['min_ms']:6.2f})   "
              f"speedup x{sp:.2f}", flush=True)
    if a.json:
        os.makedirs(os.path.dirname(a.json) or ".", exist_ok=True)
        with open(a.json, "w") as f:
            json.dump(rows, f, indent=1)


if __name__ == "__main__":
    main()
