"""Baseline: ONNX Runtime CPU latency for an ONNX model at several thread counts."""
import argparse
import statistics
import time

import numpy as np
import onnxruntime as ort


def bench(path: str, threads: int, iters: int, warmup: int) -> dict:
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    if threads:
        so.intra_op_num_threads = threads
    sess = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
    inp = sess.get_inputs()[0]
    x = np.random.default_rng(0).random(inp.shape, dtype=np.float32)
    feed = {inp.name: x}
    for _ in range(warmup):
        sess.run(None, feed)
    ts = []
    for _ in range(iters):
        t0 = time.perf_counter()
        sess.run(None, feed)
        ts.append((time.perf_counter() - t0) * 1e3)
    ts.sort()
    return {"threads": threads or "default", "median_ms": statistics.median(ts), "min_ms": ts[0],
            "p90_ms": ts[int(0.9 * len(ts))]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--threads", default="1,8,24,0")
    ap.add_argument("--iters", type=int, default=100)
    ap.add_argument("--warmup", type=int, default=20)
    a = ap.parse_args()
    for t in [int(s) for s in a.threads.split(",")]:
        r = bench(a.model, t, a.iters, a.warmup)
        print(f"{a.model}  threads={r['threads']!s:>7}  median={r['median_ms']:8.2f} ms  min={r['min_ms']:8.2f} ms  "
              f"p90={r['p90_ms']:8.2f} ms", flush=True)


if __name__ == "__main__":
    main()
