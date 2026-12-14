"""torch.compile (Inductor, CPU) latency for YOLO26 at 640x640, batch 1 (round 1 baselines: eager, torch.compile with
and without freezing, channels-last; also ONNX Runtime when given an .onnx file). research/eval/tc_sweep.sh runs the
paper's set under WSL, one process per configuration (docs/GUIDE.md, "Baselines").

Usage (in the WSL environment): python tc_bench.py <weights.pt|model.onnx> <threads> [--freeze] [--mode default|max-autotune]
                                [--eager] [--cl]
Input: one random [1, 3, 640, 640] tensor (seed 0). 10 warm-up runs, then at least --iters runs and --min-seconds.
Prints one JSON line with median/min/p90 ms.
"""
import argparse
import json
import os
import statistics
import sys
import time

ap = argparse.ArgumentParser()
ap.add_argument("weights")
ap.add_argument("threads", type=int)
ap.add_argument("--freeze", action="store_true")
ap.add_argument("--mode", default="default")
ap.add_argument("--eager", action="store_true")
ap.add_argument("--cl", action="store_true", help="channels_last model + input")
ap.add_argument("--iters", type=int, default=60)
ap.add_argument("--min-seconds", type=float, default=3.0)
a = ap.parse_args()

os.environ.setdefault("OMP_NUM_THREADS", str(a.threads))
import numpy as np  # noqa: E402
import torch  # noqa: E402

torch.set_num_threads(a.threads)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))  # repository root
from pt2native import zoo  # noqa: E402

x = torch.from_numpy(np.random.default_rng(0).random((1, 3, 640, 640), dtype=np.float32))
if a.weights.endswith(".onnx"):
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    so.intra_op_num_threads = a.threads
    sess = ort.InferenceSession(a.weights, so, providers=["CPUExecutionProvider"])
    feed = {sess.get_inputs()[0].name: x.numpy()}
    model = None
else:
    model = zoo.load_ultralytics(a.weights)
    if a.cl:
        model = model.to(memory_format=torch.channels_last)
        x = x.contiguous(memory_format=torch.channels_last)

if model is None:
    fn = lambda _x: sess.run(None, feed)  # noqa: E731
    tag = "ort"
elif a.eager:
    fn = model
    tag = "eager" + ("[cl]" if a.cl else "")
else:
    import torch._inductor.config as icfg

    if a.freeze:
        icfg.freezing = True
    fn = torch.compile(model, mode=None if a.mode == "default" else a.mode)
    tag = f"compile[{a.mode}{',freeze' if a.freeze else ''}{',cl' if a.cl else ''}]"

t_c0 = time.perf_counter()
with torch.inference_mode():
    out = fn(x)
    compile_s = time.perf_counter() - t_c0
    for _ in range(10):
        fn(x)
    ts = []
    t_start = time.perf_counter()
    while len(ts) < a.iters or time.perf_counter() - t_start < a.min_seconds:
        t0 = time.perf_counter()
        fn(x)
        ts.append((time.perf_counter() - t0) * 1e3)
ts.sort()
print(json.dumps({"engine": tag, "threads": a.threads, "median_ms": statistics.median(ts), "min_ms": ts[0],
                  "p90_ms": ts[int(0.9 * (len(ts) - 1))], "n": len(ts), "first_call_s": round(compile_s, 1),
                  "torch": torch.__version__}))
