"""Generality check: compile torchvision classifiers (random init, no downloads) and compare with eager PyTorch.

usage: python scripts/compile_torchvision.py [model ...] [--threads N] [--onnx]
With --onnx, also exports the model to ONNX and benchmarks ONNX Runtime vs the native build (same threads).
"""
import argparse
import os
import sys
import time
import traceback

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from pt2native import compile_module  # noqa: E402

sys.path.insert(0, os.path.dirname(__file__))

DEFAULT = ["resnet18", "resnet50", "mobilenet_v2", "mobilenet_v3_large", "efficientnet_b0", "regnet_y_400mf"]


def randomize_bn(m):
    """Default-initialised BN is the identity and nets can shrink activations towards 0; random statistics
    keep activations O(1) so the comparison is meaningful."""
    g = torch.Generator().manual_seed(1)
    for mod in m.modules():
        if isinstance(mod, torch.nn.BatchNorm2d):
            c = mod.num_features
            mod.weight.data = torch.rand(c, generator=g) + 0.5
            mod.bias.data = torch.rand(c, generator=g) * 0.4 - 0.2
            mod.running_mean = torch.rand(c, generator=g) * 0.4 - 0.2
            mod.running_var = torch.rand(c, generator=g) + 0.5


def bench(fn, iters=30):
    for _ in range(3):
        fn()
    ts = []
    t_end = time.perf_counter() + 1.5
    while len(ts) < iters or time.perf_counter() < t_end:
        t0 = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t0)
    return float(np.median(ts) * 1e3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="*")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--onnx", action="store_true")
    ap.add_argument("--pin", action="store_true", help="restrict the process to the first <threads> P-cores")
    a = ap.parse_args()
    if a.pin:
        import psutil
        from cpuinfo import p_cores
        psutil.Process().cpu_affinity(p_cores()[: a.threads])
    import torchvision

    for name in a.models or DEFAULT:
        try:
            torch.manual_seed(0)
            m = getattr(torchvision.models, name)(weights=None).eval()
            randomize_bn(m)
            x = torch.randn(1, 3, 224, 224)
            with torch.no_grad():
                ref = m(x).numpy()
            t0 = time.time()
            out_dir = os.path.join("artifacts", "torchvision", name)
            nm = compile_module(m, (x,), out_dir, name, log=None)
            ct = time.time() - t0
            nm.set_threads(a.threads)
            out = nm(x.numpy())
            out = out[0] if isinstance(out, (list, tuple)) else out
            scale = float(np.abs(ref).max())
            err = float(np.abs(out - ref).max()) / scale
            top1 = int(np.argmax(out)) == int(np.argmax(ref))
            line = f"{name:22s} compile {ct:5.1f}s  max|ref| {scale:8.2e}  rel_err {err:.2e}  top1_match={top1}"
            xn = x.numpy()
            t_nat = bench(lambda: nm(xn))
            line += f"  native {t_nat:7.2f} ms"
            if a.onnx:
                import onnxruntime as ort
                op = os.path.join(out_dir, f"{name}.onnx")
                torch.onnx.export(m, (x,), op, opset_version=18, dynamo=False)
                so = ort.SessionOptions()
                so.intra_op_num_threads = a.threads
                so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
                sess = ort.InferenceSession(op, so, providers=["CPUExecutionProvider"])
                iname = sess.get_inputs()[0].name
                t_ort = bench(lambda: sess.run(None, {iname: xn}))
                line += f"  ORT {t_ort:7.2f} ms  speedup x{t_ort / t_nat:.2f}"
            print(line, flush=True)
            nm.close()
        except Exception as e:  # report and continue with the next model
            print(f"{name:22s} FAILED: {type(e).__name__}: {str(e).splitlines()[0][:200]}", flush=True)
            traceback.print_exc(limit=3)


if __name__ == "__main__":
    main()
