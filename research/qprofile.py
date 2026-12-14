"""Per-node profile of a qnative build (int8 or fp32), single thread pinned to a P-core.

  python research/qprofile.py --wq rtn      # builds <out>/yolo26n_q8rtn_prof and prints the top nodes
"""
import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

from qnative import BuildOptions, NativeModel, compile_graph, frontend, zoo  # noqa: E402
from qbuild import load_codes, weight_codes  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=os.path.join(ROOT, "models", "yolo26n.pt"))
    ap.add_argument("--wq", default="rtn", choices=["rtn", "gptq", "none"])
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--top", type=int, default=25)
    ap.add_argument("--no-once", action="store_true")
    ap.add_argument("--taps", action="store_true")
    ap.add_argument("--codes", default=None, help="reuse int8 weight codes from a codes.npz (skips GPTQ)")
    ap.add_argument("--cflags", default="", help="extra C compiler flags, e.g. -DPT2N_SCHED_STATIC=0")
    ap.add_argument("--suffix", default="", help="appended to the build name")
    ap.add_argument("--attn", type=int, default=0, help="int8 activation x activation matmuls with K >= this")
    ap.add_argument("--no-head", action="store_true", help="disable the exact head rewrite")
    ap.add_argument("--spec", type=int, default=1 << 30, help="per-layer specialized int8 conv tasks, max(IC, OC) <= this")
    ap.add_argument("--rfw", action="store_true", help="receptive-field row windows (round 13)")
    ap.add_argument("--wino", action="store_true", help="carry-sparse Winograd body for the measured 3x3 shapes")
    ap.add_argument("--cpu", type=int, default=int(os.environ.get("FPQ_SINGLE_CORE", "10")),
                    help="P-core a single-thread run is pinned to (default: FPQ_SINGLE_CORE, else 10)")
    a = ap.parse_args()
    import psutil
    psutil.Process().cpu_affinity([a.cpu] if a.threads == 1 else [int(c) for c in os.environ.get("FPQ_P_CORES", "1,10,11,12,13,22,23,0").split(",")][:a.threads])
    import torch
    model = zoo.load_ultralytics(a.weights, imgsz=640)
    quant = {}
    if a.codes:
        quant = load_codes(a.codes)
    elif a.wq != "none":
        quant = {k.replace(".", "_") + "_weight": (Q.numpy().astype(np.int8), s.numpy().astype(np.float32))
                 for k, (Q, s) in weight_codes(model, a.wq).items()}
    ep = frontend.export_module(model, (torch.zeros(1, 3, 640, 640),))
    g = frontend.import_exported(ep)
    name = f"{os.path.splitext(os.path.basename(a.weights))[0]}_{'fp32' if a.wq == 'none' else 'q8' + a.wq}_prof{a.suffix}"
    lib = compile_graph(g, os.path.join(ROOT, "artifacts", "qnative", name), name,
                        BuildOptions(quant=quant, profile=True, q8_once=not a.no_once, q8_taps=a.taps,
                                     extra_cflags=a.cflags.split(), q8_attn=a.attn, q8_head=not a.no_head, q8_spec=a.spec,
                                     q8_rfw=a.rfw, q8_wino=a.wino), log=None)
    nm = NativeModel(lib, threads=a.threads)
    x = np.random.default_rng(0).random((1, 3, 640, 640), dtype=np.float32)
    for _ in range(5):
        nm.run(x, copy=False)
    nm.profile(reset=True)
    for _ in range(a.iters):
        nm.run(x, copy=False)
    prof = nm.profile()
    for p in prof:
        p["ms"] /= a.iters
    total = sum(p["ms"] for p in prof)
    by_op = {}
    for p in prof:
        key = p["op"].split(" +res")[0]
        by_op[key] = by_op.get(key, 0.0) + p["ms"]
    print(f"total {total:.2f} ms ({a.threads} thread)")
    q8 = [p for p in prof if p["op"].startswith("conv") and " g1 " in p["op"]]
    print(f"MACs: all nodes {sum(p['flops'] for p in prof) / 2e9:.3f} G; dense (g1) convs {sum(p['flops'] for p in q8) / 2e9:.3f} G in {sum(p['ms'] for p in q8):.2f} ms")
    for k, v in sorted(by_op.items(), key=lambda kv: -kv[1])[:15]:
        print(f"  {v:7.3f} ms  {100 * v / total:5.1f}%  {k}")
    print("top nodes:")
    for p in sorted(prof, key=lambda p: -p["ms"])[:a.top]:
        gf = p["flops"] / 1e9
        print(f"  {p['ms']:7.3f} ms  {gf / max(p['ms'], 1e-9) * 1e3 / 2:7.1f} GMAC/s  {p['op']:28s} {p['in']} -> {p['shape']}  {p['name']}")


if __name__ == "__main__":
    main()
