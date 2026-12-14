"""Per-node profile of a compiled model (builds a profiling variant of the library).

weights: an Ultralytics checkpoint (models/yolo26n.pt) or tv:<torchvision model name> (random init, 224x224).
"""
import argparse
import collections
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from pt2native import BuildOptions, NativeModel, compile_graph, frontend, zoo  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("weights", nargs="?", default="models/yolo26n.pt")
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--top", type=int, default=25)
    ap.add_argument("--affinity", default="", help="comma-separated logical CPUs to pin to")
    a = ap.parse_args()
    if a.affinity:
        import psutil
        psutil.Process().cpu_affinity([int(c) for c in a.affinity.split(",")])
    name = os.path.splitext(os.path.basename(a.weights))[0] + "_prof"
    if a.weights.startswith("tv:"):
        import torchvision
        sys.path.insert(0, os.path.dirname(__file__))
        from compile_torchvision import randomize_bn
        torch.manual_seed(0)
        model = getattr(torchvision.models, a.weights[3:])(weights=None).eval()
        randomize_bn(model)
        shape = (1, 3, 224, 224)
        name = a.weights[3:] + "_prof"
    else:
        model = zoo.load_ultralytics(a.weights)
        shape = (1, 3, 640, 640)
    ep = frontend.export_module(model, (torch.zeros(*shape),))
    g = frontend.import_exported(ep)
    lib = compile_graph(g, os.path.join("artifacts", "prof", name), name, BuildOptions(profile=True), log=None)
    nm = NativeModel(lib, threads=a.threads)
    x = np.random.default_rng(0).random(shape, dtype=np.float32)
    for _ in range(5):
        nm(x)
    nm.profile(reset=True)
    for _ in range(a.iters):
        nm(x)
    prof = nm.profile()
    total = sum(p["ms"] for p in prof) / a.iters
    print(f"threads={nm.threads} total {total:.2f} ms/iter, {nm.flops / 1e9 / (total / 1e3):.1f} GFLOP/s overall")
    by_op = collections.defaultdict(lambda: [0.0, 0, 0])
    for p in prof:
        k = p["op"].split(" ")[0] if not p["op"].startswith("conv") else p["op"].rsplit(" ", 2)[0] if False else p["op"]
        key = p["op"].split()[0] + (" " + p["op"].split()[1] + " " + p["op"].split()[3] if p["op"].startswith("conv") else "")
        by_op[key][0] += p["ms"] / a.iters
        by_op[key][1] += p["flops"]
        by_op[key][2] += 1
    print(f"\n{'op':28s} {'count':>5s} {'ms':>8s} {'%':>6s} {'GFLOP/s':>8s}")
    for k, (ms, fl, c) in sorted(by_op.items(), key=lambda kv: -kv[1][0]):
        print(f"{k:28s} {c:5d} {ms:8.3f} {100 * ms / total:6.1f} {fl / 1e9 / (ms / 1e3) if ms and fl else 0:8.1f}")
    print(f"\ntop {a.top} nodes:")
    for p in sorted(prof, key=lambda p: -p["ms"])[: a.top]:
        ms = p["ms"] / a.iters
        gf = p["flops"] / 1e9 / (ms / 1e3) if p["flops"] else 0
        print(f"  {p['name']:18s} {p['op']:34s} in={str(p['in']):20s} out={str(p['shape']):20s} {ms:7.3f} ms {gf:7.1f} GF/s")


if __name__ == "__main__":
    main()
