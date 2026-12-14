"""Per-node scaling of a profiled qnative build: per-node MEDIAN time over runs at 1 thread vs T threads, ranked by
the excess over perfect scaling (t_T - t_1 / T). Medians make it robust to OS preemptions on a shared machine.
Usage: python research/qscaling.py <profile build>.dll [T] [iters] [all]   (build it with research/qprofile.py)"""
import ctypes
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # repository root
sys.path.insert(0, os.path.join(ROOT, "research"))
from qnative import NativeModel  # noqa: E402

P_CORES = [int(c) for c in os.environ.get("FPQ_P_CORES", "1,10,11,12,13,22,23,0").split(",")]
SINGLE_CORE = int(os.environ.get("FPQ_SINGLE_CORE", "10"))  # FPQ_P_CORES / FPQ_SINGLE_CORE override (docs/GUIDE.md, "Timing")


def prof(lib, t, iters):
    import psutil
    psutil.Process().cpu_affinity([SINGLE_CORE] if t == 1 else (P_CORES[:t] if t <= 8 else list(range(psutil.cpu_count()))))
    nm = NativeModel(lib, threads=t)
    x = np.random.default_rng(0).random((1, 3, 640, 640), dtype=np.float32)
    nm.lib.pt2n_profile_nodes.restype = ctypes.c_char_p
    nodes = json.loads(nm.lib.pt2n_profile_nodes().decode())
    ms = (ctypes.c_double * max(1, len(nodes)))()
    for _ in range(10):
        nm.run(x, copy=False)
    nm.lib.pt2n_profile(ms, 1)
    per = np.zeros((iters, len(nodes)))
    for it in range(iters):
        nm.run(x, copy=False)
        nm.lib.pt2n_profile(ms, 1)
        per[it] = np.frombuffer(ms, dtype=np.float64, count=len(nodes))
    med = np.median(per, axis=0)
    tot = np.median(per.sum(axis=1))
    return {nd["name"]: (med[i], nd["op"], nd["in"], nd["shape"]) for i, nd in enumerate(nodes)}, tot


def main():
    lib = sys.argv[1]
    T = int(sys.argv[2]) if len(sys.argv) > 2 else 8
    iters = int(sys.argv[3]) if len(sys.argv) > 3 else 60
    a, tot1 = prof(lib, 1, iters)
    b, totT = prof(lib, T, iters)
    rows = []
    for k, (m1, op, i, s) in a.items():
        mt = b[k][0]
        rows.append((mt - m1 / T, m1, mt, op, i, s, k))
    s1 = sum(r[1] for r in rows)
    sT = sum(r[2] for r in rows)
    exc = sum(r[0] for r in rows)
    print(f"median total: 1T {tot1:.2f} ms, {T}T {totT:.3f} ms; sum of node medians 1T {s1:.2f}, {T}T {sT:.3f} "
          f"(perfect {s1 / T:.3f}); excess {exc:.3f} ms")
    by_op = {}
    for r in rows:
        key = r[3].split(" +res")[0]
        e = by_op.setdefault(key, [0.0, 0.0, 0.0])
        e[0] += r[0]; e[1] += r[1]; e[2] += r[2]
    print("excess by op type:")
    for k, (e, m1, mt) in sorted(by_op.items(), key=lambda kv: -kv[1][0])[:12]:
        print(f"  {e:6.3f} ms  (1T {m1:6.3f}, {T}T {mt:6.3f}, speedup {m1 / max(mt, 1e-9):4.1f}x)  {k}")
    print("top nodes by excess:")
    top = len(rows) if len(sys.argv) > 4 and sys.argv[4] == "all" else 24
    for e, m1, mt, op, i, s, k in sorted(rows, key=lambda r: -r[0])[:top]:
        print(f"  {e:6.3f} ms  1T {m1:6.3f}  {T}T {mt:6.3f}  x{m1 / max(mt, 1e-9):4.1f}  {op:26s} {i} -> {s}  {k}")


if __name__ == "__main__":
    main()
