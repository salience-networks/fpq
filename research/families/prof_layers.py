"""Per-node profile of a family-study model with the same build settings as build.py (int8: the build's own codes,
so the profiled library computes what the timed one does), single thread pinned to P-core 10 by default.

  python research/families/prof_layers.py resnet50                # int8, codes from artifacts/families/resnet50_q8
  python research/families/prof_layers.py resnet50 --fp32
  python research/families/prof_layers.py convnext_tiny --floor-acts silu,relu,gelu --suffix _gelu
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import common  # noqa: E402

from qnative import BuildOptions, NativeModel, compile_graph, frontend  # noqa: E402
from build import load_codes  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stem")
    ap.add_argument("--fp32", action="store_true")
    ap.add_argument("--codes", default=None, help="default: artifacts/families/<stem>_q8<suffix>/codes.npz, else _q8")
    ap.add_argument("--suffix", default="")
    ap.add_argument("--floor-acts", default=None)
    ap.add_argument("--cflags", default="")
    ap.add_argument("--no-rfw", action="store_true")
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--top", type=int, default=20)
    ap.add_argument("--json", default=None, help="write the per-node profile here")
    a = ap.parse_args()
    import psutil
    psutil.Process().cpu_affinity([int(os.environ.get("FPQ_SINGLE_CORE", "10"))] if a.threads == 1 else [int(c) for c in os.environ.get("FPQ_P_CORES", "1,10,11,12,13,22,23,0").split(",")][:a.threads])
    import torch
    torch.set_num_threads(4)
    fam = common.family(a.stem)
    model, shape = common.load(a.stem)
    quant = None
    if not a.fp32:
        cp = a.codes
        if cp is None:
            for suf in (a.suffix, ""):
                p = os.path.join(common.ROOT, "artifacts", "families", f"{a.stem}_q8{suf}", "codes.npz")
                if os.path.exists(p):
                    cp = p
                    break
        quant = load_codes(cp)
    floors = (tuple(s for s in a.floor_acts.split(",") if s) if a.floor_acts is not None
              else common.FLOOR_ACTS if fam == "tv" else ("silu",))
    ep = frontend.export_module(model, (torch.zeros(*shape),))
    g = frontend.import_exported(ep)
    name = f"{a.stem}_{'f32' if a.fp32 else 'q8'}{a.suffix}_prof"
    opts = BuildOptions(quant=quant, profile=True, extra_cflags=a.cflags.split(), q8_attn=1 if quant else 0,
                        q8_rfw=bool(quant) and not a.no_rfw, q8_floor_acts=floors)
    lib = compile_graph(g, os.path.join(common.ROOT, "artifacts", "families", name), name, opts, log=None)
    nm = NativeModel(lib, threads=a.threads)
    x = common.sample_input(a.stem)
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
        op = p["op"]
        key = op.split(" +res")[0]
        if op.startswith("conv"):
            parts = op.split()
            g1 = " g1 " in op
            k = parts[1] if len(parts) > 1 else "?"
            key = f"conv {'dense' if g1 else 'grouped/dw'} {k}" + (" int8" if "q8" in op or (g1 and quant) else "")
        by_op[key] = by_op.get(key, 0.0) + p["ms"]
    print(f"{name}: total {total:.3f} ms ({a.threads} thread), MACs {sum(p['flops'] for p in prof) / 2e9:.3f} G")
    for k, v in sorted(by_op.items(), key=lambda kv: -kv[1])[:16]:
        print(f"  {v:7.3f} ms  {100 * v / total:5.1f}%  {k}")
    print("top nodes:")
    for p in sorted(prof, key=lambda p: -p["ms"])[:a.top]:
        gf = p["flops"] / 1e9
        print(f"  {p['ms']:7.3f} ms  {gf / max(p['ms'], 1e-9) * 1e3 / 2:7.1f} GMAC/s  {p['op'][:40]:40s} {p['in']} -> "
              f"{p['shape']}  {p['name']}")
    if a.json:
        with open(a.json, "w") as f:
            json.dump({"name": name, "threads": a.threads, "iters": a.iters, "total_ms": total, "nodes": prof}, f)


if __name__ == "__main__":
    main()
