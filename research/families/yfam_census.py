"""YOLO-family study (2026-12-14): what the compiler sees in each of the 21 detectors (7 generations x n/s/m).

Per model, from the traced graph (frontend.import_exported, before any rewrite):
  * multiply-accumulates (MACs) by class: dense convolutions (groups = 1), depthwise convolutions, attention matrix
    products (both operands activations) and other matrix products, with counts of each;
  * softmaxes, max pools, upsamples; the head type (Ultralytics' end2end flag: one-to-one head with top-k, no NMS)
    and whether the head decodes boxes through DFL (a DFL module in the model);
  * the activation modules used (class names of every Conv's act and of free-standing activation modules).
And from the lowered int8 graph with letterbox band reuse planned exactly as the band build plans it (GPTQ codes of
artifacts/families/<stem>_q8/codes.npz, int8 attention, row windows, carry-sparse Winograd for m):
  * the band-eligible layers and their share of the model's MACs;
  * the MACs band reuse skips on the first 100 letterboxed COCO val images of research/results/band_inputs200.npz
    (pad rows = rows equal to the letterbox colour 114 in all channels and columns), as a share of the lowered
    graph's MACs, mean and range over the images.

Writes research/families/results/yfam_census.json (one entry per stem).

  python research/families/yfam_census.py [--stems yolov8n,...] [--n 100]
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..")))
import common  # noqa: E402
from yfam_pipeline import stems as all_stems  # noqa: E402
from qnative import frontend  # noqa: E402
from qnative.band import PAD_U8, plan_band  # noqa: E402
from qnative.codegen import CodeGen  # noqa: E402
from qnative.compiler import lower  # noqa: E402

OUT = os.path.join(common.ROOT, "research", "families", "results", "yfam_census.json")
INPUTS = os.path.join(common.ROOT, "research", "results", "band_inputs200.npz")


def shape(t):
    return tuple(int(v) for v in t.shape)


def node_macs(n) -> tuple[str, int]:
    """(class, MACs) of a conv / matmul node; ('', 0) for other ops"""
    if n.op == "conv":
        w = shape(n.inputs[1])  # [OC, IC/g, KH, KW]
        y = shape(n.outputs[0])
        g = int(n.attrs.get("groups", 1))
        macs = math.prod(y) * math.prod(w[1:])
        if g == 1:
            return "dense", macs
        return ("depthwise" if w[1] == 1 else "grouped"), macs
    if n.op == "matmul":
        a, b = shape(n.inputs[0]), shape(n.inputs[1])
        y = shape(n.outputs[0])
        k = a[-1]
        macs = math.prod(y) * k
        const = any(getattr(t, "is_const", False) for t in n.inputs[:2])
        return ("matmul_const" if const else "attention"), macs
    return "", 0


def graph_census(g) -> dict:
    macs = collections.Counter()
    count = collections.Counter()
    ops = collections.Counter()
    for n in g.nodes:
        ops[n.op] += 1
        c, m = node_macs(n)
        if c:
            macs[c] += m
            count[c] += 1
    return {"macs": dict(macs), "count": dict(count), "ops": dict(ops), "total_macs": sum(macs.values())}


def module_census(model) -> dict:
    acts = collections.Counter()
    names = collections.Counter(type(m).__name__ for m in model.modules())
    for m in model.modules():
        a = getattr(m, "act", None)
        if isinstance(a, torch.nn.Module):
            acts[type(a).__name__] += 1
    head = None
    for m in model.modules():
        if hasattr(m, "nc") and hasattr(m, "stride") and hasattr(m, "reg_max"):
            head = m
    return {"act_modules": dict(acts),
            "activation_classes": sorted(k for k in names if k in ("SiLU", "ReLU", "GELU", "Hardswish", "LeakyReLU",
                                                                   "Mish", "Sigmoid", "ReLU6", "Hardsigmoid")),
            "dfl": names.get("DFL", 0) > 0,
            "reg_max": int(getattr(head, "reg_max", 0) or 0) if head is not None else None,
            "end2end": bool(getattr(head, "end2end", False)) if head is not None else None,
            "head_class": type(head).__name__ if head is not None else None,
            "attention_modules": {k: v for k, v in names.items() if "Attn" in k or "Attention" in k or "PSA" in k}}


def pad_rows(u8: np.ndarray) -> tuple[int, int]:
    rows = np.all(u8 == PAD_U8, axis=(0, 2))  # [H]: row is padding in every channel and column
    H = rows.shape[0]
    t = int(np.argmin(rows)) if not rows.all() else H
    b = int(np.argmin(rows[::-1])) if not rows.all() else H
    return t, b


def band_census(stem: str, model, shape_in, imgs: np.ndarray) -> dict:
    z = np.load(os.path.join(common.ROOT, "artifacts", "families", f"{stem}_q8", "codes.npz"))
    quant = {k[:-3]: (z[k], z[k[:-3] + "__s"]) for k in z.files if k.endswith("__Q")}
    ep = frontend.export_module(model, (torch.zeros(*shape_in),))
    g = frontend.import_exported(ep)
    wino = stem.endswith("m") or stem.endswith("mu")
    quiet = lambda *a, **k: None  # noqa: E731
    g, arena = lower(g, log=quiet, winograd=True, quant=quant, q8_once=True, q8_rfw=True, q8_wino=wino,
                     q8_floor_acts=("silu",))
    low = graph_census(g)
    cg = CodeGen(g, arena, f"{stem}_census", quant=quant, q8_attn=1, q8_rfw=True, q8_band=True)
    plan = plan_band(g, cg, log=quiet)
    per_row = []
    for u in plan.units:
        w = shape(u.node.inputs[1])
        per_row.append(u.W * (u.c1 - u.c0) * math.prod(w[1:]))
    elig = sum(u.H * r for u, r in zip(plan.units, per_row))
    skipped, bands = [], []
    for i in range(imgs.shape[0]):
        T, B = pad_rows(imgs[i])
        ev = plan.evaluate(T, B)
        s = sum((u.H - (ev["r1"][u.idx] - ev["r0"][u.idx])) * r for u, r in zip(plan.units, per_row))
        skipped.append(s)
        bands.append(T + B)
    tot = low["total_macs"]
    sk = np.array(skipped, dtype=np.float64) / tot
    return {"lowered": low, "band_units": len(plan.units), "band_eligible_macs": elig,
            "band_eligible_share": elig / tot, "skip_share_mean": float(sk.mean()), "skip_share_min": float(sk.min()),
            "skip_share_max": float(sk.max()), "pad_rows_mean": float(np.mean(bands)), "images": int(imgs.shape[0]),
            "images_with_bands": int(sum(1 for b in bands if b > 0))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stems", default=",".join(all_stems("nsm")))
    ap.add_argument("--n", type=int, default=100)
    a = ap.parse_args()
    torch.set_num_threads(4)
    imgs = np.load(INPUTS)["u8"][:a.n]
    res = json.load(open(OUT, encoding="utf-8")) if os.path.exists(OUT) else {}
    for st in [s for s in a.stems.split(",") if s]:
        t0 = time.time()
        model, shape_in = common.load(st)
        ep = frontend.export_module(model, (torch.zeros(*shape_in),))
        rec = {"graph": graph_census(frontend.import_exported(ep)), **module_census(model)}
        params = sum(p.numel() for p in model.parameters())
        rec["params_m"] = round(params / 1e6, 3)
        try:
            rec["band"] = band_census(st, model, shape_in, imgs)
        except Exception as e:  # noqa: BLE001 - recorded, the census goes on
            rec["band"] = {"error": f"{type(e).__name__}: {e}"}
        rec["seconds"] = round(time.time() - t0, 1)
        res[st] = rec
        with open(OUT, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=1)
        g, b = rec["graph"], rec["band"]
        print(f"[census] {st}: {g['total_macs'] / 1e9:.2f} GMACs (dense {g['macs'].get('dense', 0) / 1e9:.2f}, "
              f"dw {g['macs'].get('depthwise', 0) / 1e9:.3f}, attn {g['macs'].get('attention', 0) / 1e9:.3f}), "
              f"end2end={rec['end2end']} dfl={rec['dfl']} acts={rec['act_modules']} | band "
              f"{b.get('band_units')} units, eligible {b.get('band_eligible_share', 0):.3f}, skipped "
              f"{b.get('skip_share_mean', 0):.4f} {b.get('error', '')} ({rec['seconds']} s)", flush=True)


if __name__ == "__main__":
    main()
