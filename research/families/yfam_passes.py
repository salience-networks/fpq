"""YOLO-family study (2026-12-14): which of the converter's rewrites and plans fire on each detector, from the
compiler's own log of the family build (build.py's settings: GPTQ codes, int8 attention, row windows, carry-sparse
Winograd for m; plus band reuse as yfam_band.py builds it). Writes research/families/results/yfam_passes.json with
the log lines that name a rewrite or plan, per model.

  python research/families/yfam_passes.py [--stems ...]
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..")))
import common  # noqa: E402
from yfam_pipeline import stems  # noqa: E402
from qnative import frontend  # noqa: E402
from qnative.band import plan_band  # noqa: E402
from qnative.codegen import CodeGen  # noqa: E402
from qnative.compiler import lower  # noqa: E402

OUT = os.path.join(common.ROOT, "research", "families", "results", "yfam_passes.json")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stems", default=",".join(stems("nsm")))
    a = ap.parse_args()
    res = json.load(open(OUT, encoding="utf-8")) if os.path.exists(OUT) else {}
    for st in [s for s in a.stems.split(",") if s]:
        cp = os.path.join(common.ROOT, "artifacts", "families", f"{st}_q8", "codes.npz")
        if not os.path.exists(cp):
            print(f"[passes] {st}: no codes yet", flush=True)
            continue
        z = np.load(cp)
        quant = {k[:-3]: (z[k], z[k[:-3] + "__s"]) for k in z.files if k.endswith("__Q")}
        model, shape = common.load(st)
        g = frontend.import_exported(frontend.export_module(model, (torch.zeros(*shape),)))
        lines = []
        wino = st.endswith("m") or st.endswith("mu")
        g, arena = lower(g, log=lambda *x, **k: lines.append(" ".join(str(v) for v in x)), winograd=True, quant=quant,
                         q8_once=True, q8_rfw=True, q8_wino=wino, q8_floor_acts=("silu",))
        cg = CodeGen(g, arena, f"{st}_passes", quant=quant, q8_attn=1, q8_rfw=True, q8_band=True)
        plan = plan_band(g, cg, log=lambda *x, **k: lines.append("band: " + " ".join(str(v) for v in x)))
        attn = [n for n in g.nodes if n.op == "matmul" and not any(getattr(t, "is_const", False) for t in n.inputs[:2])]
        res[st] = {"log": lines, "band_units": len(plan.units), "attention_matmuls": len(attn),
                   "q8_convs": sum(1 for n in g.nodes if n.op == "conv" and n.attrs.get("q8o") is not None
                                   or n.op == "conv" and n.attrs.get("q8i") is not None)}
        with open(OUT, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=1)
        keep = [ln for ln in lines if any(k in ln for k in ("commute", "wide", "rfw", "row window", "wino", "Winograd",
                                                            "head", "shadow", "quantize-once", "band"))]
        print(f"[passes] {st}: " + " || ".join(keep)[:900], flush=True)


if __name__ == "__main__":
    main()
