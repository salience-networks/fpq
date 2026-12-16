"""Build a model of the family study with qnative: fp32 (--fp32) or int8 (GPTQ weights, quantize-once activation
grids), and compare every output with the PyTorch module on one real image.

  python research/families/build.py yolov8n               -> artifacts/families/yolov8n_q8/yolov8n_q8.dll
  python research/families/build.py resnet50 --fp32       -> artifacts/families/resnet50_f32/resnet50_f32.dll
  python research/families/build.py yolov8s --codes artifacts/families/yolov8s_q8/codes.npz --suffix _x

Int8 settings (the YOLO26 multi-task builds' flags): int8 activation x activation matmuls (--attn 1), receptive-field
row windows (--rfw, SiLU producers), per-layer specialised tasks; torchvision models also get the floors of their
ReLU / ReLU6 / hardswish / (hard)sigmoid producers (common.FLOOR_ACTS) so they write u8 codes once.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import common  # noqa: E402

from qnative import BuildOptions, NativeModel, compile_graph, frontend  # noqa: E402

OUT = os.path.join(common.ROOT, "artifacts", "families")


def load_codes(path: str) -> dict:
    z = np.load(path)
    names = sorted({k[:-3] for k in z.files if k.endswith("__Q")})
    return {k: (z[k + "__Q"], z[k + "__s"]) for k in names}


def compare(stem: str, outs: list, ref: list) -> dict:
    rec = {}
    for k, (o, r) in enumerate(zip(outs, ref)):
        r = r.numpy()
        d = np.abs(o.astype(np.float64) - r.astype(np.float64))
        rec[f"out{k}"] = {"shape": list(o.shape), "max_abs": float(d.max()), "mean_abs": float(d.mean()),
                          "max_ref": float(np.abs(r).max())}
        if common.family(stem) == "tv":
            t5o, t5r = np.argsort(-o[0])[:5], np.argsort(-r[0])[:5]
            rec[f"out{k}"].update(top1_same=bool(t5o[0] == t5r[0]), top5_overlap=len(set(t5o) & set(t5r)))
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stem")
    ap.add_argument("--fp32", action="store_true")
    ap.add_argument("--codes", default=None, help="reuse int8 codes from a codes.npz (skips GPTQ)")
    ap.add_argument("--suffix", default="")
    ap.add_argument("--attn", type=int, default=1)
    ap.add_argument("--no-rfw", action="store_true")
    ap.add_argument("--wino", action="store_true")
    ap.add_argument("--band", action="store_true", help="letterbox band reuse (qnative/band.py; exact): rows whose "
                    "receptive field is padding come from a reference run (YOLO-family study)")
    ap.add_argument("--taps", action="store_true", help="K x K consumers of codes: per-tap exact split-K (q8_taps)")
    ap.add_argument("--no-once", action="store_true", help="no quantize-once codes: each int8 conv quantizes its input")
    ap.add_argument("--cflags", default="")
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--floor-acts", default=None,
                    help="comma list of activations whose producers write u8 codes once (default: common.FLOOR_ACTS "
                         "for torchvision models, silu for YOLO)")
    a = ap.parse_args()
    torch.set_num_threads(6)
    fam = common.family(a.stem)
    name = f"{a.stem}_{'f32' if a.fp32 else 'q8'}{a.suffix}"
    out_dir = os.path.join(OUT, name)
    os.makedirs(out_dir, exist_ok=True)
    model, shape = common.load(a.stem)
    t0 = time.time()
    quant = None
    if not a.fp32:
        quant = load_codes(a.codes) if a.codes else common.gptq_quant(model, fam, a.stem)
        np.savez_compressed(os.path.join(out_dir, "codes.npz"), **{k + "__Q": v[0] for k, v in quant.items()},
                            **{k + "__s": v[1] for k, v in quant.items()})
        print(f"weights: {len(quant)} layers to int8 ({'codes file' if a.codes else 'GPTQ'}) in {time.time() - t0:.1f}s")
    ep = frontend.export_module(model, (torch.zeros(*shape),))
    g = frontend.import_exported(ep)
    if quant:
        wnames = {t.name for t in g.tensors() if t.is_const}
        missing = [k for k in quant if k not in wnames]
        assert not missing, f"int8 weights not found in the IR: {missing[:5]}"
    floors = (tuple(s for s in a.floor_acts.split(",") if s) if a.floor_acts is not None
              else common.FLOOR_ACTS if fam == "tv" else ("silu",))
    opts = BuildOptions(quant=quant, extra_cflags=a.cflags.split(), q8_attn=a.attn if quant else 0,
                        q8_rfw=bool(quant) and not a.no_rfw, q8_wino=a.wino and bool(quant),
                        q8_band=a.band and bool(quant),
                        q8_floor_acts=floors, q8_taps=a.taps, q8_once=not a.no_once)
    t1 = time.time()
    lib = compile_graph(g, out_dir, name, opts)
    nm = NativeModel(lib, threads=a.threads)
    x = common.sample_input(a.stem)
    outs = nm.run(x)
    with torch.no_grad():
        ref = model(torch.from_numpy(x))
    ref = list(ref) if isinstance(ref, (list, tuple)) else [ref]
    rec = {"stem": a.stem, "family": fam, "build": name, "lib": os.path.relpath(lib, common.ROOT).replace("\\", "/"), "floor_acts": list(floors), "taps": a.taps, "once": not a.no_once,
           "int8_layers": len(quant or {}), "compile_s": round(time.time() - t1, 1), **compare(a.stem, outs, ref)}
    print(json.dumps(rec))
    with open(os.path.join(out_dir, "build.json"), "w") as f:
        json.dump(rec, f, indent=1)


if __name__ == "__main__":
    main()
