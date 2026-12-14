"""Where does FPQ's mAP loss come from? Full-COCO mAP of the fp32 PyTorch model with ONE source of int8 error
emulated at a time (same validator and end2end output as research/eval/native_map.py --engine torch).

  python abl_map.py TAG [--wq codes.npz] [--aq floor] [--threads 6]

--wq: every fused conv weight becomes Q * s from the engine's GPTQ codes (weights-only error).
--aq floor: every Conv(+SiLU) output is rounded to its per-pixel floor-pinned u8 grid, x = L + D*U,
            L = -0.28, D = (max(max_c y, 0) - L)/255 (activation-only error; no tile re-grid, no attention/head
            quantization, so this is the producer rounding alone).
"""
import argparse
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repository root
sys.path.insert(0, os.path.join(ROOT, "research"))
sys.path.insert(0, os.path.join(ROOT, "research", "eval"))
from qnative import zoo  # noqa: E402
import native_map  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("tag")
ap.add_argument("--wq", default="")
ap.add_argument("--aq", default="")
ap.add_argument("--wrtn", action="store_true", help="round-to-nearest int8 per output channel (s = max|w|/127)")
ap.add_argument("--keep", default="", help="comma-separated substrings of code names whose weights stay fp32")
ap.add_argument("--only", default="", help="lo-hi: quantize only model.<i> for lo <= i <= hi")
ap.add_argument("--threads", type=int, default=6)
ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "abl_map.jsonl"))
a = ap.parse_args()
L = -0.28
_orig = zoo.load_ultralytics


def floor_grid(mod, inp, y):
    mx = y.amax(1, keepdim=True).clamp(min=0.0)
    d = (mx - L) / 255.0
    u = torch.round((y - L) / d).clamp(0, 255)
    return L + d * u


def patched(path, imgsz=640, **kw):
    from ultralytics.nn.modules.conv import Conv
    m = _orig(path, imgsz=imgsz, **kw)
    names = dict(m.named_modules())
    if a.wq:
        z = np.load(a.wq)
        n = 0
        with torch.no_grad():
            for k in z.files:
                if not k.endswith("__Q"):
                    continue
                base = k[:-3]
                if any(p and p in base for p in a.keep.split(",")):
                    continue
                if a.only:  # quantize only modules model.<i> with lo <= i <= hi
                    lo, hi = (int(t) for t in a.only.split("-"))
                    if not lo <= int(base.split("_")[1]) <= hi:
                        continue
                mname = next(nm for nm in names if nm.replace(".", "_") + "_weight" == base)
                Q, s = z[k].astype(np.float32), z[base + "__s"].astype(np.float32)
                w = names[mname].weight
                assert w.shape == Q.shape and s.shape[0] == Q.shape[0], (mname, w.shape, Q.shape, s.shape)
                w.copy_(torch.from_numpy(Q * s.reshape(-1, *([1] * (Q.ndim - 1)))))
                n += 1
        print(f"weights: {n} convs replaced by GPTQ codes")
    if a.wrtn:  # the same 94 convs the engine quantizes (names from the c12 codes)
        z = np.load(os.path.join(ROOT, "artifacts", "qnative", "yolo26n_q8gptq_c12", "codes.npz"))
        n = 0
        with torch.no_grad():
            for k in z.files:
                if not k.endswith("__Q"):
                    continue
                base = k[:-3]
                mname = next(nm for nm in names if nm.replace(".", "_") + "_weight" == base)
                w = names[mname].weight
                s = w.abs().amax(dim=tuple(range(1, w.ndim)), keepdim=True).clamp(min=1e-12) / 127.0
                w.copy_(torch.round(w / s).clamp(-127, 127) * s)
                n += 1
        print(f"weights: {n} convs round-to-nearest int8")
    if a.aq == "floor":
        n = 0
        for nm, mod in m.named_modules():
            if isinstance(mod, Conv) and isinstance(mod.act, torch.nn.SiLU):
                mod.register_forward_hook(floor_grid)
                n += 1
        print(f"activations: {n} Conv+SiLU outputs on per-pixel floor grids")
    return m


zoo.load_ultralytics = patched
sys.argv = ["native_map.py", "--engine", "torch", "--tag", a.tag, "--threads", str(a.threads), "--out", a.out]
native_map.main()
