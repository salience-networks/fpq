"""Weights-only int8 effect on a torchvision CNN: the fp32 PyTorch module with its int8 codes dequantized (Q * s)
into the weights, everything else fp32, on an evenly spaced ImageNetV2-MF subset. Separates weight quantization
error from activation-grid error in the int8 engine's accuracy change.

  python research/families/weights_only.py resnet50 [--codes path/codes.npz] [--subset 2000] [--rtn]
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import common  # noqa: E402
from build import load_codes  # noqa: E402
from eval_imagenet import items  # noqa: E402


def rtn_codes(model, fam, stem):
    out = {}
    for name, mod in common.quant_layers(model, fam):
        w = mod.weight.detach().float()
        w4 = w if w.dim() == 4 else w[:, :, None, None]
        s = (w4.abs().amax(dim=(1, 2, 3)) / 127).clamp_min(1e-12)
        q = torch.clamp(torch.round(w4 / s[:, None, None, None]), -127, 127).to(torch.int8)
        out[name.replace(".", "_") + "_weight"] = (q.numpy(), s.numpy().astype(np.float32))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stem")
    ap.add_argument("--codes", default=None)
    ap.add_argument("--subset", type=int, default=2000)
    ap.add_argument("--rtn", action="store_true", help="per-channel round-to-nearest (max-abs scale) instead")
    a = ap.parse_args()
    torch.set_num_threads(8)
    ref = common.load_tv(a.stem)
    qm = common.load_tv(a.stem)
    fam = "tv"
    codes = rtn_codes(qm, fam, a.stem) if a.rtn else load_codes(
        a.codes or os.path.join(common.ROOT, "artifacts", "families", f"{a.stem}_q8", "codes.npz"))
    mods = dict(common.quant_layers(qm, fam))
    n_set = 0
    for name, mod in mods.items():
        key = name.replace(".", "_") + "_weight"
        if key not in codes:
            continue
        q, s = codes[key]
        w = torch.from_numpy(q.astype(np.float32) * s[:, None, None, None])
        mod.weight.data.copy_(w.reshape(mod.weight.shape))
        n_set += 1
    data = items(a.subset)
    agree, t1r, t1q = 0, 0, 0
    with torch.inference_mode():
        for f, lb in data:
            x = torch.from_numpy(common.tv_preprocess(a.stem, f))
            pr, pq = ref(x).argmax(1).item(), qm(x).argmax(1).item()
            t1r += pr == lb
            t1q += pq == lb
            agree += pr == pq
    n = len(data)
    print(json.dumps({"stem": a.stem, "weights": "rtn" if a.rtn else "codes", "layers": n_set, "n": n,
                      "top1_fp32": round(100 * t1r / n, 2), "top1_wq": round(100 * t1q / n, 2),
                      "top1_agree": round(100 * agree / n, 2)}))


if __name__ == "__main__":
    main()
