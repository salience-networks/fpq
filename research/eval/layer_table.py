"""Per-conv layer table (shapes, MACs) of a BN-fused YOLO26 model at 640x640, via forward hooks."""
import json
import os
import sys

import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
torch.set_num_threads(1)
from pt2native import zoo  # noqa: E402

name = sys.argv[1] if len(sys.argv) > 1 else "yolo26n"
model = zoo.load_ultralytics(os.path.join(ROOT, "models", f"{name}.pt"))
rows = []


def hook(mod, inp, out, nm):
    x = inp[0]
    w = mod.weight
    oc, icg, kh, kw = w.shape
    n, c, h, wd = x.shape
    _, _, oh, ow = out.shape
    macs = oh * ow * oc * icg * kh * kw
    kind = "dw" if mod.groups == c and mod.groups > 1 else ("g" if mod.groups > 1 else "dense")
    rows.append({"name": nm, "kind": kind, "k": f"{kh}x{kw}", "s": mod.stride[0], "ic": c, "oc": oc, "groups": mod.groups,
                 "in_hw": [h, wd], "out_hw": [oh, ow], "macs": macs})


for nm, m in model.named_modules():
    if isinstance(m, torch.nn.Conv2d):
        m.register_forward_hook(lambda mod, i, o, nm=nm: hook(mod, i, o, nm))
with torch.inference_mode():
    model(torch.zeros(1, 3, 640, 640))
tot = sum(r["macs"] for r in rows)
out = os.path.join(ROOT, "research", "results", f"{name}_layers.json")
json.dump(rows, open(out, "w"), indent=0)
print(f"{name}: {len(rows)} convs, {tot / 1e9:.3f} GMAC -> {out}")
agg = {}
for r in rows:
    key = f"{r['k']} s{r['s']} {r['kind']}"
    agg[key] = agg.get(key, 0) + r["macs"]
for k, v in sorted(agg.items(), key=lambda t: -t[1]):
    print(f"  {k:18s} {v / 1e6:9.1f} MMAC {100 * v / tot:5.1f}%")
print("top 12 layers:")
for r in sorted(rows, key=lambda r: -r["macs"])[:12]:
    print(f"  {r['name']:28s} {r['k']} s{r['s']} {r['kind']:5s} {r['ic']:4d}->{r['oc']:4d} @{r['out_hw'][0]}x{r['out_hw'][1]}  {r['macs'] / 1e6:7.1f} MMAC")
