"""How many post-SiLU channels of YOLO26n are (nearly) constant over real images?

For every Conv module with SiLU (ultralytics Conv: conv + bn + act), hook the activation output and record per
channel the min and max over N letterboxed COCO val images. A channel whose range is below a fraction of a typical
code step (per-pixel grid step D = (max_c y - L) / 255 at that layer) could be folded into its consumers exactly up
to rounding. Prints per layer: channels, near-constant channels at several thresholds, and the layer's share of MACs.
"""
import glob
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repository root
sys.path.insert(0, ROOT + "/research")
sys.path.insert(0, ROOT)
from qnative import zoo  # noqa: E402

N = int(sys.argv[1]) if len(sys.argv) > 1 else 32
model = zoo.load_ultralytics(ROOT + "/models/yolo26n.pt") if hasattr(zoo, "load_ultralytics") else None
if isinstance(model, tuple):
    model = model[0]
model.eval()

import cv2  # noqa: E402

imgs = sorted(glob.glob(ROOT + "/datasets/coco/images/val2017/*.jpg"))[:N]
if not imgs:
    imgs = sorted(glob.glob(ROOT + "/**/val2017/*.jpg", recursive=True))[:N]
assert imgs, "no COCO images found"


def letterbox(path, size=640):
    im = cv2.imread(path)[:, :, ::-1]
    h, w = im.shape[:2]
    r = min(size / h, size / w)
    nh, nw = int(round(h * r)), int(round(w * r))
    im = cv2.resize(im, (nw, nh), interpolation=cv2.INTER_LINEAR)
    out = np.full((size, size, 3), 114, np.uint8)
    top, left = (size - nh) // 2, (size - nw) // 2
    out[top:top + nh, left:left + nw] = im
    return torch.from_numpy(out.transpose(2, 0, 1).copy()).float()[None] / 255.0


stats = {}  # name -> [min per channel, max per channel, step samples, macs]


def hook(name, conv):
    def f(mod, inp, out):
        y = out.detach()
        mn = y.amin(dim=(0, 2, 3)).numpy()
        mx = y.amax(dim=(0, 2, 3)).numpy()
        pix_max = y.amax(dim=1)  # per-pixel max over channels
        step = ((pix_max.clamp(min=0) + 0.28) / 255.0).median().item()
        k = conv.kernel_size[0] * conv.kernel_size[1] * conv.in_channels // conv.groups
        macs = y.shape[1] * y.shape[2] * y.shape[3] * k
        if name in stats:
            s = stats[name]
            s[0] = np.minimum(s[0], mn)
            s[1] = np.maximum(s[1], mx)
            s[2].append(step)
        else:
            stats[name] = [mn, mx, [step], macs]
    return f


hooks = []
for name, m in model.named_modules():
    if m.__class__.__name__ == "Conv" and hasattr(m, "act") and m.act.__class__.__name__ == "SiLU":
        hooks.append(m.register_forward_hook(hook(name, m.conv)))  # m.act is one module shared by every Conv
with torch.no_grad():
    for p in imgs:
        model(letterbox(p))
tot_macs = sum(s[3] for s in stats.values())
print(f"{len(stats)} SiLU conv layers, {N} images, {tot_macs / 1e9:.3f} GMAC in them")
agg = {0.25: 0, 0.5: 0, 1.0: 0, 2.0: 0}
chans = 0
saved = {t: 0.0 for t in agg}
for name, (mn, mx, steps, macs) in stats.items():
    rng = mx - mn
    step = float(np.median(steps))
    c = len(rng)
    chans += c
    row = []
    for t in agg:
        k = int((rng < t * step).sum())
        agg[t] += k
        saved[t] += macs * k / c
        row.append(k)
    if row[-1]:
        print(f"  {name:28s} C={c:4d} step~{step:.4f}  const(<0.25/0.5/1/2 steps): {row}  "
              f"min range {rng.min():.4f}  MAC share {macs / tot_macs:.3f}")
print(f"channels: {chans}; near-constant at <0.25/0.5/1/2 code steps: {list(agg.values())}")
print("producer MAC share removable: " + ", ".join(f"{t}: {100 * v / tot_macs:.2f}%" for t, v in saved.items()))
