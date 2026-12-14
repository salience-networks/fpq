"""4:8 magnitude pruning probe (round 16): how much mAP does N:M = 4:8 structured sparsity cost YOLO26n, no retraining?

  python prune48.py IN.pt OUT.pt [min_ch] [skip_prefixes]

For every dense Conv2d (groups 1) with in_channels >= min_ch (default 8) and in_channels % 8 == 0: for each output
channel and kernel tap, the input channels are taken in blocks of 8 (the engine's K order is tap-major, then channel,
so a block of 8 consecutive K entries is 8 channels of one tap); the 4 of largest |w| stay, the rest become 0.
BN is still separate in the checkpoint; zeroing conv weights before fusion is the same as after (BN scales rows).
Prints the share of dense-conv MACs pruned (at 640x640).
"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))  # repository root
from ultralytics import YOLO  # noqa: E402

src, dst = sys.argv[1], sys.argv[2]
min_ch = int(sys.argv[3]) if len(sys.argv) > 3 else 8
skip = [s for s in (sys.argv[4] if len(sys.argv) > 4 else "").split(",") if s]
yolo = YOLO(src)
model = yolo.model

# MACs per conv at 640x640: hook output shapes
shapes = {}


def rec(name):
    def f(m, i, o):
        shapes[name] = o.shape
    return f


hs = [m.register_forward_hook(rec(n)) for n, m in model.named_modules() if isinstance(m, torch.nn.Conv2d)]
model.eval()
with torch.no_grad():
    model(torch.zeros(1, 3, 640, 640))
for h in hs:
    h.remove()

tot = pruned = 0.0
n_layers = 0
with torch.no_grad():
    for name, m in model.named_modules():
        if not isinstance(m, torch.nn.Conv2d) or name not in shapes:
            continue
        o = shapes[name]
        macs = o[1] * o[2] * o[3] * m.in_channels // m.groups * m.kernel_size[0] * m.kernel_size[1]
        tot += macs
        if m.groups != 1 or m.in_channels < min_ch or m.in_channels % 8 or any(name.startswith(s) for s in skip):
            continue
        w = m.weight  # [O, C, kh, kw]
        O, C, KH, KW = w.shape
        v = w.permute(0, 2, 3, 1).reshape(O, KH * KW, C // 8, 8)  # tap-major, channel blocks of 8
        keep = v.abs().topk(4, dim=-1).indices
        mask = torch.zeros_like(v, dtype=torch.bool).scatter_(-1, keep, True)
        v = torch.where(mask, v, torch.zeros_like(v))
        m.weight.copy_(v.reshape(O, KH, KW, C).permute(0, 3, 1, 2))
        pruned += macs / 2
        n_layers += 1
print(f"pruned {n_layers} convs to 4:8; {100 * pruned / tot:.1f}% of all conv MACs removed")
yolo.save(dst)
print("saved", dst)
