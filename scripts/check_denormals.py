"""Count denormal (subnormal) float32 values in fused YOLO weights: they trigger slow microcode assists."""
import sys

import numpy as np

sys.path.insert(0, ".")
from pt2native import zoo  # noqa: E402

TINY = np.finfo(np.float32).tiny
for w in sys.argv[1:] or ["models/yolo26n.pt", "models/yolo26m.pt"]:
    m = zoo.load_ultralytics(w)
    tot = den = 0
    layers = []
    for name, p in m.named_parameters():
        a = p.detach().numpy().ravel()
        d = int(np.sum((a != 0) & (np.abs(a) < TINY)))
        tot += a.size
        den += d
        if d:
            layers.append((name, d, a.size))
    print(f"{w}: params={tot} denormals={den} layers_with_denormals={len(layers)}")
    for entry in sorted(layers, key=lambda t: -t[1])[:6]:
        print("   ", entry)
