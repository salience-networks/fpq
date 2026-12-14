"""Inspect a YOLO26 checkpoint: module tree, export graph op histogram, outputs."""
import collections
import sys

import torch
from ultralytics import YOLO

path = sys.argv[1] if len(sys.argv) > 1 else "models/yolo26n.pt"
yolo = YOLO(path)
model = yolo.model.eval()
for p in model.parameters():
    p.requires_grad_(False)
head = model.model[-1]
print(type(head).__name__, "end2end=", getattr(head, "end2end", None), "reg_max=", getattr(head, "reg_max", None),
      "nc=", head.nc, "max_det=", getattr(head, "max_det", None))
if "--tree" in sys.argv:
    print(model)

# Put the model in export mode the same way the ONNX exporter does.
if "--e2e" in sys.argv:
    model.end2end = True
model = model.fuse() if "--fuse" in sys.argv else model
for m in model.modules():
    if hasattr(m, "export"):
        m.export = True
    if hasattr(m, "format"):
        m.format = "onnx"
x = torch.randn(1, 3, 640, 640)
with torch.no_grad():
    y = model(x)
print("output:", type(y), y.shape if torch.is_tensor(y) else [t.shape for t in y])

ep = torch.export.export(model, (x,), strict=False)
gm = ep.module()
hist = collections.Counter()
for n in ep.graph.nodes:
    if n.op == "call_function":
        hist[str(n.target)] += 1
for k, v in sorted(hist.items(), key=lambda kv: -kv[1]):
    print(f"{v:5d}  {k}")
if "--graph" in sys.argv:
    print(ep.graph)
