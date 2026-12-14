"""Print the ONNX (ultralytics export) output layout next to the PyTorch end2end output."""
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
from compile_yolo import load_image  # noqa: E402
from pt2native import zoo  # noqa: E402

import onnxruntime as ort  # noqa: E402

np.set_printoptions(precision=3, suppress=True, linewidth=140)
s = sys.argv[1] if len(sys.argv) > 1 else "n"
sess = ort.InferenceSession(f"models/yolo26{s}.onnx", providers=["CPUExecutionProvider"])
for o in sess.get_outputs():
    print("onnx output", o.name, o.shape)
x = load_image(os.path.join(os.path.dirname(__import__("ultralytics").__file__), "assets", "bus.jpg"))
o = sess.run(None, {sess.get_inputs()[0].name: x})[0]
print("ORT", o.shape)
print(o[0, :8])
model = zoo.load_ultralytics(f"models/yolo26{s}.pt")
with torch.no_grad():
    r = model(torch.from_numpy(x))
r = (r[0] if isinstance(r, (tuple, list)) else r).numpy()
print("torch", r.shape)
print(r[0, :8])
