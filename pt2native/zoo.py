"""Model loaders that reproduce the exact inference graph other exporters see."""
from __future__ import annotations

import torch


def load_ultralytics(path: str, imgsz: int = 640, end2end: bool = True, max_det: int = 1000) -> torch.nn.Module:
    """Load an Ultralytics checkpoint and configure it exactly like `model.export(format='onnx')` does."""
    from ultralytics import YOLO
    from ultralytics.nn.modules import C2f, Detect, SPPF

    model = YOLO(path).model
    if hasattr(model, "end2end"):
        model.end2end = end2end
    model = model.fuse().eval().float()
    for p in model.parameters():
        p.requires_grad_(False)
    for m in model.modules():
        if isinstance(m, SPPF):
            m.export = True
        if isinstance(m, Detect):
            m.dynamic = False
            m.export = True
            m.format = "onnx"
            available = sum(int(imgsz / s) * int(imgsz / s) for s in model.stride.tolist())
            m.max_det = min(max_det, available)
            m.agnostic_nms = False
            m.xyxy = False
            m.shape = None
        elif isinstance(m, C2f):
            m.forward = m.forward_split
    return model
