"""Model loaders that reproduce the exact inference graph other exporters see."""
from __future__ import annotations

import torch

# static input size (H, W) of each Ultralytics task's export contract (tasks report 2026-12-13)
TASK_IMGSZ = {"detect": (640, 640), "segment": (640, 640), "pose": (640, 640), "obb": (1024, 1024),
              "classify": (224, 224), "semantic": (1024, 2048), "depth": (768, 768)}


def _hw(imgsz) -> tuple[int, int]:
    if isinstance(imgsz, int):
        return imgsz, imgsz
    h, w = imgsz
    return int(h), int(w)


def task_of(path: str) -> str:
    """Ultralytics task of a checkpoint: detect, segment, pose, obb, classify, semantic or depth."""
    from ultralytics import YOLO
    return YOLO(path).task


def load_ultralytics(path: str, imgsz=640, end2end: bool = True, max_det: int = 1000) -> torch.nn.Module:
    """Load an Ultralytics checkpoint and configure it exactly like `model.export(format='onnx', nms=False)` does
    (NMS-free end2end head, top-k of `max_det` rows; Classify/SemanticSegment/Depth in export mode). `imgsz` is an
    int or (H, W); it only sets the anchor count that caps max_det."""
    from ultralytics import YOLO
    from ultralytics.nn.modules import C2f, Classify, Detect, SPPF
    from ultralytics.nn.modules.head import Depth, SemanticSegment

    H, W = _hw(imgsz)
    model = YOLO(path).model
    if hasattr(model, "end2end"):
        model.end2end = end2end
    model = model.fuse().eval().float()
    for p in model.parameters():
        p.requires_grad_(False)
    for m in model.modules():
        if isinstance(m, SPPF):
            m.export = True
        if isinstance(m, (Classify, SemanticSegment, Depth)):
            m.export = True
            m.format = "onnx"
        if isinstance(m, Detect):
            m.dynamic = False
            m.export = True
            m.format = "onnx"
            available = sum(int(H / s) * int(W / s) for s in model.stride.tolist())
            m.max_det = min(max_det, available)
            m.agnostic_nms = False
            m.xyxy = False
            m.shape = None
        elif isinstance(m, C2f):
            m.forward = m.forward_split
    return model
