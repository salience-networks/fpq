"""fp32 ONNX files of the family-study models for the ONNX Runtime / OpenVINO baselines and the Ultralytics
validator, written to artifacts/tasks/onnx/<stem>.onnx (where research/tasks/bench.py and task_val.py look), and
checked against the PyTorch module on one real image.

  * yolo: Ultralytics' own exporter exactly as research/tasks/export_all.py calls it (format=onnx, batch 1, static,
    fp32, default opset and simplify, max_det 1000, nms=False), run on a copy of the checkpoint in a work directory
    so nothing is written next to models/<stem>.pt. YOLOv10 keeps its NMS-free end2end head ([1, 1000, 6]); the
    others have no one-to-one head and export the raw one-to-many output ([1, 84, 8400], NMS by the validator).
  * tv: torch.onnx.export (TorchScript exporter, opset 18) of the wrapped module common.load_tv builds (BatchNorm
    folded, Normalize inside, [0, 1] input), so every engine runs the same function.

  python research/families/export_onnx.py --stems yolov8n,resnet50
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import common  # noqa: E402

sys.path.insert(0, os.path.join(common.ROOT, "research", "tasks"))
ONNX_DIR = os.path.join(common.ROOT, "artifacts", "tasks", "onnx")


def export_yolo(stem: str, work: str) -> str:
    import export_all as ea
    src = os.path.join(common.ROOT, "models", stem + ".pt")
    cp = os.path.join(work, stem + ".pt")
    shutil.copy2(src, cp)
    f, _ = ea.export_onnx(ea.load_yolo(cp), (640, 640))
    return str(f)


def export_tv(stem: str, work: str) -> str:
    model = common.load_tv(stem)
    f = os.path.join(work, stem + ".onnx")
    torch.onnx.export(model, (torch.zeros(1, 3, 224, 224),), f, opset_version=18, input_names=["images"],
                      output_names=["output0"], dynamo=False)
    return f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stems", required=True)
    a = ap.parse_args()
    torch.set_num_threads(6)
    import onnxruntime as ort
    os.makedirs(ONNX_DIR, exist_ok=True)
    work = tempfile.mkdtemp(prefix="fam_onnx_")
    try:
        for stem in [s for s in a.stems.split(",") if s]:
            fam = common.family(stem)
            f = export_yolo(stem, work) if fam == "yolo" else export_tv(stem, work)
            dst = os.path.join(ONNX_DIR, stem + ".onnx")
            shutil.copy2(f, dst)
            model, _ = common.load(stem)
            x = common.sample_input(stem)
            with torch.no_grad():
                ref = model(torch.from_numpy(x))
            ref = (list(ref) if isinstance(ref, (list, tuple)) else [ref])[0].numpy()
            sess = ort.InferenceSession(dst, providers=["CPUExecutionProvider"])
            y = sess.run(None, {sess.get_inputs()[0].name: x})[0]
            rec = {"stem": stem, "onnx": os.path.relpath(dst, common.ROOT).replace("\\", "/"),
                   "in": [i.shape for i in sess.get_inputs()], "out": [o.shape for o in sess.get_outputs()],
                   "max_abs_ort_vs_torch": float(np.abs(y.astype(np.float64) - ref).max()) if y.shape == ref.shape
                   else f"shape {y.shape} vs {ref.shape}"}
            print(json.dumps(rec), flush=True)
    finally:
        shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    main()
