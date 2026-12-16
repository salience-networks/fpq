"""OpenVINO + NNCF int8 baseline for the YOLO-family study (2026-12-14): research/ov/ov_int8.py generalized from
YOLO26's end2end graph to the Ultralytics ONNX export of every generation (artifacts/tasks/onnx/<stem>.onnx, the
graph the fp32 engines and the validator use).

Same recipe as ov_int8.py, which follows ultralytics' own OpenVINO int8 export (ultralytics/utils/export/openvino.py,
8.4.234): NNCF MIXED preset, model_type None (attention MatMuls quantized too), all 128 letterboxed images of
datasets/coco128/images/train2017 for calibration, and kept in float: every Sigmoid, the ops directly in the Detect
head (box and score decode, top-k), the head's DFL submodule (YOLOv5u to YOLO12; YOLO26 has none; ultralytics ignores
`<head>.dfl` too), and unscoped ops. The head is the highest /model.<i>/ index of the graph.

usage: toolchain/ov/Scripts/python.exe research/ov/ov_int8_fam.py yolov8n [yolov8s ...]
       -> artifacts/ov_fam/<stem>_int8/model.xml
"""
import os
import re
import sys
import time

import nncf
import openvino as ov

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ov_int8 import calib_images  # noqa: E402  (the same calibration images as the YOLO26 baseline)

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


def main():
    data = list(calib_images())
    for stem in sys.argv[1:]:
        src = os.path.join(ROOT, "artifacts", "tasks", "onnx", stem + ".onnx")
        out = os.path.join(ROOT, "artifacts", "ov_fam", stem + "_int8")
        t0 = time.time()
        model = ov.convert_model(src)
        ops = [op for op in model.get_ordered_ops() if op.get_type_name() not in ("Parameter", "Constant", "Result")]
        idx = [int(m.group(1)) for op in ops if (m := re.match(r"/model\.(\d+)/", op.get_friendly_name()))]
        head = f"/model.{max(idx)}/"
        ignored = []
        for op in ops:
            n, t = op.get_friendly_name(), op.get_type_name()
            rest = n[len(head):] if n.startswith(head) else None
            if t == "Sigmoid" or (rest is not None and ("/" not in rest or rest.startswith("dfl/"))) \
                    or not n.startswith("/model."):
                ignored.append(n)
        qmodel = nncf.quantize(model=model, calibration_dataset=nncf.Dataset(data),
                               preset=nncf.QuantizationPreset.MIXED, subset_size=len(data),
                               ignored_scope=nncf.IgnoredScope(names=ignored, validate=False))
        os.makedirs(out, exist_ok=True)
        ov.save_model(qmodel, os.path.join(out, "model.xml"), compress_to_fp16=False)
        nfq = sum(1 for op in qmodel.get_ordered_ops() if op.get_type_name() == "FakeQuantize")
        print(f"{stem}: {out}/model.xml, head {head}, {len(ignored)} ops kept float, {nfq} FakeQuantize, "
              f"{len(data)} calibration images, {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
