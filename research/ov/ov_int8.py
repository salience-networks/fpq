"""OpenVINO + NNCF int8 baseline of the end2end YOLO26 graph: the same graph (`models/*_e2e.onnx`, NMS-free head
+ top-k, output [1, 1000, 6]) that the native engines compile.

Follows ultralytics' own OpenVINO int8 recipe (`ultralytics/utils/export/openvino.py`, 8.4.234): NNCF MIXED preset,
model_type None (so the attention MatMuls are quantized too), and the head's decode kept in float (every Sigmoid,
every op directly in the Detect module rather than in its conv submodules, and unscoped ops). Calibration uses the
image pool of our own GPTQ conversion (`datasets/coco128/images/train2017`, letterboxed exactly like
`research/quant/ptq.py:calib_images`), all 128 images where GPTQ used 32.

usage: toolchain/ov/Scripts/python.exe research/ov/ov_int8.py models/yolo26n_e2e.onnx artifacts/ov/yolo26n
"""
import glob
import os
import sys

import cv2
import nncf
import numpy as np
import openvino as ov
from ultralytics.data.augment import LetterBox

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
CALIB_DIR = os.path.join(ROOT, "datasets", "coco128", "images", "train2017")


def calib_images(n=128, imgsz=640):
    lb = LetterBox(new_shape=(imgsz, imgsz), auto=False, stride=32)
    for f in sorted(glob.glob(os.path.join(CALIB_DIR, "*.jpg")))[:n]:
        im = lb(image=cv2.imread(f))
        im = np.ascontiguousarray(im[..., ::-1].transpose(2, 0, 1))
        yield (im[None].astype(np.float32) / 255.0)


def main():
    onnx, out = sys.argv[1], sys.argv[2]
    model = ov.convert_model(onnx)
    os.makedirs(out + "_fp32", exist_ok=True)
    ov.save_model(model, os.path.join(out + "_fp32", "model.xml"), compress_to_fp16=False)
    head = "/model.23/"
    ignored = []
    for op in model.get_ordered_ops():
        n, t = op.get_friendly_name(), op.get_type_name()
        if t in ("Parameter", "Constant", "Result"):
            continue
        in_head_decode = n.startswith(head) and "/" not in n[len(head):]
        unscoped = not n.startswith("/model.")
        if t == "Sigmoid" or in_head_decode or unscoped:
            ignored.append(n)
    print(f"ignored (kept float): {len(ignored)} ops")
    data = list(calib_images())
    qmodel = nncf.quantize(model=model, calibration_dataset=nncf.Dataset(data), preset=nncf.QuantizationPreset.MIXED,
                           subset_size=len(data), ignored_scope=nncf.IgnoredScope(names=ignored))
    os.makedirs(out + "_int8", exist_ok=True)
    ov.save_model(qmodel, os.path.join(out + "_int8", "model.xml"), compress_to_fp16=False)
    print("wrote", out + "_fp32/model.xml", out + "_int8/model.xml", f"({len(data)} calibration images)")


if __name__ == "__main__":
    main()
