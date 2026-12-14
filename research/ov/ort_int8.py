"""ONNX Runtime static int8 baseline (QDQ, u8 activations, per-channel s8 weights, MinMax calibration) of the
end2end YOLO26 graph, with the same calibration images and the same float head decode as research/ov/ov_int8.py.

usage: toolchain/py/Scripts/python.exe research/ov/ort_int8.py models/yolo26n_e2e.onnx artifacts/ort/yolo26n_int8.onnx
"""
import glob
import os
import sys

import cv2
import numpy as np
import onnx
from onnxruntime.quantization import (CalibrationDataReader, CalibrationMethod, QuantFormat, QuantType,
                                      quantize_static)
from onnxruntime.quantization.shape_inference import quant_pre_process
from ultralytics.data.augment import LetterBox

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
CALIB_DIR = os.path.join(ROOT, "datasets", "coco128", "images", "train2017")


class Reader(CalibrationDataReader):
    def __init__(self, name, n=128, imgsz=640):
        lb = LetterBox(new_shape=(imgsz, imgsz), auto=False, stride=32)
        self.items = []
        for f in sorted(glob.glob(os.path.join(CALIB_DIR, "*.jpg")))[:n]:
            im = lb(image=cv2.imread(f))
            im = np.ascontiguousarray(im[..., ::-1].transpose(2, 0, 1))[None].astype(np.float32) / 255.0
            self.items.append({name: im})
        self.it = iter(self.items)

    def get_next(self):
        return next(self.it, None)


def main():
    src, out = sys.argv[1], sys.argv[2]
    os.makedirs(os.path.dirname(out), exist_ok=True)
    pre = out.replace(".onnx", "_pre.onnx")
    quant_pre_process(src, pre, skip_symbolic_shape=True)
    m = onnx.load(pre)
    head = "/model.23/"
    exclude = [n.name for n in m.graph.node
               if n.op_type == "Sigmoid" or (n.name.startswith(head) and "/" not in n.name[len(head):])
               or not n.name.startswith("/model.")]
    print(f"excluded (kept float): {len(exclude)} nodes")
    reader = Reader(m.graph.input[0].name)
    quantize_static(pre, out, reader, quant_format=QuantFormat.QDQ, activation_type=QuantType.QUInt8,
                    weight_type=QuantType.QInt8, per_channel=True, calibrate_method=CalibrationMethod.MinMax,
                    nodes_to_exclude=exclude)
    print("wrote", out, f"({len(reader.items)} calibration images)")


if __name__ == "__main__":
    main()
