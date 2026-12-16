"""ONNX Runtime static int8 baseline for the YOLO-family study (2026-12-14): research/ov/ort_int8.py generalized from
YOLO26's end2end graph to the Ultralytics ONNX export of every generation (artifacts/tasks/onnx/<stem>.onnx, the
graph the fp32 engines and the validator use).

Same recipe as ort_int8.py: QDQ, u8 activations, per-channel s8 weights, MinMax calibration on the 128 letterboxed
images of datasets/coco128/images/train2017. Kept in float, as in ultralytics' OpenVINO int8 recipe
(ultralytics/utils/export/openvino.py, 8.4.234): every Sigmoid, the ops directly in the Detect head (box and score
decode, top-k), the head's DFL submodule (YOLOv5u to YOLO12; YOLO26 has none), and unscoped ops. The head is the
highest /model.<i>/ index of the graph.

usage: python research/ov/ort_int8_fam.py yolov8n [yolov8s ...]   -> artifacts/ort_fam/<stem>_int8.onnx
"""
import os
import re
import sys
import time

import onnx
from onnxruntime.quantization import CalibrationMethod, QuantFormat, QuantType, quantize_static
from onnxruntime.quantization.shape_inference import quant_pre_process

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ort_int8 import Reader  # noqa: E402  (the same calibration reader as the YOLO26 baseline)

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


def head_prefix(names) -> str:
    idx = [int(m.group(1)) for n in names if (m := re.match(r"/model\.(\d+)/", n))]
    return f"/model.{max(idx)}/"


def kept_float(m: onnx.ModelProto) -> list[str]:
    head = head_prefix([n.name for n in m.graph.node])
    out = []
    for n in m.graph.node:
        rest = n.name[len(head):] if n.name.startswith(head) else None
        if (n.op_type == "Sigmoid" or (rest is not None and ("/" not in rest or rest.startswith("dfl/")))
                or not n.name.startswith("/model.")):
            out.append(n.name)
    return out


def main():
    for stem in sys.argv[1:]:
        src = os.path.join(ROOT, "artifacts", "tasks", "onnx", stem + ".onnx")
        out = os.path.join(ROOT, "artifacts", "ort_fam", stem + "_int8.onnx")
        os.makedirs(os.path.dirname(out), exist_ok=True)
        t0 = time.time()
        pre = out.replace(".onnx", "_pre.onnx")
        quant_pre_process(src, pre, skip_symbolic_shape=True)
        m = onnx.load(pre)
        exclude = kept_float(m)
        reader = Reader(m.graph.input[0].name)
        quantize_static(pre, out, reader, quant_format=QuantFormat.QDQ, activation_type=QuantType.QUInt8,
                        weight_type=QuantType.QInt8, per_channel=True, calibrate_method=CalibrationMethod.MinMax,
                        nodes_to_exclude=exclude)
        os.remove(pre)
        q = onnx.load(out)
        nq = sum(1 for n in q.graph.node if n.op_type == "QuantizeLinear")
        print(f"{stem}: {out} ({os.path.getsize(out) / 1e6:.1f} MB), head {head_prefix([n.name for n in m.graph.node])}, "
              f"{len(exclude)} nodes kept float, {nq} QuantizeLinear, {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
