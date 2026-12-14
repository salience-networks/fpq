"""Export the exact end2end module pt2native compiles (NMS-free head + top-k, output [1, max_det, 6]) to ONNX.

The stock ultralytics ONNX export of YOLO26 here emits raw predictions [1, 84, 8400] without the top-k
post-processing; this export gives ONNX Runtime the same work and output format as the native library.
"""
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from pt2native import zoo  # noqa: E402


def main():
    for path in sys.argv[1:] or ["models/yolo26n.pt", "models/yolo26s.pt", "models/yolo26m.pt"]:
        model = zoo.load_ultralytics(path)
        out = os.path.splitext(path)[0] + "_e2e.onnx"
        x = torch.zeros(1, 3, 640, 640)
        torch.onnx.export(model, (x,), out, opset_version=18, dynamo=False, input_names=["images"],
                          output_names=["output0"])
        try:
            import onnxslim
            onnxslim.slim(out, out)
        except Exception as e:  # optional
            print("onnxslim skipped:", e)
        print("wrote", out, f"{os.path.getsize(out) / 2**20:.1f} MiB")


if __name__ == "__main__":
    main()
