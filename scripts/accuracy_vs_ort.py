"""Accuracy of pt2native and ONNX Runtime against PyTorch eager on real images (end2end YOLO26 detections).

For each image: run the PyTorch model, the ORT session (ultralytics' ONNX export) and the native library on the
same preprocessed input; report how many detections (conf > 0.25) each engine finds and the max abs error of
matched detections (boxes in pixels, scores, class ids) relative to PyTorch.
"""
import argparse
import glob
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
from compile_yolo import load_image, match_detections  # noqa: E402
from pt2native import NativeModel, zoo  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="n,s,m")
    ap.add_argument("--conf", type=float, default=0.25)
    a = ap.parse_args()
    import onnxruntime as ort
    assets = os.path.join(os.path.dirname(__import__("ultralytics").__file__), "assets")
    images = sorted(glob.glob(os.path.join(assets, "*.jpg")))
    for s in a.models.split(","):
        model = zoo.load_ultralytics(f"models/yolo26{s}.pt")
        sess = ort.InferenceSession(f"models/yolo26{s}_e2e.onnx", providers=["CPUExecutionProvider"])
        iname = sess.get_inputs()[0].name
        nm = NativeModel(f"artifacts/yolo/yolo26{s}/yolo26{s}.dll", threads=8)
        for img in images:
            x = load_image(img)
            with torch.no_grad():
                ref = model(torch.from_numpy(x))
            ref = (ref[0] if isinstance(ref, (tuple, list)) else ref)[0].numpy()
            o_ort = sess.run(None, {iname: x})[0][0]
            o_nat = nm(x)
            o_nat = (o_nat[0] if isinstance(o_nat, (list, tuple)) else o_nat)[0]
            rn, on, eo = match_detections(ref, o_ort, a.conf)
            _, nn_, en = match_detections(ref, o_nat, a.conf)
            print(f"yolo26{s} {os.path.basename(img):10s} torch={rn:2d} dets | ORT={on:2d} max_err={eo:.2e} | "
                  f"native={nn_:2d} max_err={en:.2e}", flush=True)
        nm.close()


if __name__ == "__main__":
    main()
