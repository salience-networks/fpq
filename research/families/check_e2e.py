"""Top detections (conf > 0.25) of an end2end build vs the PyTorch module on one image: matched by class and IoU.

  python research/families/check_e2e.py yolov10n artifacts/families/yolov10n_q8/yolov10n_q8.dll
"""
from __future__ import annotations

import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import common  # noqa: E402

from qnative import NativeModel  # noqa: E402


def iou(a, b):
    lt, rb = np.maximum(a[:2], b[:2]), np.minimum(a[2:4], b[2:4])
    inter = np.prod(np.clip(rb - lt, 0, None))
    return inter / (np.prod(a[2:4] - a[:2]) + np.prod(b[2:4] - b[:2]) - inter)


def main():
    stem, lib = sys.argv[1], sys.argv[2]
    model, _ = common.load(stem)
    x = common.sample_input(stem)
    with torch.no_grad():
        ref = model(torch.from_numpy(x))[0].numpy()
    out = NativeModel(lib, threads=6).run(x)[0][0]
    r, o = ref[ref[:, 4] > 0.25], out[out[:, 4] > 0.25]
    print(f"torch {len(r)} detections > 0.25, native {len(o)}")
    for d in r:
        cand = [(iou(d, e), e) for e in o if int(e[5]) == int(d[5])]
        best = max(cand, key=lambda t: t[0]) if cand else (0.0, None)
        print(f"  cls {int(d[5]):3d} conf {d[4]:.3f} box {np.round(d[:4], 1)} -> best IoU {best[0]:.3f}"
              + (f" conf {best[1][4]:.3f}" if best[1] is not None else ""))


if __name__ == "__main__":
    main()
