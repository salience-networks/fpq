"""GPTQ codes for YOLO26n from a different slice of the coco128 calibration images (same method as qbuild --wq gptq),
to measure how much mAP moves between equally good roundings.

  python gptq_seed.py OUT.npz OFFSET [N]
"""
import glob
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repository root
sys.path.insert(0, os.path.join(ROOT, "research"))
from qnative import zoo  # noqa: E402
from quant import ptq  # noqa: E402

out, off = sys.argv[1], int(sys.argv[2])
n = int(sys.argv[3]) if len(sys.argv) > 3 else 32
_orig = ptq.calib_images


def shifted(k, imgsz=640):
    files = sorted(glob.glob(os.path.join(ptq.CALIB_DIR, "*.jpg")))
    assert off + k <= len(files), (off, k, len(files))
    it = _orig(off + k, imgsz)
    for i, x in enumerate(it):
        if i >= off:
            yield x


ptq.calib_images = shifted
model = zoo.load_ultralytics(os.path.join(ROOT, "models", "yolo26n.pt"), imgsz=640)
codes = ptq.gptq_codes(model, ptq.calibrate_hessians(model, n), 8)
np.savez_compressed(out, **{k.replace(".", "_") + "_weight__Q": Q.numpy().astype(np.int8) for k, (Q, s) in codes.items()},
                    **{k.replace(".", "_") + "_weight__s": s.numpy().astype(np.float32) for k, (Q, s) in codes.items()})
print(f"wrote {out}: {len(codes)} convs, calibration images {off}..{off + n - 1}")
