"""Compare two compiled engines output-for-output (raw end2end tensor) on random inputs and real images.

  python research/bitexact.py A.dll B.dll [--threads 4]
"""
import argparse
import glob
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

from qnative import NativeModel  # noqa: E402
from qbuild import load_image  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--images", type=int, default=8)
    a = ap.parse_args()
    ma, mb = NativeModel(a.a, threads=a.threads), NativeModel(a.b, threads=a.threads)
    shape = tuple(ma.sig["inputs"][0]["shape"])  # task engines: [1, 3, H, W] of their export size
    assert shape == tuple(mb.sig["inputs"][0]["shape"]), "different input shapes"
    H, W = shape[2], shape[3]
    rng = np.random.default_rng(0)
    xs = [rng.random(shape, dtype=np.float32) for _ in range(2)]
    ims = sorted(glob.glob(os.path.join(ROOT, "datasets", "coco", "images", "val2017", "*.jpg")))[: a.images]
    xs += [load_image(p) if (H, W) == (640, 640) else load_image(p, size=(H, W)) for p in ims]
    worst = 0.0
    same = 0
    for x in xs:
        ya, yb = ma.run(x), mb.run(x)  # every output (detection: one; segment: rows and prototypes; ...)
        assert len(ya) == len(yb) and all(p.shape == q.shape for p, q in zip(ya, yb)), "different outputs"
        d = max(float(np.abs(p.astype(np.float64) - q.astype(np.float64)).max()) for p, q in zip(ya, yb))
        worst = max(worst, d)
        same += int(all(np.array_equal(p, q) for p, q in zip(ya, yb)))
    print(f"{same}/{len(xs)} inputs bit-identical, max |a - b| = {worst:.6g}")


if __name__ == "__main__":
    main()
