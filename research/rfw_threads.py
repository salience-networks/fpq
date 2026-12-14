"""Thread-count invariance of one compiled engine: the raw outputs at each thread count, bit for bit against the
first count, on a few inputs (one random tensor + COCO val2017 images), same ctypes loading as bitexact.py.

  python research/rfw_threads.py <engine.dll> [--threads 1,8,16] [--images 2]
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
    ap.add_argument("lib")
    ap.add_argument("--threads", default="1,8,16")
    ap.add_argument("--images", type=int, default=2)
    a = ap.parse_args()
    counts = [int(t) for t in a.threads.split(",")]
    m = NativeModel(a.lib, threads=counts[0])
    rng = np.random.default_rng(0)
    xs = [rng.random((1, 3, 640, 640), dtype=np.float32)]
    ims = sorted(glob.glob(os.path.join(ROOT, "datasets", "coco", "images", "val2017", "*.jpg")))[: a.images]
    xs += [load_image(p) for p in ims]
    ref, t0 = None, None
    for T in counts:
        got = m.set_threads(T)
        ys = [np.array(m.run(x)) for x in xs]
        if ref is None:
            ref, t0 = ys, got
            continue
        same = sum(int(np.array_equal(u.view(np.uint8), v.view(np.uint8))) for u, v in zip(ref, ys))
        d = max(float(np.abs(u.astype(np.float64) - v).max()) for u, v in zip(ref, ys))
        print(f"{got} threads vs {t0}: {same}/{len(xs)} inputs bit-identical, max |diff| = {d:.6g}")


if __name__ == "__main__":
    main()
