"""Bit-for-bit comparison of two compiled libraries of the same model on real images and random inputs.

  python research/families/compare_libs.py resnet18 artifacts/families/resnet18_q8/resnet18_q8.dll \
      artifacts/families/resnet18_q8_a2/resnet18_q8_a2.dll [--n 8]
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import common  # noqa: E402

from qnative import NativeModel  # noqa: E402


def inputs(stem: str, n: int) -> list[np.ndarray]:
    xs = [common.sample_input(stem)]
    imgs = sorted(glob.glob(os.path.join(common.ROOT, "datasets", "coco", "images", "val2017", "*.jpg")))[:n]
    for f in imgs[1:]:
        xs.append(common.tv_preprocess(stem, f) if common.family(stem) == "tv" else ptq_letterbox(f))
    rng = np.random.default_rng(0)
    xs += [rng.random(xs[0].shape, dtype=np.float32) for _ in range(2)]
    return xs


def ptq_letterbox(path: str) -> np.ndarray:
    import cv2
    im = cv2.imread(path)
    h, w = im.shape[:2]
    r = min(640 / h, 640 / w)
    nh, nw = round(h * r), round(w * r)
    im = cv2.resize(im, (nw, nh), interpolation=cv2.INTER_LINEAR)
    top, left = (640 - nh) // 2, (640 - nw) // 2
    out = np.full((640, 640, 3), 114, np.uint8)
    out[top:top + nh, left:left + nw] = im
    return np.ascontiguousarray(out[:, :, ::-1].transpose(2, 0, 1)[None], dtype=np.float32) / 255.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stem")
    ap.add_argument("lib_a")
    ap.add_argument("lib_b")
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--threads", type=int, default=6)
    a = ap.parse_args()
    A, B = NativeModel(a.lib_a, threads=a.threads), NativeModel(a.lib_b, threads=a.threads)
    res = []
    for x in inputs(a.stem, a.n):
        ya, yb = A.run(x), B.run(x)
        for k, (u, v) in enumerate(zip(ya, yb)):
            same = u.shape == v.shape and np.array_equal(u.view(np.uint32) if u.dtype == np.float32 else u,
                                                         v.view(np.uint32) if v.dtype == np.float32 else v)
            d = float(np.abs(u.astype(np.float64) - v.astype(np.float64)).max()) if u.shape == v.shape else None
            res.append({"out": k, "bitexact": bool(same), "max_abs": d})
    n_same = sum(r["bitexact"] for r in res)
    print(json.dumps({"stem": a.stem, "a": a.lib_a, "b": a.lib_b, "comparisons": len(res), "bitexact": n_same,
                      "max_abs": max((r["max_abs"] or 0) for r in res)}))


if __name__ == "__main__":
    main()
