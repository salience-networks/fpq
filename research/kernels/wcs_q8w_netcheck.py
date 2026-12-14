"""In-network bit-exactness of the Winograd layers of a -DQ8W_CHECK build (runtime/q8_wino.h, Q8W_CHECK): run a
random tensor and real COCO val2017 images through the engine; in every Winograd layer the engine compares its real
outputs with the 2-row direct reference, the Winograd accumulators with the reference accumulators, those with an
independent scalar evaluation on sampled pixels, and the 1-row-grid direct mode with production q8_conv.

  toolchain/py/Scripts/python.exe research/kernels/wcs_q8w_netcheck.py <engine.dll> [--images 3] [--threads 8] [-v]
  (build: research/qbuild.py ... --wino --cflags -DQ8W_CHECK --suffix _r13wchk)
"""
import argparse
import ctypes
import glob
import os
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "research"))
from qnative import NativeModel  # noqa: E402
from qbuild import load_image  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("lib")
    ap.add_argument("--images", type=int, default=3)
    ap.add_argument("--first", type=int, default=0, help="index of the first val2017 image (sorted)")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("-v", action="store_true", help="print every layer line")
    a = ap.parse_args()
    m = NativeModel(a.lib, threads=a.threads)
    if not hasattr(m.lib, "q8w_check_stats"):
        sys.exit(f"{a.lib}: not a -DQ8W_CHECK build with Winograd layers")
    m.lib.q8w_check_stats.restype, m.lib.q8w_check_stats.argtypes = ctypes.c_longlong, [ctypes.c_int]
    m.lib.q8w_check_log.restype, m.lib.q8w_check_log.argtypes = ctypes.c_int, [ctypes.c_char_p, ctypes.c_int]
    ims = sorted(glob.glob(os.path.join(ROOT, "datasets", "coco", "images", "val2017", "*.jpg")))
    ims = ims[a.first:a.first + a.images]
    xs = [("random", np.random.default_rng(0).random((1, 3, 640, 640), dtype=np.float32))]
    xs += [(os.path.basename(p), load_image(p)) for p in ims]
    buf = ctypes.create_string_buffer(1 << 17)
    seen = 0
    for name, x in xs:
        before = [m.lib.q8w_check_stats(i) for i in range(4)]
        m.run(x)
        after = [m.lib.q8w_check_stats(i) for i in range(4)]
        d = [u - v for u, v in zip(after, before)]
        print(f"{name}: {d[0]} Winograd layers checked, {d[1]} with a mismatch, {d[2]} scalar pixels, "
              f"{d[3]} mismatching values")
        n = m.lib.q8w_check_log(buf, len(buf))
        lines = buf.value.decode().splitlines()
        if a.v:
            for ln in lines[seen:]:
                print("   ", ln)
        seen = len(lines)
        if n >= len(buf) - 1:
            print("    (log full)")
    tot = [m.lib.q8w_check_stats(i) for i in range(4)]
    print(f"total: {tot[0]} layer runs, {tot[1]} with a mismatch, {tot[2]} scalar pixels, {tot[3]} mismatching values "
          f"({m.threads} threads)")
    sys.exit(1 if tot[1] else 0)


if __name__ == "__main__":
    main()
