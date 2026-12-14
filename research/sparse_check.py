"""Check of the contract-exact sparse box branch (round 18, BuildOptions.q8_sparse, passes.sparse_box_head): a sparse
build against the same build without it, output for output.

  python research/sparse_check.py DENSE.dll SPARSE.dll [SPARSE2.dll ...] --inputs <band_inputs.npz> --n 200 \
      --threads 1 8 16 [--rows 300 --conf 0.001]

Per input, with nv = the number of leading rows of the dense output with conf >= float32(conf), at most `rows` (the
rows are sorted by conf; the validator keeps conf > conf among the first `rows`, a subset of these):
  - rows [0, nv) of the sparse output equal the dense output's bit for bit (boxes, conf, class);
  - conf and class of every row equal bit for bit;
  - the boxes of rows >= nv are 0.
Inputs: the first n letterboxed COCO val images of research/band_inputs.py, plus random inputs and an image of
padding only (no visible rows: every box layer computes nothing).
"""
import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from band_inputs import to_float  # noqa: E402
from qnative import NativeModel  # noqa: E402
from qnative.band import PAD_F32  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("libs", nargs="+")
    ap.add_argument("--inputs", required=True)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--threads", type=int, nargs="+", default=[1, 8, 16])
    ap.add_argument("--rows", type=int, default=300)
    ap.add_argument("--conf", type=float, default=0.001)
    ap.add_argument("--select", action="store_true",
                    help="libraries with two weight sets (qbuild --twin): portrait images (pad columns) run "
                         "transposed on set 1, as deployed")
    a = ap.parse_args()
    z = np.load(a.inputs)
    u8 = z["u8"][: a.n]
    rng = np.random.default_rng(0)
    xs = [(f"coco {z['files'][i]}", to_float(u8[i])[None]) for i in range(len(u8))]
    sets = [0] * len(xs)
    if a.select:  # portrait: pad columns and no pad rows
        for i in range(len(u8)):
            pr, pc = (u8[i] == 114).all(axis=(0, 2)), (u8[i] == 114).all(axis=(0, 1))
            if not pr.any() and pc.any():
                xs[i] = (xs[i][0] + " (set 1)", np.ascontiguousarray(xs[i][1].transpose(0, 1, 3, 2)))
                sets[i] = 1
        print(f"--select: {sum(sets)} of {len(xs)} images run transposed on weight set 1")
    xs.insert(len(xs) // 2, ("random", rng.random((1, 3, 640, 640), dtype=np.float32)))
    sets.insert(len(sets) // 2, 0)
    xs.append(("all padding", np.full_like(xs[0][1], np.float32(PAD_F32))))
    xs.append(("random again", rng.random((1, 3, 640, 640), dtype=np.float32)))
    sets += [0, 1 if a.select else 0]

    def run(m, x, k):
        if a.select:
            m.select(k)
        return m.run(x)[0]

    thr = np.float32(a.conf)
    ok_all = True
    for T in a.threads:
        ref = NativeModel(os.path.abspath(a.libs[0]), threads=T)
        refs = [run(ref, x, k) for (_, x), k in zip(xs, sets)]
        nvs = []
        for r in refs:
            c = r[0, : a.rows, 4]
            below = np.nonzero(~(c >= thr))[0]
            nvs.append(int(below[0]) if len(below) else len(c))
        for lib in a.libs[1:]:
            m = NativeModel(os.path.abspath(lib), threads=T)
            bad = []
            for (tag, x), r, nv, k in zip(xs, refs, nvs, sets):
                y = run(m, x, k)
                ru, yu = r.view(np.uint32), y.view(np.uint32)
                errs = []
                if not np.array_equal(ru[:, :nv], yu[:, :nv]):
                    kk = np.nonzero((ru[0, :nv] != yu[0, :nv]).any(1))[0]
                    errs.append(f"{len(kk)} visible rows differ (first {kk[:5].tolist()})")
                if not np.array_equal(ru[:, :, 4:], yu[:, :, 4:]):
                    errs.append("conf/class differ")
                if np.any(yu[0, nv:, :4]):
                    errs.append("boxes of hidden rows not 0")
                if errs:
                    bad.append((tag, nv, errs))
            ok_all &= not bad
            print(f"{T:2d} threads  {os.path.basename(lib):34s} {len(xs) - len(bad)}/{len(xs)} inputs: visible rows "
                  f"bit-identical (nv median {int(np.median(nvs))}, max {max(nvs)}, min {min(nvs)})"
                  + (f"; FAIL: {bad[:5]}" if bad else ""), flush=True)
    print("OK" if ok_all else "FAILED")
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())
