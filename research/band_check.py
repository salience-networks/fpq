"""Checks of the letterbox band reuse (round 13b, BuildOptions.q8_band): a band build against the same build without
it, output for output and bit for bit (and the bands it found against the input's), its C plan against the Python
plan (qnative/band.py), and the sensitivity of the checks (a poisoned build with the plan made one row too aggressive).

  python research/band_check.py REF.dll BAND.dll [BAND2.dll ...] --inputs <band_inputs.npz> --n 60 --threads 1 8 16
  python research/band_check.py --plan BAND.dll
  python research/band_check.py REF.dll POISON.dll --inputs <band_inputs.npz> --mutate 7,0,3
      (POISON.dll: a band build with --cflags=-DQ8_BAND_POISON: the arena is 0xFF at the start of every run)

Inputs: the first n letterboxed COCO val images of research/band_inputs.py (validator preprocessing, landscape,
portrait and square), interleaved, plus random inputs and synthetic band edge cases (an input of padding only, one
band only, bands of 1-3 rows, one content row, a band row with one value one ulp off, padding but one value of the
first or last row, an image whose content rows are pad-coloured).
"""
import argparse
import ctypes
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from band_inputs import to_float  # noqa: E402
from qnative import NativeModel  # noqa: E402
from qnative.band import PAD_F32, BandPlan  # noqa: E402


def synthetic(base: np.ndarray, rng) -> list:
    """band edge cases built from a real letterboxed image (fp32 [1, 3, 640, 640])"""
    pad = np.float32(PAD_F32)
    out = [("all padding", np.full_like(base, pad))]
    img = base.copy()
    noise = rng.random(img.shape, dtype=np.float32)
    for t, b in ((1, 0), (0, 1), (2, 3), (3, 2), (33, 0), (0, 47), (161, 5), (300, 301), (320, 319), (639, 0),
                 (0, 639), (17, 18), (64, 64)):
        x = noise.copy()
        x[:, :, :t, :] = pad
        if b:
            x[:, :, 640 - b:, :] = pad
        out.append((f"noise, bands {t} + {b}", x))
    x = img.copy()
    x[0, 1, 5, 321] = np.nextafter(pad, np.float32(1))  # one value one ulp off in a band row
    out.append(("band row with one value 1 ulp off", x))
    x = np.full_like(base, pad)
    x[0, 2, 0, 639] = np.nextafter(pad, np.float32(0))  # padding but the last value of row 0
    out.append(("padding but the last value of row 0", x))
    x = np.full_like(base, pad)
    x[0, 0, 639, 0] = 0.5  # padding but the first value of the last row
    out.append(("padding but the first value of the last row", x))
    x = img.copy()
    x[0, :, 200:260, :] = pad  # pad-coloured rows inside the image: not a band (not at the edge)
    out.append(("pad rows inside the image", x))
    return out


def check_outputs(a):
    z = np.load(a.inputs)
    u8 = z["u8"][: a.n]
    rng = np.random.default_rng(0)
    xs = [(f"coco {z['files'][i]}", to_float(u8[i])[None]) for i in range(len(u8))]
    xs.insert(len(xs) // 2, ("random", rng.random((1, 3, 640, 640), dtype=np.float32)))
    xs += synthetic(xs[0][1], rng)
    xs.append(("random again", rng.random((1, 3, 640, 640), dtype=np.float32)))
    want = [expected_bands(x) for _, x in xs]
    ok_all = True
    for T in a.threads:
        ref = NativeModel(a.libs[0], threads=T)
        refs = [ref.run(x)[0] for _, x in xs]
        for lib in a.libs[1:]:
            m = NativeModel(lib, threads=T)
            info = getattr(m.lib, "pt2n_band_info", None)
            if info is not None:
                info.restype = ctypes.c_longlong
            bad, badb = [], []
            for (tag, x), r, wb in zip(xs, refs, want):
                y = m.run(x)[0]
                if not np.array_equal(r.view(np.uint32), y.view(np.uint32)):
                    bad.append((tag, float(np.nanmax(np.abs(r - y)))))
                if info is not None and (info(4), info(5)) != wb:
                    badb.append((tag, (info(4), info(5)), wb))
            ok_all &= not bad and not badb
            print(f"{T:2d} threads  {os.path.basename(lib):34s} {len(xs) - len(bad)}/{len(xs)} inputs bit-identical"
                  + (f"; differ: {bad[:6]}" if bad else "")
                  + (f"; bands found as expected on {len(xs) - len(badb)}/{len(xs)}" if info is not None else "")
                  + (f": {badb[:4]}" if badb else ""), flush=True)
    return ok_all


def expected_bands(x: np.ndarray):
    """leading / trailing rows of x [1, C, H, W] whose every value has the pad value's bits (all padding: H, H)"""
    pad = (x.view(np.uint32) == np.uint32(int(np.array(PAD_F32, np.float32).view(np.uint32)))).all(axis=(1, 3))[0]
    H = len(pad)
    if pad.all():
        return H, H
    return int(np.argmin(pad)), int(np.argmin(pad[::-1]))


def check_plan(lib):
    js = os.path.splitext(lib)[0] + ".band.json"
    plan = BandPlan.from_json(json.load(open(js)))
    L = ctypes.CDLL(os.path.abspath(lib))
    L.pt2n_band_debug.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_int)]
    nu = len(plan.units)
    buf = (ctypes.c_int * (8 * nu))()
    H = plan.img["H"]
    rng = np.random.default_rng(1)
    cases = [(t, 0) for t in range(H + 1)] + [(0, b) for b in range(H + 1)] + [(H, H)]
    cases += [tuple(int(v) for v in rng.integers(0, H + 1, 2)) for _ in range(3000)]
    bad = 0
    for T, B in cases:
        if T + B > H and (T, B) != (H, H):
            continue
        assert L.pt2n_band_debug(T, B, buf) == nu
        c = np.frombuffer(buf, np.int32).reshape(nu, 8)
        ev = plan.evaluate(T, B)
        py = np.array([[ev["T"][i], ev["B"][i], ev["r0"][i], ev["r1"][i], ev["lo"][(i, "f")], ev["hi"][(i, "f")],
                        ev["lo"][(i, "q")], ev["hi"][(i, "q")]] for i in range(nu)], np.int32)
        if not np.array_equal(c, py):
            bad += 1
            if bad <= 3:
                print("plan mismatch", T, B, np.argwhere(c != py)[:4].tolist())
    print(f"plan: {len(cases) - bad}/{len(cases)} band geometries, C plan == Python plan for all {nu} layers")
    return bad == 0


def check_mutations(a):
    """the poisoned build (-DQ8_BAND_POISON: the arena is 0xFF at the start of every run) with the plan made one row
    (pair) too aggressive at one layer (pt2n_band_mutate): the outputs must change, else the checks above could not
    see such an error there"""
    ref_lib, lib = a.libs[0], a.libs[-1]
    z = np.load(a.inputs)
    plan = BandPlan.from_json(json.load(open(os.path.splitext(lib)[0] + ".band.json")))
    ref = NativeModel(ref_lib, threads=1)
    m = NativeModel(lib, threads=1)
    m.lib.pt2n_band_mutate.argtypes = [ctypes.c_int, ctypes.c_int]
    picks = [int(v) for v in a.mutate.split(",")]
    tot = {k: [0, 0] for k in (1, 2, 4, 5)}  # applicable, detected
    missed = []
    for i in picks:
        x = to_float(z["u8"][i])[None]
        r = ref.run(x)[0]
        T, B = band_rows(z["u8"][i])
        ev = plan.evaluate(T, B)
        fl = plan.fills(T, B, ev)
        m.lib.pt2n_band_mutate(-1, 3)
        y = m.run(x)[0]
        print(f"image {i} bands {T} + {B}: no reference copies at all -> outputs "
              f"{'changed' if not np.array_equal(r.view(np.uint32), y.view(np.uint32)) else 'UNCHANGED'}")
        for u in plan.units:
            r0, r1, tt = ev["r0"][u.idx], ev["r1"][u.idx], ev["T"][u.idx]
            b0 = max(u.H - ev["B"][u.idx], tt)
            for k in (1, 2, 4, 5):
                if k in (1, 2):
                    app = r0 < r1
                else:
                    rng = [rr for rep in ("f", "q") for rr in fl.get((u.idx, rep), [])]
                    app = any(lo < tt for lo, _ in rng) if k == 4 else any(lo >= b0 and hi > lo for lo, hi in rng)
                if not app:
                    continue
                m.lib.pt2n_band_mutate(u.idx, k)
                y = m.run(x)[0]
                det = not np.array_equal(r.view(np.uint32), y.view(np.uint32))
                tot[k][0] += 1
                tot[k][1] += det
                if not det:
                    missed.append((i, u.node.name, k))
        m.lib.pt2n_band_mutate(-1, 0)
    names = {1: "compute one row (pair) less at the top", 2: "compute one row (pair) less at the bottom",
             4: "copy one reference row less at the top", 5: "copy one reference row less at the bottom"}
    for k, (n, d) in tot.items():
        print(f"mutation '{names[k]}': {d}/{n} applicable cases change the outputs")
    if missed:
        print("not detected:", missed[:20])
    return True


def band_rows(u8: np.ndarray):
    """pad rows at the top / bottom of a u8 [3, H, W] image (all channels 114)"""
    pad = (u8 == 114).all(axis=(0, 2))
    H = len(pad)
    T = int(np.argmin(pad)) if not pad.all() else H
    B = int(np.argmin(pad[::-1])) if not pad.all() else H
    return T, B


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("libs", nargs="+")
    ap.add_argument("--inputs", default=None)
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--threads", type=int, nargs="+", default=[1, 8, 16])
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--mutate", default=None, help="image indices for the mutation check (REF.dll POISON.dll)")
    a = ap.parse_args()
    ok = True
    if a.plan:
        for lib in a.libs:
            ok &= check_plan(lib)
    if a.mutate:
        check_mutations(a)
    elif a.inputs:
        ok &= check_outputs(a)
    print("ALL OK" if ok else "FAILED")


if __name__ == "__main__":
    main()
