"""Exactness checks of runtime/q8_dense.h against PyTorch, on random and real (dense_dump.py) feature maps.

    python research/kernels/dense_check.py <dense_test.dll> [--dumps DIR] [--exp-sweep] [--threads 1,8]

Every kernel output is compared bit for bit with torch (F.interpolate / argmax / the Depth export chain) where the
kernel claims bit-exactness; the depth tail (exp differs from MKL's) and the ConvTranspose lowering (a different
summation order than oneDNN's deconvolution) report their error instead. Exit code 1 if a bit-exactness claim fails.
"""
from __future__ import annotations

import argparse
import ctypes
import glob
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dense_torch_order import axis_tables, torch_picks_cl, up_CL, up_G  # noqa: E402

F32 = np.float32
FP = ctypes.POINTER(ctypes.c_float)
U8P = ctypes.POINTER(ctypes.c_uint8)
I32P = ctypes.POINTER(ctypes.c_int32)
LLP = ctypes.POINTER(ctypes.c_longlong)
c_int, c_long, c_double, c_float, c_ll = ctypes.c_int, ctypes.c_long, ctypes.c_double, ctypes.c_float, ctypes.c_longlong
FAILS: list[str] = []


def load(path):
    lib = ctypes.CDLL(os.path.abspath(path))
    sig = {
        "dt_init": ([c_int], c_int),
        "dt_axis": ([c_int, c_int, c_int, c_double, I32P, I32P, FP, FP], None),
        "dt_bilinear": ([FP, c_int, c_int, c_int, c_int, c_long, FP, c_int, c_int, c_long, FP, c_long, c_int, c_double,
                         c_int, c_int, c_int], c_int),
        "dt_upargmax": ([FP, c_int, c_int, c_int, c_int, c_long, U8P, c_int, c_int, c_int, c_double, c_int], c_int),
        "dt_argmax": ([FP, c_int, c_int, c_int, c_int, c_long, U8P], None),
        "dt_depth_tail": ([FP, c_int, c_int, c_int, c_long, FP, c_int, c_int, c_float, c_float, c_float, c_float, c_int,
                           c_double], c_int),
        "dt_exp_cr": ([FP, FP, c_ll], None),
        "dt_exp_sweep": ([c_float, c_float, LLP], None),
        "dt_d2s": ([FP, c_int, c_int, c_int, c_int, c_int, FP], None),
        "dt_convT": ([FP, c_int, c_int, c_int, c_int, FP, FP, c_int, c_int, FP, c_int], None),
    }
    for k, (a, r) in sig.items():
        f = getattr(lib, k)
        f.argtypes, f.restype = a, r
    return lib


def fp(a):
    return a.ctypes.data_as(FP) if a is not None else None


def bits(a):
    return np.ascontiguousarray(a, F32).view(np.uint32)


def ulp_diff(a, b):
    """|ulp| distance of float32 arrays (same sign assumed for nonzero)"""
    ia = np.ascontiguousarray(a, F32).view(np.int32).astype(np.int64)
    ib = np.ascontiguousarray(b, F32).view(np.int32).astype(np.int64)
    ia = np.where(ia < 0, -(ia & 0x7FFFFFFF), ia)
    ib = np.where(ib < 0, -(ib & 0x7FFFFFFF), ib)
    return np.abs(ia - ib)


def report(name, ok, extra=""):
    print(f"  [{'ok' if ok else 'FAIL'}] {name}{(' ' + extra) if extra else ''}", flush=True)
    if not ok:
        FAILS.append(name)


def nhwc(x: np.ndarray, xw: int | None = None, fill=np.nan) -> np.ndarray:
    """NCHW -> NHWC buffer with pixel stride xw >= C (padding channels = fill)"""
    N, C, H, W = x.shape
    xw = xw or C
    b = np.full((N, H, W, xw), fill, F32)
    b[..., :C] = x.transpose(0, 2, 3, 1)
    return b


# ------------------------------------------------------------------------------------------ axis tables
def check_tables(lib):
    print("axis tables vs torch's UpSample.h formulas (numpy float32 replica, itself verified by dense_torch_order.py)")
    bad = 0
    n = 0
    for (inn, out) in [(24, 48), (48, 96), (192, 768), (128, 1024), (256, 2048), (7, 21), (5, 40), (100, 300),
                       (13, 13), (1, 8), (2, 3), (31, 32)]:
        for align in (0, 1):
            for sf in (0.0, out / inn):
                i0, i1 = np.zeros(out, np.int32), np.zeros(out, np.int32)
                l0, l1 = np.zeros(out, F32), np.zeros(out, F32)
                lib.dt_axis(inn, out, align, sf, i0.ctypes.data_as(I32P), i1.ctypes.data_as(I32P), fp(l0), fp(l1))
                r = axis_tables(inn, out, bool(align), sf if sf > 0 else None)
                ok = (np.array_equal(i0, r[0]) and np.array_equal(i1, r[1]) and np.array_equal(bits(l0), bits(r[2]))
                      and np.array_equal(bits(l1), bits(r[3])))
                n += 1
                bad += not ok
                if not ok:
                    print(f"    mismatch in={inn} out={out} align={align} sf={sf}")
    report(f"{n} tables bit-identical", bad == 0)


# ------------------------------------------------------------------------------------------ bilinear
def run_bilinear(lib, x, s, align, sf, order, r=None, xw=None, yw=None, direct=0, clv=8):
    N, C, H, W = x.shape
    OH, OW = H * s, W * s
    xb = nhwc(x, xw)
    rb = nhwc(r, xw) if r is not None else None
    yw = yw or C
    yb = np.full((N, OH, OW, yw), 12345.0, F32)
    path = lib.dt_bilinear(fp(xb), N, C, H, W, xb.shape[3], fp(yb), OH, OW, yw, fp(rb), xb.shape[3] if r is not None else 0,
                           int(align), sf, order, clv, direct)
    pad_ok = yw == C or bool(np.all(yb[..., C:] == 12345.0))
    return yb[..., :C].transpose(0, 3, 1, 2), path, pad_ok


def torch_bilinear(x, s, align, use_sf, channels_last=False, r=None):
    xt = torch.from_numpy(x)
    if channels_last:
        xt = xt.contiguous(memory_format=torch.channels_last)
    if use_sf:
        y = F.interpolate(xt, scale_factor=s, mode="bilinear", align_corners=align)
    else:
        y = F.interpolate(xt, size=(x.shape[2] * s, x.shape[3] * s), mode="bilinear", align_corners=align)
    if r is not None:
        y = y + torch.from_numpy(r)
    return y.contiguous().numpy()


def check_bilinear(lib, rng, threads):
    print(f"bilinear (threads={threads})")
    cases = [  # C, H, W, s, align, use_sf
        (256, 24, 24, 2, True, True), (256, 48, 48, 2, True, True), (64, 12, 20, 2, True, True),
        (19, 16, 32, 8, False, True), (3, 9, 13, 4, False, False), (12, 40, 40, 2, True, True),
        (1, 192, 192, 4, True, True), (7, 30, 17, 3, False, True), (33, 10, 70, 2, False, False),
        (9, 25, 31, 4, True, False), (17, 5, 6, 8, False, True), (130, 6, 66, 2, True, True),
    ]
    for C, H, W, s, align, use_sf in cases:
        x = (rng.standard_normal((1, C, H, W)) * np.exp(rng.uniform(-3, 3, (1, C, H, W)))).astype(F32)
        r = rng.standard_normal((1, C, H * s, W * s)).astype(F32)
        sf = float(s) if use_sf else 0.0
        OH, OW = H * s, W * s
        th = axis_tables(H, OH, align, sf or None)
        tw = axis_tables(W, OW, align, sf or None)
        tag = f"C={C} {H}x{W} s={s} align={int(align)} sf={int(use_sf)}"
        # 1) torch's natural choice for an NCHW reference, with and without residual
        nat = 1 if torch_picks_cl(C, OH, OW, False, torch.get_num_threads()) else 0
        for res in (None, r):
            ref = torch_bilinear(x, s, align, use_sf, r=res)
            y, path, pad_ok = run_bilinear(lib, x, s, align, sf, nat, r=res)
            report(f"{tag} order={'CL' if nat else 'G'}{' +res' if res is not None else ''} == torch",
                   np.array_equal(bits(y), bits(ref)) and pad_ok, f"(path {path})")
        # 2) strided input / output (channel slices of wider tensors)
        ref = torch_bilinear(x, s, align, use_sf, r=r)
        y, path, pad_ok = run_bilinear(lib, x, s, align, sf, nat, r=r, xw=C + 5, yw=C + 3)
        report(f"{tag} strided (xw=C+5, yw=C+3) == torch", np.array_equal(bits(y), bits(ref)) and pad_ok)
        # 3) the other order: CL vs torch on a channels-last input (C > 3), G vs the numpy model (+ direct G)
        if C > 3:
            refc = torch_bilinear(x, s, align, use_sf, channels_last=True)
            y, _, _ = run_bilinear(lib, x, s, align, sf, 1)
            report(f"{tag} order=CL == torch(channels_last)", np.array_equal(bits(y), bits(refc)))
        refg = up_G(x, th, tw) if nat else torch_bilinear(x, s, align, use_sf)
        y, _, _ = run_bilinear(lib, x, s, align, sf, 0)
        yd, pd, _ = run_bilinear(lib, x, s, align, sf, 0, direct=1)
        report(f"{tag} order=G separable / direct == {'numpy G model' if nat else 'torch'}",
               np.array_equal(bits(y), bits(refg)) and np.array_equal(bits(yd), bits(refg)), f"(direct path {pd})")
        # CL with torch's AVX-512 tail split (V = 16) vs the numpy model
        y16, _, _ = run_bilinear(lib, x, s, align, sf, 1, clv=16)
        report(f"{tag} order=CL V=16 == numpy CL(V=16)", np.array_equal(bits(y16), bits(up_CL(x, th, tw, V=16))))


# ------------------------------------------------------------------------------------------ argmax / fused
def torch_upargmax(x, s, align, use_sf):
    xt = torch.from_numpy(x)
    if use_sf:
        y = F.interpolate(xt, scale_factor=s, mode="bilinear", align_corners=align)
    else:
        y = F.interpolate(xt, size=(x.shape[2] * s, x.shape[3] * s), mode="bilinear", align_corners=align)
    return y.argmax(1).to(torch.uint8).numpy()


def run_upargmax(lib, x, s, align, sf, dom):
    N, C, H, W = x.shape
    xb = nhwc(x, C + 3)
    y = np.full((N, H * s, W * s), 254, np.uint8)
    wide = lib.dt_upargmax(fp(xb), N, C, H, W, xb.shape[3], y.ctypes.data_as(U8P), H * s, W * s, int(align), sf, dom)
    return y, wide


def check_argmax(lib, rng, threads):
    print(f"argmax / fused upsample + argmax (threads={threads})")
    # plain argmax with ties and NaN
    x = rng.integers(-3, 4, (2, 19, 33, 47)).astype(F32)
    x[rng.random(x.shape) < 0.002] = np.nan
    x[0, :, 0, 0] = np.nan  # all-NaN pixel
    xb = nhwc(x, 21)
    y = np.zeros((2, 33, 47), np.uint8)
    lib.dt_argmax(fp(xb), 2, 19, 33, 47, 21, y.ctypes.data_as(U8P))
    report("argmax_u8 (ties, NaN) == torch.argmax", np.array_equal(y, torch.from_numpy(x).argmax(1).to(torch.uint8).numpy()))

    cases = [  # C, H, W, s, align, use_sf, kind
        (19, 128, 256, 8, False, True, "gauss"), (19, 16, 32, 8, False, True, "gauss"),
        (19, 40, 52, 2, False, False, "gauss"), (19, 20, 30, 4, True, True, "gauss"),
        (5, 33, 41, 8, False, True, "gauss"), (32, 24, 40, 4, False, True, "gauss"),
        (19, 64, 96, 8, False, True, "ties"), (19, 64, 96, 8, False, True, "regions"),
        (19, 32, 64, 8, False, True, "nan"), (19, 32, 64, 8, False, True, "inf"), (2, 50, 70, 8, False, True, "regions"),
    ]
    for C, H, W, s, align, use_sf, kind in cases:
        if kind == "gauss":
            x = (rng.standard_normal((1, C, H, W)) * 3).astype(F32)
        elif kind == "ties":  # coarse grid: exact ties in the corners and in the interpolated values
            x = (np.round(rng.standard_normal((1, C, H, W)) * 2) / 2).astype(F32)
        else:  # smooth class regions with boundaries (like a segmentation net's logits)
            yy, xx = np.meshgrid(np.linspace(0, 4, H), np.linspace(0, 6, W), indexing="ij")
            cen = rng.uniform(0, 1, (C, 2)) * [4, 6]
            d = ((yy[None] - cen[:, 0, None, None]) ** 2 + (xx[None] - cen[:, 1, None, None]) ** 2)
            x = (-d * 3 + rng.standard_normal((C, H, W)) * 0.3)[None].astype(F32)
            if kind == "nan":
                x[0, rng.integers(0, C, 6), rng.integers(0, H, 6), rng.integers(0, W, 6)] = np.nan
            if kind == "inf":
                x[0, rng.integers(0, C, 6), rng.integers(0, H, 6), rng.integers(0, W, 6)] = np.inf
                x[0, rng.integers(0, C, 3), rng.integers(0, H, 3), rng.integers(0, W, 3)] = -np.inf
                x[0, 1, 3, 3] = 3e38  # near FLT_MAX: the interpolation overflows to inf
        if kind in ("nan", "inf") and not np.isfinite(x).all():
            pass
        OH, OW = H * s, W * s
        if torch_picks_cl(C, OH, OW, False, torch.get_num_threads()):
            print(f"    skip C={C} {H}x{W} s={s}: torch takes CL there (use pt2n_bilinear CL + pt2n_argmax_u8)")
            continue
        sf = float(s) if use_sf else 0.0
        ref = torch_upargmax(x, s, align, use_sf)
        for dom in (0, 1):
            y, wide = run_upargmax(lib, x, s, align, sf, dom)
            nd = int((y != ref).sum())
            report(f"C={C} {H}x{W} s={s} align={int(align)} {kind} dom={dom} == torch interpolate+argmax", nd == 0,
                   f"({nd} px differ{', wide' if wide else ''})")


# ------------------------------------------------------------------------------------------ depth tail
def torch_tail(x, a, b, s=4, lo=-4.0, hi=5.0):
    xt = torch.from_numpy(x)
    ca, cb = torch.tensor([a], dtype=torch.float32), torch.tensor([b], dtype=torch.float32)
    e = torch.exp(ca * xt.clamp(lo, hi) + cb)
    return F.interpolate(e, scale_factor=float(s), mode="bilinear", align_corners=True).numpy(), (ca * xt.clamp(lo, hi) + cb).numpy(), e.numpy()


def run_tail(lib, x, a, b, s=4, lo=-4.0, hi=5.0, xw=1):
    N, _, H, W = x.shape
    xb = np.full((N, H, W, xw), np.nan, F32)
    xb[..., 0] = x[:, 0]
    y = np.zeros((N, 1, H * s, W * s), F32)
    lib.dt_depth_tail(fp(xb), N, H, W, xw, fp(y), H * s, W * s, lo, hi, a, b, 1, float(s))
    return y


def tail_stats(lib, x, a, b, label):
    ref, aff, e_t = torch_tail(x, a, b)
    y = run_tail(lib, x, a, b)
    d = ulp_diff(y, ref)
    rel = np.abs(y.astype(np.float64) - ref) / np.abs(ref.astype(np.float64))
    # decomposition: our output == torch's interpolation of OUR exp values (only exp differs)
    e_o = np.empty_like(aff)
    lib.dt_exp_cr(fp(np.ascontiguousarray(aff)), fp(e_o), aff.size)
    yo = F.interpolate(torch.from_numpy(e_o), scale_factor=4.0, mode="bilinear", align_corners=True).numpy()
    de = ulp_diff(e_o, e_t)
    exact_interp = np.array_equal(bits(y), bits(yo))
    report(f"depth tail {label}: output == torch.interpolate(our exp) (interpolation + clamp + affine bit-exact)",
           exact_interp)
    print(f"      vs torch chain: {100 * (d == 0).mean():.3f}% of {d.size} px bit-identical, max {d.max()} ulp, "
          f"max rel err {rel.max():.3e}; exp vs torch.exp (MKL): {100 * (de == 0).mean():.2f}% identical, max {de.max()} ulp",
          flush=True)
    return d


def check_tail(lib, rng, threads, dumps):
    print(f"depth tail (threads={threads})")
    x = rng.uniform(-6, 7, (1, 1, 192, 192)).astype(F32)
    tail_stats(lib, x, 1.0, -0.19384765625, "random [-6, 7], b=-0.194")
    x2 = rng.uniform(-6, 7, (2, 1, 37, 53)).astype(F32)
    tail_stats(lib, x2, 1.25, 0.5, "random N=2 37x53 a=1.25 b=0.5")
    # strided input (pixel stride 3) must give the same bits as dense
    y1 = run_tail(lib, x, 1.0, -0.19384765625)
    y3 = run_tail(lib, x, 1.0, -0.19384765625, xw=3)
    report("depth tail strided input == dense", np.array_equal(bits(y1), bits(y3)))
    xn = x.copy()
    xn[0, 0, 5, 7] = np.nan
    yn = run_tail(lib, xn, 1.0, 0.0)
    refn, _, _ = torch_tail(xn, 1.0, 0.0)
    report("depth tail NaN input: NaN pattern == torch", np.array_equal(np.isnan(yn), np.isnan(refn)))
    for d in sorted(glob.glob(os.path.join(dumps, "depth_*"))) if dumps else []:
        xt = np.load(os.path.join(d, "tail_x.npy"))
        a, b = np.load(os.path.join(d, "cal.npy"))
        tail_stats(lib, xt, float(a), float(b), f"real {os.path.basename(d)}")
        dep = np.load(os.path.join(d, "depth.npy"))
        ref, _, _ = torch_tail(xt, float(a), float(b))
        report(f"  (dump check) torch chain == the module's export output {os.path.basename(d)}",
               np.array_equal(bits(ref), bits(dep)))


def check_exp(lib, rng, sweep):
    print("exp (pt2n_exp_cr_ps)")
    x = rng.uniform(-6.5, 7.5, 20_000_000).astype(F32)
    y = np.empty_like(x)
    lib.dt_exp_cr(fp(x), fp(y), x.size)
    ref = np.exp(x.astype(np.float64)).astype(F32)
    dt = ulp_diff(y, ref)
    tt = ulp_diff(torch.exp(torch.from_numpy(x)).numpy(), ref)
    du = ulp_diff(y, torch.exp(torch.from_numpy(x)).numpy())
    report("exp vs round_f32(exp_f64) on 2e7 uniform [-6.5, 7.5]", dt.max() <= 1,
           f"({int((dt != 0).sum())} differ, max {dt.max()} ulp; torch.exp: {int((tt != 0).sum())} differ, "
           f"max {tt.max()} ulp; ours vs torch: {100 * (du == 0).mean():.2f}% identical)")
    if sweep:
        out = (ctypes.c_longlong * 3)()
        t0 = time.time()
        tot = [0, 0, 0]
        for lo, hi in [(0.0, 6.72), (-0.0, -4.32)]:  # every float of the depth models' reachable exp arguments
            lib.dt_exp_sweep(lo, hi, out)
            tot = [tot[0] + out[0], tot[1] + out[1], max(tot[2], out[2])]
        report(f"exhaustive sweep of every float in [-4.32, 6.72] vs round_f32(exp_f64) ({tot[0]} floats, "
               f"{time.time() - t0:.0f} s)", tot[2] <= 1, f"({tot[1]} differ, max {tot[2]} ulp)")


# ------------------------------------------------------------------------------------------ ConvTranspose / d2s
def check_convT(lib, rng, threads, dumps):
    print(f"ConvTranspose2d(k=2, s=2) lowering + depth-to-space (threads={threads})")
    z = rng.standard_normal((2, 5, 7, 4 * 6)).astype(F32)
    y = np.zeros((2, 10, 14, 6), F32)
    lib.dt_d2s(fp(z), 2, 5, 7, 6, 2, fp(y))
    ref = z.reshape(2, 5, 7, 2, 2, 6).transpose(0, 1, 3, 2, 4, 5).reshape(2, 10, 14, 6)
    report("d2s == numpy reference", np.array_equal(bits(y), bits(ref)))
    sets = [("random 128->128 12x12", rng.standard_normal((1, 128, 12, 12)).astype(F32),
             (rng.standard_normal((128, 128, 2, 2)) * 0.05).astype(F32), rng.standard_normal(128).astype(F32))]
    sets.append(("random 24->40 s=3 9x5", rng.standard_normal((1, 24, 9, 5)).astype(F32),
                 (rng.standard_normal((24, 40, 3, 3)) * 0.1).astype(F32), rng.standard_normal(40).astype(F32)))
    for d in sorted(glob.glob(os.path.join(dumps, "depth_*")))[:3] if dumps else []:
        sets.append((f"real {os.path.basename(d)}", np.load(os.path.join(d, "ct_x.npy")), np.load(os.path.join(d, "ct_w.npy")),
                     np.load(os.path.join(d, "ct_b.npy"))))
    for name, x, w, b in sets:
        N, Cin, H, W = x.shape
        Cout, s = w.shape[1], w.shape[2]
        ct = torch.nn.ConvTranspose2d(Cin, Cout, s, stride=s, bias=True)
        with torch.no_grad():
            ct.weight.copy_(torch.from_numpy(w)), ct.bias.copy_(torch.from_numpy(b))
            ref = ct(torch.from_numpy(x)).numpy()
            ref64 = F.conv_transpose2d(torch.from_numpy(x).double(), torch.from_numpy(w).double(),
                                       torch.from_numpy(b).double(), stride=s).numpy()
        xb = nhwc(x)
        outs = []
        for mode in (0, 1):
            y = np.zeros((N, H * s, W * s, Cout), F32)
            lib.dt_convT(fp(xb), N, H, W, Cin, fp(np.ascontiguousarray(w)), fp(np.ascontiguousarray(b)), Cout, s, fp(y), mode)
            outs.append(y.transpose(0, 3, 1, 2))
        same = np.array_equal(bits(outs[0]), bits(outs[1]))
        scale = np.abs(ref64).max()
        e_ours = np.abs(outs[0] - ref64).max() / scale
        e_torch = np.abs(ref - ref64).max() / scale
        e_vs = np.abs(outs[0].astype(np.float64) - ref).max() / scale
        report(f"convT {name}: 1-conv+d2s == {s} strided convs (bitwise)", same,
               f"| max err / max|y| vs fp64: ours {e_ours:.2e}, torch {e_torch:.2e}; ours vs torch {e_vs:.2e}")
        if not (e_ours < 1e-5):
            FAILS.append(f"convT {name} error {e_ours}")


# ------------------------------------------------------------------------------------------ other ratios
def check_ratios(lib, rng, threads):
    """non-integer and downscaling sizes (size=..., no scale factor): the general table paths, the lane-by-lane
    ('wide') interpolation of the fused kernels, and their refusal (-1) when the stack buffers cannot hold a chunk"""
    print(f"non-integer / downscaling ratios (threads={threads})")
    for C, H, W, OH, OW, align in [(7, 300, 400, 100, 150, False), (7, 300, 400, 100, 150, True),
                                   (12, 50, 61, 101, 67, False), (19, 64, 100, 70, 101, True), (5, 9, 9, 200, 3, False)]:
        x = (rng.standard_normal((1, C, H, W)) * 2).astype(F32)
        xb = nhwc(x)
        refs = {}
        for cl in (False, True):
            xt = torch.from_numpy(x)
            if cl:
                xt = xt.contiguous(memory_format=torch.channels_last)
            refs[cl] = F.interpolate(xt, size=(OH, OW), mode="bilinear", align_corners=align).contiguous().numpy()
        nat = torch_picks_cl(C, OH, OW, False, torch.get_num_threads())
        for order in (0, 1):
            y = np.zeros((1, OH, OW, C), F32)
            lib.dt_bilinear(fp(xb), 1, C, H, W, C, fp(y), OH, OW, C, None, 0, int(align), 0.0, order, 8, 0)
            ref = refs[False] if (order == 1) == nat else (refs[True] if order == 1 and C > 3 else None)
            if ref is None:
                th, tw = axis_tables(H, OH, align, None), axis_tables(W, OW, align, None)
                ref = up_G(x, th, tw) if order == 0 else up_CL(x, th, tw)
            report(f"bilinear C={C} {H}x{W}->{OH}x{OW} align={int(align)} order={'CL' if order else 'G'}",
                   np.array_equal(bits(y.transpose(0, 3, 1, 2)), bits(ref)))
        if not nat:
            m = np.full((1, OH, OW), 254, np.uint8)
            for dom in (0, 1):
                wide = lib.dt_upargmax(fp(xb), 1, C, H, W, C, m.ctypes.data_as(U8P), OH, OW, int(align), 0.0, dom)
                nd = int((m != refs[False].argmax(1).astype(np.uint8)).sum())
                report(f"upargmax C={C} {H}x{W}->{OH}x{OW} align={int(align)} dom={dom}", nd == 0 and wide >= 0,
                       f"({nd} px differ, wide={wide})")
    # depth tail on a non-integer ratio (wide when downscaling)
    for H, W, OH, OW in [(150, 200, 70, 90), (40, 41, 155, 160)]:
        x = rng.uniform(-6, 7, (1, 1, H, W)).astype(F32)
        y = np.zeros((1, 1, OH, OW), F32)
        rc = lib.dt_depth_tail(fp(np.ascontiguousarray(x[:, 0, :, :, None])), 1, H, W, 1, fp(y), OH, OW, -4.0, 5.0,
                               1.0, 0.25, 1, 0.0)
        e = np.empty_like(x)
        aff = (F32(1.0) * np.clip(x, -4, 5) + F32(0.25)).astype(F32)
        lib.dt_exp_cr(fp(np.ascontiguousarray(aff)), fp(e), e.size)
        ref = F.interpolate(torch.from_numpy(e), size=(OH, OW), mode="bilinear", align_corners=True).numpy()
        report(f"depth tail {H}x{W}->{OH}x{OW} == torch.interpolate(our exp)", rc >= 0 and np.array_equal(bits(y), bits(ref)),
               f"(wide={rc})")
    # refusals: 16 output columns over ~2500 input columns x 32 classes cannot fit the stack buffers
    x = rng.standard_normal((1, 32, 2, 20000)).astype(F32)
    m = np.zeros((1, 2, 130), np.uint8)
    rc = lib.dt_upargmax(fp(nhwc(x)), 1, 32, 2, 20000, 32, m.ctypes.data_as(U8P), 2, 130, 0, 0.0, 1)
    report("upargmax refuses a 154x downscale with 32 classes (returns -1, writes nothing)", rc == -1 and not m.any())
    rc = lib.dt_upargmax(fp(nhwc(x[:, :2])), 1, 40, 2, 100, 2, m.ctypes.data_as(U8P), 2, 130, 0, 0.0, 1)
    report("upargmax refuses C = 40 > PT2N_UPARG_MAXC", rc == -1)


# ------------------------------------------------------------------------------------------ real maps
def check_real(lib, dumps, threads):
    if not dumps:
        return
    print(f"real feature maps (threads={threads})")
    for d in sorted(glob.glob(os.path.join(dumps, "depth_*"))):
        for k in ("up1", "up2"):
            x, r = np.load(os.path.join(d, f"{k}_x.npy")), np.load(os.path.join(d, f"{k}_r.npy"))
            ref = torch_bilinear(x, 2, True, True, r=r)
            C, H, W = x.shape[1:]
            order = 1 if torch_picks_cl(C, 2 * H, 2 * W, False, torch.get_num_threads()) else 0
            y, path, _ = run_bilinear(lib, x, 2, True, 2.0, order, r=r)
            report(f"{os.path.basename(d)} {k}: interpolate x2 (align_corners) + add, order {'CL' if order else 'G'}",
                   np.array_equal(bits(y), bits(ref)))
    for d in sorted(glob.glob(os.path.join(dumps, "sem_*"))):
        x = np.load(os.path.join(d, "logits.npy"))
        cls = np.load(os.path.join(d, "cls.npy"))
        for dom in (0, 1):
            y, _ = run_upargmax(lib, x, 8, False, 8.0, dom)
            nd = int((y != cls).sum())
            report(f"{os.path.basename(d)}: upsample x8 + argmax dom={dom} == the module's export output", nd == 0,
                   f"({nd} px differ)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dll")
    ap.add_argument("--dumps", default=None)
    ap.add_argument("--threads", default="1,8")
    ap.add_argument("--exp-sweep", action="store_true")
    a = ap.parse_args()
    lib = load(a.dll)
    rng = np.random.default_rng(7)
    check_tables(lib)
    check_exp(lib, rng, a.exp_sweep)
    for T in [int(t) for t in a.threads.split(",")]:
        print(f"== pool threads: {lib.dt_init(T)}")
        check_bilinear(lib, rng, T)
        check_argmax(lib, rng, T)
        check_tail(lib, rng, T, a.dumps)
        check_convT(lib, rng, T, a.dumps)
        check_ratios(lib, rng, T)
        check_real(lib, a.dumps, T)
    print(f"\n{len(FAILS)} failure(s)" + (": " + "; ".join(FAILS) if FAILS else ""))
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
