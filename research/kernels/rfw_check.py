"""Bit-exactness and error check of the RFW experiment (research/kernels/rfw_bench.c).

Models in numpy, with fp32 arithmetic emulated exactly (fma32 below is a correctly rounded fp32 fma):
  - the baseline per-pixel flush (q8_qo_flush) of the input and of the producer output (validates the model);
  - the RFW window flush (windows, steps) from the producer's fp32 rows;
  - the RFW consumer: int32 partials per kernel row, z = fma(A2, D2 sw, fma(A1, D1 sw, fma(A0, D0 sw, b'))),
    residual, GCE-1 SiLU and the output flush (floor -0.56);
  - the baseline re-grid consumer (q8_fill3 / generic border fill: tile step DT, M = rne(2^15 D / DT), vpmulhrsw).
Then the consumer error (pre-activation z against the exact z of the producer's fp32 output, same int8 weights) for
per-tap (each tap on its own pixel's step, padding exact), the baseline re-grid (C output) and RFW (C output).

    toolchain/py/Scripts/python.exe research/kernels/rfw_check.py <rfw_data.bin> <dump dir>
"""
import os
import re
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repository root
BLOB = ROOT + "/artifacts/qnative/yolo26n_q8gptq_r12u/yolo26n_q8gptq_r12u.weights.bin"
GCE = ROOT + "/research/qnative/runtime/gce_coeffs.h"
P_OFF = (1571968, 1574272, 1574400, 1574464)  # producer w, sw, cs, b' (q8s_n510)
C_OFF = (1574528, 1576832, 1576960, 1577024)  # consumer (q8s_n514)
F32 = np.float32
L1 = F32(-0.28)  # producer output floor (the consumer's input grid)
L2 = F32(-0.56)  # consumer output floor
H, W_, C, TPR, WPX = 80, 80, 16, 14, 8


def fma32(a, b, c):
    """correctly rounded fp32 a * b + c: exact product in float64, sum rounded to odd (TwoSum), then to fp32"""
    a, b, c = np.broadcast_arrays(np.asarray(a, F32), np.asarray(b, F32), np.asarray(c, F32))
    p = a.astype(np.float64) * b.astype(np.float64)  # exact (24 + 24 bits)
    c64 = c.astype(np.float64)
    s = p + c64
    bb = s - p
    err = (p - (s - bb)) + (c64 - bb)  # exact: p + c = s + err
    odd = (s.view(np.int64) & 1) == 1
    fix = (err != 0) & ~odd
    s = np.where(fix, np.nextafter(s, np.where(err > 0, np.inf, -np.inf)), s)
    return s.astype(F32)


def cvt_rne_u8(v):
    """vcvtps2dq (rne) then vpackssdw / vpackuswb saturation"""
    return np.clip(np.rint(v.astype(np.float64)), 0, 255).astype(np.uint8)


def grid(mx, L):
    """q8_qo_flush grid of maxima mx (>= 0): steps dd, inverse ii, offset oo (fp32 ops in the same order)"""
    rng = (mx.astype(F32) - F32(L)).astype(F32)
    inv = (F32(255.0) / rng).astype(F32)
    dd = (rng * (F32(1.0) / F32(255.0))).astype(F32)
    oo = (F32(-L) * inv).astype(F32)
    return dd, inv, oo


def flush_pix(y, L):
    """per-pixel floor-pinned codes of y [..., C]: max(0, max_c y) as the tile epilogue records it"""
    mx = np.maximum(y.max(axis=-1), F32(0))
    dd, inv, oo = grid(mx, L)
    return cvt_rne_u8(fma32(y, inv[..., None], oo[..., None])), dd


def flush_win(y, L):
    """RFW windows of y [H, W, C]: wq [H, TPR, 8, C], ws [H, TPR]; columns 6t-1 .. 6t+6, outside = value 0"""
    pm = np.zeros((H, 96), F32)
    pm[:, 1:W_ + 1] = np.maximum(y.max(axis=-1), F32(0))
    ypad = np.zeros((H, 96, C), F32)
    ypad[:, 1:W_ + 1] = y
    cols = 6 * np.arange(TPR)[:, None] + np.arange(WPX)[None, :]  # [TPR, 8] indices into the +1 shifted arrays
    mw = pm[:, cols].max(axis=-1)  # [H, TPR]
    dd, inv, oo = grid(mw, L)
    yw = ypad[:, cols]  # [H, TPR, 8, C]
    q = cvt_rne_u8(fma32(yw, inv[..., None, None], oo[..., None, None]))
    q[:, cols - 1 > W_] = 0  # slots past column W (unread) are not written: they keep the arena's zeros
    return q, dd


def gce_tables():
    src = open(GCE).read()
    tmax = F32(float(re.search(r"#define GCE_TMAX ([0-9.e+-]+)f", src).group(1)))
    shift = F32(float(re.search(r"#define GCE_SHIFT ([0-9.e+-]+)f", src).group(1)))
    deg = int(re.search(r"#define GCE_DEG (\d)", src).group(1))
    ctr = np.array([float(v) for v in re.findall(r"[-0-9.e]+(?=f)", re.search(r"GCE_CTR\[8\][^{]*\{([^}]*)\}", src).group(1))], F32)
    body = re.search(r"GCE_C\[\d\]\[8\][^=]*=\s*\{(.*?)\};", src, re.S).group(1)
    rows = re.findall(r"\{([^}]*)\}", body)
    cc = np.array([[float(v) for v in re.findall(r"[-0-9.e]+(?=f)", r)] for r in rows], F32)
    assert deg == 3 and cc.shape == (4, 8) and ctr.shape == (8,)
    return tmax, shift, ctr, cc


TMAX, SHIFT, CTR, CC = gce_tables()


def silu_gce(z):
    """q8_silu_gce_ps (GCE-1, degree 3), op for op"""
    z = z.astype(F32)
    t = np.minimum(np.abs(z), TMAX)
    tp = (t + SHIFT).astype(F32)
    k = (tp.view(np.uint32) >> 22) & 7
    d = (tp - CTR[k]).astype(F32)
    p = CC[3][k]
    p = fma32(p, d, CC[2][k])
    p = fma32(p, d, CC[1][k])
    p = fma32(p, d, CC[0][k])
    return (np.maximum(z, F32(0)) - p).astype(F32)


def weights(blob, off):
    ow, osw, ocs, ob = off
    raw = np.frombuffer(blob, np.int8, count=144 * 16, offset=ow).reshape(36, 16, 4)
    Wk = raw.transpose(1, 0, 2).reshape(16, 144).astype(np.int64)  # [o, (kh, kw, ic)]
    sw = np.frombuffer(blob, F32, 16, osw).copy()
    cs = np.frombuffer(blob, F32, 16, ocs).copy()
    b = np.frombuffer(blob, F32, 16, ob).copy()
    return Wk, sw, cs, b


def conv_exact(xpad, Wk, sw, b_true):
    """float64 3x3 conv of a zero-padded [H + 2, W + 2, C] input"""
    pat = np.stack([xpad[kh:kh + H, kw:kw + W_] for kh in range(3) for kw in range(3)], axis=2).reshape(H, W_, 144)
    return (pat @ Wk.T.astype(np.float64)) * sw.astype(np.float64) + b_true


class Reader:
    def __init__(self, path):
        self.buf, self.pos = open(path, "rb").read(), 0

    def take(self, dtype, count):
        a = np.frombuffer(self.buf, dtype, count, self.pos).copy()
        self.pos += a.nbytes
        return a


def rfw_consumer(wq, ws, Wk, sw, b, bpad, r, act):
    """numpy model of rfw_cons_body (nosplit = 0); returns the fp32 output rows"""
    oh, ow = np.meshgrid(np.arange(H), np.arange(W_), indexing="ij")
    t, i = ow // 6, ow % 6
    v = None
    pk = np.full((H, W_), -1)
    parts = []
    for kh in range(3):
        ih = oh - 1 + kh
        ok = (ih >= 0) & (ih < H)
        ihc = np.clip(ih, 0, H - 1)
        pat = np.stack([wq[ihc, t, i + kw] for kw in range(3)], axis=2).reshape(H, W_, 48).astype(np.int64)
        A = pat @ Wk[:, kh * 48:(kh + 1) * 48].T
        A[~ok] = 0
        D = np.where(ok, ws[ihc, t], F32(0)).astype(F32)
        pk[~ok] = kh
        parts.append((A, D))
    bsel = np.where((pk >= 0)[..., None], bpad[np.clip(pk, 0, 2)], b[None, None, :]).astype(F32)
    for kh, (A, D) in enumerate(parts):
        us = (D[..., None] * sw[None, None, :]).astype(F32)
        v = fma32(A.astype(F32), us, bsel if kh == 0 else v)
    if act:
        v = silu_gce(v)
    return (v + r).astype(F32)


def regrid_consumer_z(xq, xs, Wk, sw, b_true):
    """numpy model of the baseline re-grid consumer's z (float64 dequantized operands; compared with C's z)"""
    xsp = np.zeros((H + 2, W_ + 8, ), F32)
    xsp[1:H + 1, 1:W_ + 1] = xs
    xqp = np.zeros((H + 2, W_ + 8, C), np.int64)
    xqp[1:H + 1, 1:W_ + 1] = xq
    valid = np.zeros((H + 2, W_ + 8), bool)
    valid[1:H + 1, 1:W_ + 1] = True
    z = np.zeros((H, W_, C))
    for oh in range(H):
        for t in range(TPR):
            nt = min(6, W_ - 6 * t)
            pw = nt + 2
            rows, cols = slice(oh, oh + 3), slice(6 * t, 6 * t + pw)
            st, ok = xsp[rows, cols], valid[rows, cols]
            DT = F32(st[ok].max())
            k15 = F32(F32(F32(1.0) / DT) * F32(32768.0))
            M = np.minimum(np.rint((st * k15).astype(F32).astype(np.float64)), 32767).astype(np.int64)
            U = (xqp[rows, cols] * M[..., None] + (1 << 14)) >> 15  # vpmulhrsw (U >= 0)
            upad = int(np.clip(np.rint(np.float64(F32(F32(0.28) * F32(F32(1.0) / DT)))), 0, 255))
            U = np.where(ok[..., None], np.minimum(U, 255), upad)
            xh = np.float64(L1) + np.float64(DT) * U  # dequantized patch [3, pw, C]
            for i in range(nt):
                pat = xh[:, i:i + 3].reshape(144)
                z[oh, 6 * t + i] = (Wk.astype(np.float64) @ pat) * sw + b_true
    return z


def main():
    data, ddir = sys.argv[1], sys.argv[2]
    blob = open(BLOB, "rb").read()
    Wp, swp, csp, bp = weights(blob, P_OFF)
    Wc, swc, csc, bc = weights(blob, C_OFF)
    hdr = np.fromfile(data, np.int32, 4)
    nimg = int(hdr[0])
    xs_all = np.fromfile(data, F32, offset=16).reshape(nimg, H, W_, C)
    Lf = np.float64(L1)
    colsum = Wc.sum(axis=1)
    b_true = bc.astype(np.float64) - Lf * swc.astype(np.float64) * colsum  # b' = b + L sw colsum, exactly undone
    cskh = np.stack([Wc[:, kh * 48:(kh + 1) * 48].sum(axis=1) for kh in range(3)])
    bpad_np = (bc[None, :] - ((F32(-0.28) * swc).astype(F32)[None, :] * cskh.astype(F32)).astype(F32)).astype(F32)
    ok_all = True
    agg = {k: [0.0, 0] for k in ("pt", "rg", "rfw", "rgm")}
    infl = {"T": [], "w": []}
    xerr_w = 0.0
    for k in range(nimg):
        rd = Reader(f"{ddir}/rfw_dump_{k}.bin")
        xq, xs = rd.take(np.uint8, H * W_ * C).reshape(H, W_, C), rd.take(F32, H * W_).reshape(H, W_)
        y1a = rd.take(F32, H * W_ * C).reshape(H, W_, C)
        y1q, y1s = rd.take(np.uint8, H * W_ * C).reshape(H, W_, C), rd.take(F32, H * W_).reshape(H, W_)
        y1b = rd.take(F32, H * W_ * C).reshape(H, W_, C)
        wq, ws = rd.take(np.uint8, H * TPR * WPX * C).reshape(H, TPR, WPX, C), rd.take(F32, H * TPR).reshape(H, TPR)
        oa_n, ob_n = rd.take(F32, H * W_ * C).reshape(H, W_, C), rd.take(F32, H * W_ * C).reshape(H, W_, C)
        oa_s = rd.take(F32, H * W_ * C).reshape(H, W_, C)
        zaq, zas = rd.take(np.uint8, H * W_ * C).reshape(H, W_, C), rd.take(F32, H * W_).reshape(H, W_)
        ob_s = rd.take(F32, H * W_ * C).reshape(H, W_, C)
        zbq, zbs = rd.take(np.uint8, H * W_ * C).reshape(H, W_, C), rd.take(F32, H * W_).reshape(H, W_)
        bpad = rd.take(F32, 48).reshape(3, 16)
        assert rd.pos == len(rd.buf)
        x = xs_all[k]
        checks = {}
        q, s = flush_pix(x, L1)
        checks["input per-pixel flush (baseline, model check)"] = np.array_equal(q, xq) and np.array_equal(s, xs)
        q, s = flush_pix(y1a, L1)
        checks["producer A per-pixel codes (baseline, model check)"] = np.array_equal(q, y1q) and np.array_equal(s, y1s)
        checks["producer B fp32 rows == producer A rows"] = np.array_equal(y1a.view(np.uint32), y1b.view(np.uint32))
        q, s = flush_win(y1b, L1)
        checks["producer B windows + steps (RFW flush)"] = np.array_equal(q, wq) and np.array_equal(s, ws)
        checks["consumer B floor terms b' - L sw colsum_kh"] = np.array_equal(bpad.view(np.uint32), bpad_np.view(np.uint32))
        ob_model = rfw_consumer(wq, ws, Wc, swc, bc, bpad, x, act=False)
        checks["consumer B fp32 outputs, no activation"] = np.array_equal(ob_model.view(np.uint32), ob_n.view(np.uint32))
        ob_model = rfw_consumer(wq, ws, Wc, swc, bc, bpad, x, act=True)
        checks["consumer B fp32 outputs, SiLU + residual"] = np.array_equal(ob_model.view(np.uint32), ob_s.view(np.uint32))
        q, s = flush_pix(ob_s, L2)
        checks["consumer B output codes + steps"] = np.array_equal(q, zbq) and np.array_equal(s, zbs)
        q, s = flush_pix(oa_s, L2)
        checks["consumer A output codes + steps (baseline, model check)"] = np.array_equal(q, zaq) and np.array_equal(s, zas)
        for name, v in checks.items():
            ok_all &= bool(v)
            if not v:
                print(f"  image {k}: MISMATCH {name}")
        if k == 0 or not all(checks.values()):
            for name, v in checks.items():
                print(f"  image {k}: {name}: {'bit-exact' if v else 'DIFFERS'}")
        # ---- consumer error (pre-activation z, act = none runs: out = fl(z + r)) ----
        ypad = np.zeros((H + 2, W_ + 2, C))
        ypad[1:H + 1, 1:W_ + 1] = y1a
        z_ref = conv_exact(ypad, Wc, swc, b_true)
        xp = np.zeros((H + 2, W_ + 2, C))
        xp[1:H + 1, 1:W_ + 1] = Lf + y1s.astype(np.float64)[..., None] * y1q
        z_pt = conv_exact(xp, Wc, swc, b_true)
        z_rg = oa_n.astype(np.float64) - x
        z_rfw = ob_n.astype(np.float64) - x
        z_rgm = regrid_consumer_z(y1q, y1s, Wc, swc, b_true) if k == 0 else None
        for key, z in (("pt", z_pt), ("rg", z_rg), ("rfw", z_rfw)):
            agg[key][0] += float(((z - z_ref) ** 2).sum())
            agg[key][1] += z.size
        if z_rgm is not None:
            print(f"  image 0: numpy re-grid model vs C baseline consumer z: max |diff| {np.abs(z_rgm - z_rg).max():.2e} "
                  f"(fp32 rounding; z rms {np.sqrt((z_ref ** 2).mean()):.3f})")
        # per-input-element error of the windows in window steps (single rounding: <= 1/2)
        cols = 6 * np.arange(TPR)[:, None] + np.arange(WPX)[None, :] - 1
        okc = (cols >= 0) & (cols < W_)
        ywin = np.where(okc[None, :, :, None], y1a[:, np.clip(cols, 0, W_ - 1)], 0.0)
        xw = Lf + ws.astype(np.float64)[..., None, None] * wq
        wr = np.broadcast_to((cols <= W_)[None, :, :, None], xw.shape)  # written slots (incl. padding columns)
        xerr_w = max(xerr_w, float((np.abs(xw - ywin) / ws[..., None, None])[wr].max()))
        # step inflation over the taps: tile step DT / pixel step, window step / pixel step
        sp = np.zeros((H + 2, W_ + 8))
        sp[1:H + 1, 1:W_ + 1] = y1s
        for oh in range(H):
            for t in range(TPR):
                nt = min(6, W_ - 6 * t)
                blk = sp[oh:oh + 3, 6 * t:6 * t + nt + 2]
                DT = blk.max()
                for kh in range(3):
                    ih = oh - 1 + kh
                    if ih < 0 or ih >= H:
                        continue
                    row = blk[kh][blk[kh] > 0]
                    infl["T"].append(DT / row)
                    infl["w"].append(ws[ih, t] / row)
    print(f"\nbit-exact (all checks, {nimg} images): {'YES' if ok_all else 'NO'}")
    print(f"max per-element window error |L + D_w U - y| / D_w: {xerr_w:.6f} (bound 1/2)")
    rms = {k: np.sqrt(v[0] / v[1]) for k, v in agg.items() if v[1]}
    print(f"\nconsumer pre-activation error vs exact z (GPTQ weights, {nimg} images): rms")
    print(f"  per-tap (own pixel steps, padding exact)  {rms['pt']:.6f}  1.000")
    print(f"  re-grid (baseline C)                       {rms['rg']:.6f}  {rms['rg'] / rms['pt']:.3f}")
    print(f"  RFW windows (C)                            {rms['rfw']:.6f}  {rms['rfw'] / rms['pt']:.3f}")
    print(f"  RFW / re-grid                              {rms['rfw'] / rms['rg']:.3f}")
    for key, nm in (("T", "tile step DT / pixel step"), ("w", "window step / pixel step")):
        a = np.concatenate(infl[key])
        print(f"  {nm}: p50 {np.percentile(a, 50):.3f} p90 {np.percentile(a, 90):.3f} p99 {np.percentile(a, 99):.3f} "
              f"rms {np.sqrt((a ** 2).mean()):.3f}")


if __name__ == "__main__":
    main()
