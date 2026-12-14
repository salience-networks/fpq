"""Bit-exact check of the RFW layers of a qnative engine (round 13, BuildOptions.q8_rfw) against numpy models.

The engine is built with -DQ8_RFW_DUMP: after each listed layer, q8_conv writes the layer's header, weights, bias
(and the RFW bias table), inputs, residual and outputs to <dir>/<node>.bin (q8_kernels.h q8_rfw_dump). Each layer is
then recomputed here from its own dumped inputs, with fp32 arithmetic emulated exactly (fma32 of rfw_check.py), and
compared bit for bit:
  - window readers (rfw_in): one int32 partial per kernel row on the window codes, z = fma(A2, D2 sw, fma(A1, D1 sw,
    fma(A0, D0 sw, bias[mask]))), residual, GCE-1 SiLU;
  - producers on other inputs: the image stem (u8 image x s8), pointwise on codes (one segment, or split-K over 2-4
    segments), K x K on per-pixel codes (re-grid fill: tile step DT, M = rne(2^15 D / DT), vpmulhrsw, padding code);
    pointwise on fp32 inputs is taken from the dumped fp32 output (its dynamic grids are the unchanged baseline);
  - outputs: the fp32 rows (when stored), the windows + steps (rfw_out; only the slots the reader tile reads are
    written) or the per-pixel codes + steps (q8_qo_flush).

  dump:   Q8_RFW_DUMP_DIR=<dir> Q8_RFW_DUMP_NODES=n207,n211,... python research/kernels/rfw_edges.py run <dll> [cpu]
  check:  python research/kernels/rfw_edges.py check <dir> [nodes]
"""
import glob
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from rfw_check import F32, cvt_rne_u8, fma32, grid, silu_gce  # noqa: E402

ACT_NONE, ACT_SILU = 0, 2
HDR = ["magic", "img", "pointwise", "rfw_in", "rfw_out", "rfw_wtpr", "N", "IH", "IW", "IC", "OH", "OW", "OC", "KH",
       "KW", "SH", "SW", "PH", "PW", "act", "res_pre", "has_r", "rup", "y_store", "has_qo", "qi_pix", "qi_spix",
       "qi_nseg"]


class Dump:
    def __init__(self, path):
        self.path = path
        buf = open(path, "rb").read()
        h = np.frombuffer(buf, np.int64, 64, 0)
        assert h[0] == 0x31574652, path
        for i, k in enumerate(HDR):
            setattr(self, k, int(h[i]))
        self.seg_k0, self.seg_k1, self.seg_slot = [int(v) for v in h[28:32]], [int(v) for v in h[32:36]], [int(v) for v in h[36:40]]
        (self.qo_pix, self.qo_spix, self.npn, self.K4, self.ICp, self.tpr, self.acc22) = [int(v) for v in h[40:47]]
        self.qi_floor = np.array([h[47]], np.uint32).view(F32)[0]
        self.qo_floor = np.array([h[48]], np.uint32).view(F32)[0]
        (self.has_qi, self.kxk2, self.stemfast, self.pwfast, self.pwx2, self.x2) = [int(v) for v in h[49:55]]
        self.buf, self.pos = buf, 512
        np_, oc16 = self.npn, self.npn * 16
        w = self.take(np.int8, np_ * self.K4 * 64).reshape(np_, self.K4, 16, 4)
        self.Wk = w.transpose(0, 2, 1, 3).reshape(oc16, self.K4 * 4).astype(np.int64)[: self.OC]  # [o, (kh, kw, ic)]
        self.sw = self.take(F32, oc16)[: self.OC]
        self.b = self.take(F32, oc16)[: self.OC]
        self.cs = self.take(F32, oc16)[: self.OC]
        self.btab = self.take(F32, 8 * oc16).reshape(8, oc16)[:, : self.OC] if self.rfw_in else None
        N, IH, IW, IC = self.N, self.IH, self.IW, self.IC
        if self.img:
            self.ximg = self.take(np.uint8, N * (IH + 2 * self.PH) * (IW + 2 * self.PW) * 4).reshape(
                N, IH + 2 * self.PH, IW + 2 * self.PW, 4)
        elif self.has_qi:
            if self.rfw_in:
                wpx, nwin = 5 * self.SW + 3, N * IH * self.tpr
                raw = self.take(np.uint8, (nwin * wpx - 1) * self.qi_pix + IC)
                full = np.zeros(nwin * wpx * self.qi_pix, np.uint8)
                full[: raw.size] = raw
                self.win = full.reshape(nwin, wpx, self.qi_pix)[:, :, :IC]
                self.wsteps = self.take(F32, nwin)
            else:
                P = N * IH * IW
                raw = self.take(np.uint8, (P - 1) * self.qi_pix + IC)
                full = np.zeros(P * self.qi_pix, np.uint8)
                full[: raw.size] = raw
                self.U = full.reshape(N, IH, IW, self.qi_pix)[..., :IC]
                self.ust = self.take(F32, P * self.qi_spix).reshape(N, IH, IW, self.qi_spix)
        else:
            self.x = self.take(F32, N * IH * IW * IC).reshape(N, IH, IW, IC)
        OH, OW, OC = self.OH, self.OW, self.OC
        self.r = (self.take(F32, N * (OH >> self.rup) * (OW >> self.rup) * OC).reshape(N, OH >> self.rup, OW >> self.rup, OC)
                  if self.has_r else None)
        if self.rfw_out:
            wpx, nwo = 5 * self.rfw_out + 3, N * OH * self.rfw_wtpr
            self.wq = self.take(np.uint8, nwo * wpx * self.qo_pix).reshape(N * OH, self.rfw_wtpr, wpx, self.qo_pix)[..., :OC]
            self.ws = self.take(F32, nwo).reshape(N * OH, self.rfw_wtpr)
        elif self.has_qo:
            self.q = self.take(np.uint8, N * OH * OW * OC).reshape(N, OH, OW, OC)
            self.qs = self.take(F32, N * OH * OW).reshape(N, OH, OW)
        self.y = self.take(F32, N * OH * OW * OC).reshape(N, OH, OW, OC) if self.y_store else None
        assert self.pos == len(buf), (path, self.pos, len(buf))

    def take(self, dtype, count):
        a = np.frombuffer(self.buf, dtype, count, self.pos).copy()
        self.pos += a.nbytes
        return a


def epilogue(d, v):
    """residual (before or after the activation) and the activation of fp32 pre-activations v [N, OH, OW, OC]"""
    r = None
    if d.r is not None:
        oh, ow = np.arange(d.OH) >> d.rup, np.arange(d.OW) >> d.rup
        r = d.r[:, oh][:, :, ow]
        if d.res_pre:
            v = (v + r).astype(F32)
    if d.act == ACT_SILU:
        v = silu_gce(v)
    else:
        assert d.act == ACT_NONE, d.act
    if r is not None and not d.res_pre:
        v = (v + r).astype(F32)
    return v


def model_window_reader(d):
    """3 x 3 pad-1 conv on windows (q8_kxk_body2r with rfw_in): pre-activations [1, OH, OW, OC]"""
    assert d.N == 1 and (d.KH, d.KW, d.PH, d.PW) == (3, 3, 1, 1) and d.SH == d.SW and d.ICp == d.IC
    s, IC, OH, OW = d.SW, d.IC, d.OH, d.OW
    win = d.win.astype(np.int64)
    oh, ow = np.arange(OH), np.arange(OW)
    t, i = ow // 6, ow % 6
    v = None
    parts, mask = [], np.zeros(OH, np.int64)
    for kh in range(3):
        ih = oh * s - 1 + kh
        ok = (ih >= 0) & (ih < d.IH)
        mask |= (~ok).astype(np.int64) << kh
        wi = np.clip(ih, 0, d.IH - 1)[:, None] * d.tpr + t[None, :]  # [OH, OW]
        pat = np.stack([win[wi, (s * i + kw)[None, :]] for kw in range(3)], axis=2)  # [OH, OW, 3, IC]
        A = pat.reshape(OH, OW, 3 * IC) @ d.Wk[:, kh * 3 * IC:(kh + 1) * 3 * IC].T
        A[~ok] = 0
        D = np.where(ok[:, None], d.wsteps[wi], F32(0)).astype(F32)
        parts.append((A, D))
    v = np.broadcast_to(d.btab[mask][:, None, :], (OH, OW, d.OC)).astype(F32)
    for A, D in parts:
        us = (D[..., None] * d.sw[None, None, :]).astype(F32)
        v = fma32(A.astype(F32), us, v)
    return v[None]


def model_stem(d):
    """image stem 3x3 s2 on the u8 image (q8_stem_body2): v = fma(acc, (1/255) sw, b)"""
    X = d.ximg.astype(np.int64)
    OH, OW = d.OH, d.OW
    pat = np.stack([X[:, kh:kh + 2 * OH:2, kw:kw + 2 * OW:2, :] for kh in range(3) for kw in range(3)], axis=3)
    acc = pat.reshape(d.N, OH, OW, 36) @ d.Wk.T
    us = (F32(F32(1.0) / F32(255.0)) * d.sw).astype(F32)
    return fma32(acc.astype(F32), us, d.b)


def model_pointwise(d):
    """1x1 on per-pixel codes (q8_pw_body2s / q8_pw_epi): one segment z = fma(acc, D sw, b); 2-4 segments split-K
    f = fma(acc_s, D_s, f) from 0, z = fma(f, sw, b)"""
    U = d.U.astype(np.int64)
    if d.qi_nseg == 1:
        acc = U @ d.Wk[:, : d.IC].T
        D = d.ust[..., d.seg_slot[0]]
        return fma32(acc.astype(F32), (D[..., None] * d.sw).astype(F32), d.b)
    f = np.zeros(U.shape[:3] + (d.OC,), F32)
    for s in range(d.qi_nseg):
        k0, k1 = d.seg_k0[s], d.seg_k1[s]
        acc = U[..., k0:k1] @ d.Wk[:, k0:k1].T
        f = fma32(acc.astype(F32), d.ust[..., d.seg_slot[s]][..., None], f)
    return fma32(f, d.sw, d.b)


def model_regrid_kxk(d):
    """K x K on per-pixel codes (q8_kxk_fill + q8_kxk_body2s): tile step DT = max of the valid patch steps,
    M = min(rne(fl(s fl(fl(1 / DT) 32768))), 32767), U' = (U M + 2^14) >> 15, padding rne(-L / DT);
    z = fma(acc, DT sw, b)"""
    assert d.N == 1 and d.ICp == d.IC
    KH, KW, s, IC = d.KH, d.KW, d.SW, d.IC
    U, st = d.U[0].astype(np.int64), d.ust[0, ..., d.seg_slot[0]]
    out = np.zeros((d.OH, d.OW, d.OC), F32)
    for oh in range(d.OH):
        ih0 = oh * d.SH - d.PH
        for t in range(d.tpr):
            ow0 = 6 * t
            nt = min(6, d.OW - ow0)
            iw0, pw = ow0 * s - d.PW, (nt - 1) * s + KW
            ih = ih0 + np.arange(KH)
            iw = iw0 + np.arange(pw)
            ok = ((ih >= 0) & (ih < d.IH))[:, None] & ((iw >= 0) & (iw < d.IW))[None, :]
            ihc, iwc = np.clip(ih, 0, d.IH - 1), np.clip(iw, 0, d.IW - 1)
            sp = np.where(ok, st[ihc][:, iwc], F32(0)).astype(F32)
            DT = sp.max()
            if not DT > 0:
                DT = F32(1)
            inv = F32(F32(1) / DT)
            upad = int(np.clip(np.rint(np.float64(F32(-d.qi_floor * inv))), 0, 255))
            k15 = F32(inv * F32(32768))
            M = np.minimum(np.rint((sp * k15).astype(F32).astype(np.float64)), 32767).astype(np.int64)
            Up = (U[ihc][:, iwc] * M[..., None] + (1 << 14)) >> 15
            Up = np.where(ok[..., None], Up, upad)  # [KH, pw, IC]
            for i in range(nt):
                pat = Up[:, i * s:i * s + KW].reshape(-1)
                acc = d.Wk @ pat
                out[oh, ow0 + i] = fma32(acc.astype(F32), (DT * d.sw).astype(F32), d.b)
    return out[None]


def flush_pixels(y, L):
    mx = np.maximum(y.max(axis=-1), F32(0))
    dd, inv, oo = grid(mx, L)
    return cvt_rne_u8(fma32(y, inv[..., None], oo[..., None])), dd


def flush_windows(y, L, s, wtpr):
    """RFW windows of y [H, W, C] (q8_rfw_flush): codes [H, wtpr, WPX, C], steps [H, wtpr], written-slot mask"""
    H, W, C = y.shape
    wpx, owc = 5 * s + 3, (W - 1) // s + 1
    idx = 6 * s * np.arange(wtpr)[:, None] + np.arange(wpx)[None, :]  # column + 1
    pm = np.zeros((H, int(idx.max()) + 2), F32)
    pm[:, 1:W + 1] = np.maximum(y.max(axis=-1), F32(0))
    mw = pm[:, idx].max(axis=-1)
    dd, inv, oo = grid(mw, L)
    cols = idx - 1
    inimg = (cols >= 0) & (cols < W)
    yc = y[:, np.clip(cols, 0, W - 1)]  # [H, wtpr, wpx, C]
    q = cvt_rne_u8(fma32(yc, inv[..., None, None], oo[..., None, None]))
    q = np.where(inimg[None, :, :, None], q, cvt_rne_u8(oo)[:, :, None, None])
    jn = s * (np.minimum(6, owc - 6 * np.arange(wtpr)) - 1) + 3
    written = np.arange(wpx)[None, :] < jn[:, None]
    return q, dd, written


def check_bias_table(d):
    """bias[mask] = b + L sw (colsum minus the rows in mask), each rounded once: consistent with bias[0] = b' within
    a few fp32 ulps of the terms (catches a wrong row or sign; the outputs alone cannot, the model reads the table)"""
    L, IC = np.float64(d.qi_floor), d.IC
    rows = [d.Wk[:, kh * 3 * IC:(kh + 1) * 3 * IC].sum(axis=1) for kh in range(3)]
    lsw = np.abs(L * d.sw.astype(np.float64))
    worst = 0.0
    for m in range(8):
        drop = sum((rows[kh] for kh in range(3) if (m >> kh) & 1), np.zeros_like(rows[0]))
        exp = d.btab[0].astype(np.float64) - L * d.sw.astype(np.float64) * drop
        # each entry is one rounding of a sum whose terms are at most |b'| + |L sw| sum_kh |colsum_kh|
        scale = np.abs(d.btab[0]) + lsw * sum(np.abs(r) for r in rows) + np.abs(exp) + 1e-30
        worst = max(worst, float((np.abs(d.btab[m].astype(np.float64) - exp) / scale).max()))
    return worst <= 4 * 2.0 ** -24


def check(d, name):
    res = {}
    if d.rfw_in:
        res["bias table"] = check_bias_table(d)
    if d.rfw_in:
        kind, v = "window reader", epilogue(d, model_window_reader(d))
    elif d.img:
        kind, v = "image stem", epilogue(d, model_stem(d))
    elif d.pointwise and d.has_qi:
        kind, v = f"1x1 on codes ({d.qi_nseg} seg)", epilogue(d, model_pointwise(d))
    elif d.pointwise:
        kind, v = "1x1 on fp32 (fp32 output from the dump)", d.y
    else:
        kind, v = "K x K re-grid", epilogue(d, model_regrid_kxk(d))
    if d.y_store and v is not d.y:
        res["fp32 output"] = np.array_equal(v.view(np.uint32), d.y.view(np.uint32))
    if d.rfw_out:
        q, dd, wr = flush_windows(v[0], d.qo_floor, d.rfw_out, d.rfw_wtpr)
        wrb = np.broadcast_to(wr[None, :, :, None], q.shape)
        res["windows (written slots)"] = np.array_equal(q[wrb], d.wq[wrb])
        res["window steps"] = np.array_equal(dd.view(np.uint32), d.ws.view(np.uint32))
    elif d.has_qo:
        q, dd = flush_pixels(v, d.qo_floor)
        res["per-pixel codes"] = np.array_equal(q, d.q)
        res["per-pixel steps"] = np.array_equal(dd.view(np.uint32), d.qs.view(np.uint32))
    io = (f"{'img' if d.img else ('win' if d.rfw_in else ('codes' if d.has_qi else 'fp32'))} {d.IC}x{d.IH}x{d.IW} -> "
          f"{'win' if d.rfw_out else 'codes' if d.has_qo else 'fp32'} {d.OC}x{d.OH}x{d.OW}"
          f"{' +fp32' if d.y_store else ''}{' +res' if d.r is not None else ''} k{d.KH} s{d.SW}")
    ok = all(res.values())
    print(f"{name:6s} {kind:38s} {io:48s} {'BIT-EXACT' if ok else 'DIFFERS'}: " +
          ", ".join(f"{k} {'ok' if v else 'DIFF'}" for k, v in res.items()))
    return ok


def main():
    mode = sys.argv[1]
    if mode == "run":
        import psutil
        sys.path.insert(0, os.path.dirname(HERE))
        psutil.Process().cpu_affinity([int(sys.argv[3]) if len(sys.argv) > 3 else 12])
        from qnative import NativeModel
        from qbuild import load_image
        root = os.path.dirname(os.path.dirname(HERE))
        im = sorted(glob.glob(os.path.join(root, "datasets", "coco", "images", "val2017", "*.jpg")))[0]
        m = NativeModel(sys.argv[2], threads=1)
        m.run(load_image(im))
        print("dumped:", os.environ.get("Q8_RFW_DUMP_NODES"), "->", os.environ.get("Q8_RFW_DUMP_DIR"), "image", os.path.basename(im))
        return
    ddir = sys.argv[2]
    names = sys.argv[3].split(",") if len(sys.argv) > 3 else sorted(
        os.path.splitext(os.path.basename(p))[0] for p in glob.glob(os.path.join(ddir, "*.bin")))
    allok = True
    for nm in names:
        allok &= check(Dump(os.path.join(ddir, nm + ".bin")), nm)
    print(f"\nall layers bit-exact: {'YES' if allok else 'NO'}")


if __name__ == "__main__":
    main()
