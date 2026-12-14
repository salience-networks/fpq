"""Two-level carry-sparse Winograd for stride-1 3x3 convs: candidate decompositions measured on dumped real layers
(wcs_dump2.py: COCO activation codes on their per-pixel grids, GPTQ weights).

Nested family (4 x 4 output blocks). 1-D, 4 outputs of a 3-tap filter g: zero-pad g to 4 taps, outer F(2,2)
{0, 1, inf} over output pairs and tap pairs G0 = (g0, g1), G1 = (g2, 0), S = G0 + G1 = (g0 + g2, g1), on the input
blocks D0 = x0..2, D1 = x2..4, D2 = x4..6:  Y0 = G0*(D0 - D1) + S*D1,  Y1 = S*D1 + G1*(D2 - D1)  (outer slots M1, M2,
M3). Each block product * is the inner F(2,2) (filter (a, b) on (e0, e1, e2): a (e0 - e1), (a + b) e1, b (e2 - e1);
3 products) or direct (4 products; 2 for G1, whose second tap is 0). 2-D: the outer F(2,2) in both dimensions (9
outer slots), per outer slot the inner algorithm per dimension with the fewest products whose operands have order
<= the budget (order = log2 of the number of codes in the operand: raw 0, first differences 1, mixed second
differences 2, ...):  budget 2 (operands of <= 4 codes, as now): 81 products per 4 x 4 block;  budget 3: 67;
budget 4: 64 (inner F(2,2) everywhere: the tensor square of the 8-product 1-D form, with M3 direct).
Current algorithm (q8_wino.h): 2 x 2 blocks, 1-D (x0 - x1) g0, x1 (g0 + g1), (x2 - x1) g1, x2 g2, x3 g2 squared:
25 products per 2 x 2 block (100 per 4 x 4).
F(2,3) family (2 x 2 blocks, the current 2-row grid): {0, 1, -1, inf} with the output doubled (no 1/2):
(x0 - x2) g0 -> 2 y0, (x1 + x2)(g0 + g1 + g2) -> y0 + y1, (x2 - x1)(g0 - g1 + g2) -> y0 - y1, (x1 - x3) g2 -> -2 y1;
2-D 16 products (4 y); every operand has 4 codes; one is a 4-code SUM (needs an offset window), six are (a + b) -
(c + d). W23 x cur: F(2,3) rows, current columns: 20 products.

Measured per layer (stride 1 only):
  * carries: an operand t is fed as (t - c) mod 256 with the window [c, c + 255]: differences (codes sum to 0)
    c = -128; raw codes c = 0 (never carry); sums of s codes: policy 0: c = 0; policy z: c = s upad_T - 128 (centred
    on the tile's zero point); policy b: c = s upad_T + delta, delta per (layer, slot) the best static offset. Carry
    h = floor((t - c) / 256) != 0. Counted per slot (a carry costs one int16 row add per slot it feeds), per (block,
    channel), on the scheme's own tile grid (2 x 2 schemes: 2 x 6 tiles; 4 x 4: 4 x 4 tiles);
  * weights: slot weight = signed sum of the taps in its mask, s8 main part + s8 residual pieces, residual steps per
    (class, 16-channel panel) exactly as wino_prep.py counts them (8-channel halves paired);
  * projected class-GEMM multiply-adds (main + residual steps) per output pixel, vs direct and vs the current one;
  * output codes: the layer (exact integer accumulators, epilogue z = sw (L colsum + D_T acc) + b, SiLU, residual,
    per-pixel output grid) on 1 x 6, 2 x 6, 4 x 4 and 4 x 8 tile grids vs the per-pixel-code reference (float64).
Every scheme's identity (sum over slots of coef x operand x weight == scale x the convolution) is checked.

    toolchain/py/Scripts/python.exe research/kernels/wcs4_stats.py [-q] <dump.bin> [<dump.bin> ...]
    (-q: skip the output-code part)
"""
import math
import struct
import sys
from itertools import product

import numpy as np

# ------------------------------------------------------------------------------------------ schemes
# a 1-D slot: (operand {input index: coef}, weight {tap: coef}, outputs {output: coef})


def _add(a, b, s=1):
    r = dict(a)
    for k, v in b.items():
        r[k] = r.get(k, 0) + s * v
        if r[k] == 0:
            del r[k]
    return r


def _x(*idx):
    return {i: 1 for i in idx}


def _o(*idx):
    return {i: 1 for i in idx}


CUR1 = [({0: 1, 1: -1}, {0: 1}, _o(0)), ({1: 1}, {0: 1, 1: 1}, _o(0, 1)), ({2: 1, 1: -1}, {1: 1}, _o(1)),
        ({2: 1}, {2: 1}, _o(0)), ({3: 1}, {2: 1}, _o(1))]
W23 = [({0: 1, 2: -1}, {0: 1}, {0: 2}), ({1: 1, 2: 1}, {0: 1, 1: 1, 2: 1}, {0: 1, 1: 1}),
       ({2: 1, 1: -1}, {0: 1, 1: -1, 2: 1}, {0: 1, 1: -1}), ({1: 1, 3: -1}, {2: 1}, {1: -2})]

# outer slots: (block operand [e0, e1, e2], filter (fa, fb), outputs (o0, o1))
OUTER = {
    1: ([_add(_x(0), _x(2), -1), _add(_x(1), _x(3), -1), _add(_x(2), _x(4), -1)], ({0: 1}, {1: 1}), (_o(0), _o(1))),
    2: ([_x(2), _x(3), _x(4)], ({0: 1, 2: 1}, {1: 1}), (_o(0, 2), _o(1, 3))),
    3: ([_add(_x(4), _x(2), -1), _add(_x(5), _x(3), -1), _add(_x(6), _x(4), -1)], ({2: 1}, {}), (_o(2), _o(3))),
}


def inner(a, kind):
    """1-D slots of outer slot a with the inner algorithm kind ('F' or 'D')"""
    (e0, e1, e2), (fa, fb), (o0, o1) = OUTER[a]
    if kind == "F":
        sl = [(_add(e0, e1, -1), fa, o0), (e1, _add(fa, fb), _add(o0, o1)), (_add(e2, e1, -1), fb, o1)]
    else:
        sl = [(e0, fa, o0), (e1, fb, o0), (e1, fa, o1), (e2, fb, o1)]
    return [s for s in sl if s[1]]


def order(op):
    return int(round(math.log2(len(op))))


def tensor(rs, cs):
    out = []
    for (opr, wr, orr), (opc, wc, oc) in product(rs, cs):
        op = {(i, j): a * b for i, a in opr.items() for j, b in opc.items()}
        w = {(i, j): a * b for i, a in wr.items() for j, b in wc.items()}
        o = {(i, j): a * b for i, a in orr.items() for j, b in oc.items()}
        out.append((op, w, o))
    return out


def nested2d(budget):
    slots, choice = [], {}
    for a, b in product((1, 2, 3), (1, 2, 3)):
        best = None
        for kr, kc in product("FD", "FD"):
            s = tensor(inner(a, kr), inner(b, kc))
            mo = max(order(op) for op, _, _ in s)
            if mo <= budget and (best is None or len(s) < len(best[0]) or (len(s) == len(best[0]) and mo < best[2])):
                best = (s, kr + kc, mo)
        slots += best[0]
        choice[(a, b)] = best[1]
    return slots, choice


def verify(slots, n_out, n_in, scale):
    T = np.zeros((n_out, n_out, n_in, n_in, 3, 3), np.int64)
    for op, w, o in slots:
        for (i, j), oc in o.items():
            for (r, c), a in op.items():
                for (p, q), b in w.items():
                    T[i, j, r, c, p, q] += oc * a * b
    R = np.zeros_like(T)
    for i, j, p, q in product(range(n_out), range(n_out), range(3), range(3)):
        R[i, j, i + p, j + q, p, q] = scale
    return np.array_equal(T, R)


def classes(slots):
    cl = {}
    for k, (_, _, o) in enumerate(slots):
        cl.setdefault(tuple(sorted(o.items())), []).append(k)
    return list(cl.values())


def schemes():
    out = {"cur 2x2 (25)": (tensor(CUR1, CUR1), 2, 1)}
    for bud in (2, 3, 4):
        s, _ = nested2d(bud)
        out[f"nest4 b{bud} ({len(s)})"] = (s, 4, 1)
    out["W23 2x2 (16)"] = (tensor(W23, W23), 2, 4)
    out["W23xcur 2x2 (20)"] = (tensor(W23, CUR1), 2, 2)
    return out


# ------------------------------------------------------------------------------------------ layer data
def load(path):
    b = open(path, "rb").read()
    assert b[:4] == b"WCS2", path
    H, W, C, OC, S, OH, OW, act, res_pre, has_res, rup, needs, has_q8o, nseg, _, _ = struct.unpack("<16i", b[4:68])
    Lin, Lout = struct.unpack("<2f", b[68:76])
    off = 76
    U = np.frombuffer(b, np.uint8, H * W * C, off).reshape(H, W, C)
    off += H * W * C
    D = np.frombuffer(b, np.float32, H * W, off).reshape(H, W)
    off += 4 * H * W
    Wq = np.frombuffer(b, np.int8, OC * C * 9, off).reshape(OC, C, 3, 3)
    off += OC * C * 9
    sw = np.frombuffer(b, np.float32, OC, off)
    off += 4 * OC
    bias = np.frombuffer(b, np.float32, OC, off)
    off += 4 * OC
    R = None
    if has_res:
        n = (len(b) - off) // 4
        R = np.frombuffer(b, np.float32, n, off)
        R = R.reshape(OH, OW, OC) if n == OH * OW * OC else R.reshape(OH // 2, OW // 2, OC).repeat(2, 0).repeat(2, 1)
    return dict(H=H, W=W, C=C, OC=OC, S=S, OH=OH, OW=OW, act=act, res_pre=res_pre, R=R, Lin=np.float32(Lin),
                Lout=np.float32(Lout), U=U, D=D, Wq=Wq, sw=sw, bias=bias, has_q8o=has_q8o)


def tile_patches(L, TR, TC, PR, PC):
    """per tile (TR x TC outputs, stride 1, pad 1): the PR x PC input patch from (r0 - 1, c0 - 1) re-gridded to the
    tile step (q8w_fill arithmetic). -> codes [nti, ntj, PR, PC, C] uint8, D_T [nti, ntj] float32, upad [nti, ntj]"""
    U, D, H, W, C, OH, OW = L["U"], L["D"], L["H"], L["W"], L["C"], L["OH"], L["OW"]
    nti, ntj = -(-OH // TR), -(-OW // TC)
    out = np.empty((nti, ntj, PR, PC, C), np.uint8)
    DT = np.empty((nti, ntj), np.float32)
    UP = np.empty((nti, ntj), np.int32)
    k32 = np.float32(32768.0)
    for ti in range(nti):
        r0 = ti * TR
        for tj in range(ntj):
            c0 = tj * TC
            ra, rb = max(r0 - 1, 0), min(min(r0 + TR, OH) + 1, H)  # receptive field of the valid outputs
            ca, cb = max(c0 - 1, 0), min(min(c0 + TC, OW) + 1, W)
            dt = D[ra:rb, ca:cb].max()
            dt = np.float32(dt) if dt > 0 else np.float32(1.0)
            inv = np.float32(1.0) / dt
            upad = int(np.clip(np.rint(np.float32(-L["Lin"]) * inv), 0, 255))
            k15 = np.float32(inv * k32)
            blk = np.full((PR, PC, C), upad, np.uint8)
            pr0, pr1 = max(0, -(r0 - 1)), min(PR, rb - (r0 - 1))
            pc0, pc1 = max(0, -(c0 - 1)), min(PC, cb - (c0 - 1))
            if pr1 > pr0 and pc1 > pc0:
                rr = slice(r0 - 1 + pr0, r0 - 1 + pr1)
                cc = slice(c0 - 1 + pc0, c0 - 1 + pc1)
                M = np.minimum(np.rint(D[rr, cc] * k15), 32767).astype(np.int32)
                blk[pr0:pr1, pc0:pc1] = ((U[rr, cc].astype(np.int32) * M[:, :, None] + 16384) >> 15).astype(np.uint8)
            out[ti, tj] = blk
            DT[ti, tj] = dt
            UP[ti, tj] = upad
    return out, DT, UP


def grid_blocks(L, bsz):
    """full bsz x bsz output blocks of the scheme's tile grid: patches [nb, bsz + 2 (+1), .., C] int16, upad [nb]"""
    if bsz == 2:
        pt, _, up = tile_patches(L, 2, 6, 4, 8)
        nti, ntj = pt.shape[:2]
        bl, ub = [], []
        for k in range(3):
            ok = (np.arange(ntj) * 6 + 2 * k + 2) <= L["OW"]
            bl.append(pt[:, ok, :, 2 * k:2 * k + 4])
            ub.append(np.broadcast_to(up[:, ok], (nti, int(ok.sum()))))
        okr = (np.arange(nti) * 2 + 2) <= L["OH"]
        blocks = np.concatenate([b[okr].reshape(-1, 4, 4, L["C"]) for b in bl])
        upad = np.concatenate([u[okr].reshape(-1) for u in ub])
    else:
        assert L["OH"] % 4 == 0 and L["OW"] % 4 == 0
        pt, _, up = tile_patches(L, 4, 4, 6, 6)
        blocks = pt.reshape(-1, 6, 6, L["C"])
        upad = up.reshape(-1)
    return blocks.astype(np.int16), upad


# ------------------------------------------------------------------------------------------ carries
def operand_values(blocks, op):
    v = None
    for (r, c), a in op.items():
        t = blocks[:, r, c, :].astype(np.int32)
        v = a * t if v is None else v + a * t
    return v


def best_window(v):
    """the static offset delta minimising P(v - delta outside [0, 255]) (v: values relative to s upad_T)"""
    lo, hi = int(v.min()), int(v.max())
    hist = np.bincount((v - lo).reshape(-1), minlength=hi - lo + 1)
    cs = np.concatenate([[0], np.cumsum(hist)])
    n = hist.size
    if n <= 256:
        return lo
    inside = cs[256:] - cs[:n - 255]
    return lo + int(np.argmax(inside))


def carry_stats(blocks, upad, slots, policy):
    """per slot: P(h != 0), P(|h| >= 2), mean |h|"""
    cache = {}
    res = []
    for op, w, o in slots:
        key = tuple(sorted(op.items()))
        if key not in cache:
            s = sum(op.values())
            if len(op) == 1:
                cache[key] = (0.0, 0.0, 0.0)
            else:
                v = operand_values(blocks, op)
                if s == 0:
                    c = -128
                elif policy == "0":
                    c = 0
                else:
                    zp = (s * upad.astype(np.int32))[:, None]
                    v = v - zp
                    c = -128 if policy == "z" else best_window(v)
                h = np.floor_divide(v - c, 256)
                ah = np.abs(h)
                cache[key] = (float((ah > 0).mean()), float((ah > 1).mean()), float(ah.mean()))
        res.append(cache[key])
    return np.array(res)


# ------------------------------------------------------------------------------------------ weights
def _pieces(G):
    rem = G - np.clip(G, -128, 127)
    cnt = np.zeros(G.shape, np.int32)
    while np.any(rem):
        cnt += rem != 0
        rem = rem - np.clip(rem, -128, 127)
    return cnt


def weight_steps(Wq, slots):
    """(main steps, residual steps, max |G|, fraction of |G| > 127) summed over classes and 16-channel panels"""
    OC, C = Wq.shape[:2]
    Wt = Wq.astype(np.int32)
    npn = OC // 16
    main = res = 0
    maxabs = 0
    nbig = ntot = 0
    for cl in classes(slots):
        GX = []
        for k in cl:
            G = sum(a * Wt[:, :, p, q] for (p, q), a in slots[k][1].items())
            GX.append(G)
            maxabs = max(maxabs, int(np.abs(G).max()))
            nbig += int((np.abs(G) > 127).sum())
            ntot += G.size
        GX = np.concatenate(GX, axis=1)
        nm = GX.shape[1] // 4
        cnt = _pieces(GX)
        for pn in range(npn):
            nr = 0
            for hf in range(2):
                c4 = cnt[pn * 16 + 8 * hf:pn * 16 + 8 * hf + 8].reshape(8, nm, 4).max(axis=(0, 2))
                nr = max(nr, int(c4.sum()))
            main += nm
            res += nr
    return main, res, maxabs, nbig / ntot


# ------------------------------------------------------------------------------------------ output codes
def act_res(L, z):
    y = z / (1.0 + np.exp(-z)) if L["act"] != 0 else z
    if L["R"] is not None:
        y = y + L["R"].astype(np.float64)
    return y


def out_codes(L, y):
    m = np.maximum(y.max(-1), 0.0)
    Dq = (m - np.float64(L["Lout"])) / 255.0
    return np.clip(np.rint((y - np.float64(L["Lout"])) / Dq[..., None]), 0, 255).astype(np.int32)


def conv_ref(L):
    H, W, C, OH, OW = L["H"], L["W"], L["C"], L["OH"], L["OW"]
    X = np.zeros((H + 2, W + 2, C))
    X[1:-1, 1:-1] = np.float64(L["Lin"]) + L["D"].astype(np.float64)[:, :, None] * L["U"]
    Wm = L["Wq"].astype(np.float64).transpose(2, 3, 1, 0).reshape(9 * C, -1)
    z = np.empty((OH, OW, L["OC"]))
    for r in range(OH):
        cols = np.stack([X[r + a, b:b + OW] for a in range(3) for b in range(3)], 1).reshape(OW, 9 * C)
        z[r] = cols @ Wm
    return z * L["sw"].astype(np.float64) + L["bias"].astype(np.float64)


def conv_grid(L, TR, TC):
    C, OH, OW, OC = L["C"], L["OH"], L["OW"], L["OC"]
    pt, DT, _ = tile_patches(L, TR, TC, TR + 2, TC + 2)
    Wm = L["Wq"].astype(np.float64).transpose(2, 3, 1, 0).reshape(9 * C, OC)
    colsum = L["Wq"].astype(np.float64).sum(axis=(1, 2, 3))
    z = np.empty((OH, OW, OC))
    ntj = pt.shape[1]
    for ti in range(pt.shape[0]):
        P = pt[ti].astype(np.float64)
        cols = np.stack([P[:, a:a + TR, b:b + TC] for a in range(3) for b in range(3)], 3)  # [ntj, TR, TC, 9, C]
        acc = (cols.reshape(-1, 9 * C) @ Wm).reshape(ntj, TR, TC, OC)
        zz = (np.float64(L["Lin"]) * colsum + DT[ti].astype(np.float64)[:, None, None, None] * acc) * \
            L["sw"].astype(np.float64) + L["bias"].astype(np.float64)
        zz = zz.transpose(1, 0, 2, 3).reshape(TR, ntj * TC, OC)
        r0 = ti * TR
        nr = min(TR, OH - r0)
        z[r0:r0 + nr] = zz[:nr, :OW]
    return z


# ------------------------------------------------------------------------------------------ main
def main():
    args = [a for a in sys.argv[1:] if not a.startswith("-")]
    quick = "-q" in sys.argv
    SCH = schemes()
    print("schemes:")
    for name, (s, bsz, scale) in SCH.items():
        ok = verify(s, bsz, bsz + 3, scale)
        nterm = {}
        for op, _, _ in s:
            k = (len(op), sum(op.values()))
            nterm[k] = nterm.get(k, 0) + 1
        mw = max(len(w) for _, w, _ in s)
        print(f"  {name:18s} {len(s):3d} products per {bsz}x{bsz} block = {len(s) / bsz ** 2:5.3f} per output, "
              f"{len(classes(s)):2d} classes, max taps per weight {mw}, operands (codes, coef sum): "
              + ", ".join(f"{k}: {v}" for k, v in sorted(nterm.items())) + f"   identity {'OK' if ok else 'FAILED'}")
        assert ok
    for bud in (2, 3, 4):
        print(f"  nest4 b{bud}: inner (row, col) per outer slot:", nested2d(bud)[1])
    tot = {}
    for path in args:
        L = load(path)
        if L["S"] != 1:
            print(f"\n{path}: stride {L['S']}, skipped")
            continue
        C, OC = L["C"], L["OC"]
        print(f"\n{path}\n  {C}x{L['H']}x{L['W']} -> {OC}x{L['OH']}x{L['OW']}, act {L['act']}, "
              f"res {L['R'] is not None}")
        dmain = 9 * C // 4 * (OC // 16)
        base = None
        gb = {2: grid_blocks(L, 2), 4: grid_blocks(L, 4)}
        for name, (s, bsz, scale) in SCH.items():
            blocks, upad = gb[bsz]
            m, r, mx, fbig = weight_steps(L["Wq"], s)
            per_px = (m + r) / bsz ** 2
            if base is None:
                base = per_px
            has_sum = any(len(op) > 1 and sum(op.values()) != 0 for op, _, _ in s)
            for pol in (("0", "z", "b") if has_sum else ("-",)):
                st = carry_stats(blocks, upad, s, pol)
                cb = st[:, 0].sum()
                pn = f"{name} [{pol}]" if has_sum else name
                print(f"  {pn:22s} carries per (block, ch) {cb:7.3f}, per (output, ch) {cb / bsz ** 2:6.4f}, per "
                      f"product {cb / len(s):6.4f}; |h|>=2 per (block, ch) {st[:, 1].sum():6.3f}  [{len(blocks)} blocks]")
                tot.setdefault(pn, []).append((cb / len(s), cb / bsz ** 2))
            print(f"  {'':22s} weights: max |G| {mx:4d}, {100 * fbig:5.2f}% of |G| > 127, residual steps {r / m:6.3f} of "
                  f"main; class-GEMM MACs per output {per_px / dmain:6.4f} of direct, {per_px / base:6.4f} of current")
            tot.setdefault(name + " gemm", []).append(per_px / base)
            by = {}
            for (op, _, _), v in zip(s, carry_stats(blocks, upad, s, "z")):
                if len(op) > 1:
                    ext = max(max(i for i, _ in op) - min(i for i, _ in op),
                              max(j for _, j in op) - min(j for _, j in op))
                    k = (len(op), sum(op.values()), ext)
                    a = by.setdefault(k, [0, 0.0])
                    a[0] += 1
                    a[1] += v[0]
            print(f"  {'':22s} P(carry) by operand (codes, coef sum, extent): " +
                  ", ".join(f"({k[0]},{k[1]},{k[2]}): {v[1] / v[0]:.4f} x{v[0]}" for k, v in sorted(by.items())))
        if quick:
            continue
        yr = act_res(L, conv_ref(L))
        cr = out_codes(L, yr)
        dref = (np.maximum(yr.max(-1), 0.0) - np.float64(L["Lout"])) / 255.0
        res = {}
        for TR, TC in ((1, 6), (2, 6), (4, 4), (4, 8)):
            yg = act_res(L, conv_grid(L, TR, TC))
            c = out_codes(L, yg)
            res[(TR, TC)] = c
            d = c != cr
            rms = float(np.sqrt((((yg - yr) / dref[..., None]) ** 2).mean()))
            print(f"  output codes on {TR}x{TC} tiles vs per-pixel codes: {100 * d.mean():6.3f}% differ "
                  f"(|diff| >= 2: {100 * (np.abs(c - cr) >= 2).mean():.4f}%); rms error of y {rms:.4f} output steps")
            tot.setdefault(f"codes {TR}x{TC} (differ, rms)", []).append((d.mean(), rms))
        for g in ((4, 4), (4, 8)):
            d = res[g] != res[(2, 6)]
            print(f"  output codes {g[0]}x{g[1]} vs 2x6 tiles: {100 * d.mean():6.3f}% differ")
    if len(args) > 1:
        print("\nmeans over layers:")
        for k, v in tot.items():
            a = np.array(v)
            print(f"  {k:28s} " + "  ".join(f"{x:.4f}" for x in a.mean(0).reshape(-1)) + f"   (n={len(a)})")


if __name__ == "__main__":
    main()
