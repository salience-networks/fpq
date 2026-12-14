"""Offline tables for the carry-sparse nested F(2,2) Winograd 3x3 body (runtime/q8_wino.h).

A 3x3 pad-1 stride-1/2 int8 conv with GPTQ codes W[oc][c][kh][kw] (|W| <= 127) is evaluated per 2 x 2 output block as
25 products per input channel in 9 accumulator classes (A00 A01 A10 A11: 4 slots, S01 S10 S12 S21: 2 slots,
S11: 1 slot). A slot's weight is the sum of the taps in its mask; its activation is a raw u8 code or a difference of
codes fed to the VNNI as (t + 128) mod 256 (carries 256 h G and the static bias -128 sum G restore the exact sum;
Lean sketch in the phase-1 report). This module builds, from the codes alone:

  class weights   per (class X, 16-channel panel): the main K4 steps (slot weights clamped to s8), then the residual
                  steps (the s8 pieces of slot weights outside [-128, 127], per 8-channel half; half-0 piece j and
                  half-1 piece j share step j: two activation offsets, one per half)
  residual offs   per residual step: the activation byte offsets (half 0, half 1) in the class rows
  obias           int32 [4][OC]: -128 x the difference slots' weight sums, per output position (y00 y01 y10 y11)
  G16             int16 [ngm][C][OC]: the distinct difference-slot weight matrices, pairs (G[j], G[j + 8]) per panel
  decode records  per carry word (block, 32-channel chunk, word): operand offset, G16 offset, sign word, rows fed

Blob layout (little endian, every section 64-byte aligned; q8_wino.h reads it through q8w_hdr_t):
  int32 hdr[64]: magic 'WCS1', version, C, OC, S, npn, NCH, ngm, c16cap, gb, cmode, NW, off_obias, off_g16, off_wd,
                 off_steps, gmax, total bytes, residual steps, 0...
  int32 steps[9][npn][4]: (byte offset of the step weights, main steps, residual steps, byte offset of the residual
                 offsets); weights [steps][16][4] int8, offsets [residual steps][2] int32; the sections are stored
                 panel-major (pn, then X: the order the body reads them)
  ... obias, G16, records int32 {opo, gb2, sidx, mix} + int16 {r0, r1, d1, 0} (24 bytes each)

    wino_tables(Q, stride) -> np.ndarray[uint8]      (Q: int8 [OC, C, 3, 3])
    wino_ok(C, OC, stride) -> bool                   (shapes the body supports)
    python wino_prep.py --from-dump <q8w_dump.bin> <out.wt>      (tables for wcs_q8w_test.c)
    python wino_prep.py <codes.npz> <weight name> <stride> <out.wt>
"""
import struct
import sys

import numpy as np

MAGIC = 0x31534357  # 'WCS1'
VERSION = 1
NCLS, NDIFF, NWORD = 9, 16, 20
NSLOTS = [4, 4, 4, 4, 2, 2, 2, 2, 1]
CL_OFF = [0, 4, 8, 12, 16, 18, 20, 22, 24]


def _tp(*t):
    return sum(1 << k for k in t)


# stride-2 slot tap masks (tap = kh * 3 + kw); stride 1 maps taps 0, 1, 2 -> 0, 2, 1 per dimension
CL_TAPS2 = [[_tp(0), _tp(1), _tp(3), _tp(4)], [_tp(2), _tp(1), _tp(5), _tp(4)], [_tp(6), _tp(7), _tp(3), _tp(4)],
            [_tp(8), _tp(7), _tp(5), _tp(4)], [_tp(0, 2), _tp(3, 5)], [_tp(0, 6), _tp(1, 7)], [_tp(2, 8), _tp(1, 7)],
            [_tp(6, 8), _tp(3, 5)], [_tp(0, 2, 6, 8)]]
CL_DIFF = [[1, 1, 1, 0]] * 4 + [[1, 0]] * 4 + [[0]]
K_CLS = [0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 5, 6, 7]
K_SLOT = [0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 0, 0, 0]
POS_CLS = [[0, 4, 5, 8], [1, 4, 6, 8], [2, 5, 7, 8], [3, 6, 7, 8]]  # y00 y01 y10 y11
GB_MAX = 4
GB_BYTES = 1536 * 1024  # group blocking 4 when the class weights (25 C OC bytes) exceed this


def cl_taps(stride):
    if stride == 2:
        return [list(r) for r in CL_TAPS2]
    pt = [0, 2, 1]
    out = []
    for row in CL_TAPS2:
        o = []
        for m in row:
            mm = 0
            for t in range(9):
                if m >> t & 1:
                    mm |= 1 << (3 * pt[t // 3] + pt[t % 3])
            o.append(mm)
        out.append(o)
    return out


def wino_ok(C, OC, stride):
    """shapes the body supports: stride 1/2, 3x3 pad 1 (checked by the caller), C % 32 == 0, OC % 16 == 0"""
    return stride in (1, 2) and C % 32 == 0 and OC % 16 == 0 and 32 <= C <= 1024 and 16 <= OC <= 1024


def _clamp8(v):
    return np.clip(v, -128, 127)


def _align(n, a=64):
    return (n + a - 1) // a * a


def wino_tables(Q, stride, gb=None, cmode=None):
    Q = np.asarray(Q)
    OC, C, KH, KW = Q.shape
    assert (KH, KW) == (3, 3) and wino_ok(C, OC, stride), (Q.shape, stride)
    assert np.abs(Q.astype(np.int32)).max() <= 127, "GPTQ codes must be in [-127, 127]"
    Wt = Q.astype(np.int32).reshape(OC, C, 9)
    taps = cl_taps(stride)
    npn, NCH = OC // 16, C // 32

    def gsum(mask):  # [OC, C]
        idx = [t for t in range(9) if mask >> t & 1]
        return Wt[:, :, idx].sum(2)

    G = [[gsum(taps[X][s]) for s in range(NSLOTS[X])] for X in range(NCLS)]
    gb = gb if gb is not None else (GB_MAX if 25 * C * OC > GB_BYTES else 1)
    cmode = cmode if cmode is not None else (0 if OC <= 128 else 1)
    # ---- class steps
    sect = []  # (X, pn, weights bytes, offsets bytes, nm, nr)
    nres_total = 0
    for X in range(NCLS):
        GX = np.concatenate(G[X], axis=1)  # [OC, KX], k = slot * C + c
        KX = GX.shape[1]
        nm = KX // 4
        main = _clamp8(GX)
        rem0 = GX - main
        p1 = _clamp8(rem0)
        r1 = rem0 - p1
        p2 = _clamp8(r1)
        r2 = r1 - p2
        p3 = _clamp8(r2)
        assert not np.any(r2 - p3), "slot weight needs more than 3 residual pieces"
        cnt = (rem0 != 0).astype(np.int32) + (r1 != 0) + (r2 != 0)  # pieces per element
        pieces = np.stack([p1, p2, p3])  # [3, OC, KX]
        for pn in range(npn):
            o0 = pn * 16
            wmain = main[o0:o0 + 16].reshape(16, nm, 4).transpose(1, 0, 2)  # [nm][16][4]
            lists = []
            for hf in range(2):
                oc = slice(o0 + 8 * hf, o0 + 8 * hf + 8)
                c4 = cnt[oc].reshape(8, nm, 4).max(axis=(0, 2))  # pieces per K4 group of the half
                k4s, ts = np.nonzero(c4[:, None] > np.arange(3)[None, :])  # k4 ascending, then piece index
                w8 = pieces[:, oc].reshape(3, 8, nm, 4)  # [piece][o][k4][b]
                lists.append((k4s, [np.ascontiguousarray(w8[t, :, k4, :]) for k4, t in zip(k4s, ts)]))
            nr = max(len(lists[0][0]), len(lists[1][0]))
            wres = np.zeros((nr, 16, 4), np.int8)
            offs = np.zeros((nr, 2), np.int32)
            for hf in range(2):
                k4s, ws = lists[hf]
                for j in range(len(k4s)):
                    wres[j, 8 * hf:8 * hf + 8] = ws[j]
                    offs[j, hf] = 4 * k4s[j]
            w = np.concatenate([wmain.astype(np.int8), wres]).reshape(-1)
            sect.append((X, pn, w.tobytes(), offs.tobytes(), nm, nr))
            nres_total += nr
    # ---- carries: distinct difference-slot masks, G16 in pair layout, static bias
    gm_mask, k_gm = [], []
    for k in range(NDIFF):
        m = taps[K_CLS[k]][K_SLOT[k]]
        if m not in gm_mask:
            gm_mask.append(m)
        k_gm.append(gm_mask.index(m))
    ngm = len(gm_mask)
    perm = np.array([(o & ~15) + 2 * (o & 7) + ((o >> 3) & 1) for o in range(OC)])
    G16 = np.zeros((ngm, C, OC), np.int16)
    for m, mask in enumerate(gm_mask):
        G16[m][:, perm] = gsum(mask).T.astype(np.int16)
    gmax = max(1, int(np.abs(G16.astype(np.int32)).max()))
    c16cap = 32767 // gmax
    bcl = np.zeros((NCLS, OC), np.int64)
    for X in range(NCLS):
        for s in range(NSLOTS[X]):
            if CL_DIFF[X][s]:
                bcl[X] += G[X][s].sum(1)
    bcl *= -128
    obias = np.stack([bcl[POS_CLS[p]].sum(0) for p in range(4)]).astype(np.int32)  # [4][OC]
    # ---- decode records
    NW = 6 * NCH * NWORD
    rec = np.zeros(NW, dtype=[("opo", "<i4"), ("gb2", "<i4"), ("sidx", "<i4"), ("mix", "<u4"), ("r0", "<i2"),
                              ("r1", "<i2"), ("d1", "<i2"), ("pad", "<i2")])
    for i in range(6):
        for q in range(NCH):
            for kk in range(NWORD):
                w = (i * NCH + q) * NWORD + kk
                k = kk if kk < 16 else 3 * (kk - 16)
                pos = [p for p in range(4) if K_CLS[k] in POS_CLS[p]]
                assert len(pos) in (1, 2)
                rec[w] = ((CL_OFF[K_CLS[k]] + 25 * i + K_SLOT[k]) * C + 32 * q, 2 * (k_gm[k] * C + 32 * q) * OC,
                          (i * NCH + q) * 16 + k, 0xFFFFFFFF if (k < 12 and k % 3 == 0) else 0, 4 * i + pos[0],
                          4 * i + pos[-1], len(pos) - 1, 0)
    # ---- assemble
    hdr_bytes = 64 * 4
    off = _align(hdr_bytes)
    off_steps = off
    off = _align(off + NCLS * npn * 16)
    parts, steps = [], np.zeros((NCLS, npn, 4), np.int32)
    # panel-major (for pn, for X): the body's loop order, so a pass reads the class weights front to back and its
    # software prefetch (q8_wino.h Q8W_PFD) runs into the next panels
    for X, pn, wb, ob, nm, nr in sorted(sect, key=lambda t: (t[1], t[0])):
        steps[X, pn] = (off, nm, nr, 0)
        parts.append((off, wb))
        off = _align(off + len(wb))
        steps[X, pn, 3] = off
        parts.append((off, ob))
        off = _align(off + len(ob))
    off_obias = off
    off = _align(off + obias.nbytes)
    off_g16 = off
    off = _align(off + G16.nbytes)
    off_wd = off
    off = _align(off + rec.nbytes)
    total = off
    assert total < 2 ** 31
    blob = np.zeros(total, np.uint8)
    hdr = np.zeros(64, np.int32)
    hdr[:19] = [MAGIC, VERSION, C, OC, stride, npn, NCH, ngm, c16cap, gb, cmode, NW, off_obias, off_g16, off_wd,
                off_steps, gmax, total, nres_total]
    blob[:hdr_bytes] = np.frombuffer(hdr.tobytes(), np.uint8)
    blob[off_steps:off_steps + steps.nbytes] = np.frombuffer(steps.tobytes(), np.uint8)
    for o, b in parts:
        blob[o:o + len(b)] = np.frombuffer(b, np.uint8)
    blob[off_obias:off_obias + obias.nbytes] = np.frombuffer(obias.tobytes(), np.uint8)
    blob[off_g16:off_g16 + G16.nbytes] = np.frombuffer(G16.tobytes(), np.uint8)
    blob[off_wd:off_wd + rec.nbytes] = np.frombuffer(rec.tobytes(), np.uint8)
    return blob


def header(blob):
    h = np.frombuffer(np.asarray(blob, np.uint8)[:256].tobytes(), np.int32)
    keys = ["magic", "version", "C", "OC", "S", "npn", "NCH", "ngm", "c16cap", "gb", "cmode", "NW", "off_obias",
            "off_g16", "off_wd", "off_steps", "gmax", "total", "nres"]
    return dict(zip(keys, (int(v) for v in h[:len(keys)])))


def _from_dump(path):
    with open(path, "rb") as f:
        assert f.read(4) == b"WCS2", path
        hd = struct.unpack("<16i", f.read(64))
        H, W, C, OC, S = hd[:5]
        f.read(8)
        f.seek(H * W * C + H * W * 4, 1)
        Q = np.frombuffer(f.read(OC * C * 9), np.int8).reshape(OC, C, 3, 3)
    return Q, S


def main():
    if sys.argv[1] == "--from-dump":
        Q, S = _from_dump(sys.argv[2])
        out = sys.argv[3]
    else:
        z = np.load(sys.argv[1])
        Q, S, out = z[sys.argv[2] + "__Q"], int(sys.argv[3]), sys.argv[4]
    blob = wino_tables(Q, S)
    blob.tofile(out)
    h = header(blob)
    print(f"{out}: C {h['C']} OC {h['OC']} s{h['S']}, {h['total'] / 2 ** 20:.2f} MiB, groups per pass {h['gb']}, "
          f"carries {'lists' if h['cmode'] else 'buckets'}, {h['nres']} residual steps, c16cap {h['c16cap']}")


if __name__ == "__main__":
    main()
