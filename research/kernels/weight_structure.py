"""Exact structure in the int8 weight codes that could remove MACs without changing any output:
dead output channels (all-zero rows), unused input channels (all-zero columns across every output),
all-zero VNNI blocks (4 consecutive K x 16 outputs), duplicate rows, and the overall zero fraction."""
import sys

import numpy as np

z = np.load(sys.argv[1])
tot_mac_w = tot_zero = 0
rows = []
for k in z.keys():
    if not k.endswith("__Q"):
        continue
    w = z[k]
    if w.ndim != 4:
        continue
    oc, ic, kh, kw = w.shape
    if ic == 1:  # depthwise: fp32 in the engine
        continue
    w2 = w.reshape(oc, ic, kh * kw)
    dead_out = int(np.sum(np.all(w2 == 0, axis=(1, 2))))
    unused_in = int(np.sum(np.all(w2 == 0, axis=(0, 2))))
    # K order in the engine: (kh, kw, ic) for K x K, ic for 1x1; blocks of 4 K x 16 outputs
    wk = w.transpose(0, 2, 3, 1).reshape(oc, -1)
    K = wk.shape[1]
    Kp = (K + 3) // 4 * 4
    ocp = (oc + 15) // 16 * 16
    wp = np.zeros((ocp, Kp), np.int8)
    wp[:oc, :K] = wk
    blocks = wp.reshape(ocp // 16, 16, Kp // 4, 4)
    zero_blocks = int(np.sum(np.all(blocks == 0, axis=(1, 3))))
    nblocks = (ocp // 16) * (Kp // 4)
    dup = oc - len({row.tobytes() for row in wk})
    zfrac = float(np.mean(wk == 0))
    tot_mac_w += wk.size
    tot_zero += int(np.sum(wk == 0))
    rows.append((k[:-3], oc, ic, kh, dead_out, unused_in, zero_blocks, nblocks, dup, zfrac))
print(f"{'layer':40s} {'OC':>4s} {'IC':>4s} {'k':>2s} {'deadOC':>6s} {'unusedIC':>8s} {'0blk':>6s} {'blocks':>7s} {'dupOC':>5s} {'zero%':>6s}")
for r in rows:
    if r[4] or r[5] or r[6] or r[8] or r[9] > 0.1:
        print(f"{r[0][:40]:40s} {r[1]:4d} {r[2]:4d} {r[3]:2d} {r[4]:6d} {r[5]:8d} {r[6]:6d} {r[7]:7d} {r[8]:5d} {100 * r[9]:6.2f}")
print(f"layers: {len(rows)}; weights zero overall: {100 * tot_zero / tot_mac_w:.2f}%")
print(f"dead output channels: {sum(r[4] for r in rows)}; unused input channels: {sum(r[5] for r in rows)}; "
      f"zero VNNI blocks: {sum(r[6] for r in rows)} of {sum(r[7] for r in rows)}; duplicate rows: {sum(r[8] for r in rows)}")
