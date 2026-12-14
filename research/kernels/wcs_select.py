"""Which 3x3 int8 convs of YOLO26m / YOLO26s should run the carry-sparse Winograd body (runtime/q8_wino.h).

Selection rule (measured shapes only):
  1. the body supports the layer: 3x3, pad 1, groups 1, stride 1 or 2, C % 32 == 0, OC % 16 == 0, C, OC <= 1024
     (wino_prep.wino_ok), and its input is a one-segment quantize-once shadow (codegen: "q8i" with one segment);
  2. its exact shape class (stride, C, OC, OH, OW, fused residual) was measured with the production bodies
     (research/kernels/wcs_q8w_test.c: q8_conv vs q8w_conv, per-layer tasks, 1 thread pinned to CPU 11, real COCO codes);
  3. the class's speedup is >= MIN_SPEEDUP both warm (min-time ratio) and cold (L3 evicted before every run: tables,
     weights and input from DRAM; the smaller of the min-time and median-time ratios). The L3 scenario (L2 evicted,
     tables warm in L3) is reported, and selectable with --scenario l3 (optimistic: model + tables stay in L3).
Layers whose shape was not measured stay direct (conservative), whatever their neighbours suggest.

  toolchain/py/Scripts/python.exe research/kernels/wcs_select.py [--scenario cold|l3] [-v]
      (reads artifacts/qnative/yolo26{m,s}_q8gptq_r12u/*.ir.txt; prints the qualifying layers and the 1-thread saving)
  from wcs_select import decide          # stage B: decide(stride, C, OC, OH, OW, res) -> bool

Measurements (2026-12-12, image 000000009914; times in us of the per-layer tasks): wcs_q8w_test.exe -n -r 15 (warm),
-n -r 11 -f 96 (cold), -n -r 11 -f 4 (L3), interleaved, on dumps from wcs_dump2.py, tables from wino_prep.py.
Every measured layer is also bit-exact against the direct 2-row reference (541 checks, see wcs_q8w_test.c).
A second image (000000010092, 7 layers) gives the same picture (cold: m silu_21 1.33, silu_11 1.18, silu_79 1.18,
silu_24 1.10, add_4 1.01, s silu_21 1.02, s silu_11 1.15).
"""
import glob
import os
import re
import sys

MIN_SPEEDUP = 1.05
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")).replace("\\", "/")
NET_MS = {"m": 128.0, "s": 43.7}  # network time at 1 thread (FPQ r12)

# (model, layer): stride, C, OC, OH, OW, residual, warm min-ratio, warm median-ratio, L3 min-ratio, cold min-ratio,
#                 cold median-ratio, direct warm us, winograd warm us, direct cold us, winograd cold us
MEASURED = {
    ('m', 'silu_21'): (2, 512, 512, 40, 40, 0, 1.239, 1.166, 1.230, 1.178, 1.176, 12557.9, 10136.4, 12636.4, 10723.2),
    ('m', 'silu_31'): (2, 512, 512, 20, 20, 0, 1.224, 1.153, 1.230, 1.041, 1.029, 3561.8, 2910.9, 3682.6, 3538.4),
    ('m', 'silu_11'): (2, 256, 256, 80, 80, 0, 1.194, 1.193, 1.196, 1.170, 1.161, 12638.0, 10585.0, 12859.5, 10993.1),
    ('m', 'silu_63'): (2, 256, 256, 40, 40, 0, 1.276, 1.274, 1.277, 1.230, 1.209, 3138.4, 2458.9, 3260.7, 2651.9),
    ('m', 'add_18'): (1, 128, 256, 20, 20, 1, 1.172, 1.167, 1.158, 1.005, 0.990, 452.8, 386.4, 503.4, 501.0),
    ('m', 'silu_75'): (1, 256, 128, 20, 20, 0, 1.215, 1.230, 1.214, 1.118, 1.093, 442.0, 363.9, 482.7, 431.9),
    ('m', 'silu_81'): (1, 512, 64, 40, 40, 0, 1.189, 1.183, 1.174, 1.124, 1.121, 1577.6, 1327.0, 1650.6, 1468.9),
    ('m', 'silu_83'): (1, 512, 64, 20, 20, 0, 1.165, 1.155, 1.151, 1.010, 1.002, 448.0, 384.7, 482.7, 477.7),
    ('m', 'silu_79'): (1, 256, 64, 80, 80, 0, 1.182, 1.189, 1.187, 1.181, 1.174, 3158.4, 2672.1, 3283.5, 2779.3),
    ('m', 'silu_24'): (1, 128, 128, 40, 40, 0, 1.159, 1.156, 1.152, 1.108, 1.083, 802.3, 692.0, 836.2, 755.0),
    ('m', 'add_4'): (1, 128, 128, 40, 40, 1, 1.098, 1.104, 1.089, 1.026, 1.015, 812.7, 740.2, 889.2, 866.8),
    ('m', 'add_6'): (1, 128, 128, 20, 20, 1, 1.105, 1.084, 1.096, 0.972, 0.955, 230.7, 208.7, 266.6, 274.2),
    ('m', 'silu_34'): (1, 128, 128, 20, 20, 0, 1.144, 1.116, 1.134, 1.058, 1.014, 228.5, 199.7, 253.9, 239.9),
    ('m', 'silu_1'): (2, 64, 128, 160, 160, 0, 1.090, 1.132, 1.094, 1.078, 1.079, 6664.4, 6112.7, 6773.7, 6285.4),
    ('m', 'add_2'): (1, 64, 64, 80, 80, 1, 0.960, 0.959, 0.925, 0.956, 0.942, 877.0, 913.1, 984.6, 1029.9),
    ('m', 'silu_14'): (1, 64, 64, 80, 80, 0, 1.054, 1.054, 1.023, 1.034, 1.046, 864.9, 820.6, 905.9, 876.0),
    ('m', 'silu_80'): (1, 64, 64, 80, 80, 0, 1.077, 1.073, 1.045, 1.044, 1.049, 865.5, 803.4, 905.1, 867.3),
    ('m', 'silu_84'): (1, 64, 64, 20, 20, 0, 1.057, 1.051, 1.011, 0.882, 0.864, 61.2, 57.9, 74.3, 84.2),
    ('m', 'silu_4'): (1, 32, 32, 160, 160, 0, 0.976, 0.973, 0.923, 0.968, 0.963, 965.8, 989.1, 1003.4, 1036.7),
    ('s', 'silu_21'): (2, 256, 512, 20, 20, 0, 1.182, 1.181, 1.167, 0.979, 0.976, 1783.9, 1509.8, 1866.5, 1905.6),
    ('s', 'silu_11'): (2, 256, 256, 40, 40, 0, 1.193, 1.196, 1.194, 1.115, 1.082, 3151.9, 2641.3, 3244.5, 2910.3),
    ('s', 'silu_63'): (2, 256, 256, 20, 20, 0, 1.229, 1.224, 1.220, 1.073, 1.039, 884.0, 719.2, 945.6, 881.4),
    ('s', 'add_16'): (1, 128, 256, 20, 20, 1, 1.170, 1.165, 1.150, 1.010, 0.998, 454.3, 388.3, 503.3, 498.2),
    ('s', 'silu_65'): (1, 256, 128, 20, 20, 0, 1.219, 1.221, 1.210, 1.072, 1.083, 445.7, 365.5, 475.1, 443.1),
    ('s', 'silu_24'): (1, 128, 128, 20, 20, 0, 1.137, 1.114, 1.122, 0.959, 0.933, 227.7, 200.2, 252.9, 263.6),
    ('s', 'silu_53'): (2, 128, 128, 40, 40, 0, 1.203, 1.202, 1.194, 1.135, 1.128, 806.7, 670.3, 866.5, 763.5),
    ('s', 'silu_6'): (2, 128, 128, 80, 80, 0, 1.097, 1.099, 1.087, 1.085, 1.083, 3244.8, 2957.3, 3406.6, 3140.5),
    ('s', 'silu_73'): (1, 512, 32, 20, 20, 0, 1.013, 0.990, 1.004, 0.874, 0.876, 229.5, 226.6, 256.3, 293.1),
    ('s', 'silu_71'): (1, 256, 32, 40, 40, 0, 1.027, 1.021, 1.021, 0.977, 0.994, 407.4, 396.7, 447.7, 458.4),
    ('s', 'add_2'): (1, 64, 64, 40, 40, 1, 1.004, 1.011, 0.965, 0.934, 0.916, 219.9, 219.0, 257.8, 276.1),
    ('s', 'silu_14'): (1, 64, 64, 40, 40, 0, 1.049, 1.038, 1.018, 0.953, 0.959, 216.8, 206.7, 240.9, 252.7),
    ('s', 'silu_69'): (1, 128, 32, 80, 80, 0, 1.090, 1.088, 1.084, 1.063, 1.063, 842.5, 773.2, 887.1, 834.5),
    ('s', 'add_1'): (1, 32, 64, 80, 80, 1, 0.911, 0.909, 0.904, 0.898, 0.913, 485.4, 532.6, 581.9, 647.8),
    ('s', 'silu_1'): (2, 32, 64, 160, 160, 0, 0.921, 0.921, 0.859, 0.917, 0.910, 1890.7, 2051.8, 1990.5, 2171.6),
    ('s', 'silu_8'): (1, 64, 32, 80, 80, 0, 1.011, 1.007, 0.966, 1.048, 1.029, 446.3, 441.6, 512.9, 489.4),
    ('s', 'silu_46'): (1, 32, 32, 80, 80, 0, 0.983, 0.977, 0.936, 0.934, 0.943, 248.5, 252.7, 275.4, 294.9),
}
CLASSES = {}  # (stride, C, OC, OH, OW, res) -> (measured layers, shape, the smallest ratios, the mean times)
for _k, _v in MEASURED.items():
    _n, _vs = CLASSES.get(_v[:6], ([], []))
    CLASSES[_v[:6]] = (_n + [_k], _vs + [_v])
for _s, (_n, _vs) in CLASSES.items():
    CLASSES[_s] = (_n, _s + tuple(min(v[i] for v in _vs) for i in range(6, 11)) +
                   tuple(sum(v[i] for v in _vs) / len(_vs) for i in range(11, 15)))


def wino_ok(C, OC, stride):
    return stride in (1, 2) and C % 32 == 0 and OC % 16 == 0 and 32 <= C <= 1024 and 16 <= OC <= 1024


def speedup(v, scenario="cold"):
    """the class's speedup in a scenario: warm / l3 / cold (cold: the smaller of the min and median ratios)"""
    return {"warm": v[6], "l3": v[8], "cold": min(v[9], v[10])}[scenario]


def decide(stride, C, OC, OH, OW, res, scenario="cold", nseg=1):
    """True: run this 3x3 pad-1 layer with q8_wino.h (rule in the module docstring); nseg: the segments of its
    quantize-once input (0: no quantize-once input)"""
    if not wino_ok(C, OC, stride) or nseg != 1:
        return False
    m = CLASSES.get((stride, C, OC, OH, OW, int(bool(res))))
    if m is None:
        return False
    v = m[1]
    return v[6] >= MIN_SPEEDUP and speedup(v, scenario) >= MIN_SPEEDUP


PAT = re.compile(r'^\[%(\S+?)<f32\[1, (\d+), (\d+), (\d+)\]>\] = conv\(\[%(\S+?)<f32\[1, (\d+), (\d+), (\d+)\]>, '
                 r'%(\S+?)<f32\[(\d+), (\d+), (\d+), (\d+)\] const>.*?stride=\((\d+), (\d+)\).*?groups=(\d+)')


def q8i_segments(line):
    """segments of the conv's own quantize-once input: the last element of its q8i=(Shadow(...), off, [segments])
    tuple (0: the conv has no quantize-once input)"""
    i = line.find("q8i=(")
    if i < 0:
        return 0
    i += 4
    depth, start, elems = 0, i + 1, []
    for j in range(i, len(line)):
        ch = line[j]
        if ch in "([":
            depth += 1
        elif ch in ")]":
            depth -= 1
            if depth == 0:
                elems.append(line[start:j])
                break
        elif ch == "," and depth == 1:
            elems.append(line[start:j])
            start = j + 1
    return elems[-1].count("(") if elems else 0


def convs3(path):
    """the dense 3x3 convs of a qnative IR file; a conv whose output is named add_* carries a fused residual"""
    out = []
    for line in open(path, encoding="utf-8"):
        m = PAT.match(line)
        if not m:
            continue
        (oname, oc, oh, ow, iname, c, h, w, wname, woc, wic, kh, kw, sh, sw, g) = m.groups()
        oc, oh, ow, c, wic, kh, sh, g = map(int, (oc, oh, ow, c, wic, kh, sh, g))
        if kh == 3 and g == 1:
            out.append(dict(name=oname, C=c, OC=oc, OH=oh, OW=ow, s=sh, res=int(oname.startswith("add")),
                            macs=oc * oh * ow * wic * 9, w=wname, nseg=q8i_segments(line)))
    return out


def main():
    scenario = sys.argv[sys.argv.index("--scenario") + 1] if "--scenario" in sys.argv else "cold"
    verbose = "-v" in sys.argv
    print(f"rule: measured shape, warm >= {MIN_SPEEDUP} and {scenario} >= {MIN_SPEEDUP}")
    for mk in ("m", "s"):
        paths = glob.glob(ROOT + f"/artifacts/qnative/yolo26{mk}_q8gptq_r12u/*.ir.txt")
        if not paths:
            print(f"yolo26{mk}: no IR file")
            continue
        rows = convs3(paths[0])
        sel, sav = [], {"warm": 0.0, "l3": 0.0, "cold": 0.0}
        print(f"\nYOLO26{mk} ({len(rows)} dense 3x3 convs, {sum(r['macs'] for r in rows) / 1e9:.2f} GMAC)")
        if verbose:
            print("  %-9s %4s %4s %2s %7s %3s  %6s %6s %6s  %-6s %s" % ("layer", "C", "OC", "s", "out", "res", "warm",
                                                                     "L3", "cold", "pick", "class"))
        for r in rows:
            key = (r["s"], r["C"], r["OC"], r["OH"], r["OW"], r["res"])
            m = CLASSES.get(key)
            ok = decide(*key, scenario=scenario, nseg=r["nseg"])
            if ok:
                sel.append(r["name"])
                v = m[1]
                sav["warm"] += v[11] * (1 - 1 / v[6])
                sav["l3"] += v[11] * (1 - 1 / v[8])
                sav["cold"] += v[13] * (1 - 1 / speedup(v, "cold"))
            if verbose:
                why = ("unsupported shape" if not wino_ok(r["C"], r["OC"], r["s"]) else
                       f"input not one quantize-once segment ({r['nseg']})" if r["nseg"] != 1 else
                       "shape not measured" if m is None else ", ".join(f"{a} {b}" for a, b in m[0]))
                sp = ("%6.3f %6.3f %6.3f" % (m[1][6], m[1][8], speedup(m[1], "cold"))) if m else "     -      -      -"
                print("  %-9s %4d %4d %2d %3dx%-3d %3d  %s  %-6s %s" % (r["name"], r["C"], r["OC"], r["s"], r["OH"],
                                                                      r["OW"], r["res"], sp, "wino" if ok else "-", why))
        print(f"  qualifying ({len(sel)}): {', '.join(sel)}")
        print("  1-thread saving of the qualifying layers: %.2f ms warm, %.2f ms L3-warm, %.2f ms cold "
              "(%.1f%% / %.1f%% / %.1f%% of %.1f ms)" % (sav["warm"] / 1e3, sav["l3"] / 1e3, sav["cold"] / 1e3,
                                                         sav["warm"] / 10 / NET_MS[mk], sav["l3"] / 10 / NET_MS[mk],
                                                         sav["cold"] / 10 / NET_MS[mk], NET_MS[mk]))


if __name__ == "__main__":
    main()
