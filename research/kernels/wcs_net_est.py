"""1-thread network-saving estimate for the carry-sparse F(2,2) winograd (wcs_bench.c) from a qnative IR file.

usage: toolchain/py/Scripts/python.exe research/kernels/wcs_net_est.py <model.ir.txt> [network ms at 1 thread] [-v]

Every dense 3 x 3 conv gets
  direct time  T = MACs * (OWp / OW) / R   (OWp = output width padded to 6-pixel tiles; R = padded-MAC throughput of
                                           the bench's direct kernel, fill included, mean of 7 measured layers)
and a speedup from the measured (stride, C, OC) class: the class of its stride with the largest C * OC among those
with C <= its C and OC <= its OC (speedup grows with C and OC: per-pixel work scales with C or OC, the GEMM saving
with C * OC); no such class, or a speedup < 1, keeps the layer direct. Three cache scenarios (wcs_bench -f):
  warm  : layer re-run with its tables in L2/L3 (3 COCO images, mean of min-time ratios)
  L3    : L2 swept before each run (-f 4), tables warm in L3: the case where model + tables fit in L3 (1 image)
  cold  : L3 swept (-f 96), input re-read: weights and winograd tables from DRAM (1 image). For a layer smaller than
          its measured class the class's absolute table penalty P (us) is added unscaled (conservative):
          direct_cold = T * Dc/Dw, winograd_cold = direct_cold / s_warm + P.
"""
import re
import sys

R_GMACS = 319.0  # padded GMAC/s of the bench's direct kernel (7 measured layers: 313..325)
# (stride, C, OC): name, warm speedup (3 images), L3 speedup, direct warm us, direct cold us, winograd cold us
# (the last four on image 000000009914; winograd = best of the four configurations)
MEASURED = {
    (2, 64, 64): ('n silu_6', 0.916, None, None, None, None),
    (2, 128, 128): ('n silu_11', 1.093, 1.085, 770.0, 834.2, 884.0),
    (2, 64, 128): ('m silu_1', 1.056, 1.029, 6109.2, 6079.6, 6057.8),
    (2, 256, 256): ('m silu_11', 1.182, 1.176, 12453.3, 12519.7, 10821.2),
    (2, 512, 512): ('m silu_21', 1.235, 1.231, 12437.8, 12429.2, 10362.9),
    (1, 64, 64): ('m silu_14', 1.038, 1.021, 784.1, 819.3, 841.4),
    (1, 128, 128): ('m silu_24', 1.140, 1.121, 762.2, 808.7, 761.5),
    (1, 256, 64): ('m silu_79', 1.165, 1.167, 3104.9, 3141.5, 2788.5),
}

pat = re.compile(r'^\[%(\S+?)<f32\[1, (\d+), (\d+), (\d+)\]>\] = conv\(\[%(\S+?)<f32\[1, (\d+), (\d+), (\d+)\]>, '
                 r'%(\S+?)<f32\[(\d+), (\d+), (\d+), (\d+)\] const>.*?stride=\((\d+), (\d+)\).*?groups=(\d+)')


def convs(path):
    out = []
    for line in open(path, encoding='utf-8'):
        m = pat.match(line)
        if not m:
            continue
        (oname, oc, oh, ow, iname, c, h, w, wname, woc, wic, kh, kw, sh, sw, g) = m.groups()
        oc, oh, ow, c, wic, kh, kw, sh, g = map(int, (oc, oh, ow, c, wic, kh, kw, sh, g))
        out.append(dict(out=oname, C=c, OC=oc, OH=oh, OW=ow, k=kh, s=sh, g=g, macs=oc * oh * ow * wic * kh * kw))
    return out


def cls(s, c, oc):
    best = None
    for (ms, mc, moc), v in MEASURED.items():
        if ms == s and mc <= c and moc <= oc:
            key = (mc * moc, -v[1])  # largest C * OC; on a tie the smaller speedup
            if best is None or key > best[0]:
                best = (key, v, (mc, moc) == (c, oc))
    return (best[1], best[2]) if best else (None, False)


def speedups(r, t_us):
    v, exact = cls(r['s'], r['C'], r['OC'])
    if v is None:
        return 1.0, 1.0, 1.0, 'none', exact
    name, sw, sl3, dw, dc, wc = v
    if sl3 is None:
        return 1.0, 1.0, 1.0, name, exact
    pen = wc - dc / sw  # absolute table penalty of the class, us
    d_cold = t_us * dc / dw
    sc = d_cold / (d_cold / sw + pen)
    return max(sw, 1.0), max(sl3, 1.0), max(sc, 1.0), name, exact


def main():
    path = sys.argv[1]
    net_ms = float(sys.argv[2]) if len(sys.argv) > 2 and sys.argv[2] != '-v' else 0.0
    verbose = '-v' in sys.argv
    rows = [r for r in convs(path) if r['k'] == 3 and r['g'] == 1]
    tot = [0.0, 0.0, 0.0]
    t_all = 0.0
    if verbose:
        print('%-10s %4s %4s %7s %2s %8s %8s %6s %6s %6s  %s' % ('layer', 'C', 'OC', 'out', 's', 'MMAC', 'direct',
                                                              'warm', 'L3', 'cold', 'class'))
    for r in rows:
        owp = -(-r['OW'] // 6) * 6
        t = r['macs'] * owp / r['OW'] / (R_GMACS * 1e9) * 1e3  # ms
        sw, sl3, sc, name, exact = speedups(r, t * 1e3)
        t_all += t
        for i, sp in enumerate((sw, sl3, sc)):
            tot[i] += t * (1 - 1 / sp)
        if verbose:
            print('%-10s %4d %4d %3dx%-3d %2d %8.1f %8.3f %6.3f %6.3f %6.3f  %s%s' % (
                r['out'], r['C'], r['OC'], r['OH'], r['OW'], r['s'], r['macs'] / 1e6, t, sw, sl3, sc, name,
                '' if exact or name == 'none' else ' (shape bound)'))
    print('3x3 dense layers: direct %.2f ms (model); winograd saves %.2f ms warm, %.2f ms L3-warm, %.2f ms cold'
          % (t_all, *tot))
    if net_ms:
        print('network at 1 thread %.1f ms: saving %.1f%% warm, %.1f%% L3-warm, %.1f%% cold'
              % (net_ms, *(100 * x / net_ms for x in tot)))


if __name__ == '__main__':
    main()
