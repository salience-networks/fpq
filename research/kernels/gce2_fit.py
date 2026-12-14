"""Fit GCE-2, the clamp-free SiLU surrogate of the qnative int8 epilogue.

    silu(z) = z/2 + psi(|z|),   psi(t) = t/2 - phi(t) = (t/2) tanh(t/2),   phi(t) = t / (1 + e^t)

(exact; Lean: QOnce.silu_psi_split). With a = |z| the kernel evaluates

    tp = fma(a, ALPHA, SHIFT),  k = min(bits(tp) >> 22, HTOP) & 7,
    P = ((C3[k] a + C2[k]) a + C1[k]) a + C0[k],   y = fma(z, 1/2, P)

i.e. a polynomial in a itself (no centring subtraction), a saturating segment index instead of a clamped argument
(no vminps), and z/2 + P instead of max(z, 0) - p (no vmaxps): 7 FP-port uops instead of 9. Since a is never
clamped, the top segment [T, inf) must extrapolate, so it is exactly linear, P = a/2 - c, with error <= phi(T)/2.
The segments are the half-binades of tp = ALPHA a + SHIFT: for SHIFT in [1, 1.5) they are
[SHIFT, 1.5), [1.5, 2), [2, 3), [3, 4), [4, 6), [6, 8), [8, 12) and the tail [12, inf); for SHIFT in [1.5, 2) the
list starts at [SHIFT, 2) and the tail is [16, inf). ALPHA stretches all of them at the cost of nothing (the fma
replaces an add).

Coefficients: minimax (IRLS) in a centred basis, expanded to monomials in a in float64, rounded to fp32, then each
segment's constant term re-centred against the bit-faithful fp32 model. The error printed is on a dense grid; the
certificate is the exhaustive 2^32 check (gce2_check.c).

    python gce2_fit.py [SHIFT ALPHA] [--search] [--write]
"""
import math
import os
import sys

import numpy as np

DEG = 3


def phi(t):
    return t / (1.0 + np.exp(t))


def psi(t):
    return 0.5 * t - phi(t)


def hb(x):
    """half-binade number bits(x) >> 22 of a float32"""
    return int(np.array([x], np.float32).view(np.uint32)[0] >> 22)


def segments(shift, alpha):
    """[lo, hi) in a = |z| for each vpermps index k, and the saturation index HTOP"""
    assert 1.0 <= shift < 2.0
    tps = [shift, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0] if shift < 1.5 else [shift, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 16.0]
    segs = {}
    for i, lo in enumerate(tps):
        hi = tps[i + 1] if i + 1 < len(tps) else np.inf
        segs[hb(lo) & 7] = ((lo - shift) / alpha, (hi - shift) / alpha)
    assert sorted(segs) == list(range(8)), segs
    return [segs[k] for k in range(8)], hb(tps[-1])


def fit(lo, hi, n=8001, iters=80):
    """cubic minimax of psi on [lo, hi] (IRLS in a centred basis), as float64 monomial coefficients in a"""
    m = 0.5 * (lo + hi)
    a = np.linspace(lo, hi, n)
    d = a - m
    y = psi(a)
    w = np.ones_like(d)
    best = None
    for _ in range(iters):
        A = np.vander(d, DEG + 1, increasing=True) * w[:, None]
        cc, *_ = np.linalg.lstsq(A, y * w, rcond=None)
        e = np.polyval(cc[::-1], d) - y
        mx = np.abs(e).max()
        if best is None or mx < best[0]:
            best = (mx, cc.copy())
        w = w * (1.0 + 2.0 * np.abs(e) / mx)
        w /= w.mean()
    mono = np.zeros(DEG + 1)
    for j, cj in enumerate(best[1]):
        for i in range(j + 1):
            mono[i] += cj * math.comb(j, i) * (-m) ** (j - i)
    return mono


def index(z, shift, alpha, htop):
    a = np.abs(z.astype(np.float32)).astype(np.float64)
    tp = (a * np.float64(np.float32(alpha)) + np.float64(np.float32(shift))).astype(np.float32)  # fma: one rounding
    return (np.minimum(tp.view(np.uint32) >> 22, np.uint32(htop)) & 7).astype(np.int64)


def eval32(C, z, shift, alpha, htop):
    """bit-faithful model of the kernel (each fma rounds once; products of two fp32 are exact in fp64)"""
    z = z.astype(np.float32)
    a = np.abs(z).astype(np.float64)
    k = index(z, shift, alpha, htop)
    p = C[3][k]
    for j in (2, 1, 0):
        p = (p.astype(np.float64) * a + C[j][k].astype(np.float64)).astype(np.float32)
    return (z.astype(np.float64) * 0.5 + p.astype(np.float64)).astype(np.float32)


L_FLOOR = -0.28


def code_err(y, z):
    """grid-relative error: 255 |y_hat - silu(z)| / (max(y_hat, 0) - L) bounds the code-step error of y_hat on every
    floor-pinned grid that holds it (D >= (max(y_hat, 0) - L) / 255; Lean: QOnce.surrogate_licence_rel)"""
    yd = y.astype(np.float64)
    return 255.0 * np.abs(yd - ref(z)) / (np.maximum(yd, 0.0) - L_FLOOR)


def ref(z):
    zd = z.astype(np.float64)
    with np.errstate(over="ignore"):
        return zd / (1.0 + np.exp(-zd))


def dense(scale=1):
    return np.unique(np.concatenate([np.linspace(-40, 40, 4_000_001 // scale), np.linspace(-2, 2, 2_000_001 // scale),
                                     np.linspace(-1e-3, 1e-3, 100_001 // scale), np.geomspace(16, 1e30, 20001),
                                     -np.geomspace(16, 1e30, 20001)]).astype(np.float32))


def build(shift, alpha, z=None, n=8001, iters=80):
    segs, htop = segments(shift, alpha)
    C = np.zeros((DEG + 1, 8), np.float32)
    for k, (lo, hi) in enumerate(segs):
        if np.isinf(hi):  # linear tail: P = a/2 - c, c centres the error phi(a) in (0, phi(lo)]
            C[1][k] = 0.5
            C[0][k] = np.float32(-0.5 * phi(lo))
            continue
        C[:, k] = fit(lo, hi, n, iters).astype(np.float32)
    z = dense() if z is None else z
    kk = index(z, shift, alpha, htop)
    for _ in range(2):  # re-centre each cubic segment's fp32 error by its constant term (|z| < 16)
        e = eval32(C, z, shift, alpha, htop).astype(np.float64) - ref(z)
        e = np.where(np.abs(z) < 16, e, 0.0)
        for k in range(8):
            if np.isinf(segs[k][1]) or not (kk == k).any():
                continue
            ek = e[kk == k]
            C[0][k] = np.float32(C[0][k] - 0.5 * (ek.max() + ek.min()))
    return C, segs, htop


def report(C, segs, htop, shift, alpha, z):
    y = eval32(C, z, shift, alpha, htop)
    e = np.abs(y.astype(np.float64) - ref(z))
    ce = code_err(y, z)
    a = np.abs(z.astype(np.float64))
    small = a < 16
    per = [ce[(a >= lo) & (a < hi)].max() for lo, hi in segs]
    print(f"GCE-2 shift={shift} alpha={alpha} HTOP={htop}: max grid-relative error {ce.max():.4f} code steps at "
          f"z={z[ce.argmax()]:.6g}; max |silu_hat - silu| on |z| < 16: {e[small].max():.3e}; "
          f"min output {y.min():.6f}")
    print("  per segment (code steps): " + " ".join(f"[{lo:.3g},{hi:.3g}) {p:.4f}" for (lo, hi), p in zip(segs, per)))
    return ce.max()


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    shift = float(args[0]) if args else 1.0625
    alpha = float(np.float32(float(args[1]))) if len(args) > 1 else float(np.float32(0.96))
    if "--search" in sys.argv:  # fine search of (shift, alpha) with the fp32 model on a coarser grid
        z = dense(8)
        best = []
        for s in np.arange(shift - 0.0625, shift + 0.0626, 0.015625):
            for al in np.arange(alpha - 0.03, alpha + 0.0301, 0.005):
                al32 = float(np.float32(al))
                try:
                    C, segs, htop = build(float(s), al32, z, 2001, 40)
                except AssertionError:
                    continue
                e = code_err(eval32(C, z, float(s), al32, htop), z).max()
                best.append((e, float(s), al32))
        best.sort()
        for e, s, al in best[:8]:
            print(f"  {e:.4f} code steps  shift={s}  alpha={al!r}")
        return
    C, segs, htop = build(shift, alpha)
    emax = report(C, segs, htop, shift, alpha, dense())
    if "--write" in sys.argv:
        out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "qnative", "runtime", "gce2_coeffs.h")
        with open(out, "w") as f:
            f.write(f"/* GCE-2 SiLU surrogate (generated by research/kernels/gce2_fit.py {shift!r} {alpha!r}).\n"
                    f" * silu(z) = z/2 + psi(|z|), psi(a) ~ ((C3[k] a + C2[k]) a + C1[k]) a + C0[k] with\n"
                    f" * k = min(bits(fma(a, GCE2_ALPHA, GCE2_SHIFT)) >> 22, GCE2_HTOP) & 7; the top segment is\n"
                    f" * linear (a/2 - c), so a is never clamped. Max grid-relative error on a dense grid (fp32\n"
                    f" * model): {emax:.4f} code steps.\n"
                    f" * Certificate: research/kernels/gce2_check.c (all 2^32 inputs). */\n")
            f.write(f"#define GCE2_SHIFT {shift!r}f\n#define GCE2_ALPHA {alpha!r}f\n#define GCE2_HTOP {htop}\n")
            f.write("static const float GCE2_C[4][8] __attribute__((aligned(32))) = {\n")
            for j in range(DEG + 1):
                f.write("    {" + ", ".join(f"{float(v)!r}f" for v in C[j]) + "},\n")
            f.write("};\n")
        print("wrote", os.path.normpath(out))


if __name__ == "__main__":
    main()
