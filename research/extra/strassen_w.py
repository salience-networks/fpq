"""Round 19 feasibility: weight side of an exact int8 Strassen step for 1x1 convs.

C = A B with A = codes (pixels x K), B = W^T (K x N) int8 per-output-channel codes.
Classical Strassen products need weight operands
  B11+B22, B11, B12-B22, B21-B11, B22, B11+B12, B21+B22
(each entry a sum/difference of two int8 codes, range [-254, 254]).
An operand entry overflows s8 when it leaves [-128, 127]. Overflowing entries must be
split (clamp8 + residual); a residual row c costs one extra K row for that product.

Reports per layer: |q| > 63 fraction, entry overflow rate, fraction of K rows with any
overflow (= extra-K cost of the residual split), for the natural halving and for a
greedy pairing that sorts rows/cols by magnitude and pairs large with small.
"""
import sys
import numpy as np

SUMS = [("B11+B22", (0, 0), (1, 1), +1), ("B12-B22", (0, 1), (1, 1), -1),
        ("B21-B11", (1, 0), (0, 0), -1), ("B11+B12", (0, 0), (0, 1), +1),
        ("B21+B22", (1, 0), (1, 1), +1)]


def blocks(B, rp, cp):
    K, N = B.shape
    k2, n2 = K // 2, N // 2
    B = B[rp][:, cp].astype(np.int32)
    return {(i, j): B[i * k2:(i + 1) * k2, j * n2:(j + 1) * n2] for i in (0, 1) for j in (0, 1)}


def stats(B, rp, cp):
    bl = blocks(B, rp, cp)
    over_e, over_r, tot_e, tot_r = 0, 0, 0, 0
    for _, a, b, s in SUMS:
        S = bl[a] + s * bl[b]
        o = (S > 127) | (S < -128)
        over_e += o.sum(); tot_e += o.size
        over_r += o.any(axis=1).sum(); tot_r += o.shape[0]
    return over_e / tot_e, over_r / tot_r


def greedy(B):
    K, N = B.shape
    # rows: pair a heavy row with a light row; columns likewise
    rmag = np.abs(B.astype(np.int32)).max(axis=1)
    cmag = np.abs(B.astype(np.int32)).max(axis=0)
    ro = np.argsort(-rmag, kind="stable"); co = np.argsort(-cmag, kind="stable")
    rp = np.concatenate([ro[:K // 2], ro[K // 2:][::-1]])
    cp = np.concatenate([co[:N // 2], co[N // 2:][::-1]])
    return rp, cp


def main(path):
    z = np.load(path, allow_pickle=True)
    rows = []
    for k in sorted(z.keys()):
        q = z[k]
        if q.ndim != 4 or q.shape[2:] != (1, 1) or q.shape[0] < 32 or q.shape[1] < 32:
            continue
        B = q[:, :, 0, 0].T  # K x N
        K, N = B.shape
        if K % 2 or N % 2:
            continue
        big = (np.abs(B.astype(np.int32)) > 63).mean()
        nat = stats(B, np.arange(K), np.arange(N))
        rp, cp = greedy(B)
        gr = stats(B, rp, cp)
        rows.append((k, K, N, big, nat, gr))
    print(f"{'layer':44s} {'K':>4s} {'N':>4s} {'|q|>63':>7s}  {'nat ovf':>8s} {'nat rows':>8s}  {'grd ovf':>8s} {'grd rows':>8s}")
    for k, K, N, big, nat, gr in rows:
        print(f"{k[:44]:44s} {K:4d} {N:4d} {big:7.3%}  {nat[0]:8.3%} {nat[1]:8.1%}  {gr[0]:8.3%} {gr[1]:8.1%}")
    w = np.array([K * N for _, K, N, *_ in rows], float)
    print("MAC-weighted mean: entry overflow nat %.3f%%, rows nat %.1f%%, grd rows %.1f%%" % (
        100 * np.average([r[4][0] for r in rows], weights=w),
        100 * np.average([r[4][1] for r in rows], weights=w),
        100 * np.average([r[5][1] for r in rows], weights=w)))


if __name__ == "__main__":
    main(sys.argv[1])
