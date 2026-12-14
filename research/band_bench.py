"""Latency of the letterbox band reuse (round 13b) on real letterboxed COCO val images: builds A (without --band) and
B (with it, or more builds) in ONE process, interleaved and quiet-gated as research/qbench_ab.py (same gate: waits
while research/eval/native_map.py runs and for a quiet machine before each round; same pinning: 1 thread on CPU 10,
up to 8 threads on the P-cores).

Inputs: research/band_inputs.py's capture of the validator's preprocessing (ultralytics LetterBox fill 114,
.float().div_(255)), the first --n images. Before every timed run the image is copied (untimed) into one fixed input
buffer, as a pipeline's preprocessing would leave it, so every build sees the same cache state.

  set:    python research/band_bench.py <threads> <passes> A.dll B.dll --inputs X.npz [--n 100] [--chunk 10]
          a round = one chunk of images for every build (order alternating); per image and build the minimum over
          the quiet passes; mean over the images, by geometry (landscape: top / bottom pad rows; portrait; square)
  single: python research/band_bench.py <threads> <rounds> A.dll B.dll --inputs X.npz --single 7,10 [--k 10]
          a round = k inferences of the image per build, as qbench_ab.py
  --cycles (1 thread): the calling thread's cycle time instead of wall time, for a machine that does not get quiet
"""
import argparse
import os
import sys
import time

import numpy as np
import psutil

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from band_inputs import to_float  # noqa: E402
from qbench_ab import MAX_WAIT, QUIET, busy, wait_quiet  # noqa: E402
from qnative import NativeModel  # noqa: E402


def geometry(u8: np.ndarray):
    """(top, bottom, left, right) pad rows / columns of a u8 [3, H, W] image (all channels 114)"""
    pr = (u8 == 114).all(axis=(0, 2))
    pc = (u8 == 114).all(axis=(0, 1))

    def ends(p):
        if p.all():
            return len(p), len(p)
        return int(np.argmin(p)), int(np.argmin(p[::-1]))
    return ends(pr) + ends(pc)


def pin(T: int):
    me = psutil.Process()
    P = [int(c) for c in os.environ.get("FPQ_P_CORES", "1,10,11,12,13,22,23,0").split(",")]  # FPQ_P_CORES / FPQ_SINGLE_CORE override (docs/GUIDE.md, "Timing")
    if T == 1:
        me.cpu_affinity([int(os.environ.get("FPQ_SINGLE_CORE", "10"))])
    elif T <= 8:
        me.cpu_affinity(P[:T])
    return me


CYCLES = {"on": False, "per_ms": 1.0}  # --cycles: the calling thread's cycle time instead of wall time (1 thread)


def thread_cycles() -> int:
    """QueryThreadCycleTime of the calling thread (Windows: ticks of the invariant TSC while the thread runs)"""
    import ctypes
    k = ctypes.windll.kernel32
    c = ctypes.c_ulonglong()
    k.QueryThreadCycleTime(ctypes.c_void_p(k.GetCurrentThread()), ctypes.byref(c))
    return c.value


def calibrate_cycles(reps: int = 9, dt: float = 0.03) -> float:
    """thread cycles per ms of wall time while spinning (the largest of reps spins: a preempted spin counts fewer)"""
    best = 0.0
    for _ in range(reps):
        c0, t0 = thread_cycles(), time.perf_counter()
        while time.perf_counter() - t0 < dt:
            pass
        best = max(best, (thread_cycles() - c0) / ((time.perf_counter() - t0) * 1e3))
    return best


def run_block_sel(me, m, buf, xs, ks):
    """as run_block, for a library with two weight sets (--select): pt2n_select(k) before each run, timed with it"""
    np.copyto(buf, xs[0])
    m.select(ks[0])
    m.run(buf, copy=False)  # wake the pool
    ts = []
    b0, o0, w0 = busy(), sum(me.cpu_times()[:2]), time.perf_counter()
    for x, k in zip(xs, ks):
        np.copyto(buf, x)
        t0 = time.perf_counter()
        m.select(k)
        m.run(buf, copy=False)
        ts.append((time.perf_counter() - t0) * 1e3)
    b1, o1, w1 = busy(), sum(me.cpu_times()[:2]), time.perf_counter()
    m.select(0)
    return ts, ((b1 - b0) - (o1 - o0)) / (w1 - w0)


def run_block(me, m, buf, xs):
    """one timed run per image (copied into buf first, untimed); returns times (ms) and the foreign load (cores).

    m may be a list of (model, images) groups (--twin): each group is a sub-block started by an untimed wake-up run,
    after a 10 ms pause (the other model's pool stops spinning after 2 ms); xs is then ignored."""
    if isinstance(m, list):
        ts, fl = [], 0.0
        for k, (mk, xk) in enumerate(g for g in m if len(g[1])):
            if k:
                time.sleep(0.01)
            t, f = run_block(me, mk, buf, xk)
            ts += t
            fl = max(fl, f)
        return ts, fl
    np.copyto(buf, xs[0])
    m.run(buf, copy=False)  # wake the pool
    ts = []
    b0, o0, w0 = busy(), sum(me.cpu_times()[:2]), time.perf_counter()
    for x in xs:
        np.copyto(buf, x)
        if CYCLES["on"]:
            c0 = thread_cycles()
            m.run(buf, copy=False)
            ts.append((thread_cycles() - c0) / CYCLES["per_ms"])
            continue
        t0 = time.perf_counter()
        m.run(buf, copy=False)
        ts.append((time.perf_counter() - t0) * 1e3)
    b1, o1, w1 = busy(), sum(me.cpu_times()[:2]), time.perf_counter()
    return ts, ((b1 - b0) - (o1 - o0)) / (w1 - w0)


def bench_set(a, me, ms, X, geo, tw=None, sel=None):
    """tw = (twin model, transposed inputs, portrait flags): the LAST build runs portrait images on its twin;
    sel = (transposed inputs, portrait flags): the LAST build has both weight sets (pt2n_select), images in order"""
    n, nb = len(X), len(ms)
    buf = np.empty_like(X[0])
    chunks = [list(range(i, min(n, i + a.chunk))) for i in range(0, n, a.chunk)]
    t = np.full((a.passes, nb, n), np.nan)  # every round
    quiet = np.zeros((a.passes, n), bool)
    fls = []
    nround = nquiet = 0
    waited = 0.0
    t_start = time.perf_counter()
    for p in range(a.passes):
        for ci, ch in enumerate(chunks):
            waited += wait_quiet(me, MAX_WAIT)
            order = list(range(nb)) if nround % 2 == 0 else list(range(nb))[::-1]
            res, fl = {}, []
            for j in order:
                time.sleep(0.01)
                if sel is not None and (j == nb - 1 or (a.select_all and ms[j].has_twin)):  # one library
                    Xt, pf = sel
                    chj = ch
                    r, f = run_block_sel(me, ms[j], buf, [Xt[i] if pf[i] else X[i] for i in ch],
                                         [1 if pf[i] else 0 for i in ch])
                elif tw is not None:  # every build: the chunk's other images, a pause, then its portrait images
                    mt, Xt, pf = tw
                    c0, c1 = [i for i in ch if not pf[i]], [i for i in ch if pf[i]]
                    chj = c0 + c1
                    last = j == nb - 1
                    r, f = run_block(me, [(ms[j], [X[i] for i in c0]),
                                          (mt if last else ms[j], [Xt[i] if last else X[i] for i in c1])], buf, None)
                else:
                    chj = ch
                    r, f = run_block(me, ms[j], buf, [X[i] for i in ch])
                res[j] = dict(zip(chj, r))
                fl.append(f)
            nround += 1
            fls += fl
            for j in range(nb):
                t[p, j, ch] = [res[j][i] for i in ch]
            if max(fl) < QUIET:
                nquiet += 1
                quiet[p, ch] = True
    print(f"{a.threads} threads, {n} images x {a.passes} passes, chunks of {a.chunk}: {nquiet}/{nround} rounds quiet "
          f"(foreign load < {QUIET} cores in every block; per block median {np.median(fls):.2f}, max {max(fls):.2f}); "
          f"waited {waited:.0f} s of {time.perf_counter() - t_start:.0f} s")
    land = np.array([g[0] + g[1] > 0 for g in geo])
    port = np.array([g[0] + g[1] == 0 and g[2] + g[3] > 0 for g in geo])
    sq = ~land & ~port
    names = [os.path.basename(p) for p in a.libs]
    if tw is not None:
        names[-1] += "+twin"
    if sel is not None:
        for j in range(nb):
            if j == nb - 1 or (a.select_all and ms[j].has_twin):
                names[j] += "+select"
    for qsel, qtag in ((quiet, "quiet rounds"), (np.ones_like(quiet), "all rounds")):
        tq = np.where(qsel[:, None, :], t, np.nan)
        with np.errstate(all="ignore"):
            best = np.nanmin(tq, axis=0) if qsel.any() else tq[0]  # [build, image]: minimum over the passes
        ok = ~np.isnan(best).any(axis=0)
        print(f"  [{qtag}: per image the minimum over its passes, then the mean over the images]")
        if not ok.any():
            print("    no data")
            continue
        for sel, tag in ((ok, "all"), (ok & land, "landscape (pad rows)"), (ok & port, "portrait (pad columns)"),
                         (ok & sq, "square (no padding)")):
            k = int(sel.sum())
            if not k:
                continue
            line = f"    {tag:24s} {k:3d} images:"
            for j in range(nb):
                line += f"  {names[j]} {best[j, sel].mean():7.3f} ms"
            for j in range(1, nb):
                d = best[j, sel] - best[0, sel]
                line += f"  | B - A: mean {d.mean():+.3f} ms ({100 * d.mean() / best[0, sel].mean():+.1f}%)"
                line += f", median {np.median(d):+.3f}"
            print(line)
        if land.any():
            tb = np.array([g[0] + g[1] for g in geo])
            for lo, hi in ((1, 60), (60, 120), (120, 200), (200, 641)):
                sel = ok & (tb >= lo) & (tb < hi)
                if sel.any():
                    d = best[1, sel] - best[0, sel]
                    print(f"      pad rows {lo:3d}-{hi - 1:3d}: {int(sel.sum()):3d} images, A {best[0, sel].mean():7.3f} "
                          f"ms, B - A {d.mean():+.3f} ms ({100 * d.mean() / best[0, sel].mean():+.1f}%)")
    return t


def bench_single(a, me, ms, X, geo, idx):
    nb = len(ms)
    x = X[idx]
    buf = np.empty_like(x)
    ts = [[[] for _ in range(a.passes)] for _ in ms]
    fl = np.zeros((a.passes, nb))
    for r in range(a.passes):
        wait_quiet(me, MAX_WAIT)
        order = list(range(nb)) if r % 2 == 0 else list(range(nb))[::-1]
        for j in order:
            time.sleep(0.01)
            ts[j][r], fl[r, j] = run_block(me, ms[j], buf, [x] * a.k)
    quiet = [r for r in range(a.passes) if fl[r].max() < QUIET]
    print(f"  image {idx} {a.files[idx]} (pad rows {geo[idx][0]} + {geo[idx][1]}, columns {geo[idx][2]} + "
          f"{geo[idx][3]}): {len(quiet)}/{a.passes} rounds of {a.k} quiet (foreign load per block median "
          f"{np.median(fl):.2f}, max {fl.max():.2f} cores)")
    for sel, tag in ((quiet, "quiet rounds"), (list(range(a.passes)), "all rounds")):
        if not sel:
            print(f"    [{tag}] no data")
            continue
        ref = np.array([np.mean(ts[0][r]) for r in sel])
        vA = np.concatenate([ts[0][r] for r in sel])
        for j, p in enumerate(a.libs):
            v = np.concatenate([ts[j][r] for r in sel])
            rm = np.array([np.mean(ts[j][r]) for r in sel])
            print(f"    [{tag}] {os.path.basename(p):30s} median {np.median(v):7.3f} ms  min {v.min():7.3f}  "
                  f"paired vs A {100 * (float(np.median(rm / ref)) - 1):+6.1f}%  "
                  f"(median - A's median {np.median(v) - np.median(vA):+.3f} ms)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("threads", type=int)
    ap.add_argument("passes", type=int)
    ap.add_argument("libs", nargs="+")
    ap.add_argument("--inputs", required=True)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--chunk", type=int, default=10)
    ap.add_argument("--single", default=None)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--cycles", action="store_true",
                    help="1 thread: time by the thread's cycle time (QueryThreadCycleTime), which a preemption by a "
                         "foreign load does not inflate; cache and frequency effects remain")
    ap.add_argument("--twin", default=None,
                    help="transposed twin DLL of the LAST build (qbuild --transpose): portrait images (padding "
                         "columns) run on it with the transposed input, written untimed like any preprocessing")
    ap.add_argument("--select", action="store_true",
                    help="the LAST build holds both weight sets (qbuild --twin): portrait images run on set 1 with the "
                         "transposed input; pt2n_select is timed with each run; images in their own order")
    ap.add_argument("--select-all", action="store_true",
                    help="with --select: every build with two weight sets runs as the last one (e.g. A/B of two "
                         "one-library builds)")
    a = ap.parse_args()
    me = pin(a.threads)
    if a.cycles:
        assert a.threads == 1, "--cycles: 1 thread (the pool runs the tasks on the calling thread)"
        CYCLES["on"], CYCLES["per_ms"] = True, calibrate_cycles()
        print(f"timing by thread cycle time: {CYCLES['per_ms'] / 1e3:.3f} G cycles per s")
    z = np.load(a.inputs)
    a.files = list(z["files"])
    picks = [int(v) for v in a.single.split(",")] if a.single else list(range(a.n))
    U = z["u8"]
    X = {i: to_float(U[i])[None] for i in picks}
    geo = {i: geometry(U[i]) for i in picks}
    ms = [NativeModel(p, threads=a.threads) for p in a.libs]
    land = next((i for i in picks if geo[i][0] + geo[i][1] > 0), picks[0])
    for m in ms:  # warm-up; the band build captures its reference on the first banded input
        for _ in range(3):
            m.run(X[land], copy=False)
    if a.single:
        print(f"{a.threads} threads, single images, {a.passes} rounds x {a.k} inferences per build")
        for i in picks:
            bench_single(a, me, ms, X, geo, i)
    else:
        tw = None
        if a.twin:
            mt = NativeModel(a.twin, threads=a.threads)
            pf = [geo[i][0] + geo[i][1] == 0 and geo[i][2] + geo[i][3] > 0 for i in picks]
            Xt = [np.ascontiguousarray(X[i].transpose(0, 1, 3, 2)) if f else None for i, f in zip(picks, pf)]
            port = next((k for k, f in enumerate(pf) if f), None)
            for _ in range(3 if port is not None else 0):
                mt.run(Xt[port], copy=False)
            tw = (mt, Xt, pf)
            print(f"twin {os.path.basename(a.twin)}: {sum(pf)} of {len(picks)} images run transposed")
        sel = None
        if a.select:
            assert ms[-1].has_twin, "--select: the last build has no second weight set"
            pf = [geo[i][0] + geo[i][1] == 0 and geo[i][2] + geo[i][3] > 0 for i in picks]
            Xt = [np.ascontiguousarray(X[i].transpose(0, 1, 3, 2)) if f else None for i, f in zip(picks, pf)]
            sel = (Xt, pf)
            print(f"weight set 1 of {os.path.basename(a.libs[-1])}: {sum(pf)} of {len(picks)} images run transposed")
        bench_set(a, me, ms, [X[i] for i in picks], [geo[i] for i in picks], tw, sel)


if __name__ == "__main__":
    main()
