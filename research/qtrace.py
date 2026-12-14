"""Where multi-thread time goes: per-region trace of a qnative build compiled with -DPT2N_REGION_TRACE.

For every pt2n_parallel region of a run it reads the caller's publish/join times and, per thread, when the thread
saw the job, its first task start, last task end, busy time, task count and CPU. Reported (medians over runs):
  - serial gaps: caller time between regions (op setup, serial code) while the other threads idle
  - per region: duration, busy work / T (perfect packing), start-up (thread first-task latency), tail (last finisher
    minus the mean finisher) and join latency
  - P-core vs E-core work share (P-cores: 0, 1, 10-13, 22, 23 on this machine)

Usage: python research/qtrace.py <traced build>.dll <threads> [iters] [noise|band] [top]
"""
import ctypes
import os
import sys
import time

import numpy as np
import psutil

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # repository root
sys.path.insert(0, os.path.join(ROOT, "research"))
from qnative import NativeModel  # noqa: E402

P_CORES = [int(c) for c in os.environ.get("FPQ_P_CORES", "1,10,11,12,13,22,23,0").split(",")]
SINGLE_CORE = int(os.environ.get("FPQ_SINGLE_CORE", "10"))  # FPQ_P_CORES / FPQ_SINGLE_CORE override (docs/GUIDE.md, "Timing")
MAXT = 32
W = 4 + 6 * MAXT


def main():
    lib, T = sys.argv[1], int(sys.argv[2])
    iters = int(sys.argv[3]) if len(sys.argv) > 3 else 100
    mode = sys.argv[4] if len(sys.argv) > 4 else "noise"
    top = int(sys.argv[5]) if len(sys.argv) > 5 else 25
    me = psutil.Process()
    me.cpu_affinity([SINGLE_CORE] if T == 1 else (P_CORES[:T] if T <= 8 else list(range(psutil.cpu_count()))))
    nm = NativeModel(lib, threads=T)
    L = nm.lib
    L.pt2n_trace_get.restype = ctypes.c_int
    L.pt2n_trace_tsc_hz.restype = ctypes.c_double
    hz = L.pt2n_trace_tsc_hz()
    if mode == "band":
        u8 = np.load(os.environ.get("BAND_NPZ", os.path.join(ROOT, "research", "results",
                                                             "band_inputs200.npz")))["u8"][:20]
        xs = [u.astype(np.float32) / np.float32(255) for u in u8]  # as band_bench: float(u8) / 255
    else:
        xs = [np.random.default_rng(0).random((1, 3, 640, 640), dtype=np.float32)]
    xs = [np.ascontiguousarray(x.reshape(1, 3, 640, 640), dtype=np.float32) for x in xs]
    for i in range(20):
        nm.run(xs[i % len(xs)], copy=False)
    buf = (ctypes.c_double * (W * 1024))()
    runs, walls = [], []
    for it in range(iters):
        x = xs[it % len(xs)]
        L.pt2n_trace_reset()
        t0 = time.perf_counter()
        nm.run(x, copy=False)
        walls.append((time.perf_counter() - t0) * 1e3)
        n = L.pt2n_trace_get(buf, 1024)
        runs.append(np.frombuffer(buf, dtype=np.float64, count=n * W).reshape(n, W).copy())
    nreg = min(r.shape[0] for r in runs)
    runs = [r[:nreg] for r in runs]
    us = 1e6 / hz
    A = np.stack(runs)  # iters x nreg x W
    pub, join, ntasks = A[:, :, 0] * us, A[:, :, 1] * us, A[:, :, 2]
    th = A[:, :, 4:].reshape(iters, nreg, MAXT, 6)
    seen, first, last, busy, cnt, cpu = (th[..., k] for k in range(6))
    seen, first, last = seen * us, first * us, last * us
    busy = busy * us
    dur = join - pub
    gap = np.concatenate([pub[:, 1:] - join[:, :-1], np.zeros((iters, 1))], axis=1)
    span = join[:, -1] - pub[:, 0]
    Tn = T
    work = busy.sum(axis=2)  # thread-us of task execution per region
    active = cnt > 0
    # start-up: mean over threads that ran tasks of (first task start - publish)
    with np.errstate(invalid="ignore"):
        st = np.where(active, first - pub[..., None], np.nan)
        startup = np.nanmean(st, axis=2)
        lastv = np.where(active, last, np.nan)
        lmax = np.nanmax(lastv, axis=2)
        lmean = np.nanmean(lastv, axis=2)
    tail = lmax - lmean
    joinlat = join - lmax
    serial_reg = (ntasks <= 1) | (A[:, :, 3] <= 1)
    med = lambda a: float(np.median(a))  # noqa: E731
    print(f"{os.path.basename(lib)}  T={T}  input={mode}  iters={iters}  regions/run={nreg}  TSC {hz / 1e9:.3f} GHz")
    print(f"  run wall (perf_counter) median {med(walls):.3f} ms, min {min(walls):.3f}; traced span median "
          f"{med(span) / 1e3:.3f} ms")
    tot_dur = dur.sum(axis=1)
    tot_gap = gap.sum(axis=1)
    tot_work = work.sum(axis=1)
    print(f"  sum of region durations {med(tot_dur) / 1e3:.3f} ms; serial gaps between regions {med(tot_gap) / 1e3:.3f} ms")
    print(f"  task work {med(tot_work) / 1e3:.3f} thread-ms -> perfect packing on T threads {med(tot_work) / Tn / 1e3:.3f} ms")
    par = ~serial_reg
    idle = np.where(par, dur - work / Tn, 0).sum(axis=1)
    print(f"  parallel-region idle (duration - work/T) {med(idle) / 1e3:.3f} ms; serial regions "
          f"{med(np.where(serial_reg, dur, 0).sum(axis=1)) / 1e3:.3f} ms")
    print(f"    start-up (mean first-task latency) {med(np.where(par, startup, 0).sum(axis=1)) / 1e3:.3f} ms; "
          f"tail (last - mean finisher) {med(np.where(par, tail, 0).sum(axis=1)) / 1e3:.3f} ms; "
          f"join latency {med(np.where(par, joinlat, 0).sum(axis=1)) / 1e3:.3f} ms")
    # P vs E work share
    isP = np.isin(cpu, P_CORES)
    isE = (cpu >= 0) & ~isP
    wP = np.where(isP, busy, 0).sum(axis=(1, 2))
    wE = np.where(isE, busy, 0).sum(axis=(1, 2))
    print(f"  work on P-cores {med(wP) / 1e3:.3f} thread-ms, on E-cores {med(wE) / 1e3:.3f} thread-ms")
    # threads per core type (median over runs of distinct CPUs seen)
    nP = [len(set(cpu[i][isP[i]].astype(int).tolist())) for i in range(iters)]
    nE = [len(set(cpu[i][isE[i]].astype(int).tolist())) for i in range(iters)]
    print(f"  distinct P CPUs used per run (median) {np.median(nP):.0f}, E CPUs {np.median(nE):.0f}")
    # per region table
    rows = []
    for r in range(nreg):
        rows.append((med(dur[:, r] - work[:, r] / Tn) if par[0, r] else med(dur[:, r]), r))
    rows.sort(reverse=True)
    labels = [""] * nreg
    if hasattr(L, "pt2n_trace_label"):
        L.pt2n_trace_label.restype = ctypes.c_char_p
        labels = [(L.pt2n_trace_label(r) or b"").decode() for r in range(nreg)]
    print(f"  top regions by idle (duration - work/T), us: region label ntasks | dur work/T startup tail join gap_after")
    for v, r in rows[:top]:
        print(f"    r{r:3d} {labels[r]:6s} n={int(ntasks[0, r]):4d} | {med(dur[:, r]):7.1f} {med(work[:, r]) / Tn:7.1f} "
              f"{med(startup[:, r]) if par[0, r] else 0:6.2f} {med(tail[:, r]) if par[0, r] else 0:6.2f} "
              f"{med(joinlat[:, r]) if par[0, r] else 0:6.2f} {med(gap[:, r]):6.2f}  idle {v:6.1f}")
    # idle by op kind (the label is "<node> <op>")
    idle_r = np.array([med(dur[:, r] - work[:, r] / Tn) if par[0, r] else med(dur[:, r]) for r in range(nreg)])
    dur_r = np.array([med(dur[:, r]) for r in range(nreg)])
    kinds = {}
    for r in range(nreg):
        k = labels[r].split(" ", 1)[1] if " " in labels[r] else "(none)"
        a = kinds.setdefault(k, [0.0, 0.0, 0])
        a[0] += idle_r[r]
        a[1] += dur_r[r]
        a[2] += 1
    print("  idle by op kind, us: idle / duration (regions)")
    for k, (i, d, c) in sorted(kinds.items(), key=lambda kv: -kv[1][0]):
        print(f"    {k:22s} {i:7.1f} / {d:7.1f}  ({c})")


if __name__ == "__main__":
    main()
