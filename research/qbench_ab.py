"""Burst-robust interleaved latency of several compiled engines in ONE process. A WSL llama-server on this machine
serves requests in bursts of ~11 cores, which corrupts qbench's 1.5 s per-build blocks; here every round runs k
inferences of every build (order rotating, reversed every other round, 10 ms pause between builds so the previous
pool's spinners park) and records the foreign CPU load of each block (system busy time minus this process's own, in
cores). Each round starts once the foreign load stays below 1.5 cores for 0.3 s (up to Q8WC_MAX_WAIT s); a round is
quiet if every block of it saw < QUIET foreign cores. Per build: median / min over the inferences of the quiet rounds,
and the median over quiet rounds of the paired round-mean ratio to build A.
Pinned like qbench.py --pin (1 thread: CPU 10; up to 8 threads: the P-cores; more: unpinned).

  python research/qbench_ab.py <threads> <rounds> <k> A.dll B.dll ...   (Q8WC_MAX_WAIT: seconds to wait for quiet)
"""
import os
import sys
import time

import numpy as np
import psutil

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # repository root
sys.path.insert(0, ROOT + "/research")
from qnative import NativeModel  # noqa: E402

QUIET = 2.5  # cores; the idle baseline here is 0.2-2 cores (median 0.8), llama-server bursts 6-13
MAX_WAIT = float(os.environ.get("Q8WC_MAX_WAIT", "60"))  # seconds to wait for quiet before each round


def busy():
    c = psutil.cpu_times()
    return c.user + c.system + getattr(c, "interrupt", 0.0) + getattr(c, "dpc", 0.0)


def foreign(me, dt=0.3):
    """foreign CPU load (cores) over dt seconds: system busy time minus this process's"""
    b0, o0, w0 = busy(), sum(me.cpu_times()[:2]), time.perf_counter()
    time.sleep(dt)
    b1, o1, w1 = busy(), sum(me.cpu_times()[:2]), time.perf_counter()
    return ((b1 - b0) - (o1 - o0)) / (w1 - w0)


def gate_busy():
    """a COCO evaluation (native_map.py) is running: no timing until it ends"""
    for p in psutil.process_iter(["cmdline"]):
        try:
            if any("native_map.py" in a for a in (p.info["cmdline"] or [])):
                return True
        except (psutil.Error, TypeError):
            pass
    return False


def wait_quiet(me, max_s, thr=1.5):
    """wait while native_map.py runs, then (up to max_s seconds) until the foreign load stays below thr cores for
    0.3 s; returns seconds waited"""
    t0 = time.perf_counter()
    while gate_busy():
        time.sleep(30)
    t1 = time.perf_counter()
    while time.perf_counter() - t1 < max_s:
        if foreign(me) < thr:
            break
        time.sleep(0.7)
    return time.perf_counter() - t0


def main():
    T, rounds, k = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
    libs = sys.argv[4:]
    P = [int(c) for c in os.environ.get("FPQ_P_CORES", "1,10,11,12,13,22,23,0").split(",")]  # FPQ_P_CORES / FPQ_SINGLE_CORE override (docs/GUIDE.md, "Timing")
    me = psutil.Process()
    if T == 1:
        me.cpu_affinity([int(os.environ.get("FPQ_SINGLE_CORE", "10"))])
    elif T <= 8:
        me.cpu_affinity(P[:T])
    ms = [NativeModel(p, threads=T) for p in libs]
    x = np.random.default_rng(0).random((1, 3, 640, 640), dtype=np.float32)
    for m in ms:
        for _ in range(5):
            m.run(x, copy=False)
    nb = len(ms)
    ts = [[[] for _ in range(rounds)] for _ in ms]
    fl = np.zeros((rounds, nb))
    waited = 0.0
    t_start = time.perf_counter()
    for r in range(rounds):
        waited += wait_quiet(me, MAX_WAIT)
        order = [(r + j) % nb for j in range(nb)]
        if r % 2:
            order = order[::-1]
        for j in order:
            m = ms[j]
            time.sleep(0.01)
            m.run(x, copy=False)  # wake the pool
            b0, o0, w0 = busy(), sum(me.cpu_times()[:2]), time.perf_counter()
            for _ in range(k):
                t0 = time.perf_counter()
                m.run(x, copy=False)
                ts[j][r].append((time.perf_counter() - t0) * 1e3)
            b1, o1, w1 = busy(), sum(me.cpu_times()[:2]), time.perf_counter()
            fl[r, j] = ((b1 - b0) - (o1 - o0)) / (w1 - w0)
    quiet = [r for r in range(rounds) if fl[r].max() < QUIET]
    print(f"{T} threads: {rounds} rounds x {k} inferences per build; quiet rounds (foreign load < {QUIET} cores in "
          f"every block): {len(quiet)}; foreign load per block: median {np.median(fl):.2f}, max {fl.max():.2f} cores; "
          f"waited {waited:.0f} s for quiet of {time.perf_counter() - t_start:.0f} s")
    for sel, tag in ((quiet, "quiet"), (list(range(rounds)), "all")):
        if not sel:
            print(f"  [{tag}] no rounds")
            continue
        print(f"  [{tag} rounds: {len(sel)}]")
        ref = np.array([np.mean(ts[0][r]) for r in sel])
        for j, p in enumerate(libs):
            v = np.concatenate([ts[j][r] for r in sel])
            rm = np.array([np.mean(ts[j][r]) for r in sel])
            rmin = np.array([min(ts[j][r]) for r in sel])
            ratio = float(np.median(rm / ref))
            print(f"    {os.path.basename(p):28s} median {np.median(v):7.2f} ms  min {v.min():7.2f}  "
                  f"median of round-mins {np.median(rmin):7.2f}  paired vs A {100 * (ratio - 1):+6.1f}%")


if __name__ == "__main__":
    main()
