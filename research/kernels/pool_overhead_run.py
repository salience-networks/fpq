"""Run pool_overhead.exe pinned the way the benches pin (1 thread: CPU 10; up to 8: the P-cores; 16: all CPUs).

Usage: python pool_overhead_run.py <exe> <threads>,<ntasks>,<work_ns> [...more triples] [--iters N]
"""
import os
import subprocess
import sys

import psutil

P = [1, 10, 11, 12, 13, 22, 23, 0]


def main():
    exe = os.path.abspath(sys.argv[1])
    args = sys.argv[2:]
    iters = "20000"
    if "--iters" in args:
        i = args.index("--iters")
        iters = args[i + 1]
        args = args[:i] + args[i + 2:]
    print(f"machine load before: {sum(psutil.cpu_percent(interval=1.0, percpu=True)) / 100:.2f} cores busy")
    env = dict(os.environ, PT2N_PIN="1")
    allc = list(range(psutil.cpu_count()))
    for trip in args:
        T, ntasks, work = trip.split(",")
        T = int(T)
        aff = [10] if T == 1 else (P[:T] if T <= 8 else allc)
        me = psutil.Process()
        me.cpu_affinity(aff)  # inherited by the child before its pool starts
        r = subprocess.Popen([exe, str(T), ntasks, work, iters], env=env, stdout=subprocess.PIPE,
                             stderr=subprocess.PIPE, text=True)
        out, err = r.communicate()
        me.cpu_affinity(allc)
        sys.stdout.write(out)
        sys.stderr.write(err)
    print(f"machine load after: {sum(psutil.cpu_percent(interval=1.0, percpu=True)) / 100:.2f} cores busy")


if __name__ == "__main__":
    main()
