"""YOLO-family study (2026-12-14): the runs that need a quiet machine, in order.

  1-3  latency of the 21 detectors (n, s, m groups): PyTorch eager, ONNX Runtime fp32 and static int8, OpenVINO fp32
       and NNCF int8, our fp32 and FPQ int8 libraries, at 1 and 8 threads, through research/families/run_bench.py
       (research/tasks/bench.py: 8 interleaved rounds of ~1.5 s blocks, foreign-load gate, 1 thread pinned to a
       P-core, 8 threads on the P-cores); records in research/families/results/bench.jsonl, labels yfam_sweep_<g>
  4    letterbox band reuse: research/band_bench.py, default build A against band build B on the first 100
       letterboxed COCO val images, 3 passes, at 1 and 8 threads; output research/families/results/yfam_band_bench.txt
  5    per-node profiles of the 7 n models at 1 thread (research/families/prof_layers.py), JSON in
       research/families/results/prof_<stem>_q8_yfam.json
  6    NMS after the network for the 15 models that need it (yfam_nms.py; 1 thread, pinned), results/yfam_nms.json

Before each step this waits until the whole machine has stayed under --quiet-cores busy cores for --quiet-hold
seconds (at most --wait-max, then it goes on and says so), as research/families/sweep_all.py does.

  python research/families/yfam_sweep.py [--skip 4,5] [--wait-max 7200]
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
from sweep_all import wait_for_quiet  # noqa: E402
from yfam_pipeline import stems  # noqa: E402

PY = os.path.join(ROOT, "toolchain", "py", "Scripts", "python.exe")
RES = os.path.join(ROOT, "research", "families", "results")
INPUTS = os.path.join(ROOT, "research", "results", "band_inputs200.npz")
ENGINES = "torch,ort,ov,ortq,ovq,native,native_f32"


def lib(name):
    return os.path.join(ROOT, "artifacts", "families", name, name + ".dll")


def run(cmd, out=None):
    t0 = time.time()
    if out:
        with open(out, "a", encoding="utf-8") as f:
            f.write(f"### {time.strftime('%Y-%m-%d %H:%M:%S')} {' '.join(os.path.relpath(c, ROOT) if os.path.isabs(c) else c for c in cmd[1:])}\n")
            f.flush()
            r = subprocess.run(cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT)
    else:
        r = subprocess.run(cmd, cwd=ROOT)
    print(f"[yfam-sweep] {time.strftime('%H:%M:%S')} rc={r.returncode} {time.time() - t0:.0f}s {os.path.basename(cmd[1])}",
          flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip", default="")
    ap.add_argument("--quiet-cores", type=float, default=2.0)
    ap.add_argument("--quiet-hold", type=float, default=60)
    ap.add_argument("--wait-max", type=float, default=7200)
    ap.add_argument("--gate-wait", default="300")
    ap.add_argument("--gate-budget", default="900")
    ap.add_argument("--prof-stems", default="", help="step 5 only for these stems (comma-separated; default all n)")
    ap.add_argument("--step-wait", type=float, default=1800, help="quiet wait before each step-4..6 run")
    a = ap.parse_args()
    skip = {s for s in a.skip.split(",") if s}
    for k, g in (("1", "n"), ("2", "s"), ("3", "m")):
        if k in skip:
            continue
        wait_for_quiet(a.quiet_cores, a.quiet_hold, a.wait_max)
        run([PY, os.path.join(HERE, "run_bench.py"), "--groups", g, "--stems", ",".join(stems(g)), "--engines", ENGINES,
             "--threads", "1,8", "--label", "yfam_sweep", "--gate-wait", a.gate_wait, "--gate-budget", a.gate_budget])
    if "4" not in skip:
        for st in stems("nsm"):
            A, B = lib(f"{st}_q8"), lib(f"{st}_q8_band")
            if not (os.path.exists(A) and os.path.exists(B)):
                print(f"[yfam-sweep] {st}: band build missing, skipped", flush=True)
                continue
            for t in ("1", "8"):
                wait_for_quiet(a.quiet_cores, a.quiet_hold, a.step_wait)
                run([PY, os.path.join(ROOT, "research", "band_bench.py"), t, "3", A, B, "--inputs", INPUTS,
                     "--n", "100", "--chunk", "10"], out=os.path.join(RES, "yfam_band_bench.txt"))
    if "5" not in skip:
        for st in ([s for s in a.prof_stems.split(",") if s] or stems("n")):
            wait_for_quiet(a.quiet_cores, a.quiet_hold, a.step_wait)
            run([PY, os.path.join(HERE, "prof_layers.py"), st, "--json", os.path.join(RES, f"prof_{st}_q8_yfam.json")],
                out=os.path.join(RES, "yfam_prof.txt"))
    if "6" not in skip:  # NMS after the network, for the five generations that need it (yfam_nms.py)
        wait_for_quiet(a.quiet_cores, a.quiet_hold, a.step_wait)
        run([PY, os.path.join(HERE, "yfam_nms.py")], out=os.path.join(RES, "yfam_nms.txt"))


if __name__ == "__main__":
    main()
