"""Latency sweep over the YOLO26 task models: PyTorch, ONNX Runtime, OpenVINO (fp32) and our FPQ int8 engine.

Maps every available int8 build artifacts/qnative/<stem><suffix>/<stem><suffix>.dll to bench.py's --native option
and runs research/tasks/bench.py once per scale group, so a crash loses at most one group.

  python research/tasks/run_bench_all.py --scales n,s,m,l,x --threads 1,8 [--smoke] [--engines torch,ort,ov,native]
"""
import argparse
import os
import subprocess
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
PY = os.path.join(ROOT, "toolchain", "py", "Scripts", "python.exe")
BENCH = os.path.join(ROOT, "research", "tasks", "bench.py")
SUFFIXES = ["", "-seg", "-sem", "-depth", "-cls", "-pose", "-obb"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scales", default="n,s,m,l,x")
    ap.add_argument("--tasks", default=",".join(s or "det" for s in SUFFIXES),
                    help="subset of det,-seg,-sem,-depth,-cls,-pose,-obb")
    ap.add_argument("--threads", default="1,8")
    ap.add_argument("--engines", default="torch,ort,ov,native")
    ap.add_argument("--build-suffix", default="_q8t")
    ap.add_argument("--rounds", type=int, default=8)
    ap.add_argument("--label", default="tasks_sweep")
    ap.add_argument("--no-gate", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    tasks = ["" if t == "det" else t for t in a.tasks.split(",")]
    for sc in a.scales.split(","):
        stems, natives, missing = [], [], []
        for suf in tasks:
            stem = f"yolo26{sc}{suf}"
            stems.append(stem)
            dll = os.path.join(ROOT, "artifacts", "qnative", stem + a.build_suffix, stem + a.build_suffix + ".dll")
            if os.path.exists(dll):
                natives += ["--native", f"{stem}={dll}"]
            else:
                missing.append(stem)
        block = "1500" if sc in "nsm" else "3000"
        cmd = [PY, BENCH, "--models", ",".join(stems), "--engines", a.engines, "--threads", a.threads,
               "--rounds", str(a.rounds), "--block-ms", block, "--label", f"{a.label}_{sc}"] + natives
        if not a.no_gate:
            cmd.append("--gate")
        if a.smoke:
            cmd.append("--smoke")
        print(f"[scale {sc}] models={len(stems)} native builds={len(natives) // 2} missing native={missing}", flush=True)
        if a.dry:
            print(" ".join(cmd))
            continue
        r = subprocess.run(cmd, cwd=ROOT)
        print(f"[scale {sc}] exit {r.returncode}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
