"""Latency sweep of the family-study models: PyTorch eager, ONNX Runtime, OpenVINO (fp32) and our engine's fp32 and
int8 libraries, through research/tasks/bench.py with the YOLO26 sweep's settings (8 interleaved rounds, ~1.5 s blocks,
foreign-load gate, 1 thread pinned to a P-core, 8 threads on the P-cores). One bench.py run per group (old YOLO, CNN)
so a crash loses at most one group. Records: research/families/results/bench.jsonl.

  python research/families/run_bench.py [--groups yolo,tv] [--threads 1,8] [--smoke] [--dry]
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import common  # noqa: E402

BENCH = os.path.join(common.ROOT, "research", "tasks", "bench.py")
OUT = os.path.join(common.ROOT, "research", "families", "results", "bench.jsonl")
YOLO_N = ["yolov5nu", "yolov8n", "yolov9t", "yolov10n", "yolo11n", "yolo12n"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--groups", default="yolo,tv")
    ap.add_argument("--stems", default=None, help="override the group's stems (comma list)")
    ap.add_argument("--threads", default="1,8")
    ap.add_argument("--engines", default="torch,ort,ov,native,native_f32")
    ap.add_argument("--rounds", type=int, default=8)
    ap.add_argument("--block-ms", default="1500")
    ap.add_argument("--q8-suffix", default="")
    ap.add_argument("--label", default="fam_sweep")
    ap.add_argument("--no-gate", action="store_true")
    ap.add_argument("--gate-wait", default="60", help="bench.py: max seconds to wait for quiet before a round")
    ap.add_argument("--gate-budget", default="0", help="bench.py: max total gate seconds per (model, threads) worker")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    for grp in a.groups.split(","):
        stems = a.stems.split(",") if a.stems else (YOLO_N if grp == "yolo" else list(common.TV_STEMS))
        natives, missing = [], []
        for stem in stems:
            for kind, key in (("q8" + a.q8_suffix, stem), ("f32", f"{stem}:f32")):
                dll = os.path.join(common.ROOT, "artifacts", "families", f"{stem}_{kind}", f"{stem}_{kind}.dll")
                if os.path.exists(dll):
                    natives += ["--native", f"{key}={dll}"]
                else:
                    missing.append(f"{stem}_{kind}")
        cmd = [sys.executable, BENCH, "--models", ",".join(stems), "--engines", a.engines, "--threads", a.threads,
               "--rounds", str(a.rounds), "--block-ms", a.block_ms, "--label", f"{a.label}_{grp}", "--out", OUT,
               "--gate-procs", "native_map.py,task_val.py,eval_imagenet.py,build.py", "--gate-wait", a.gate_wait, "--gate-budget", a.gate_budget] + natives
        if not a.no_gate:
            cmd.append("--gate")
        if a.smoke:
            cmd.append("--smoke")
        print(f"[{grp}] {len(stems)} models, missing libraries: {missing or 'none'}", flush=True)
        if a.dry:
            print(" ".join(cmd))
            continue
        r = subprocess.run(cmd, cwd=common.ROOT)
        print(f"[{grp}] exit {r.returncode}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
