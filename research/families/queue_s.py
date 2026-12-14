"""Build queue after the n-scale builds: ConvNeXt-T with the GELU floor (same int8 codes as convnext_tiny_q8, so the
floor is the only difference), then the YOLO s checkpoints in int8 and fp32. Each build appends its JSON record to
research/families/results/builds.jsonl (through run_builds.py).

  python research/families/queue_s.py
"""
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
RB = os.path.join(HERE, "run_builds.py")
S = "yolov8s,yolo11s,yolov5su,yolov10s,yolov9s,yolo12s"
GELU = ("--codes artifacts/families/convnext_tiny_q8/codes.npz --suffix _gelu "
        "--floor-acts silu,relu,relu6,hardswish,sigmoid,hardsigmoid,gelu")
JOBS = [["--stems", "convnext_tiny", "--extra", GELU], ["--stems", S], ["--stems", S, "--fp32"]]

for j in JOBS:
    r = subprocess.run([sys.executable, RB] + j, cwd=ROOT, capture_output=True, text=True, encoding="utf-8",
                       errors="replace")
    print(r.stdout.strip(), flush=True)
    if r.returncode:
        print(r.stderr[-3000:], flush=True)
