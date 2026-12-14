"""Run research/families/build.py for several stems in sequence, one subprocess each, collecting the last JSON line.

  python research/families/run_builds.py --stems yolov8n,yolo11n [--fp32] [--extra "--suffix _x"]
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stems", required=True)
    ap.add_argument("--fp32", action="store_true")
    ap.add_argument("--extra", default="")
    ap.add_argument("--out", default=os.path.join(ROOT, "research", "families", "results", "builds.jsonl"))
    a = ap.parse_args()
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    for stem in [s for s in a.stems.split(",") if s]:
        cmd = [sys.executable, os.path.join(HERE, "build.py"), stem] + (["--fp32"] if a.fp32 else []) + a.extra.split()
        t0 = time.time()
        r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", cwd=ROOT)
        lines = [ln for ln in r.stdout.splitlines() if ln.startswith("{")]
        if r.returncode == 0 and lines:
            rec = json.loads(lines[-1])
            rec["wall_s"] = round(time.time() - t0, 1)
            with open(a.out, "a") as f:
                f.write(json.dumps(rec) + "\n")
            print(json.dumps(rec), flush=True)
        else:
            err = (r.stderr or "")[-3000:]
            print(f"{stem}: FAILED rc={r.returncode}\n{r.stdout[-2000:]}\n{err}", flush=True)


if __name__ == "__main__":
    main()
