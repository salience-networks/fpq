"""Every family int8 library run twice on the same inputs with 6 threads must give the same bits (compare_libs.py with
A = B). Added 2026-12-13 after ResNet-50's int8 build failed it (uninitialized segment steps, q8_kernels.h).

  python research/families/selfcheck_all.py [--skip resnet50]
"""
import argparse
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
import common  # noqa: E402

S_STEMS = ["yolov5su", "yolov8s", "yolov9s", "yolov10s", "yolo11s", "yolo12s"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip", default="")
    ap.add_argument("--threads", type=int, default=6)
    a = ap.parse_args()
    skip = set(a.skip.split(","))
    builds = [(s, f"{s}_q8") for s in common.YOLO_STEMS + common.TV_STEMS + S_STEMS if s not in skip]
    builds.append(("convnext_tiny", "convnext_tiny_q8_gelu"))
    seen = set()
    for stem, name in builds:
        if name in seen:
            continue
        seen.add(name)
        lib = os.path.join("artifacts", "families", name, name + ".dll")
        if not os.path.exists(os.path.join(ROOT, lib)):
            print(f"{name}: no library", flush=True)
            continue
        r = subprocess.run([sys.executable, os.path.join(HERE, "compare_libs.py"), stem, lib, lib, "--threads",
                            str(a.threads)], cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace")
        line = [ln for ln in r.stdout.splitlines() if ln.startswith("{")]
        if not line:
            print(f"{name}: FAILED rc={r.returncode} {r.stderr[-600:]}", flush=True)
            continue
        d = json.loads(line[-1])
        ok = d["bitexact"] == d["comparisons"]
        print(f"{name}: {'reproducible' if ok else 'NOT REPRODUCIBLE'} {d['bitexact']}/{d['comparisons']} "
              f"max_abs {d['max_abs']}", flush=True)


if __name__ == "__main__":
    main()
