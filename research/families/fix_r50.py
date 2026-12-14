"""Rebuild ResNet-50 int8 after the segmented strided-1x1 fix (q8_kernels.h, 2026-12-13) from its own GPTQ codes, then
check that the library reproduces itself on 6 threads (it did not before) and score it on an ImageNetV2 subset.

  python research/families/fix_r50.py [--subset 2000]
"""
import argparse
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))


def run(cmd):
    r = subprocess.run([sys.executable] + cmd, cwd=ROOT, capture_output=True, text=True, encoding="utf-8",
                       errors="replace")
    lines = [ln for ln in r.stdout.splitlines() if ln.startswith("{")]
    if r.returncode or not lines:
        print(f"FAILED rc={r.returncode}: {' '.join(cmd)}\n{r.stdout[-1500:]}\n{r.stderr[-2500:]}", flush=True)
        return None
    return lines[-1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stem", default="resnet50")
    ap.add_argument("--subset", type=int, default=2000)
    a = ap.parse_args()
    d = os.path.join(ROOT, "artifacts", "families", f"{a.stem}_q8")
    codes, tmp = os.path.join(d, "codes.npz"), os.path.join(d, "codes.src.npz")
    os.replace(codes, tmp)  # build.py rewrites codes.npz in its output directory from what it loaded
    t0 = time.time()
    r = run([os.path.join(HERE, "build.py"), a.stem, "--codes", tmp])
    if not r:
        os.replace(tmp, codes)
        return
    os.remove(tmp)
    rec = json.loads(r)
    rec["wall_s"] = round(time.time() - t0, 1)
    rec["note"] = "rebuilt from its own codes after the segmented strided-1x1 fix (was non-deterministic)"
    with open(os.path.join(HERE, "results", "builds.jsonl"), "a") as f:
        f.write(json.dumps(rec) + "\n")
    print(json.dumps(rec)[:400], flush=True)
    lib = os.path.join("artifacts", "families", f"{a.stem}_q8", f"{a.stem}_q8.dll")
    for th in (6, 8):
        print(f"self-check {th} threads:", run([os.path.join(HERE, "compare_libs.py"), a.stem, lib, lib, "--threads",
                                                 str(th)]), flush=True)
    r = subprocess.run([sys.executable, os.path.join(HERE, "run_imagenet.py"), "--stems", a.stem, "--engines", "q8",
                        "--subset", str(a.subset)], cwd=ROOT, capture_output=True, text=True, encoding="utf-8",
                       errors="replace")
    print(r.stdout[-1500:], flush=True)


if __name__ == "__main__":
    main()
