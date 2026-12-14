"""Redo the experiments that ResNet-50's non-reproducible int8 build spoiled, after the segmented strided-1x1 fix:
(1) the wider two-phase gate for the K x K body (-DQ8_2PHASE_ALL_KXK) must be bit-identical to the default;
(2) row-crossing K x K tiles (-DQ8_FLAT_KXK, which needs the K x K two-phase body, so with the wider gate for ReLU
networks) for ResNet-18 and ResNet-50, and (3) per-tap exact K x K consumers (q8_taps), scored on ImageNetV2.

  python research/families/recheck_r50.py [--subset 0]
"""
import argparse
import os
import subprocess
import sys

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


def lib(name):
    return os.path.join("artifacts", "families", name, name + ".dll")


def build(stem, suffix, extra):
    codes = os.path.join("artifacts", "families", f"{stem}_q8", "codes.npz")
    b = run([os.path.join(HERE, "build.py"), stem, "--codes", codes, "--suffix", suffix] + extra)
    if b:
        print(b[:300], flush=True)
    return b


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subset", type=int, default=0)
    a = ap.parse_args()
    if build("resnet50", "_gk", ["--cflags=-DQ8_2PHASE_ALL_KXK"]):
        print("gate KXK vs default:", run([os.path.join(HERE, "compare_libs.py"), "resnet50", lib("resnet50_q8"),
                                           lib("resnet50_q8_gk")]), flush=True)
    flags = "--cflags=-DQ8_FLAT_KXK -DQ8_2PHASE_ALL_KXK"
    engines = {"resnet18": ["q8"], "resnet50": ["q8"]}
    for stem in ("resnet18", "resnet50"):
        if build(stem, "_flat", [flags]):
            print(f"{stem} flat vs default:", run([os.path.join(HERE, "compare_libs.py"), stem, lib(f"{stem}_q8"),
                                                   lib(f"{stem}_q8_flat")]), flush=True)
            engines[stem].append("q8_flat")
    if build("resnet50", "_taps", ["--taps"]):
        engines["resnet50"].append("q8_taps")
    for stem, engs in engines.items():
        cmd = [sys.executable, os.path.join(HERE, "run_imagenet.py"), "--stems", stem, "--engines", ",".join(engs)]
        if a.subset:
            cmd += ["--subset", str(a.subset)]
        r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace")
        print(r.stdout[-2500:], flush=True)


if __name__ == "__main__":
    main()
