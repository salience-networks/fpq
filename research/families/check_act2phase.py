"""Rebuild int8 libraries with the widened two-phase gate (q8_kernels.h Q8_ACT_2PHASE, 2026-12-13) from the same
int8 codes as the existing builds (compiled with the SiLU-only gate) and compare outputs bit for bit.

  python research/families/check_act2phase.py [--stems resnet18,mobilenet_v3_large,...]
"""
import argparse
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
FLOORS_GELU = "silu,relu,relu6,hardswish,sigmoid,hardsigmoid,gelu"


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
    ap.add_argument("--stems", default="resnet18,mobilenet_v3_large,efficientnet_b0,convnext_tiny_gelu,yolov8n")
    ap.add_argument("--suffix", default="_a2")
    a = ap.parse_args()
    for spec in a.stems.split(","):
        stem, variant = (spec[:-5], "_gelu") if spec.endswith("_gelu") else (spec, "")
        old = f"{stem}_q8{variant}"
        new = f"{old}{a.suffix}"
        codes = os.path.join("artifacts", "families", old, "codes.npz")
        extra = ["--floor-acts", FLOORS_GELU] if variant == "_gelu" else []
        b = run([os.path.join(HERE, "build.py"), stem, "--codes", codes, "--suffix", variant + a.suffix] + extra)
        if b is None:
            continue
        print(b[:300], flush=True)
        c = run([os.path.join(HERE, "compare_libs.py"), stem, os.path.join("artifacts", "families", old, old + ".dll"),
                 os.path.join("artifacts", "families", new, new + ".dll")])
        print(c, flush=True)


if __name__ == "__main__":
    main()
