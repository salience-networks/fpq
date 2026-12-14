"""Locate which two-phase body breaks ResNet-50 bit-exactness under the wider activation gate: build the model with
the gate opened for the K x K body only (-DQ8_2PHASE_ALL_KXK) and for the fp32-input 1 x 1 body only
(-DQ8_2PHASE_ALL_PWX), from the same int8 codes, and compare each with the default library.

  python research/families/check_gate.py [--stem resnet50]
"""
import argparse
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
VARIANTS = [("_gk", "-DQ8_2PHASE_ALL_KXK"), ("_gp", "-DQ8_2PHASE_ALL_PWX")]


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stem", default="resnet50")
    a = ap.parse_args()
    codes = os.path.join("artifacts", "families", f"{a.stem}_q8", "codes.npz")
    for suffix, flag in VARIANTS:
        b = run([os.path.join(HERE, "build.py"), a.stem, "--codes", codes, "--suffix", suffix, f"--cflags={flag}"])
        if b:
            print(flag, run([os.path.join(HERE, "compare_libs.py"), a.stem, lib(f"{a.stem}_q8"),
                             lib(f"{a.stem}_q8{suffix}")]), flush=True)


if __name__ == "__main__":
    main()
