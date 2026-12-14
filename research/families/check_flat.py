"""Row-crossing K x K tiles (q8_kernels.h, -DQ8_FLAT_KXK, opt-in): (1) the default build must stay bit-identical to
the existing int8 library after the edit; (2) the flat builds (same int8 codes) are compared with the row-tile builds.

  python research/families/check_flat.py [--stems resnet18,resnet50]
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stems", default="resnet18,resnet50")
    ap.add_argument("--default-check", default="resnet18")
    a = ap.parse_args()
    for stem in a.default_check.split(","):
        if not stem:
            continue
        codes = os.path.join("artifacts", "families", f"{stem}_q8", "codes.npz")
        b = run([os.path.join(HERE, "build.py"), stem, "--codes", codes, "--suffix", "_a3"])
        if b:
            print(run([os.path.join(HERE, "compare_libs.py"), stem, lib(f"{stem}_q8"), lib(f"{stem}_q8_a3")]), flush=True)
    for stem in a.stems.split(","):
        codes = os.path.join("artifacts", "families", f"{stem}_q8", "codes.npz")
        b = run([os.path.join(HERE, "build.py"), stem, "--codes", codes, "--suffix", "_flat", "--cflags=-DQ8_FLAT_KXK"])
        if b:
            print(b[:400], flush=True)
            print(run([os.path.join(HERE, "compare_libs.py"), stem, lib(f"{stem}_q8"), lib(f"{stem}_q8_flat")]), flush=True)


if __name__ == "__main__":
    main()
