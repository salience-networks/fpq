"""Where does ResNet-50 lose its int8 top-1 (-0.83 on ImageNetV2; weights alone cost -0.05)? Rebuild it from the same
int8 codes with (a) per-tap exact K x K consumers (q8_taps: every input pixel keeps its own grid, no re-grid of the
receptive field to one tile step) and (b) no quantize-once codes (each int8 conv quantizes its fp32 input), then
score both and the default on the same ImageNetV2 subset.

  python research/families/diag_r50.py [--subset 2000]
"""
import argparse
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
VARIANTS = [("_taps", ["--taps"]), ("_noonce", ["--no-once"])]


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
    codes = os.path.join("artifacts", "families", f"{a.stem}_q8", "codes.npz")
    engines = ["q8"]
    for suffix, extra in VARIANTS:
        b = run([os.path.join(HERE, "build.py"), a.stem, "--codes", codes, "--suffix", suffix] + extra)
        if b:
            print(b[:400], flush=True)
            engines.append("q8" + suffix)
    r = subprocess.run([sys.executable, os.path.join(HERE, "run_imagenet.py"), "--stems", a.stem, "--engines",
                        ",".join(engines), "--subset", str(a.subset)], cwd=ROOT, capture_output=True, text=True,
                       encoding="utf-8", errors="replace")
    print(r.stdout[-4000:], r.stderr[-1500:] if r.returncode else "", flush=True)


if __name__ == "__main__":
    main()
