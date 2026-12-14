"""ImageNetV2-MF evaluations of the torchvision CNNs in sequence (research/families/eval_imagenet.py), one subprocess
per (stem, engine). engines: ort, torch, q8 / f32 (artifacts/families/<stem>_<q8|f32><suffix>/...dll)

  python research/families/run_imagenet.py --stems resnet18,resnet50 --engines ort,q8
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stems", required=True)
    ap.add_argument("--engines", default="ort,q8")
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--subset", type=int, default=0)
    ap.add_argument("--suffix", default="")
    a = ap.parse_args()
    for stem in [s for s in a.stems.split(",") if s]:
        for eng in [e for e in a.engines.split(",") if e]:
            cmd = [sys.executable, os.path.join(HERE, "eval_imagenet.py"), stem, "--threads", str(a.threads)]
            if eng in ("ort", "torch"):
                cmd += ["--engine", eng]
            else:
                name = f"{stem}_{eng}{a.suffix}"
                cmd += ["--engine", "native", "--lib", os.path.join(ROOT, "artifacts", "families", name, name + ".dll")]
            if a.subset:
                cmd += ["--subset", str(a.subset)]
            t0 = time.time()
            r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", cwd=ROOT)
            last = [ln for ln in r.stdout.splitlines() if ln.startswith("{")]
            print(f"{stem} {eng}: rc={r.returncode} {time.time() - t0:.0f}s " + (last[-1][:400] if last else ""), flush=True)
            if r.returncode != 0:
                print((r.stderr or "")[-2000:], flush=True)


if __name__ == "__main__":
    main()
