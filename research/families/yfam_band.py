"""YOLO-family study (2026-12-14): letterbox band reuse on every generation. For each of the 21 detectors, build
<stem>_q8_band from the default int8 build's own codes (the same flags plus --band; --wino for m, as the default m
builds), then check it against the default build, output for output and bit for bit, with research/band_check.py
(letterboxed COCO val inputs, random inputs and the synthetic band edge cases, at 1 and 8 threads).

Build records go to research/families/results/builds.jsonl (run_builds.py); the check output is appended to
research/families/results/yfam_band_check.txt.

  python research/families/yfam_band.py [--stems yolov8n,...] [--n 20]
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
from yfam_pipeline import stems  # noqa: E402

PY = os.path.join(ROOT, "toolchain", "py", "Scripts", "python.exe")
OUT = os.path.join(ROOT, "research", "families", "results", "yfam_band_check.txt")
INPUTS = os.path.join(ROOT, "research", "results", "band_inputs200.npz")


def lib(name):
    return os.path.join(ROOT, "artifacts", "families", name, name + ".dll")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stems", default=",".join(stems("nsm")))
    ap.add_argument("--n", type=int, default=20)
    a = ap.parse_args()
    for st in [s for s in a.stems.split(",") if s]:
        base, band = lib(f"{st}_q8"), lib(f"{st}_q8_band")
        codes = os.path.join(ROOT, "artifacts", "families", f"{st}_q8", "codes.npz")
        if not (os.path.exists(base) and os.path.exists(codes)):
            print(f"[band] {st}: no default int8 build yet, skipped", flush=True)
            continue
        if not os.path.exists(band):
            extra = f"--codes {codes} --suffix _band --band" + (" --wino" if st.endswith("m") or st.endswith("mu") else "")
            t0 = time.time()
            r = subprocess.run([PY, os.path.join(HERE, "run_builds.py"), "--stems", st, "--extra=" + extra], cwd=ROOT,
                               capture_output=True, text=True, encoding="utf-8", errors="replace")
            print(f"[band] {st}: build rc={r.returncode} {time.time() - t0:.0f}s", flush=True)
            if not os.path.exists(band):
                print((r.stdout + r.stderr)[-1500:], flush=True)
                continue
        t0 = time.time()
        r = subprocess.run([PY, os.path.join(ROOT, "research", "band_check.py"), base, band, "--inputs", INPUTS,
                            "--n", str(a.n), "--threads", "1", "8"], cwd=ROOT, capture_output=True, text=True,
                           encoding="utf-8", errors="replace")
        with open(OUT, "a", encoding="utf-8") as f:
            f.write(f"### {time.strftime('%Y-%m-%d %H:%M:%S')} {st}: band_check rc={r.returncode} "
                    f"({time.time() - t0:.0f} s)\n{r.stdout}\n{r.stderr[-2000:] if r.returncode else ''}\n")
        tail = [ln for ln in r.stdout.splitlines() if ln.strip()][-2:]
        print(f"[band] {st}: check rc={r.returncode} | {' | '.join(tail)[-300:]}", flush=True)


if __name__ == "__main__":
    main()
