"""After restoring the SiLU-only two-phase gate (q8_kernels.h, 2026-12-13): (1) check that the current header's
default build of yolov8n is bit-identical to yolov8n_q8 (compiled before any edit; it exercises the restructured
q8_kxk_body2s through its SiLU layers); (2) rebuild the YOLO s int8 libraries that were compiled while the wider gate
was the default, from their own int8 codes, and append their build records.

  python research/families/rebuild_s.py
"""
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
REBUILD = ["yolo11s", "yolov5su", "yolov10s", "yolov9s", "yolo12s"]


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
    b = run([os.path.join(HERE, "build.py"), "yolov8n", "--codes", os.path.join("artifacts", "families", "yolov8n_q8",
                                                                                "codes.npz"), "--suffix", "_a4"])
    c = run([os.path.join(HERE, "compare_libs.py"), "yolov8n", lib("yolov8n_q8"), lib("yolov8n_q8_a4")]) if b else None
    print(c, flush=True)
    if not c or json.loads(c)["bitexact"] != json.loads(c)["comparisons"]:
        print("STOP: the default build is not bit-identical to the pre-edit library", flush=True)
        return
    for stem in REBUILD:
        codes = os.path.join(ROOT, "artifacts", "families", f"{stem}_q8", "codes.npz")
        tmp = codes + ".src.npz"
        os.replace(codes, tmp)  # build.py rewrites codes.npz in the output directory from what it loaded
        t0 = time.time()
        r = run([os.path.join(HERE, "build.py"), stem, "--codes", tmp])
        if r:
            rec = json.loads(r)
            rec["wall_s"] = round(time.time() - t0, 1)
            rec["note"] = "rebuilt from its own codes after restoring the SiLU-only two-phase gate"
            with open(os.path.join(ROOT, "research", "families", "results", "builds.jsonl"), "a") as f:
                f.write(json.dumps(rec) + "\n")
            print(json.dumps(rec)[:300], flush=True)
            os.remove(tmp)
        else:
            os.replace(tmp, codes)


if __name__ == "__main__":
    main()
