"""YOLO-family study (2026-12-14): quantize and score the 21 detectors (YOLOv5u, v8, v9, v10, 11, 12 and 26 at n, s
and m scale) in one pass. Jobs run as subprocesses, at most --slots at a time, each as soon as the files it needs
exist; a job whose result is already in research/families/results/task_val.jsonl (same tag, full COCO) is skipped,
so the script can be re-run after an interruption.

  quantize  research/ov/ort_int8_fam.py and research/ov/ov_int8_fam.py (one process per model)
  score     research/families/run_map.py --engines <e>: ort (fp32 reference), q8 (FPQ int8 library), ortq (ONNX
            Runtime static int8), ovq (OpenVINO + NNCF int8)

  python research/families/yfam_pipeline.py [--slots 3] [--threads 4] [--only ortq,ovq] [--dry]
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
PY = os.path.join(ROOT, "toolchain", "py", "Scripts", "python.exe")
OVPY = os.path.join(ROOT, "toolchain", "ov", "Scripts", "python.exe")
VAL = os.path.join(ROOT, "research", "families", "results", "task_val.jsonl")
GENS = ["yolov5{}u", "yolov8{}", "yolov9{}", "yolov10{}", "yolo11{}", "yolo12{}", "yolo26{}"]


def stems(scales="nsm"):
    out = []
    for sc in scales:
        for g in GENS:
            s = g.format(sc)
            out.append("yolov9t" if s == "yolov9n" else s)
    return out


NEW = [s for s in stems("m") if not s.startswith("yolo26")] + ["yolo26n", "yolo26s", "yolo26m"]


def done_tags() -> set:
    tags = set()
    if os.path.exists(VAL):
        for ln in open(VAL, encoding="utf-8"):
            try:
                r = json.loads(ln)
            except json.JSONDecodeError:
                continue
            if r.get("images") == 5000 and not r.get("subset"):
                tags.add(r["tag"])
    return tags


def q_path(stem, kind):
    if kind == "ortg":  # the control: ONNX Runtime static int8 with FPQ's GPTQ weights
        return os.path.join(ROOT, "artifacts", "ort_fam", stem + "_gptq_int8.onnx")
    return (os.path.join(ROOT, "artifacts", "ort_fam", stem + "_int8.onnx") if kind == "ortq"
            else os.path.join(ROOT, "artifacts", "ov_fam", stem + "_int8", "model.xml"))


def codes_ready(stem):
    return os.path.exists(os.path.join(ROOT, "artifacts", "families", f"{stem}_q8", "codes.npz")) and lib_ready(stem)


def lib_ready(stem):
    """the FPQ int8 library is built and its build check is recorded"""
    p = os.path.join(ROOT, "research", "families", "results", "builds.jsonl")
    if not os.path.exists(p):
        return False
    for ln in open(p, encoding="utf-8"):
        try:
            r = json.loads(ln)
        except json.JSONDecodeError:
            continue
        if r.get("build") == f"{stem}_q8" and os.path.exists(os.path.join(ROOT, r.get("lib", "-"))):
            return True
    return False


def jobs(a):
    js = []
    order = stems("nsm")
    for st in order:  # quantizers first (cheap, they unlock the most scoring jobs)
        for kind, script, py in (("ortq", "ort_int8_fam.py", PY), ("ovq", "ov_int8_fam.py", OVPY)):
            js.append({"name": f"quant {kind} {st}", "kind": kind, "out": q_path(st, kind),
                       "cmd": [py, os.path.join(ROOT, "research", "ov", script), st], "needs": lambda: True})
    for st in order:  # the GPTQ-weight control needs FPQ's codes (written by the int8 build)
        js.append({"name": f"quant ortg {st}", "kind": "ortg", "out": q_path(st, "ortg"),
                   "cmd": [PY, os.path.join(ROOT, "research", "ov", "ort_int8_gptq.py"), st],
                   "needs": (lambda st=st: codes_ready(st))})
    for st in order:
        for eng in ("ortq", "ovq", "ortg"):
            js.append({"name": f"score {eng} {st}", "kind": eng, "tag": f"fam_{st}_{eng}",
                       "cmd": [PY, os.path.join(HERE, "run_map.py"), "--stems", st, "--engines", eng,
                               "--threads", str(a.threads)],
                       "needs": (lambda st=st, eng=eng: os.path.exists(q_path(st, eng)))})
        if st in NEW:
            js.append({"name": f"score ort {st}", "kind": "ort", "tag": f"fam_{st}_ort",
                       "cmd": [PY, os.path.join(HERE, "run_map.py"), "--stems", st, "--engines", "ort",
                               "--threads", str(a.threads)], "needs": lambda: True})
            js.append({"name": f"score q8 {st}", "kind": "q8", "tag": f"fam_{st}_q8",
                       "cmd": [PY, os.path.join(HERE, "run_map.py"), "--stems", st, "--engines", "q8",
                               "--threads", str(a.threads)], "needs": (lambda st=st: lib_ready(st))})
    if a.only:
        keep = set(a.only.split(","))
        js = [j for j in js if j["kind"] in keep]
    return js


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--slots", type=int, default=3)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--only", default="")
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--logdir", default=os.path.join(ROOT, "research", "families", "results", "yfam_logs"),
                    help="one output file per job")
    a = ap.parse_args()
    pending = jobs(a)
    tags = done_tags()
    pending = [j for j in pending if not (("tag" in j and j["tag"] in tags) or ("out" in j and os.path.exists(j["out"])))]
    print(f"[yfam] {time.strftime('%H:%M:%S')} {len(pending)} jobs", flush=True)
    if a.dry:
        for j in pending:
            print("  ", j["name"])
        return
    running = []
    quant_busy = {"ortq": False, "ovq": False, "ortg": False}  # one quantizer process per toolchain at a time
    os.makedirs(a.logdir, exist_ok=True)
    while pending or running:
        for j, p, t0, fh, path in list(running):
            if p.poll() is not None:
                running.remove((j, p, t0, fh, path))
                fh.close()
                if j["name"].startswith("quant"):
                    quant_busy[j["kind"]] = False
                with open(path, encoding="utf-8", errors="replace") as f:
                    out = [ln.strip() for ln in f if ln.strip() and "━" not in ln and "---" not in ln]
                print(f"[yfam] {time.strftime('%H:%M:%S')} done {j['name']} rc={p.returncode} {time.time() - t0:.0f}s"
                      f" | {' | '.join(out[-2:])[-400:]}", flush=True)
        for j in list(pending):
            if len(running) >= a.slots:
                break
            is_q = j["name"].startswith("quant")
            if is_q and quant_busy[j["kind"]]:
                continue
            if not j["needs"]():
                continue
            pending.remove(j)
            if is_q:
                quant_busy[j["kind"]] = True
            path = os.path.join(a.logdir, j["name"].replace(" ", "_") + ".txt")
            fh = open(path, "w", encoding="utf-8")
            p = subprocess.Popen(j["cmd"], cwd=ROOT, stdout=fh, stderr=subprocess.STDOUT)
            running.append((j, p, time.time(), fh, path))
            print(f"[yfam] {time.strftime('%H:%M:%S')} start {j['name']}", flush=True)
        time.sleep(5)
    print(f"[yfam] {time.strftime('%H:%M:%S')} all done", flush=True)


if __name__ == "__main__":
    main()
