"""COCO val2017 (5000 images) mAP of the older YOLO detectors through Ultralytics' own validator
(research/eval/task_val.py: square 640 letterbox, batch 1, Ultralytics NMS for the one-to-many heads), one
subprocess per (stem, engine) in sequence. Results go to research/families/results/task_val.jsonl.

  python research/families/run_map.py --stems yolov8n,yolo11n --engines ort,q8 [--subset 500]
engines: ort (fp32 ONNX Runtime, the reference), q8 / f32 (artifacts/families/<stem>_<q8|f32>/<..>.dll), torch,
  ortq / ovq (the static int8 baselines of the YOLO-family study: artifacts/ort_fam/<stem>_int8.onnx under ONNX
  Runtime, artifacts/ov_fam/<stem>_int8/model.xml under OpenVINO)
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
OUT = os.path.join(ROOT, "research", "families", "results", "task_val.jsonl")


def main():
    sys.stdout.reconfigure(errors="replace")  # child output may hold characters the console code page lacks
    ap = argparse.ArgumentParser()
    ap.add_argument("--stems", required=True)
    ap.add_argument("--engines", default="ort,q8")
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--subset", type=int, default=0)
    ap.add_argument("--suffix", default="", help="build suffix, e.g. _x for artifacts/families/<stem>_q8_x")
    a = ap.parse_args()
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    tv = os.path.join(ROOT, "research", "eval", "task_val.py")
    data = os.path.join(ROOT, "research", "eval", "coco_val.yaml")
    for stem in [s for s in a.stems.split(",") if s]:
        onnx = os.path.join(ROOT, "artifacts", "tasks", "onnx", stem + ".onnx")
        for eng in [e for e in a.engines.split(",") if e]:
            tag = f"fam_{stem}_{eng}{a.suffix}" + (f"_sub{a.subset}" if a.subset else "")
            cmd = [sys.executable, tv, "--task", "detect", "--onnx", onnx, "--data", data, "--threads", str(a.threads),
                   "--tag", tag, "--out", OUT]
            if eng == "ort":
                cmd += ["--engine", "ort"]
            elif eng == "torch":
                cmd += ["--engine", "torch", "--weights", os.path.join(ROOT, "models", stem + ".pt")]
            elif eng == "ortq":  # ONNX Runtime static int8 (research/ov/ort_int8_fam.py), YOLO-family study
                cmd += ["--engine", "ortq", "--q-model", os.path.join(ROOT, "artifacts", "ort_fam", stem + "_int8.onnx")]
            elif eng == "ortg":  # control: ONNX Runtime static int8 with FPQ's GPTQ weights (research/ov/ort_int8_gptq.py)
                cmd += ["--engine", "ortq", "--q-model",
                        os.path.join(ROOT, "artifacts", "ort_fam", stem + "_gptq_int8.onnx")]
            elif eng == "ovq":  # OpenVINO + NNCF int8 (research/ov/ov_int8_fam.py), YOLO-family study
                cmd += ["--engine", "ov", "--q-model",
                        os.path.join(ROOT, "artifacts", "ov_fam", stem + "_int8", "model.xml")]
            else:
                name = f"{stem}_{eng}{a.suffix}"
                lib = os.path.join(ROOT, "artifacts", "families", name, name + ".dll")
                cmd += ["--engine", "native", "--lib", lib, "--native-check", "8"]
            if a.subset:
                cmd += ["--subset", str(a.subset)]
            t0 = time.time()
            r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", cwd=ROOT)
            tail = [ln for ln in r.stdout.splitlines() if ln.strip()][-3:]
            print(f"{tag}: rc={r.returncode} {time.time() - t0:.0f}s | " + " | ".join(tail)[-600:], flush=True)
            if r.returncode != 0:
                print((r.stderr or "")[-2500:], flush=True)


if __name__ == "__main__":
    main()
