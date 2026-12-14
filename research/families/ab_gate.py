"""Interleaved A/B of the opt-in wide two-phase gate (the two-phase K x K and 1 x 1 bodies opened to ReLU, ReLU6,
hardswish, GELU and no activation) against the default int8 libraries, which give bit-identical outputs:
-DQ8_2PHASE_ALL_ACTS builds (<stem>_q8_a2) for ResNet-18, MobileNetV3-L, EfficientNet-B0 and YOLOv8n, and the K x K
body only (resnet50_q8_gk) for ResNet-50. Records: results/bench.jsonl, label fam_var_gate.

  python research/families/ab_gate.py
"""
import argparse
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
BENCH = os.path.join(ROOT, "research", "tasks", "bench.py")
OUT = os.path.join(ROOT, "research", "families", "results", "bench.jsonl")
PAIRS = [("resnet18", "resnet18_q8_a2"), ("resnet50", "resnet50_q8_gk"), ("mobilenet_v3_large", "mobilenet_v3_large_q8_a2"),
         ("efficientnet_b0", "efficientnet_b0_q8_a2"), ("yolov8n", "yolov8n_q8_a2")]
GATE = "native_map.py,task_val.py,eval_imagenet.py,build.py"


def lib(name):
    return os.path.join(ROOT, "artifacts", "families", name, name + ".dll")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gate-wait", default="300", help="bench.py: max seconds to wait for quiet before a round")
    ap.add_argument("--gate-budget", default="600", help="bench.py: max total gate seconds per (model, threads)")
    a = ap.parse_args()
    natives, stems = [], []
    for stem, var in PAIRS:
        if os.path.exists(lib(f"{stem}_q8")) and os.path.exists(lib(var)):
            natives += ["--native", f"{stem}={lib(stem + '_q8')}", "--native", f"{stem}:var={lib(var)}"]
            stems.append(stem)
    print(f"[ab_gate] {stems}", flush=True)
    r = subprocess.run([sys.executable, BENCH, "--models", ",".join(stems), "--engines", "native,native_var",
                        "--threads", "1,8", "--rounds", "8", "--block-ms", "1500", "--label", "fam_var_gate",
                        "--out", OUT, "--gate", "--gate-procs", GATE, "--gate-wait", a.gate_wait,
                        "--gate-budget", a.gate_budget] + natives,
                       cwd=ROOT)
    print(f"[ab_gate] exit {r.returncode}", flush=True)


if __name__ == "__main__":
    main()
