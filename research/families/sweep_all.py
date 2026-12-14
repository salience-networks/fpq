"""The family study's latency runs, in order: (1) the six YOLO n models and the six CNNs under PyTorch eager, ONNX
Runtime, OpenVINO and our fp32 and int8 libraries; (2) the six YOLO s models the same way; (3) interleaved A/B of the
opt-in variants against the default int8 libraries (row-crossing K x K tiles for ResNet-18/50, the GELU floor for
ConvNeXt-T, then the wide two-phase gate via ab_gate.py).

bench.py is meant for a quiet machine. Before each step this waits until the whole machine's CPU load has stayed
under --quiet-cores for --quiet-hold seconds (nothing of ours runs then, so it is all foreign load), at most
--wait-max seconds, and then goes on either way (logged). Within a step, bench.py's own gate waits up to --gate-wait
seconds before every round and records which rounds stayed quiet.

  python research/families/sweep_all.py [--skip 1,2] [--wait-max 7200] [--gate-wait 300] [--gate-budget 600]
"""
import argparse
import os
import subprocess
import sys
import time

import psutil

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
BENCH = os.path.join(ROOT, "research", "tasks", "bench.py")
OUT = os.path.join(ROOT, "research", "families", "results", "bench.jsonl")
S_STEMS = "yolov5su,yolov8s,yolov9s,yolov10s,yolo11s,yolo12s"
VARIANTS = [("resnet18", "flat"), ("resnet50", "flat"), ("convnext_tiny", "gelu")]
GATE = "native_map.py,task_val.py,eval_imagenet.py,build.py"


def lib(name):
    return os.path.join(ROOT, "artifacts", "families", name, name + ".dll")


def wait_for_quiet(cores, hold, max_s):
    """block until total busy cores < `cores` for `hold` seconds straight (2 s samples), or `max_s` passed"""
    n, t0, since, last_log = psutil.cpu_count(), time.time(), None, 0.0
    while time.time() - t0 < max_s:
        busy = psutil.cpu_percent(interval=2.0) / 100 * n
        now = time.time()
        if busy < cores:
            since = since or now
            if now - since >= hold:
                print(f"[sweep] {time.strftime('%H:%M:%S')} quiet after {now - t0:.0f} s ({busy:.1f} busy cores)",
                      flush=True)
                return True
        else:
            since = None
        if now - last_log > 300:
            print(f"[sweep] {time.strftime('%H:%M:%S')} waiting for quiet: {busy:.1f} busy cores", flush=True)
            last_log = now
    print(f"[sweep] {time.strftime('%H:%M:%S')} not quiet within {max_s:.0f} s; going on under load", flush=True)
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip", default="")
    ap.add_argument("--quiet-cores", type=float, default=2.0)
    ap.add_argument("--quiet-hold", type=float, default=60)
    ap.add_argument("--wait-max", type=float, default=7200)
    ap.add_argument("--gate-wait", default="300", help="per round, when the step started on a quiet machine")
    ap.add_argument("--gate-budget", default="600", help="per (model, threads), when the step started quiet")
    a = ap.parse_args()
    skip = set(a.skip.split(","))
    runner = os.path.join(HERE, "run_bench.py")

    def gate_args():
        """quiet at the start: long per-round waits (a burst of load is skipped), capped per model; still busy after
        --wait-max: short waits, so the step ends in bounded time (its rounds are then recorded as not quiet)"""
        quiet = wait_for_quiet(a.quiet_cores, a.quiet_hold, a.wait_max)
        return ["--gate-wait", a.gate_wait, "--gate-budget", a.gate_budget] if quiet else \
            ["--gate-wait", "5", "--gate-budget", "40"]

    if "1" not in skip:
        g = gate_args()
        print(f"[sweep] 1: YOLO n + CNNs {g}", flush=True)
        subprocess.run([sys.executable, runner, "--groups", "yolo,tv"] + g, cwd=ROOT)
    if "2" not in skip:
        g = gate_args()
        print(f"[sweep] 2: YOLO s {g}", flush=True)
        subprocess.run([sys.executable, runner, "--groups", "yolos", "--stems", S_STEMS] + g, cwd=ROOT)
    if "3" not in skip:
        natives, stems = [], []
        for stem, var in VARIANTS:
            if os.path.exists(lib(f"{stem}_q8")) and os.path.exists(lib(f"{stem}_q8_{var}")):
                natives += ["--native", f"{stem}={lib(stem + '_q8')}", "--native", f"{stem}:var={lib(stem + '_q8_' + var)}"]
                stems.append(stem)
        g = gate_args()
        print(f"[sweep] 3: variants {stems} {g}", flush=True)
        if stems:
            subprocess.run([sys.executable, BENCH, "--models", ",".join(stems), "--engines", "native,native_var",
                            "--threads", "1,8", "--rounds", "8", "--block-ms", "1500", "--label", "fam_var_tv",
                            "--out", OUT, "--gate", "--gate-procs", GATE] + g + natives, cwd=ROOT)
        subprocess.run([sys.executable, os.path.join(HERE, "ab_gate.py")] + g, cwd=ROOT)
    print("[sweep] done", flush=True)


if __name__ == "__main__":
    main()
