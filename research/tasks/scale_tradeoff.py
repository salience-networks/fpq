"""Accuracy against speed per kind: official accuracy (Part 1 of the comparison report) next to the FPQ int8 latency
measured here (research/results/tasks_bench.jsonl, labels tasks_sweep_*), and what each step up in scale buys.

  python research/tasks/scale_tradeoff.py [--threads 8]
"""
import argparse
import json
import os

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
# kind -> (suffix, metric, official values n..x), from docs.ultralytics.com/models/yolo26 (fetched 2026-12-13)
OFFICIAL = {
    "Detection": ("", "mAP50-95", [40.1, 47.8, 52.5, 54.4, 56.9]),
    "Instance segmentation": ("-seg", "mask mAP50-95", [33.9, 40.0, 44.1, 45.5, 47.0]),
    "Semantic segmentation": ("-sem", "mIoU", [78.3, 80.8, 82.0, 82.9, 83.6]),
    "Depth estimation": ("-depth", "delta1 (TTA)", [0.882, 0.896, 0.921, 0.930, 0.933]),
    "Classification": ("-cls", "top-1", [71.4, 76.0, 78.1, 79.0, 79.9]),
    "Pose": ("-pose", "pose mAP50-95", [57.2, 63.0, 68.8, 70.4, 71.6]),
    "Oriented boxes": ("-obb", "mAP50-95 (test)", [52.4, 54.8, 55.3, 56.2, 56.7]),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=8)
    a = ap.parse_args()
    ms = {}
    for line in open(os.path.join(ROOT, "research", "results", "tasks_bench.jsonl"), encoding="utf-8"):
        r = json.loads(line)
        if (not r.get("smoke") and str(r.get("label", "")).startswith("tasks_sweep_") and r["engine"] == "native"
                and r["threads"] == a.threads):
            ms[r["stem"]] = r["stats_all"]["median_ms"]
    out = [f"| Kind | Metric | n | s | m | l | x |", "|---|---|---|---|---|---|---|"]
    steps = ["| Kind | n to s | s to m | m to l | l to x |", "|---|---|---|---|---|"]
    for kind, (suf, metric, acc) in OFFICIAL.items():
        t = [ms[f"yolo26{sc}{suf}"] for sc in "nsmlx"]
        dec = 3 if acc[0] < 1 else 1
        cell = lambda v, x: f"{v:.{dec}f} @ {x:.1f} ms" if x >= 10 else f"{v:.{dec}f} @ {x:.2f} ms"
        out.append(f"| {kind} | {metric} | " + " | ".join(cell(v, x) for v, x in zip(acc, t)) + " |")
        st = []
        for i in range(4):
            d = acc[i + 1] - acc[i]
            st.append((f"{d:+.3f}" if dec == 3 else f"{d:+.1f}") + f" for {t[i + 1] / t[i]:.2f}x time")
        steps.append(f"| {kind} | " + " | ".join(st) + " |")
    print(f"Official accuracy @ FPQ int8 latency, {a.threads} threads (ms):\n")
    print("\n".join(out))
    print(f"\nWhat each step up in scale buys (official accuracy) and costs (FPQ int8 latency, {a.threads} threads):\n")
    print("\n".join(steps))


if __name__ == "__main__":
    main()
