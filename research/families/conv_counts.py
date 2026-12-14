"""Per model: convs in the graph (our fp32 build's IR, before any int8 splitting), how many run on int8 (weight codes
in the int8 build's codes.npz), how many stay fp32, and the attention matmuls. Writes results/conv_counts.json.

  python research/families/conv_counts.py
"""
import collections
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import common  # noqa: E402

STEMS = ["yolov5nu", "yolov8n", "yolov9t", "yolov10n", "yolo11n", "yolo12n",
         "yolov5su", "yolov8s", "yolov9s", "yolov10s", "yolo11s", "yolo12s"] + list(common.TV_STEMS)


def ops(path):
    c = collections.Counter()
    for ln in open(path, encoding="utf-8", errors="replace"):
        k = ln.find("] = ")
        if k >= 0:
            c[ln[k + 4:ln.find("(", k)]] += 1
    return c


def main():
    out = {}
    for stem in STEMS:
        base = os.path.join(common.ROOT, "artifacts", "families")
        f32 = ops(os.path.join(base, f"{stem}_f32", f"{stem}_f32.ir.txt"))
        q8 = ops(os.path.join(base, f"{stem}_q8", f"{stem}_q8.ir.txt"))
        codes = np.load(os.path.join(base, f"{stem}_q8", "codes.npz"))
        n8 = sum(k.endswith("__Q") for k in codes.files)
        out[stem] = {"convs": f32["conv"], "int8_convs": n8, "fp32_convs": f32["conv"] - n8,
                     "int8_conv_nodes_after_split": q8["conv"] - (f32["conv"] - n8), "matmuls": f32.get("matmul", 0)}
        print(stem, out[stem])
    with open(os.path.join(HERE, "results", "conv_counts.json"), "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
