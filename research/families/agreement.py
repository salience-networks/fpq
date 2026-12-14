"""Per-image agreement on ImageNetV2 between each int8 library and our fp32 library of the same CNN (and between our
fp32 library and ONNX Runtime): share of the 10,000 images with the same top-1 class, and with the same top-5 set.
Reads the per-image top-5 files eval_imagenet.py writes (results/imagenet_<tag>.npz); full runs only.

  python research/families/agreement.py
"""
import glob
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import common  # noqa: E402


def load(stem, tag):
    p = os.path.join(HERE, "results", f"imagenet_{stem}_{tag}.npz")
    if not os.path.exists(p):
        return None
    d = np.load(p)
    return d["top5"] if len(d["labels"]) == 10000 else None


def main():
    print("| Model | build | top-1 same as our fp32 | top-5 set same | our fp32 vs ORT: top-1 same | "
          "top-1 change (points) | paired SE (points) | only fp32 right / only int8 right |")
    print("|---|---|---|---|---|---|---|---|")
    labels = {}
    for stem in common.TV_STEMS:
        p = os.path.join(HERE, "results", f"imagenet_{stem}_native_{stem}_f32.npz")
        if os.path.exists(p):
            labels[stem] = np.load(p)["labels"]
    for stem in common.TV_STEMS:
        f32, ort = load(stem, f"native_{stem}_f32"), load(stem, "ort")
        fo = f"{(f32[:, 0] == ort[:, 0]).mean() * 100:.2f}%" if f32 is not None and ort is not None else "-"
        for p in sorted(glob.glob(os.path.join(HERE, "results", f"imagenet_{stem}_native_{stem}_q8*.npz"))):
            tag = os.path.basename(p)[len(f"imagenet_{stem}_"):-4]
            q = load(stem, tag)
            if q is None or f32 is None:
                continue
            t1 = (q[:, 0] == f32[:, 0]).mean() * 100
            t5 = np.mean([set(a) == set(b) for a, b in zip(q, f32)]) * 100
            lab = labels[stem]
            rf, rq = f32[:, 0] == lab, q[:, 0] == lab
            b, c, n = int((rf & ~rq).sum()), int((~rf & rq).sum()), len(lab)
            # paired (McNemar) standard error of the accuracy difference, in points
            se = np.sqrt(b + c - (c - b) ** 2 / n) / n * 100
            print(f"| {stem} | {tag[len('native_'):]} | {t1:.2f}% | {t5:.2f}% | {fo} | {(c - b) / n * 100:+.2f} | "
                  f"{se:.2f} | {b} / {c} |")


if __name__ == "__main__":
    main()
