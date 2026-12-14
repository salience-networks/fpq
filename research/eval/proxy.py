"""Fast accuracy proxy: drift of the detection head's raw outputs against fp32 on COCO val images.

For each variant: mean |d logit| over all classes at anchors whose fp32 max confidence > 0.001, and mean |d box|
in pixels at anchors with fp32 confidence > 0.25. Much less noisy than mAP on a small subset.

  python research/eval/proxy.py --variants fp32 w8_only a8pixel_only --images 64
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import numpy as np
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "research"))
sys.path.insert(0, os.path.join(ROOT, "research", "eval"))


def val_images(n):
    import cv2
    from ultralytics.data.augment import LetterBox

    lb = LetterBox(new_shape=(640, 640), auto=False, stride=32)
    files = sorted(glob.glob(os.path.join(ROOT, "datasets", "coco", "images", "val2017", "*.jpg")))[:n]
    for f in files:
        im = lb(image=cv2.imread(f))
        im = np.ascontiguousarray(im[..., ::-1].transpose(2, 0, 1))
        yield torch.from_numpy(im).float().unsqueeze(0) / 255.0


@torch.inference_mode()
def head_outputs(model, images):
    h = model.model[-1]
    caps = {}
    hooks = []
    for i in range(len(h.cv2)):
        hooks.append(h.cv2[i][-1].register_forward_hook(lambda m, a, o, i=i: caps.__setitem__(("box", i), o)))
        hooks.append(h.cv3[i][-1].register_forward_hook(lambda m, a, o, i=i: caps.__setitem__(("cls", i), o)))
    outs = []
    for x in images:
        caps.clear()
        model(x)
        logits = torch.cat([caps[("cls", i)].flatten(2) for i in range(len(h.cv2))], 2)[0]  # 80 x A
        boxes = torch.cat([caps[("box", i)].flatten(2) * float(h.stride[i]) for i in range(len(h.cv2))], 2)[0]
        outs.append((logits.clone(), boxes.clone()))
    for hk in hooks:
        hk.remove()
    return outs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", nargs="+", required=True)
    ap.add_argument("--images", type=int, default=64)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--weights", default=os.path.join(ROOT, "models", "yolo26n.pt"))
    ap.add_argument("--out", default=os.path.join(ROOT, "research", "results", "proxy.jsonl"))
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    from ultralytics import YOLO

    from coco_map import VARIANTS

    imgs = list(val_images(a.images))
    ref_model = YOLO(a.weights).model
    VARIANTS["fp32"](ref_model)
    ref = head_outputs(ref_model, imgs)
    for v in a.variants:
        model = YOLO(a.weights).model
        VARIANTS[v](model)
        out = head_outputs(model, imgs)
        dl, db, nl, nb = 0.0, 0.0, 0, 0
        for (l0, b0), (l1, b1) in zip(ref, out):
            conf = torch.sigmoid(l0).amax(0)
            m1 = conf > 0.001
            m2 = conf > 0.25
            dl += float((l1 - l0)[:, m1].abs().sum())
            nl += int(m1.sum()) * l0.shape[0]
            db += float((b1 - b0)[:, m2].abs().sum())
            nb += int(m2.sum()) * 4
        row = {"variant": v, "images": a.images, "dlogit": dl / max(nl, 1), "dbox_px": db / max(nb, 1)}
        print(json.dumps(row), flush=True)
        with open(a.out, "a") as f:
            f.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
