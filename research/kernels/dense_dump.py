"""Dump real Depth / SemanticSegment head tensors (inputs of every dense-op kernel) for dense_check.py / dense_bench.py.

Runs the PyTorch checkpoints on COCO val2017 images (plain resize to the task's export size: depth 768x768, semantic
1024x2048; pixels / 255, RGB) and saves, per model and image, NCHW float32 .npy files:
  depth: up1_x [1,256,24,24] + up1_r (feats[1]) -> upsample x2 (align_corners=True) + add
         up2_x [1,256,48,48] + up2_r (feats[0])
         ct_x  [1,128,96,96] (ConvTranspose2d input) + ct_w [128,128,2,2] + ct_b [128] + ct_y (its torch output)
         tail_x [1,1,192,192] (last conv output, before clamp) + cal.npy [cal_a, cal_b] + depth [1,1,768,768] (export)
  sem:   logits [1,19,128,256] + cls [1,1024,2048] uint8 (the export's interpolate + argmax)

    python research/kernels/dense_dump.py <out_dir> [--models n,s] [--images 2]
"""
from __future__ import annotations

import argparse
import os

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from ultralytics import YOLO

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
MODELS = os.path.join(ROOT, "models")
IMAGES = os.path.join(ROOT, "datasets", "coco", "images", "val2017")


def load_image(path: str, w: int, h: int) -> torch.Tensor:
    im = cv2.imread(path)[:, :, ::-1]  # BGR -> RGB
    im = cv2.resize(im, (w, h), interpolation=cv2.INTER_LINEAR)
    return torch.from_numpy(np.ascontiguousarray(im.transpose(2, 0, 1))).float().div(255.0)[None]


def head_inputs(model, x):
    """run the model and capture the head's input list"""
    head = model.model[-1]
    cap = {}

    def hook(mod, inp):
        cap["x"] = [t.detach().clone() for t in inp[0]]

    hdl = head.register_forward_pre_hook(hook)
    with torch.no_grad():
        model(x)
    hdl.remove()
    return cap["x"]


def save(d, name, t):
    np.save(os.path.join(d, name + ".npy"), t.detach().cpu().numpy() if torch.is_tensor(t) else t)


def dump_depth(size: str, images: list[str], out: str):
    y = YOLO(os.path.join(MODELS, f"yolo26{size}-depth.pt"))
    m = y.model.float().eval()
    h = m.model[-1]
    for k, img in enumerate(images):
        d = os.path.join(out, f"depth_{size}_{k}")
        os.makedirs(d, exist_ok=True)
        x = load_image(img, 768, 768)
        xs = head_inputs(m, x)
        with torch.no_grad():
            feats = [h.proj[i](xs[i]) for i in range(h.nl)]
            out_t = feats[-1]
            ups = []
            for i in range(h.nl - 2, -1, -1):
                ups.append((out_t, feats[i]))
                out_t = F.interpolate(out_t, scale_factor=2, mode="bilinear", align_corners=True) + feats[i]
                out_t = h.refine[i](out_t)
            t = h.head[0](out_t)
            ct = h.head[1]
            t2 = ct(t)
            tail = h.head[3](h.head[2](t2))
            h.export = True
            depth = h(xs)
            h.export = False
        save(d, "up1_x", ups[0][0]), save(d, "up1_r", ups[0][1])
        save(d, "up2_x", ups[1][0]), save(d, "up2_r", ups[1][1])
        save(d, "ct_x", t), save(d, "ct_w", ct.weight), save(d, "ct_b", ct.bias), save(d, "ct_y", t2)
        save(d, "tail_x", tail)
        save(d, "cal", np.array([h.cal_a.item(), h.cal_b.item()], np.float32))
        save(d, "depth", depth)
        print(f"{d}: up1 {tuple(ups[0][0].shape)} up2 {tuple(ups[1][0].shape)} ct {tuple(t.shape)} tail "
              f"{tuple(tail.shape)} [{tail.min():.2f}, {tail.max():.2f}] depth {tuple(depth.shape)}", flush=True)


def dump_sem(size: str, images: list[str], out: str):
    y = YOLO(os.path.join(MODELS, f"yolo26{size}-sem.pt"))
    m = y.model.float().eval()
    h = m.model[-1]
    for k, img in enumerate(images):
        d = os.path.join(out, f"sem_{size}_{k}")
        os.makedirs(d, exist_ok=True)
        x = load_image(img, 2048, 1024)
        xs = head_inputs(m, x)
        with torch.no_grad():
            logits = h.classifier(xs[0])
            h.export, h.format = True, "onnx"
            cls = h(xs)
            h.export, h.format = False, None
        save(d, "logits", logits), save(d, "cls", cls)
        print(f"{d}: logits {tuple(logits.shape)} [{logits.min():.2f}, {logits.max():.2f}] cls {tuple(cls.shape)} "
              f"{cls.dtype}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--models", default="n,s")
    ap.add_argument("--images", type=int, default=2)
    a = ap.parse_args()
    imgs = sorted(os.listdir(IMAGES))[: a.images]
    imgs = [os.path.join(IMAGES, f) for f in imgs]
    torch.set_num_threads(8)
    for s in a.models.split(","):
        dump_depth(s, imgs, a.out)
        dump_sem(s, imgs, a.out)


if __name__ == "__main__":
    main()
