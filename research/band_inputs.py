"""Letterboxed COCO val inputs exactly as research/eval/native_map.py feeds them to the engine (ultralytics' own
validator: square 640 x 640 letterbox, rect=False, uint8 .float().div_(255)), saved as their uint8 codes for the band
reuse checks and timings (round 13b, BuildOptions.q8_band). x = float32(u8) / 255 reproduces the validator's tensor
bit for bit (checked for every image while saving).

  python research/band_inputs.py --subset 200 --out <file.npz>

The npz holds u8 [N, 3, 640, 640], the image files and their original (h, w).
"""
import argparse
import os
import sys

import numpy as np
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "research"))


def to_float(u8: np.ndarray) -> np.ndarray:
    """the validator's tensor from the saved codes: fp32 division by 255 (correctly rounded, as torch's div_)"""
    return np.ascontiguousarray(u8.astype(np.float32) / np.float32(255))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=os.path.join(ROOT, "models", "yolo26n.pt"))
    ap.add_argument("--subset", type=int, default=200)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.set_num_threads(2)
    from ultralytics import YOLO
    from ultralytics.models.yolo.detect import DetectionValidator

    yolo = YOLO(a.weights)
    calls = []  # per forward call: the batch's codes (the first call is the validator's warmup on an empty tensor)

    def forward(x, *args, **kwargs):  # [B, 3, 640, 640] in [0, 1]: record, answer with no detections
        xb = x.float().numpy()
        calls.append([np.rint(xb[i] * np.float32(255)).clip(0, 255).astype(np.uint8) for i in range(xb.shape[0])])
        if len(calls) > 1:  # every image of the dataloader: the codes reproduce the tensor bit for bit
            for i, u in enumerate(calls[-1]):
                assert np.array_equal(to_float(u).view(np.uint32), np.ascontiguousarray(xb[i]).view(np.uint32))
        return torch.zeros(x.shape[0], 1000, 6)

    yolo.model.forward = forward
    data = os.path.join(ROOT, "research", "eval", "coco_val.yaml")
    if a.subset:
        data = os.path.join(ROOT, "research", "eval", f"coco_val_first{a.subset}.yaml")
    args = dict(model=a.weights, data=data, imgsz=640, batch=16, save_json=False, device="cpu", rect=False,
                workers=0, plots=False, verbose=False, half=False, mode="val",
                project=os.path.join(ROOT, "research", "results", "runs"), name="band_inputs", exist_ok=True)
    validator = DetectionValidator(args=args)
    validator(model=yolo.model)
    ds = validator.dataloader.dataset
    files = [os.path.basename(f) for f in ds.im_files]
    shapes = np.array([lb["shape"] for lb in ds.labels], np.int32)  # original (h, w)
    saved = [u for c in calls[1:] for u in c]
    assert len(calls[0]) == 1 and len(saved) == len(files), (len(calls[0]), len(saved), len(files))
    np.savez(a.out, u8=np.stack(saved), files=np.array(files), shapes=shapes)
    print(f"saved {len(saved)} inputs to {a.out}")


if __name__ == "__main__":
    main()
