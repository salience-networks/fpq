"""Sanity-check the street-fidelity set with the fp32 semantic model: per-class pixel shares of the predicted maps.

Runs YOLO('models/yolo26n-sem.pt').predict on research/eval/data/street-fidelity-200.txt (1:2 crops; predict letterboxes
them to imgsz x imgsz/2 without padding) and prints the share of pixels per Cityscapes class and how many images
contain road, car and person. This is a plausibility check of the inputs, not an accuracy measurement (no labels).

  toolchain/py/Scripts/python.exe -I research/eval/data/check_street_fidelity.py --imgsz 1024 --threads 6
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
LIST = ROOT / "research" / "eval" / "data" / "street-fidelity-200.txt"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--imgsz", type=int, default=1024)
    ap.add_argument("--threads", type=int, default=6)
    a = ap.parse_args()
    import torch

    import ultralytics.utils
    from ultralytics import YOLO

    ultralytics.utils.NUM_THREADS = a.threads
    for m in list(sys.modules.values()):
        if getattr(m, "__name__", "").startswith("ultralytics") and hasattr(m, "NUM_THREADS"):
            m.NUM_THREADS = a.threads
    torch.set_num_threads(a.threads)
    files = [f if os.path.isabs(f) else str(ROOT / f) for f in LIST.read_text(encoding="utf-8").split()]
    model = YOLO(str(ROOT / "models" / "yolo26n-sem.pt"))
    names = model.names
    counts = torch.zeros(len(names), dtype=torch.float64)
    present = torch.zeros(len(names), dtype=torch.int64)
    shapes = set()
    for i in range(0, len(files), 8):
        for r in model.predict(files[i : i + 8], imgsz=a.imgsz, device="cpu", verbose=False):
            m = torch.as_tensor(r.semantic_mask.data).long().flatten()
            c = torch.bincount(m, minlength=len(names))[: len(names)].double()
            counts += c
            present += (c > 0.001 * m.numel()).long()  # class covers > 0.1% of the image
            shapes.add(tuple(r.orig_shape))
    share = counts / counts.sum()
    out = {
        "images": len(files),
        "imgsz": a.imgsz,
        "torch_threads": torch.get_num_threads(),
        "pixel_share": {names[i]: round(float(share[i]), 4) for i in share.argsort(descending=True).tolist()},
        "images_with_class_over_0.1pct": {names[i]: int(present[i]) for i in range(len(names))},
        "orig_shapes": sorted(shapes),
    }
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    os.environ.setdefault("YOLO_OFFLINE", "true")
    os.environ.setdefault("YOLO_AUTOINSTALL", "false")
    sys.exit(main())
