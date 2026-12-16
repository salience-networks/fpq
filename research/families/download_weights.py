"""Download the checkpoints of the model-family study (2026-12-13) from their official public sources.

  * older Ultralytics YOLO detectors (n, s and m; YOLOv9 t, s and m): github.com/ultralytics/assets releases, through Ultralytics' own
    attempt_download_asset (the same URL and checks YOLO('yolov8n.pt') uses), saved as models/<name>.pt
  * torchvision ImageNet classifiers (DEFAULT weights): download.pytorch.org, through torchvision's own
    Weights.get_state_dict, cached under models/torch/hub/checkpoints

New files only: nothing that already exists under models/ is touched.

  python research/families/download_weights.py
"""
from __future__ import annotations

import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
MODELS = os.path.join(ROOT, "models")

YOLO_NAMES = ["yolov5nu", "yolov8n", "yolov9t", "yolov10n", "yolo11n", "yolo12n",
              "yolov5mu", "yolov8m", "yolov9m", "yolov10m", "yolo11m", "yolo12m",
              "yolov5su", "yolov8s", "yolov9s", "yolov10s", "yolo11s", "yolo12s"]
TV_MODELS = ["resnet18", "resnet50", "mobilenet_v2", "mobilenet_v3_large", "efficientnet_b0", "convnext_tiny",
             "vit_b_16"]


def main():
    from ultralytics.utils.downloads import attempt_download_asset
    for name in YOLO_NAMES:
        p = os.path.join(MODELS, name + ".pt")
        if os.path.exists(p):
            print(f"{name}: present ({os.path.getsize(p)} bytes)")
            continue
        got = attempt_download_asset(p)
        print(f"{name}: {got} ({os.path.getsize(got)} bytes)")

    import torch
    import torchvision.models as tvm
    torch.hub.set_dir(os.path.join(MODELS, "torch", "hub"))
    for name in TV_MODELS:
        w = tvm.get_model_weights(name).DEFAULT
        sd = w.get_state_dict(progress=False)
        acc = w.meta.get("_metrics", {}).get("ImageNet-1K", {})
        print(f"{name}: {w} params {sum(v.numel() for v in sd.values())} ImageNet-1K {acc}")
    sys.stdout.flush()


if __name__ == "__main__":
    main()
