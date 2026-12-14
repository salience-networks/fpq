"""Parameters and compute of the family-study models, computed locally, as multiply-accumulates (GMACs) for both
families: YOLO checkpoints fused (BatchNorm folded, as Ultralytics' model tables report them), parameter count and
Ultralytics' get_flops at 640 x 640 halved (get_flops counts 2 FLOPs per multiply-add); CNNs from torchvision's
weights metadata (num_params; _ops at 224 x 224, which already counts multiply-adds). Writes
research/families/results/model_info.json.

  python research/families/model_info.py
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import common  # noqa: E402

S_STEMS = ["yolov5su", "yolov8s", "yolov9s", "yolov10s", "yolo11s", "yolo12s"]


def main():
    out = {}
    from ultralytics import YOLO
    from ultralytics.utils.torch_utils import get_flops
    for stem in dict.fromkeys(common.YOLO_STEMS + S_STEMS):
        m = YOLO(os.path.join(common.ROOT, "models", f"{stem}.pt")).model.fuse(verbose=False)
        params = sum(p.numel() for p in m.parameters())
        gflops = get_flops(m, imgsz=640)
        out[stem] = {"params_m": round(params / 1e6, 2), "gflops": round(gflops, 1), "gmacs": round(gflops / 2, 2),
                     "source": "fused model: parameter count, ultralytics get_flops at 640 (GMACs = GFLOPs / 2)"}
    for stem in common.TV_STEMS:
        w = common.tv_weights(stem)
        out[stem] = {"params_m": round(w.meta["num_params"] / 1e6, 2), "gmacs": round(w.meta["_ops"], 2),
                     "weights": str(w).split(".")[-1], "source": "torchvision weights meta at 224 (_ops = GMACs)"}
    path = os.path.join(HERE, "results", "model_info.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=1)
    for k, v in out.items():
        print(k, v)


if __name__ == "__main__":
    main()
