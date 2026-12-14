"""Reference fp32 PyTorch validation of the n-scale YOLO26 task models on the prepared datasets.

Each run calls Ultralytics' own validator through YOLO(model).val(...) on CPU with at most --threads intra-op threads
and appends one JSON line to research/results/tasks_ref_fp32.jsonl: requested settings, the settings the validator
actually used (conf, iou, max_det, rect, end2end head, ...), image count, the full metrics dict, the docs n-scale
values for comparison and the wall-clock runtime (a correctness record, not a latency measurement: other jobs share
this CPU).

  toolchain/py/Scripts/python.exe -I research/eval/data/run_tasks_ref_fp32.py --runs seg,pose,obb,cls,sem,depth
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "research" / "eval" / "data"
OUT = ROOT / "research" / "results" / "tasks_ref_fp32.jsonl"
SCRATCH = Path(os.environ.get("TASKS_REF_RUNS", ROOT / "artifacts" / "tasks_ref_runs"))

COMMON = dict(device="cpu", workers=0, plots=False, verbose=True)  # quantize unset: fp32 on CPU
SEG = dict(model="yolo26n-seg.pt", imgsz=640, batch=16, rect=False, nms=False)
POSE = dict(model="yolo26n-pose.pt", imgsz=640, batch=16, rect=False, nms=False)
SEG_DOCS = {"metrics/mAP50-95(B)": 0.396, "metrics/mAP50-95(M)": 0.339}
POSE_DOCS = {"metrics/mAP50-95(P)": 0.572, "metrics/mAP50(P)": 0.833}
OBB_DOCS = {"test mAP50-95 (DOTAv1 test, multi-scale, DOTA server)": 0.524, "test mAP50": 0.789}
CLS_DOCS = {"ImageNet val top1": 0.714, "ImageNet val top5": 0.901}
SEM_DOCS = {"Cityscapes val mIoU (500 images, imgsz 2048)": 0.783}
DEPTH_DOCS = {"delta1 single-scale (median align)": 0.783, "delta1 TTA (table)": 0.882, "abs_rel (table, TTA)": 0.109,
              "rmse (table, TTA)": 0.414}

RUNS = {
    # instance segmentation, COCO val2017 (5000 images)
    "seg": dict(SEG, data="coco-seg-val.yaml", docs=SEG_DOCS,
                note="E2E head (nms=False), square 640 letterbox; scored against official COCO JSON (faster-coco-eval)"),
    "seg-yololabels": dict(SEG, data="coco-seg-val-yololabels.yaml", docs=SEG_DOCS,
                           note="as seg, but scored by Ultralytics' matcher against the converted polygon labels"),
    "seg-rect": dict(SEG, data="coco-seg-val.yaml", rect=True, docs=SEG_DOCS,
                     note="docs CLI defaults: rect=True batch=16 nms=False"),
    # pose, COCO val2017 person keypoints (2346 images)
    "pose": dict(POSE, data="coco-pose-val.yaml", docs=POSE_DOCS,
                 note="E2E head (nms=False), square 640; scored against person_keypoints_val2017.json"),
    "pose-yololabels": dict(POSE, data="coco-pose-val-yololabels.yaml", docs=POSE_DOCS,
                            note="as pose, but scored against the YOLO keypoint labels"),
    "pose-rect": dict(POSE, data="coco-pose-val.yaml", rect=True, docs=POSE_DOCS,
                      note="docs command: yolo pose val data=coco-pose.yaml nms=False (rect=True default)"),
    # oriented boxes, DOTAv1 val split into 1024 crops (5297 crops)
    "obb": dict(model="yolo26n-obb.pt", data="dota-val.yaml", imgsz=1024, batch=8, rect=False, nms=False,
                docs=OBB_DOCS, note="DOTAv1 val crops (not the docs test set / DOTA server protocol)"),
    # classification, ImageNetV2 MatchedFrequency (10000 images) instead of ImageNet val
    "cls": dict(model="yolo26n-cls.pt", data=str(ROOT / "datasets" / "imagenetv2-mf"), split="val", imgsz=224,
                batch=64, docs=CLS_DOCS, note="ImageNetV2-MF stands in for the registration-gated ImageNet val"),
    # semantic segmentation, cityscapes8 (4 val images, 1024x2048)
    "sem": dict(model="yolo26n-sem.pt", data="cityscapes8-val.yaml", imgsz=2048, batch=1, rect=True,
                docs=SEM_DOCS, note="docs command imgsz=2048 (rect=True default): 1024x2048 input, 4-image smoke test"),
    "sem-1024": dict(model="yolo26n-sem.pt", data="cityscapes8-val.yaml", imgsz=1024, batch=1, rect=False,
                     docs=SEM_DOCS, note="training imgsz 1024, square letterbox (512x1024 content), smoke test"),
    # depth, NYU Depth V2 Eigen test split (654 images)
    "depth": dict(model="yolo26n-depth.pt", data="nyu-depth-val.yaml", imgsz=768, batch=8, rect=False,
                  docs=DEPTH_DOCS, note="single-scale, 768x768 stretch, per-image median alignment (docs single-scale)"),
}


def to_builtin(x):
    """Convert numpy / torch scalars and containers to JSON-serializable Python objects."""
    if isinstance(x, dict):
        return {str(k): to_builtin(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [to_builtin(v) for v in x]
    if hasattr(x, "item") and getattr(x, "ndim", 0) == 0:
        return x.item()
    if hasattr(x, "tolist"):
        return x.tolist()
    if isinstance(x, Path):
        return x.as_posix()
    return x


def pin_threads(threads: int) -> None:
    """Cap Ultralytics' NUM_THREADS, which select_device('cpu') passes to torch.set_num_threads (default 8 here)."""
    import ultralytics.utils

    ultralytics.utils.NUM_THREADS = threads  # modules imported later copy this value
    for m in list(sys.modules.values()):
        if getattr(m, "__name__", "").startswith("ultralytics") and hasattr(m, "NUM_THREADS"):
            m.NUM_THREADS = threads


def run_one(name: str, threads: int) -> dict:
    """Run one validation and return its JSON record."""
    import torch

    from ultralytics import YOLO, __version__

    pin_threads(threads)
    cfg = dict(RUNS[name])
    docs, note = cfg.pop("docs"), cfg.pop("note")
    model_path = ROOT / "models" / cfg.pop("model")
    data = cfg.pop("data")
    data = data if Path(data).is_absolute() else str(DATA / data)
    kwargs = dict(COMMON, **cfg, data=data, project=str(SCRATCH), name=name, exist_ok=True)
    captured = {}

    def on_val_end(v):
        captured["torch_threads_during_val"] = torch.get_num_threads()
        a = v.args
        captured["resolved"] = {k: to_builtin(getattr(a, k, None)) for k in (
            "imgsz", "batch", "rect", "conf", "iou", "max_det", "nms", "augment", "quantize", "split", "save_json",
            "single_cls", "agnostic_nms", "retina_masks", "workers")}
        captured["end2end_head"] = bool(getattr(v, "end2end", False))
        captured["images"] = int(getattr(v, "seen", 0) or len(getattr(v.dataloader, "dataset", [])))
        captured["is_coco_json_scoring"] = bool(getattr(v, "is_coco", False))
        if name == "cls":  # per-class top-1 from the stored predictions: a wrong folder->class map collapses this
            pred = torch.cat(v.pred)[:, 0]
            tgt = torch.cat(v.targets)
            correct = torch.bincount(tgt[pred == tgt].long(), minlength=1000)
            total = torch.bincount(tgt.long(), minlength=1000)
            acc = correct.float() / total.clamp_min(1).float()
            captured["per_class_top1"] = {
                "classes": int((total > 0).sum()),
                "median": float(acc.median()),
                "classes_with_0_of_10": int((correct == 0).sum()),
                "classes_with_10_of_10": int((correct == 10).sum()),
            }
        if hasattr(v.metrics, "per_class_iou"):
            names = v.metrics.names or {}
            captured["per_class_iou"] = {names.get(i, str(i)): round(float(x), 4)
                                         for i, x in enumerate(v.metrics.per_class_iou)
                                         if v.metrics.nt_per_class[i] > 0}

    torch.set_num_threads(threads)
    model = YOLO(str(model_path))
    model.add_callback("on_val_end", on_val_end)
    t0 = time.perf_counter()
    metrics = model.val(**kwargs)
    dt = time.perf_counter() - t0
    rec = {
        "run": name,
        "task": model.task,
        "model": model_path.relative_to(ROOT).as_posix(),
        "data": Path(data).relative_to(ROOT).as_posix() if Path(data).is_relative_to(ROOT) else data,
        "note": note,
        "requested": {k: to_builtin(v) for k, v in kwargs.items() if k not in ("project", "name", "exist_ok")},
        **captured,
        "metrics": to_builtin(metrics.results_dict),
        "docs_n": docs,
        "runtime_s": round(dt, 1),
        "torch_threads": torch.get_num_threads(),
        "ultralytics": __version__,
        "torch": torch.__version__,
        "date": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    return rec


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True, help=f"comma list of {', '.join(RUNS)}")
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()
    for name in a.runs.split(","):
        rec = run_one(name, a.threads)
        with open(a.out, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        print("RESULT", json.dumps({k: rec[k] for k in ("run", "metrics", "runtime_s", "images")}), flush=True)
    return 0


if __name__ == "__main__":
    os.environ.setdefault("YOLO_OFFLINE", "true")
    os.environ.setdefault("YOLO_AUTOINSTALL", "false")
    _t = str(int(sys.argv[sys.argv.index("--threads") + 1])) if "--threads" in sys.argv else "6"
    for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[_v] = _t
    sys.exit(main())
