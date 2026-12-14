"""Semantic segmentation, int8 against fp32 on 200 unlabeled street scenes (research/eval/data/street-fidelity-200.txt).

Cityscapes is gated, so the semantic models' accuracy cannot be measured here on their own benchmark. This check runs
each scale's official ONNX export (ONNX Runtime fp32) and our FPQ int8 library on the same 1024x2048 input tensors
(Ultralytics' predictor preprocessing, research/tasks/export_all.preprocess) and compares the two uint8 class maps:

- pixel agreement (share of pixels with the same class), overall and per image;
- per-class IoU of the int8 map against the fp32 map, accumulated over all images, and its mean over the classes
  the fp32 maps contain (at least 0.01% of all pixels).

  python research/tasks/street_fidelity.py [--scales n,s,m,l,x] [--threads 4] [--limit 200]
Appends one JSON line per scale to research/results/tasks_street_fidelity.jsonl.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "research", "tasks"))
sys.path.insert(0, os.path.join(ROOT, "research", "eval"))
NAMES = ["road", "sidewalk", "building", "wall", "fence", "pole", "traffic light", "traffic sign", "vegetation",
         "terrain", "sky", "person", "rider", "car", "truck", "bus", "train", "motorcycle", "bicycle"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scales", default="n,s,m,l,x")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--limit", type=int, default=200)
    ap.add_argument("--build-suffix", default="_q8t")
    ap.add_argument("--out", default=os.path.join(ROOT, "research", "results", "tasks_street_fidelity.jsonl"))
    a = ap.parse_args()
    import onnxruntime as ort
    import torch

    from export_all import preprocess
    from native_engine import NativeLib

    torch.set_num_threads(a.threads)
    files = open(os.path.join(ROOT, "research", "eval", "data", "street-fidelity-200.txt"),
                 encoding="utf-8").read().split()[: a.limit]
    files = [f if os.path.isabs(f) else os.path.join(ROOT, f) for f in files]  # list is repository-relative
    t0 = time.time()
    xs = [np.ascontiguousarray(preprocess("semantic", (1024, 2048), f), dtype=np.float32) for f in files]
    print(f"preprocessed {len(xs)} images in {time.time() - t0:.1f}s", flush=True)
    for sc in a.scales.split(","):
        stem = f"yolo26{sc}-sem"
        so = ort.SessionOptions()
        so.intra_op_num_threads = a.threads
        sess = ort.InferenceSession(os.path.join(ROOT, "artifacts", "tasks", "onnx", stem + ".onnx"), so,
                                    providers=["CPUExecutionProvider"])
        iname = sess.get_inputs()[0].name
        import ast
        names = ast.literal_eval(sess.get_modelmeta().custom_metadata_map["names"])  # {id: name}, from the export
        assert [names[i] for i in range(19)] == NAMES, names
        dll =os.path.join(ROOT, "artifacts", "qnative", stem + a.build_suffix, stem + a.build_suffix + ".dll")
        lib = NativeLib(dll, threads=a.threads)
        conf = np.zeros((19, 19), dtype=np.int64)  # rows fp32 class, columns int8 class
        per_img = []
        t0 = time.time()
        for x in xs:
            ref = sess.run(None, {iname: x})[0].reshape(-1).astype(np.int64)
            got = lib.run(x)[0].reshape(-1).astype(np.int64)
            assert ref.shape == got.shape, (ref.shape, got.shape)
            per_img.append(float((ref == got).mean()))
            conf += np.bincount(ref * 19 + got, minlength=19 * 19)[: 19 * 19].reshape(19, 19)
        tp = np.diag(conf).astype(np.float64)
        ref_px, got_px = conf.sum(1), conf.sum(0)
        iou = tp / np.maximum(ref_px + got_px - tp, 1)
        present = ref_px >= 1e-4 * conf.sum()
        rec = {
            "time": time.strftime("%Y-%m-%dT%H:%M:%S"), "stem": stem, "lib": os.path.relpath(dll, ROOT),
            "images": len(xs), "threads": a.threads, "wall_s": round(time.time() - t0, 1),
            "pixel_agree": float(tp.sum() / conf.sum()),
            "per_image_agree": {"min": min(per_img), "median": float(np.median(per_img)),
                                "share_ge_99pct": float(np.mean(np.array(per_img) >= 0.99))},
            "miou_int8_vs_fp32": float(iou[present].mean()), "classes_present": int(present.sum()),
            "class_iou": {NAMES[i]: round(float(iou[i]), 4) for i in range(19) if present[i]},
            "fp32_pixel_share": {NAMES[i]: round(float(ref_px[i] / conf.sum()), 4) for i in range(19) if present[i]},
        }
        open(a.out, "a", encoding="utf-8").write(json.dumps(rec) + "\n")
        worst = sorted(rec["class_iou"].items(), key=lambda kv: kv[1])[:3]
        print(f"{stem}: pixel agreement {rec['pixel_agree']:.4%}, mIoU int8 vs fp32 {rec['miou_int8_vs_fp32']:.4f} "
              f"over {rec['classes_present']} classes, per-image min {rec['per_image_agree']['min']:.4f}, "
              f"worst classes {worst}, {rec['wall_s']}s", flush=True)
        del sess, lib


if __name__ == "__main__":
    main()
