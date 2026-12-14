"""ImageNetV2 MatchedFrequency top-1 / top-5 of a torchvision CNN of the family study, with one engine:

  torch   the wrapped module (common.load_tv: BatchNorm folded, Normalize inside), fp32 eager
  ort     artifacts/tasks/onnx/<stem>.onnx under ONNX Runtime (CPU EP, ORT_ENABLE_ALL)
  native  a compiled qnative library of the same module (fp32 or int8)

Every engine gets the same input: the weights' own resize (antialias) + centre crop, as [0, 1] floats. Labels: the
dataset folder's wnid index in sorted order (= torchvision's class index). Per-image top-5 predictions are saved
so engines can be compared image by image.

  python research/families/eval_imagenet.py resnet50 --engine native --lib artifacts/families/resnet50_q8/resnet50_q8.dll
"""
from __future__ import annotations

import argparse
import datetime
import glob
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import common  # noqa: E402

DATA = os.path.join(common.ROOT, "datasets", "imagenetv2-mf", "val")
RESULTS = os.path.join(common.ROOT, "research", "families", "results")


def items(subset: int = 0) -> list[tuple[str, int]]:
    wnids = sorted(os.listdir(DATA))
    assert len(wnids) == 1000
    out = []
    for i, w in enumerate(wnids):
        for f in sorted(glob.glob(os.path.join(DATA, w, "*"))):
            out.append((f, i))
    if subset:
        idx = np.linspace(0, len(out) - 1, subset).round().astype(int)
        out = [out[k] for k in idx]
    return out


def engine(stem: str, name: str, lib: str | None, threads: int):
    if name == "torch":
        import torch
        torch.set_num_threads(threads)
        model = common.load_tv(stem)

        def run(x):
            with torch.inference_mode():
                return model(torch.from_numpy(x)).numpy()
        return run, {"torch": torch.__version__}
    if name == "ort":
        import onnxruntime as ort
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        so.inter_op_num_threads = 1
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        path = lib or os.path.join(common.ROOT, "artifacts", "tasks", "onnx", stem + ".onnx")
        sess = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
        iname = sess.get_inputs()[0].name
        return (lambda x: sess.run(None, {iname: x})[0]), {"onnxruntime": ort.__version__,
                                                          "onnx": os.path.relpath(path, common.ROOT)}
    from qnative import NativeModel
    nm = NativeModel(lib, threads=threads)
    return (lambda x: nm.run(x)[0]), {"lib": os.path.relpath(lib, common.ROOT).replace("\\", "/")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stem")
    ap.add_argument("--engine", required=True, choices=("torch", "ort", "native"))
    ap.add_argument("--lib", default=None)
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--subset", type=int, default=0, help="N evenly spaced images (0: all 10,000)")
    ap.add_argument("--tag", default=None)
    a = ap.parse_args()
    run, info = engine(a.stem, a.engine, a.lib, a.threads)
    data = items(a.subset)
    top5 = np.zeros((len(data), 5), np.int16)
    labels = np.array([lb for _, lb in data], np.int16)
    t0 = time.time()
    t_inf = 0.0
    for k, (f, _) in enumerate(data):
        x = common.tv_preprocess(a.stem, f)
        t1 = time.perf_counter()
        y = run(x)
        t_inf += time.perf_counter() - t1
        top5[k] = np.argsort(-y.reshape(-1))[:5]
    top1 = float((top5[:, 0] == labels).mean() * 100)
    top5a = float((top5 == labels[:, None]).any(1).mean() * 100)
    tag = a.tag or f"{a.stem}_{a.engine}" + (f"_{os.path.basename(os.path.dirname(a.lib))}" if a.lib else "")
    os.makedirs(RESULTS, exist_ok=True)
    np.savez_compressed(os.path.join(RESULTS, f"imagenet_{tag}.npz"), top5=top5, labels=labels)
    rec = {"stem": a.stem, "engine": a.engine, "tag": tag, "n": len(data), "top1": round(top1, 3),
           "top5": round(top5a, 3), "threads": a.threads, "infer_s": round(t_inf, 1), "wall_s": round(time.time() - t0, 1),
           "dataset": "ImageNetV2 MatchedFrequency (datasets/imagenetv2-mf/val)", **info,
           "date": datetime.datetime.now().isoformat(timespec="seconds")}
    with open(os.path.join(RESULTS, "imagenet.jsonl"), "a") as fo:
        fo.write(json.dumps(rec) + "\n")
    print(json.dumps(rec))


if __name__ == "__main__":
    main()
