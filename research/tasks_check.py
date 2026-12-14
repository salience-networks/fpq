"""Fidelity checks of the qnative task engines (detect, segment, pose, obb, classify, semantic, depth).

  python research/tasks_check.py models/yolo26n-pose.pt --f32 F.dll --q8 Q.dll [--n-ref 10] [--n-q8 20] [--json OUT]

(a) the --fp32 engine against the PyTorch export-mode forward (zoo.load_ultralytics, the ONNX export's graph) on
    --n-ref real images: elementwise errors of every output, plus row matching for the detection-style outputs;
(b) the int8 engine against the fp32 engine on --n-q8 real images, with task-level agreement metrics:
    detect/obb: matched boxes (same class, IoU >= 0.5; OBB: probiou), score / angle differences;
    segment: also the mask IoU after Ultralytics' mask assembly (ops.process_mask, upsampled to the input);
    pose: keypoint pixel error; classify: top-1 / top-5 agreement and probability error;
    semantic: class-map pixel agreement; depth: relative error.
These are fidelity checks (engine against engine), not accuracy; the harness measures accuracy.
Images: COCO val2017 (detect, segment, pose; classify after imagenet10), dota8 + flips (obb), cityscapes8 +
street-fidelity crops (semantic), depth8-png + NYU val (depth). Also (--n-onnx) the contract and the fp32 engine
against the exported ONNX file in artifacts/tasks/onnx (onnxruntime).
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

from qnative import NativeModel, zoo  # noqa: E402

DS = os.path.join(ROOT, "datasets")


def _files(*patterns) -> list[str]:
    out = []
    for p in patterns:
        out += sorted(glob.glob(os.path.join(DS, p)))
    return out


def task_inputs(task: str, n: int, offset: int = 0) -> list[tuple[str, str]]:
    """(image path, flip) pairs; flip in '', 'h', 'v'"""
    coco = _files("coco/images/val2017/*.jpg")
    if task in ("detect", "segment", "pose"):
        base = [(p, "") for p in coco]
    elif task == "classify":  # imagenet10 holds "<name> copy.JPEG" duplicates: skipped
        inet = [p for p in _files("imagenet10/val/*/*.JPEG", "imagenet10/train/*/*.JPEG") if " copy" not in p]
        base = [(p, "") for p in inet] + [(p, "") for p in coco]
    else:
        small = {"obb": _files("dota8/images/train/*.jpg", "dota8/images/val/*.jpg"),
                 "semantic": _files("cityscapes8/images/train/*.png", "cityscapes8/images/val/*.png"),
                 "depth": _files("depth8-png/images/train/*.jpg", "depth8-png/images/val/*.jpg")}[task]
        base = [(p, f) for f in ("", "h", "v") for p in small]
        if task == "semantic":  # + the harness's unlabeled street crops (1:2, upscaled into 1024x2048)
            base = [(p, "") for p in small] + [(p, "") for p in _files("street-fidelity/images/*.png")]
        if task == "depth":
            base = [(p, "") for p in small] + [(p, "") for p in _files("nyu-depth-png/images/*.jpg",
                                                                        "nyu-depth-png/images/*/*.jpg")] + base[len(small):]
    return base[offset:offset + n]


def preprocess(path: str, flip: str, task: str, hw) -> np.ndarray:
    """float32 [1, 3, H, W] RGB in [0, 1]: Ultralytics' predictor preprocessing (letterbox, gray 114; classify:
    resize the short side and center-crop; depth: stretch)"""
    import cv2
    from ultralytics.data.augment import LetterBox
    H, W = hw
    im = cv2.imread(path)
    if flip == "h":
        im = im[:, ::-1]
    elif flip == "v":
        im = im[::-1]
    if task == "classify":
        h0, w0 = im.shape[:2]
        r = max(H, W) / min(h0, w0)
        im = cv2.resize(np.ascontiguousarray(im), (max(W, round(w0 * r)), max(H, round(h0 * r))),
                        interpolation=cv2.INTER_LINEAR)
        t, l = (im.shape[0] - H) // 2, (im.shape[1] - W) // 2
        im = im[t:t + H, l:l + W]
    else:  # depth: stretched to (H, W) (LetterBox scale_fill, the depth predictor's preprocessing)
        im = LetterBox(new_shape=(H, W), auto=False, stride=32, scale_fill=task == "depth")(image=np.ascontiguousarray(im))
    return np.ascontiguousarray(im[..., ::-1].transpose(2, 0, 1)[None], dtype=np.float32) / 255.0


# ---------------------------------------------------------------------------------------------- detection rows
def _iou_xyxy(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:4], b[None, :, 2:4])
    inter = np.clip(rb - lt, 0, None).prod(2)
    aa = np.clip(a[:, 2:4] - a[:, :2], 0, None).prod(1)
    ab = np.clip(b[:, 2:4] - b[:, :2], 0, None).prod(1)
    return inter / np.maximum(aa[:, None] + ab[None, :] - inter, 1e-9)


def _iou_obb(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    from ultralytics.utils.metrics import batch_probiou
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    return batch_probiou(torch.from_numpy(a[:, :5].astype(np.float32)), torch.from_numpy(b[:, :5].astype(np.float32))).numpy()


def det_boxes(rows: np.ndarray, task: str) -> np.ndarray:
    """[K, 4] xyxy (detect/segment/pose) or [K, 5] xywhr (obb: columns 0-3 and the angle at 6)"""
    if task == "obb":
        return np.concatenate([rows[:, :4], rows[:, 6:7]], 1)
    return rows[:, :4]


def match_rows(ref: np.ndarray, out: np.ndarray, task: str, conf: float = 0.25, iou_thr: float = 0.5):
    """COCO-style greedy matching with ref (the fp32 engine) as ground truth: out rows (conf > conf / 2) in
    descending score order each take the unmatched same-class ref row (conf > `conf`) of highest IoU >= iou_thr.
    Returns (ref index, out index, iou) pairs and the indices of out rows above `conf` left unmatched."""
    ri = np.where(ref[:, 4] > conf)[0]
    oi = np.where(out[:, 4] > conf / 2)[0]
    pairs = []
    if len(ri) and len(oi):
        iou = (_iou_obb if task == "obb" else _iou_xyxy)(det_boxes(ref[ri], task), det_boxes(out[oi], task))
        iou = np.where(ref[ri, 5][:, None] == out[oi, 5][None, :], iou, 0.0)
        ua = set()
        for b in np.argsort(-out[oi, 4], kind="stable"):
            col = [(iou[a, b], a) for a in range(len(ri)) if a not in ua and iou[a, b] >= iou_thr]
            if not col:
                continue
            v, a = max(col)
            ua.add(a)
            pairs.append((int(ri[a]), int(oi[b]), float(v)))
    matched_out = {b for _, b, _ in pairs}
    extra = [int(j) for j in np.where(out[:, 4] > conf)[0] if j not in matched_out]
    return pairs, extra


class Agg:
    """sums and maxima of named metrics over images"""

    def __init__(self):
        self.s, self.n, self.mx, self.mn = {}, {}, {}, {}

    def add(self, k, v, w=1):
        if v is None or (isinstance(v, float) and math.isnan(v)):
            return
        self.s[k] = self.s.get(k, 0.0) + float(v) * w
        self.n[k] = self.n.get(k, 0) + w
        self.mx[k] = max(self.mx.get(k, -math.inf), float(v))
        self.mn[k] = min(self.mn.get(k, math.inf), float(v))

    def mean(self, k):
        return self.s[k] / self.n[k] if self.n.get(k) else None

    def max(self, k):
        return self.mx.get(k)

    def min(self, k):
        return self.mn.get(k)


def det_metrics(ref_outs, outs, task: str, H: int, W: int, agg: Agg, proto=None):
    """task-level agreement of one image's detection-style outputs (rows [1, K, D]); ref = fp32 engine"""
    ref, out = ref_outs[0][0], outs[0][0]
    pairs, extra = match_rows(ref, out, task)
    nref = int((ref[:, 4] > 0.25).sum())
    agg.add("ref_dets", nref, 1)
    agg.add("matched", len(pairs), 1)
    agg.add("extra_dets", len(extra), 1)
    for a, b, v in pairs:
        agg.add("iou", v)
        agg.add("dscore", abs(float(ref[a, 4] - out[b, 4])))
        if task == "obb":
            d = abs(float(ref[a, 6] - out[b, 6])) % math.pi
            agg.add("dangle", min(d, math.pi - d))
        if task == "pose":
            kr, ko = ref[a, 6:].reshape(-1, 3), out[b, 6:].reshape(-1, 3)
            vis = kr[:, 2] > 0.5
            if vis.any():
                e = np.linalg.norm(kr[vis, :2] - ko[vis, :2], axis=1)
                for v_ in e:
                    agg.add("kpt_px", float(v_))
            agg.add("dvis", float(np.abs(kr[:, 2] - ko[:, 2]).mean()))
    if task == "segment" and pairs:
        from ultralytics.utils import ops
        pr, po = torch.from_numpy(ref_outs[1][0]), torch.from_numpy(outs[1][0])
        ia = [a for a, _, _ in pairs]
        ib = [b for _, b, _ in pairs]
        mr = ops.process_mask(pr, torch.from_numpy(ref[ia, 6:]), torch.from_numpy(ref[ia, :4]), (H, W), upsample=True)
        mo = ops.process_mask(po, torch.from_numpy(out[ib, 6:]), torch.from_numpy(out[ib, :4]), (H, W), upsample=True)
        inter = (mr & mo).flatten(1).sum(1).double()
        union = (mr | mo).flatten(1).sum(1).double()
        for v in (inter / union.clamp(min=1)).tolist():
            agg.add("mask_iou", v)
        d = np.abs(ref_outs[1].astype(np.float64) - outs[1].astype(np.float64))
        agg.add("proto_rel", float(d.mean() / max(1e-9, np.abs(ref_outs[1]).mean())))


def summarize_det(agg: Agg, task: str) -> dict:
    nref = agg.s.get("ref_dets", 0)
    r = {"ref_dets": int(nref), "match_rate": (agg.s.get("matched", 0) / nref) if nref else None,
         "extra_per_img": agg.mean("extra_dets"), "mean_iou": agg.mean("iou"), "mean_dscore": agg.mean("dscore"),
         "max_dscore": agg.max("dscore")}
    if task == "obb":
        r.update(mean_dangle=agg.mean("dangle"), max_dangle=agg.max("dangle"))
    if task == "pose":
        r.update(mean_kpt_px=agg.mean("kpt_px"), max_kpt_px=agg.max("kpt_px"), mean_dvis=agg.mean("dvis"))
    if task == "segment":
        r.update(mean_mask_iou=agg.mean("mask_iou"), min_mask_iou=agg.min("mask_iou"),
                 proto_rel_err=agg.mean("proto_rel"))
    return r


def _r(v, nd=5):
    return None if v is None else (round(v, nd) if isinstance(v, float) else v)


# ---------------------------------------------------------------------------------------------- checks
def elementwise(ref_outs, outs, agg: Agg, prefix: str):
    for k, (r, o) in enumerate(zip(ref_outs, outs)):
        if r.dtype == np.uint8 or o.dtype == np.uint8:
            agg.add(f"{prefix}{k}_equal", float(np.mean(r == o)))
            continue
        d = np.abs(r.astype(np.float64) - o.astype(np.float64))
        agg.add(f"{prefix}{k}_max_abs", float(d.max()))
        agg.add(f"{prefix}{k}_max_rel", float(d.max() / max(1e-12, np.abs(r).max())))


def check_f32(model, f32: NativeModel, task: str, hw, inputs) -> dict:
    """the fp32 engine against the PyTorch export-mode forward"""
    agg, aggd = Agg(), Agg()
    for path, flip in inputs:
        x = preprocess(path, flip, task, hw)
        with torch.no_grad():
            ref = model(torch.from_numpy(x))
        ref = [t.numpy() for t in (ref if isinstance(ref, (list, tuple)) else [ref])]
        outs = f32.run(x)
        elementwise(ref, outs, agg, "out")
        if task in ("detect", "segment", "pose", "obb"):
            pairs, extra = match_rows(ref[0][0], outs[0][0], task, iou_thr=0.9)
            n = int((ref[0][0][:, 4] > 0.25).sum())
            aggd.add("ref_dets", n, 1)
            aggd.add("matched", len(pairs), 1)
            aggd.add("extra_dets", len(extra), 1)
            for a, b, v in pairs:
                aggd.add("row_max_abs", float(np.abs(ref[0][0][a] - outs[0][0][b]).max()))
            # rows in the same order (exact top-k ties aside)
            aggd.add("rows_same_order", float(np.mean(np.all(np.abs(ref[0][0] - outs[0][0]) < 1e-2, axis=1))))
        if task == "classify":
            aggd.add("top1_agree", float(np.argmax(ref[0]) == np.argmax(outs[0])))
        if task == "depth":
            aggd.add("rel_err", float((np.abs(ref[0] - outs[0]) / np.maximum(np.abs(ref[0]), 1e-6)).max()))
    res = {k: _r(agg.max(k), 7) for k in agg.s if k.endswith(("max_abs", "max_rel"))}
    res.update({k: _r(agg.mean(k), 6) for k in agg.s if k.endswith("_equal")})
    if aggd.s:
        if "ref_dets" in aggd.s:
            nref = aggd.s["ref_dets"]
            res.update(ref_dets=int(nref), match_rate=_r(aggd.s.get("matched", 0) / nref if nref else None),
                       extra_dets=int(aggd.s.get("extra_dets", 0)), row_max_abs=_r(aggd.max("row_max_abs"), 6),
                       rows_same_order=_r(aggd.mean("rows_same_order"), 4))
        if "top1_agree" in aggd.s:
            res["top1_agree"] = _r(aggd.mean("top1_agree"), 4)
        if "rel_err" in aggd.s:
            res["max_rel_err"] = _r(aggd.max("rel_err"), 7)
    res["images"] = len(inputs)
    return res


def check_onnx(onnx_path: str, f32: NativeModel, task: str, hw, inputs) -> dict:
    """the contract against the exported ONNX file (onnxruntime): output count, order, shapes and dtypes, and the
    fp32 engine's outputs against ONNX Runtime's on a few images"""
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.intra_op_num_threads = 8
    sess = ort.InferenceSession(onnx_path, so, providers=["CPUExecutionProvider"])
    dt = {"tensor(float)": "f32", "tensor(uint8)": "u8", "tensor(int64)": "i64", "tensor(int32)": "i32"}
    want = [{"shape": list(o.shape), "dtype": dt.get(o.type, o.type)} for o in sess.get_outputs()]
    have = [{"shape": list(o["shape"]), "dtype": o["dtype"]} for o in f32.sig["outputs"]]
    res = {"contract_equal": want == have, "onnx_outputs": want}
    agg, aggd = Agg(), Agg()
    name = sess.get_inputs()[0].name
    for path, flip in inputs:
        x = preprocess(path, flip, task, hw)
        ref = sess.run(None, {name: x})
        outs = f32.run(x)
        if not res["contract_equal"]:
            break
        elementwise(ref, outs, agg, "out")
        if task in ("detect", "segment", "pose", "obb"):
            pairs, extra = match_rows(ref[0][0], outs[0][0], task, iou_thr=0.9)
            aggd.add("ref_dets", int((ref[0][0][:, 4] > 0.25).sum()), 1)
            aggd.add("matched", len(pairs), 1)
            for a_, b_, v in pairs:
                aggd.add("row_max_abs", float(np.abs(ref[0][0][a_] - outs[0][0][b_]).max()))
    res.update({k: _r(agg.max(k), 7) for k in agg.s if k.endswith(("max_abs", "max_rel"))})
    res.update({k: _r(agg.mean(k), 6) for k in agg.s if k.endswith("_equal")})
    if "ref_dets" in aggd.s:
        nref = aggd.s["ref_dets"]
        res.update(match_rate=_r(aggd.s.get("matched", 0) / nref if nref else None),
                   row_max_abs=_r(aggd.max("row_max_abs"), 6))
    res["images"] = len(inputs)
    return res


def check_q8(f32: NativeModel, q8: NativeModel, task: str, hw, inputs, model=None) -> dict:
    """the int8 engine against the fp32 engine (task-level agreement)"""
    H, W = hw
    agg = Agg()
    for path, flip in inputs:
        x = preprocess(path, flip, task, hw)
        ref = f32.run(x)
        outs = q8.run(x)
        elementwise(ref, outs, agg, "out")
        if task in ("detect", "segment", "pose", "obb"):
            det_metrics(ref, outs, task, H, W, agg)
        elif task == "classify":
            pr, po = ref[0][0], outs[0][0]
            agg.add("top1_agree", float(np.argmax(pr) == np.argmax(po)))
            t5r, t5o = set(np.argsort(-pr)[:5]), set(np.argsort(-po)[:5])
            agg.add("top5_overlap", len(t5r & t5o) / 5)
            agg.add("top1_in_top5", float(np.argmax(pr) in t5o))
            agg.add("max_dprob", float(np.abs(pr - po).max()))
            agg.add("dprob_top1", float(abs(pr[np.argmax(pr)] - po[np.argmax(pr)])))
        elif task == "semantic":
            agg.add("pixel_agree", float(np.mean(ref[0] == outs[0])))
        elif task == "depth":
            dr, do = ref[0].astype(np.float64), outs[0].astype(np.float64)
            rel = np.abs(do - dr) / np.maximum(dr, 1e-6)
            agg.add("mean_rel", float(rel.mean()))
            agg.add("max_rel", float(rel.max()))
            agg.add("delta_1.05", float(np.mean(np.maximum(do / dr, dr / do) < 1.05)))
    res = {}
    if task in ("detect", "segment", "pose", "obb"):
        res.update({k: _r(v) for k, v in summarize_det(agg, task).items()})
    elif task == "classify":
        res.update(top1_agree=_r(agg.mean("top1_agree"), 4), top5_overlap=_r(agg.mean("top5_overlap"), 4),
                   top1_in_top5=_r(agg.mean("top1_in_top5"), 4), max_dprob=_r(agg.max("max_dprob")),
                   mean_dprob_top1=_r(agg.mean("dprob_top1")))
    elif task == "semantic":
        res.update(pixel_agree=_r(agg.mean("pixel_agree"), 5))
    elif task == "depth":
        res.update(mean_rel=_r(agg.mean("mean_rel"), 6), max_rel=_r(agg.max("max_rel"), 4),
                   delta_1_05=_r(agg.mean("delta_1.05"), 5))
    res.update({k: _r(agg.mean(k), 6) for k in agg.s if k.endswith("_equal")})
    res["images"] = len(inputs)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("weights")
    ap.add_argument("--f32", required=True)
    ap.add_argument("--q8", default=None)
    ap.add_argument("--n-ref", type=int, default=10)
    ap.add_argument("--n-q8", type=int, default=20)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--n-onnx", type=int, default=3, help="images for the check against artifacts/tasks/onnx (0: off)")
    ap.add_argument("--json", default=None, help="write the result dict here")
    a = ap.parse_args()
    torch.set_num_threads(8)
    task = zoo.task_of(a.weights)
    hw = zoo.TASK_IMGSZ[task]
    f32 = NativeModel(a.f32, threads=a.threads)
    # the reference forward with the engine's own top-k rows (detection-style heads: output 0 is [1, max_det, D])
    max_det = f32.sig["outputs"][0]["shape"][1] if task in ("detect", "segment", "pose", "obb") else 1000
    model = zoo.load_ultralytics(a.weights, imgsz=hw if hw != (640, 640) else 640, max_det=max_det)
    t0 = time.time()
    res = {"stem": os.path.splitext(os.path.basename(a.weights))[0], "task": task, "imgsz": list(hw)}
    res["contract"] = [{"shape": o["shape"], "dtype": o["dtype"]} for o in f32.sig["outputs"]]
    res["f32_vs_torch"] = check_f32(model, f32, task, hw, task_inputs(task, a.n_ref))
    onnx_path = os.path.join(ROOT, "artifacts", "tasks", "onnx", res["stem"] + ".onnx")
    if a.n_onnx and os.path.exists(onnx_path):
        try:
            res["f32_vs_onnx"] = check_onnx(onnx_path, f32, task, hw, task_inputs(task, a.n_onnx))
        except ImportError as e:
            res["f32_vs_onnx"] = {"skipped": str(e)}
    if a.q8:
        q8 = NativeModel(a.q8, threads=a.threads)
        assert [o["shape"] for o in q8.sig["outputs"]] == [o["shape"] for o in f32.sig["outputs"]]
        res["q8_vs_f32"] = check_q8(f32, q8, task, hw, task_inputs(task, a.n_q8))
    res["check_s"] = round(time.time() - t0, 1)
    print(json.dumps(res, indent=1))
    if a.json:
        with open(a.json, "w") as f:
            json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
