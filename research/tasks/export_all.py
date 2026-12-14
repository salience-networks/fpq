"""Export the 35 official YOLO26 checkpoints (7 tasks x 5 scales) to fp32 ONNX with Ultralytics' own exporter, record
params / GFLOPs / ONNX I/O, and check ONNX Runtime against the export-mode PyTorch forward on one real image.

  python research/tasks/export_all.py                          # full run (manifest overwritten): n of every task
                                                               # first, then s, m, l, x
  python research/tasks/export_all.py --scales n --tasks detect,semantic   # subset: manifest lines upserted by stem
  python research/tasks/export_all.py --only yolo26n-sem,yolo26s-obb       # same
  python research/tasks/export_all.py --resume                 # full run that skips stems already ok in the manifest

Per checkpoint (models/<stem>.pt, never modified: the export runs from a copy in --work):
  * task, class count, head; params and GFLOPs of the fused model with the unused one-to-many branch removed (the
    convention of the Ultralytics docs footnote), non-export inference mode, batch 1, at the native static input size,
    via ultralytics.utils.torch_utils.get_num_params / get_flops (thop's stride-aware proxy extrapolation). A direct
    thop count at the full input size is recorded as a cross-check (gflops_direct).
  * ONNX through ultralytics.engine.exporter.Exporter exactly as YOLO.export() calls it: format=onnx, batch 1, static
    shape, fp32, default opset (18 with torch 2.15) and simplify (onnxslim), default max_det (1000), and nms=False.
    In Ultralytics 8.4.x the export default nms=None selects the raw one-to-many output (e.g. [1, 84, 8400] for
    detect); nms=False keeps YOLO26's NMS-free one-to-one end2end head (e.g. [1, 1000, 6]). Written to
    artifacts/tasks/onnx/<stem>.onnx.
  * parity on one COCO val2017 image (a numerical check only), preprocessed the way Ultralytics' predictor does for
    the exported static model: LetterBox to the export size (pad 114, centred) for detect/segment/pose/obb/semantic,
    a stretch resize (DepthPredictor.scale_fill) for depth, classify_transforms (shorter side to 224 + centre crop)
    for classify; BGR->RGB, /255. The tensor is checked bit-for-bit against the real predictor's preprocess() on the
    exported file. Engines: the module the exporter traced (Exporter.model, export mode) in eager PyTorch, and ONNX
    Runtime (CPU EP, ORT_ENABLE_ALL, sequential, intra-op threads = --threads). Per output: max abs / relative
    differences. For end2end heads also the decoded predictions before the top-k (an extra ONNX output on an
    in-memory copy) and the order of the 1000 top-k rows; for semantic the upsampled logits before the ArgMax.
    Task-level: det/seg/pose/obb top detections agree (same class, IoU, score; seg mask IoU, pose keypoints, obb
    angle), classify same top-5, semantic class-map pixel agreement, depth relative error.
  * one JSON line per model in research/results/tasks_manifest.jsonl.
"""
from __future__ import annotations

import argparse
import gc
import json
import logging
import os
import platform
import shutil
import sys
import tempfile
import time
import traceback
import warnings
from collections import Counter
from copy import deepcopy
from pathlib import Path

# No network and no pip from inside Ultralytics: no analytics events, no downloads, no AutoUpdate.
os.environ["YOLO_OFFLINE"] = "1"
os.environ["YOLO_AUTOINSTALL"] = "false"

import numpy as np  # noqa: E402
import torch  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
MODELS = ROOT / "models"
OUT_DIR = ROOT / "artifacts" / "tasks" / "onnx"
MANIFEST = ROOT / "research" / "results" / "tasks_manifest.jsonl"
DEFAULT_IMAGE = ROOT / "datasets" / "coco" / "images" / "val2017" / "000000000139.jpg"

SCALES = ("n", "s", "m", "l", "x")
TASKS = ("detect", "segment", "semantic", "depth", "classify", "pose", "obb")
SUFFIX = {"detect": "", "segment": "-seg", "semantic": "-sem", "depth": "-depth", "classify": "-cls",
          "pose": "-pose", "obb": "-obb"}
IMGSZ = {"detect": (640, 640), "segment": (640, 640), "pose": (640, 640), "obb": (1024, 1024),
         "classify": (224, 224), "semantic": (1024, 2048), "depth": (768, 768)}  # (H, W)
E2E_TASKS = ("detect", "segment", "pose", "obb")

# task-level parity criteria
CONF = 0.25  # Ultralytics' predict default: detections at or above it are "the top detections"
MIN_TOP = 5  # fewer than 5 at CONF (e.g. a DOTA OBB model on a COCO image): compare the 5 highest-scoring instead
IOU_MIN = 0.99  # matched detection: same class, IoU (probiou for obb) >= IOU_MIN, |score difference| <= SCORE_TOL
SCORE_TOL = 1e-3
MASK_IOU_MIN = 0.99  # segment: binary-mask IoU of matched detections
KPT_TOL = 0.5  # pose: keypoint x/y difference of matched detections, pixels
SEM_AGREE_MIN = 0.9999  # semantic: fraction of class-map pixels that agree
DEPTH_REL_MAX = 1e-3  # depth: max |ort - torch| / torch
NUM_REL_MAX = 1e-3  # numerical sanity on order-free tensors (pre-top-k predictions, logits, probs): max |d| / max |ref|


def stem_of(scale: str, task: str) -> str:
    return f"yolo26{scale}{SUFFIX[task]}"


def rel(p) -> str:
    p = Path(p).resolve()
    try:
        return p.relative_to(ROOT).as_posix()
    except ValueError:
        return p.as_posix()


def jsonable(o):
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return rel(o)
    if isinstance(o, float) and not np.isfinite(o):
        return str(o)
    return o


class LogCapture(logging.Handler):
    """Collects WARNING+ records of the 'ultralytics' logger."""

    def __init__(self):
        super().__init__(logging.WARNING)
        self.msgs = []

    def emit(self, record):
        try:
            self.msgs.append(record.getMessage())
        except Exception:  # noqa: BLE001
            pass


def dedupe(msgs, cap=40, width=400):
    c = Counter(" ".join(str(m).split())[:width] for m in msgs)
    out = [f"{m} (x{n})" if n > 1 else m for m, n in c.items()]
    return out[:cap] + ([f"... {len(out) - cap} more"] if len(out) > cap else [])


# ----------------------------------------------------------------------------------------------- model helpers

def load_yolo(path):
    from ultralytics import YOLO
    return YOLO(str(path))


def model_stats(yolo, imgsz):
    """params / GFLOPs of the fused model with the one-to-many branch removed, like the exporter's own summary"""
    import thop
    from ultralytics.utils.torch_utils import get_flops, get_num_params

    out = {"params_checkpoint": int(get_num_params(yolo.model))}  # unfused, both heads (training graph)
    m = deepcopy(yolo.model).float().eval()
    for p in m.parameters():
        p.requires_grad = False
    if hasattr(m, "end2end"):
        m.end2end = True  # what the exporter sets for nms=False before it fuses
    m = m.fuse(verbose=False)
    out["params"] = int(get_num_params(m))
    t0 = time.perf_counter()
    out["gflops"] = float(get_flops(m, list(imgsz)))
    try:
        im = torch.zeros(1, 3, *imgsz)
        out["gflops_direct"] = float(thop.profile(deepcopy(m), inputs=[im], verbose=False)[0] / 1e9 * 2)
    except Exception as e:  # noqa: BLE001
        out["gflops_direct"] = None
        out["gflops_direct_error"] = f"{type(e).__name__}: {e}"
    out["flops_s"] = round(time.perf_counter() - t0, 2)
    head = m.model[-1]
    out["fused_head"] = {k: getattr(head, k) is not None for k in ("cv2", "one2one_cv2") if hasattr(head, k)}
    del m
    return out


def export_mode_model(pt_path, task: str, imgsz=None, max_det: int = 1000):
    """Eager replica of the module Ultralytics' exporter traces for format=onnx, nms=False, dynamic=False, batch 1
    (engine/exporter.py Exporter.__call__): end2end on, fused, export flags set. Used by bench.py's torch engine;
    export_all.py checks it is bit-identical to Exporter.model on the parity image (replica_bitexact)."""
    from ultralytics.nn.modules import C2f, SPPF, Classify, Detect
    from ultralytics.nn.modules.head import Depth, SemanticSegment

    imgsz = tuple(imgsz or IMGSZ[task])
    model = deepcopy(load_yolo(pt_path).model)
    if hasattr(model, "end2end"):
        model.end2end = True  # nms=False
    for p in model.parameters():
        p.requires_grad = False
    model.eval()
    model.float()
    model = model.fuse(verbose=False)
    for m in model.modules():
        if isinstance(m, SPPF):
            m.export = True
        if isinstance(m, (Classify, SemanticSegment, Depth)):
            m.export = True
            m.format = "onnx"
        if isinstance(m, Detect):
            m.dynamic = False
            m.export = True
            m.format = "onnx"
            available = sum(int(imgsz[0] / s) * int(imgsz[1] / s) for s in model.stride.tolist())
            m.max_det = min(max_det, available)
            m.agnostic_nms = False
            m.xyxy = False
            m.shape = None
        elif isinstance(m, C2f):
            m.forward = m.forward_split
    return model


def export_onnx(yolo, imgsz):
    """YOLO.export(format='onnx', imgsz=imgsz, nms=False) through the Exporter object, so the traced module stays
    reachable (Exporter.model). Everything else is the Ultralytics default (opset, simplify, max_det, fp32)."""
    from ultralytics.engine.exporter import Exporter

    custom = {"imgsz": list(imgsz), "batch": 1, "data": None, "device": None, "verbose": False}  # YOLO.export()
    args = {**yolo.overrides, **custom, "format": "onnx", "nms": False, "mode": "export"}
    exp = Exporter(overrides=args, _callbacks=yolo.callbacks)
    f = exp(model=yolo.model)
    return Path(f), exp


def onnx_io(path):
    import onnx

    m = onnx.load(str(path))
    init = {i.name for i in m.graph.initializer}

    def vi(v):
        t = v.type.tensor_type
        shape = [d.dim_value if d.HasField("dim_value") else (d.dim_param or None) for d in t.shape.dim]
        return {"name": v.name, "shape": shape, "dtype": np.dtype(onnx.helper.tensor_dtype_to_np_dtype(t.elem_type)).name}

    ops = Counter(n.op_type for n in m.graph.node)
    meta = {p.key: p.value for p in m.metadata_props}
    return {
        "inputs": [vi(v) for v in m.graph.input if v.name not in init],
        "outputs": [vi(v) for v in m.graph.output],
        "opset": {(o.domain or "ai.onnx"): o.version for o in m.opset_import},
        "ir_version": m.ir_version,
        "nodes": len(m.graph.node),
        "op_types": dict(sorted(ops.items(), key=lambda kv: -kv[1])),
        "metadata": {k: meta[k] for k in ("task", "imgsz", "batch", "end2end", "stride", "head", "version", "args")
                     if k in meta},
    }


# ----------------------------------------------------------------------------------------------- preprocessing

def preprocess(task: str, imgsz, img_path, stride=32) -> np.ndarray:
    """Ultralytics' predictor input for an exported static model of `task` (BasePredictor.pre_transform/_normalize_batch,
    DepthPredictor.scale_fill, ClassificationPredictor.setup_source/preprocess), as a float32 NCHW numpy array"""
    from ultralytics.data.augment import LetterBox, classify_transforms
    from ultralytics.utils.patches import imread

    im0 = imread(str(img_path))  # BGR uint8, as the image loader reads it
    imgsz = tuple(imgsz)
    if task == "classify":
        import torchvision.transforms as T
        from PIL import Image

        tf = classify_transforms(list(imgsz))
        tfl = tf.transforms  # Resize, CenterCrop, ToTensor, Normalize: host resize/crop on BGR, device normalize
        assert tuple(map(type, tfl)) == (T.Resize, T.CenterCrop, T.ToTensor, T.Normalize), tfl
        im = np.array(T.Compose(tfl[:2])(Image.fromarray(im0)))
        t = torch.from_numpy(im).unsqueeze(0).permute(0, 3, 1, 2).contiguous().flip(1).float().div_(255)
        return tfl[-1](t).numpy()
    from ultralytics.models.yolo.depth import DepthPredictor

    scale_fill = task == "depth" and DepthPredictor.scale_fill
    im = im0 if im0.shape[:2] == imgsz else LetterBox(imgsz, auto=False, scale_fill=scale_fill, stride=stride)(image=im0)
    t = torch.from_numpy(im).unsqueeze(0).permute(0, 3, 1, 2).contiguous().flip(1).float().div_(255)
    return t.numpy()


def predictor_input(onnx_path, task: str, img_path) -> np.ndarray:
    """The tensor Ultralytics' own predictor feeds the exported ONNX model (YOLO(onnx).predict() setup, no inference)"""
    from ultralytics import YOLO

    nthreads = torch.get_num_threads()
    try:
        ym = YOLO(str(onnx_path), task=task)
        args = {**ym.overrides, "conf": 0.25, "batch": 1, "save": False, "mode": "predict", "rect": True,
                "embed": None, "device": "cpu", "verbose": False}
        p = ym._smart_load("predictor")(overrides=args, _callbacks=ym.callbacks)
        p.setup_model(model=ym.model, verbose=False)
        p.setup_source(str(img_path))
        for _paths, im0s, _info in p.dataset:
            return p.preprocess(im0s).cpu().numpy()
    finally:
        torch.set_num_threads(nthreads)  # setup_model drops torch to 2 threads for ONNX backends


# ----------------------------------------------------------------------------------------------- engines

def ort_session(model, threads: int):
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(model if isinstance(model, bytes) else str(model), so,
                                providers=["CPUExecutionProvider"])


def flatten(y):
    if isinstance(y, torch.Tensor):
        return [y]
    if isinstance(y, (list, tuple)):
        return [t for v in y for t in flatten(v)]
    if isinstance(y, dict):
        return [t for v in y.values() for t in flatten(v)]
    return []


def torch_forward(model, x: np.ndarray, task: str):
    """export-mode forward; also returns the head's pre-top-k predictions (end2end) or upsampled logits (semantic)"""
    head = model.model[-1]
    extra = {}
    if task in E2E_TASKS and getattr(head, "end2end", False):
        orig = head.postprocess

        def capture(preds):
            extra["pre_topk"] = preds.detach().clone()
            return orig(preds)

        head.postprocess = capture
    try:
        with torch.inference_mode():
            y = model(torch.from_numpy(x))
            if task == "semantic":
                fmt = head.format
                head.format = "torchscript"  # the same head returns its upsampled logits instead of the class map
                try:
                    extra["logits"] = model(torch.from_numpy(x)).detach().clone()
                finally:
                    head.format = fmt
    finally:
        head.__dict__.pop("postprocess", None)
    outs = [t.detach().cpu().numpy() for t in flatten(y)]
    return outs, {k: v.cpu().numpy() for k, v in extra.items()}


def onnx_extra_outputs(onnx_path, task: str):
    """In-memory copy of the exported graph with an intermediate exposed as an extra output: the input of the end2end
    post-process (pre-top-k decoded predictions) or the ArgMax input (semantic logits). Returns (bytes, name) or None."""
    import onnx

    m = onnx.load(str(onnx_path))
    prod = {o: n for n in m.graph.node for o in n.output}
    name = None
    if task in E2E_TASKS:
        topk = next((n for n in m.graph.node if n.op_type == "TopK"), None)
        t = topk.input[0] if topk is not None else None
        for _ in range(4):  # TopK <- ReduceMax <- Split/Slice(scores) <- post-process input
            n = prod.get(t)
            if n is None:
                break
            if n.op_type in ("Split", "Slice"):
                name = n.input[0]
                break
            t = n.input[0]
    elif task == "semantic":
        am = next((n for n in m.graph.node if n.op_type == "ArgMax"), None)
        name = am.input[0] if am is not None else None
    if name is None:
        return None
    if name not in {o.name for o in m.graph.output}:
        m.graph.output.append(onnx.helper.make_tensor_value_info(name, onnx.TensorProto.FLOAT, None))
    return m.SerializeToString(), name


# ----------------------------------------------------------------------------------------------- comparisons

def diff_stats(ref: np.ndarray, other: np.ndarray) -> dict:
    r = {"shape_torch": list(ref.shape), "shape_ort": list(other.shape), "dtype_torch": ref.dtype.name,
         "dtype_ort": other.dtype.name}
    if ref.shape != other.shape:
        r["error"] = "shape mismatch"
        return r
    a, b = ref.astype(np.float64), other.astype(np.float64)
    d = np.abs(a - b)
    rng = float(np.abs(a).max()) if a.size else 0.0
    big = np.abs(a) > 1e-3 * rng if rng > 0 else np.zeros(a.shape, bool)
    r.update(max_abs=float(d.max()) if d.size else 0.0, mean_abs=float(d.mean()) if d.size else 0.0,
             max_abs_ref=rng, max_rel_range=float(d.max() / rng) if rng > 0 else None,
             max_rel_elem=float((d[big] / np.abs(a[big])).max()) if big.any() else None,
             exact_frac=float((d == 0).mean()) if d.size else 1.0)
    return r


def iou_xyxy(a, b):
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:4], b[None, :, 2:4])
    inter = np.clip(rb - lt, 0, None).prod(-1)
    aa = np.clip(a[:, 2:4] - a[:, :2], 0, None).prod(-1)
    ab = np.clip(b[:, 2:4] - b[:, :2], 0, None).prod(-1)
    return inter / (aa[:, None] + ab[None] - inter + 1e-9)


def pair_iou(task, A, B):
    if task == "obb":  # rows [x, y, w, h, score, cls, angle]
        from ultralytics.utils.metrics import batch_probiou

        xa = torch.from_numpy(A[:, [0, 1, 2, 3, 6]].astype(np.float32))
        xb = torch.from_numpy(B[:, [0, 1, 2, 3, 6]].astype(np.float32))
        return batch_probiou(xa, xb).numpy().astype(np.float64)
    return iou_xyxy(A[:, :4].astype(np.float64), B[:, :4].astype(np.float64))


def match_dets(task, a, b):
    """every top detection of `a` (rows [box(4), score, cls, extra], sorted by score) has a counterpart in all rows
    of `b`: same class, IoU >= IOU_MIN, |score difference| <= SCORE_TOL"""
    sel = np.flatnonzero(a[:, 4] >= CONF)
    basis = f"score>={CONF}"
    if len(sel) < MIN_TOP:
        sel = np.arange(min(MIN_TOP, len(a)))
        basis = f"top-{MIN_TOP} by score (fewer than {MIN_TOP} at score>={CONF})"
    A = a[sel]
    iou = pair_iou(task, A, b)
    iou = np.where(A[:, 5:6] == b[None, :, 5], iou, -1.0)
    j = iou.argmax(1)
    best = iou[np.arange(len(A)), j]
    ds = np.abs(A[:, 4].astype(np.float64) - b[j, 4])
    ok = (best >= IOU_MIN) & (ds <= SCORE_TOL)
    return {"basis": basis, "n": int(len(A)), "matched": int(ok.sum()), "min_iou": float(best.min()) if len(A) else None,
            "max_dscore": float(ds.max()) if len(A) else None, "pairs": [(int(i), int(k)) for i, k in zip(sel, j)],
            "ok": bool(ok.all())}


def order_prefix(a, b, box_tol=1.0):
    """length of the common prefix of the score-sorted top-k rows (same class, score within SCORE_TOL, box within
    box_tol px): later rows can swap places between engines when their scores are near-ties"""
    same = (a[:, 5] == b[:, 5]) & (np.abs(a[:, 4] - b[:, 4]) <= SCORE_TOL) & (np.abs(a[:, :4] - b[:, :4]).max(1) <= box_tol)
    n = len(a) if same.all() else int(np.argmin(same))
    return {"rows_same_order": n, "rows": len(a),
            "max_abs_in_prefix": float(np.abs(a[:n].astype(np.float64) - b[:n]).max()) if n else None,
            "score_at_first_divergence": float(a[n, 4]) if n < len(a) else None}


def seg_masks(rows, protos, idx):
    """binary masks (proto resolution) of the given rows: sigmoid(coef @ protos) cropped to the box, > 0.5"""
    c, mh, mw = protos.shape[1:]
    p = protos[0].reshape(c, -1).astype(np.float64)
    out = []
    for i in idx:
        r = rows[i].astype(np.float64)
        m = (1.0 / (1.0 + np.exp(-(r[6:6 + c] @ p)))).reshape(mh, mw)
        h, w = IMGSZ["segment"]
        x1, y1, x2, y2 = r[0] * mw / w, r[1] * mh / h, r[2] * mw / w, r[3] * mh / h
        xs, ys = np.arange(mw)[None, :], np.arange(mh)[:, None]
        out.append((m > 0.5) & (xs >= x1) & (xs < x2) & (ys >= y1) & (ys < y2))
    return out


def task_check(task, pt, ort_, extra_pt, extra_ort):
    """task-level verdict inputs; returns (dict, ok)"""
    if task in E2E_TASKS:
        a, b = pt[0][0], ort_[0][0]
        fwd, bwd = match_dets(task, a, b), match_dets(task, b, a)
        r = {"torch_in_ort": {k: v for k, v in fwd.items() if k != "pairs"},
             "ort_in_torch": {k: v for k, v in bwd.items() if k != "pairs"},
             "order": order_prefix(a, b),
             "n_torch_at_conf": int((a[:, 4] >= CONF).sum()), "n_ort_at_conf": int((b[:, 4] >= CONF).sum())}
        ok = fwd["ok"] and bwd["ok"]
        pairs = fwd["pairs"]
        if task == "segment" and pairs:
            mp = seg_masks(a, pt[1], [i for i, _ in pairs])
            mo = seg_masks(b, ort_[1], [k for _, k in pairs])
            ious = [float((x & y).sum() / max((x | y).sum(), 1)) if (x | y).any() else 1.0 for x, y in zip(mp, mo)]
            dcoef = max(float(np.abs(a[i, 6:].astype(np.float64) - b[k, 6:]).max()) for i, k in pairs)
            r["mask"] = {"min_mask_iou": min(ious), "mean_mask_iou": float(np.mean(ious)), "max_abs_mask_coef": dcoef}
            ok = ok and min(ious) >= MASK_IOU_MIN
        if task == "pose" and pairs:
            ka = np.stack([a[i, 6:].reshape(-1, 3) for i, _ in pairs]).astype(np.float64)
            kb = np.stack([b[k, 6:].reshape(-1, 3) for _, k in pairs]).astype(np.float64)
            dxy, dv = float(np.abs(ka[..., :2] - kb[..., :2]).max()), float(np.abs(ka[..., 2] - kb[..., 2]).max())
            r["keypoints"] = {"max_abs_xy_px": dxy, "max_abs_visibility": dv}
            ok = ok and dxy <= KPT_TOL
        if task == "obb" and pairs:
            da = max(float(abs(a[i, 6] - b[k, 6])) for i, k in pairs)
            dx = max(float(np.abs(a[i, :4].astype(np.float64) - b[k, :4]).max()) for i, k in pairs)
            r["obb"] = {"max_abs_angle_rad": da, "max_abs_xywh_px": dx}
        return r, ok
    if task == "classify":
        p, q = pt[0][0], ort_[0][0]
        t5p, t5o = np.argsort(-p, kind="stable")[:5], np.argsort(-q, kind="stable")[:5]
        r = {"top5_torch": t5p.tolist(), "top5_ort": t5o.tolist(), "top5_same": bool((t5p == t5o).all()),
             "top1_prob_torch": float(p[t5p[0]]), "top1_prob_ort": float(q[t5o[0]])}
        return r, r["top5_same"]
    if task == "semantic":
        mp, mo = pt[0], ort_[0]
        agree = float((mp == mo).mean())
        r = {"pixel_agreement": agree, "pixels_differ": int((mp != mo).sum()), "pixels": int(mp.size)}
        lg = extra_pt.get("logits")
        if lg is not None:
            am = lg.argmax(1).astype(mp.dtype)
            r["torch_logits_argmax_equals_torch_map"] = bool((am == mp).all())
            if (mp != mo).any():  # how close to a tie the disagreeing pixels are, in PyTorch's own logits
                top2 = np.sort(lg[0], axis=0)[-2:]
                margin = (top2[1] - top2[0])[(mp[0] != mo[0])]
                r["torch_top2_margin_at_disagreements"] = {"max": float(margin.max()), "median": float(np.median(margin))}
        return r, agree >= SEM_AGREE_MIN
    if task == "depth":
        d, e = pt[0].astype(np.float64), ort_[0].astype(np.float64)
        relerr = np.abs(e - d) / np.maximum(np.abs(d), 1e-12)
        r = {"max_rel": float(relerr.max()), "mean_rel": float(relerr.mean()), "depth_min": float(d.min()),
             "depth_max": float(d.max())}
        return r, r["max_rel"] <= DEPTH_REL_MAX
    return {}, False


def parity(task, exp_model, onnx_path, x, threads):
    t0 = time.perf_counter()
    pt, extra_pt = torch_forward(exp_model, x, task)
    t_pt = time.perf_counter() - t0
    sess = ort_session(onnx_path, threads)
    feed = {sess.get_inputs()[0].name: x}
    names = [o.name for o in sess.get_outputs()]
    t0 = time.perf_counter()
    ort_ = sess.run(None, feed)
    t_ort = time.perf_counter() - t0
    del sess
    res = {"outputs": [{"name": n, **diff_stats(a, b)} for n, a, b in zip(names, pt, ort_)],
           "n_outputs_torch": len(pt), "n_outputs_ort": len(ort_)}
    extra_ort = {}
    xo = onnx_extra_outputs(onnx_path, task)
    key = "pre_topk" if task in E2E_TASKS else "logits" if task == "semantic" else None
    if key and xo is not None and key in extra_pt:
        blob, name = xo
        s2 = ort_session(blob, threads)
        allnames = [o.name for o in s2.get_outputs()]
        vals = s2.run([name], feed)
        del s2, blob
        extra_ort[key] = vals[0]
        res[key] = {"onnx_tensor": name, **diff_stats(extra_pt[key], vals[0])}
        _ = allnames
    elif key:
        res[key] = {"error": "intermediate tensor not found in the ONNX graph or not captured in PyTorch"}
    tc, task_ok = task_check(task, pt, ort_, extra_pt, extra_ort)
    res["task"] = tc
    # numerical sanity on order-free tensors
    num = []
    if key and "max_rel_range" in res.get(key, {}):
        num.append(res[key]["max_rel_range"])
    if task in ("classify", "depth"):
        num.append(res["outputs"][0].get("max_rel_range"))
    if task == "segment":
        num.append(res["outputs"][1].get("max_rel_range"))  # protos
    num = [v for v in num if v is not None]
    num_ok = all(v <= NUM_REL_MAX for v in num)
    res["numerical_max_rel_range"] = max(num) if num else None
    shapes_ok = len(pt) == len(ort_) and all("error" not in o for o in res["outputs"])
    res["verdict"] = "PASS" if (task_ok and num_ok and shapes_ok) else ("WARN" if task_ok and shapes_ok else "FAIL")
    res["criteria"] = {"conf": CONF, "min_top": MIN_TOP, "iou_min": IOU_MIN, "score_tol": SCORE_TOL,
                       "mask_iou_min": MASK_IOU_MIN, "kpt_tol_px": KPT_TOL, "sem_agree_min": SEM_AGREE_MIN,
                       "depth_rel_max": DEPTH_REL_MAX, "num_rel_max": NUM_REL_MAX}
    res["torch_forward_s"], res["ort_run_s"] = round(t_pt, 3), round(t_ort, 3)
    return res, pt


# ----------------------------------------------------------------------------------------------- driver

def run_one(scale, task, a, work):
    from ultralytics import __version__ as ul_version

    stem = stem_of(scale, task)
    imgsz = IMGSZ[task]
    rec = {"stem": stem, "task": task, "scale": scale, "imgsz": list(imgsz), "status": "ok",
           "checkpoint": rel(MODELS / f"{stem}.pt")}
    cap = LogCapture()
    ul_log = logging.getLogger("ultralytics")
    ul_log.addHandler(cap)
    pt_copy = work / f"{stem}.pt"
    t_all = time.perf_counter()
    with warnings.catch_warnings(record=True) as wl:
        warnings.simplefilter("always")
        try:
            shutil.copy2(MODELS / f"{stem}.pt", pt_copy)
            yolo = load_yolo(pt_copy)
            if yolo.task != task:
                raise RuntimeError(f"checkpoint task {yolo.task!r} != expected {task!r}")
            head = yolo.model.model[-1]
            names = getattr(yolo.model, "names", None) or {}
            rec.update(head=type(head).__name__, nc=len(names), train_imgsz=(getattr(yolo.model, "args", {}) or {}).get("imgsz"),
                       stride=[float(s) for s in yolo.model.stride.tolist()])
            if hasattr(head, "kpt_shape"):
                rec["kpt_shape"] = list(head.kpt_shape)
            st = model_stats(yolo, imgsz)
            rec.update(st)
            rec["flops_note"] = ("params/gflops: Ultralytics get_num_params/get_flops on the fused model with the "
                                 "unused one-to-many branch removed (end2end=True), non-export eval mode, batch 1, "
                                 "input " + "x".join(map(str, imgsz)) + "; gflops_direct: thop at the full input size")
            print(f"[{stem}] params {st['params'] / 1e6:.2f} M, {st['gflops']:.2f} GFLOPs "
                  f"(direct {st['gflops_direct'] if st['gflops_direct'] is None else round(st['gflops_direct'], 2)})",
                  flush=True)

            t0 = time.perf_counter()
            f, exp = export_onnx(yolo, imgsz)
            rec["export_s"] = round(time.perf_counter() - t0, 2)
            dst = OUT_DIR / f"{stem}.onnx"
            OUT_DIR.mkdir(parents=True, exist_ok=True)
            if dst.exists():
                dst.unlink()
            shutil.move(str(f), str(dst))
            for left in work.glob(f"{stem}*"):  # nothing else of the export should remain next to the copy
                if left != pt_copy and left.is_file():
                    rec.setdefault("export_side_files", []).append(left.name)
            rec["onnx"] = rel(dst)
            rec["onnx_bytes"] = dst.stat().st_size
            rec.update(onnx_io(dst))
            ehead = exp.model.model[-1]
            rec["export"] = {"format": "onnx", "nms": exp.args.nms, "dynamic": exp.args.dynamic, "batch": exp.args.batch,
                             "simplify": exp.args.simplify, "opset_arg": exp.args.opset, "quantize": exp.args.quantize,
                             "input_shape": list(exp.im.shape), "end2end": bool(getattr(exp.model, "end2end", False)),
                             "max_det": getattr(ehead, "max_det", None), "output_shape_torch": exp.output_shape}
            print(f"[{stem}] exported in {rec['export_s']} s -> {rec['onnx']} "
                  f"outputs {[(o['name'], o['shape'], o['dtype']) for o in rec['outputs']]}", flush=True)

            img = Path(a.image)
            x = preprocess(task, imgsz, img, stride=int(max(yolo.model.stride.tolist())))
            pre = {"image": rel(img), "shape": list(x.shape),
                   "method": {"classify": "classify_transforms: resize shorter side to 224 (bilinear, antialias) + "
                                          "centre crop 224; BGR->RGB; /255; Normalize(0, 1)",
                              "depth": "LetterBox scale_fill (stretch to 768x768, no pad); BGR->RGB; /255"}.get(
                       task, "LetterBox " + "x".join(map(str, imgsz)) + " (keep ratio, centred, pad 114); BGR->RGB; /255")}
            if a.verify_preprocess:
                try:
                    xp = predictor_input(dst, task, img)
                    pre["matches_ultralytics_predictor"] = bool(xp.shape == x.shape and np.array_equal(xp, x))
                    if not pre["matches_ultralytics_predictor"]:
                        pre["predictor_max_abs"] = float(np.abs(xp - x).max()) if xp.shape == x.shape else "shape"
                        x = xp  # the predictor's own tensor is the reference input
                except Exception as e:  # noqa: BLE001
                    pre["matches_ultralytics_predictor"] = None
                    pre["predictor_error"] = f"{type(e).__name__}: {e}"
            t0 = time.perf_counter()
            par, pt_out = parity(task, exp.model, dst, x, a.threads)
            par["preprocess"] = pre
            par["threads"] = a.threads
            # the eager replica bench.py times must be the very module the exporter traced
            try:
                rep = export_mode_model(pt_copy, task, imgsz)
                rep_out, _ = torch_forward(rep, x, task)
                par["replica_bitexact"] = bool(len(rep_out) == len(pt_out) and
                                               all(np.array_equal(u, v) for u, v in zip(rep_out, pt_out)))
                del rep, rep_out
            except Exception as e:  # noqa: BLE001
                par["replica_bitexact"] = None
                par["replica_error"] = f"{type(e).__name__}: {e}"
            rec["parity_s"] = round(time.perf_counter() - t0, 2)
            rec["parity"] = par
            o0 = par["outputs"][0]
            print(f"[{stem}] parity {par['verdict']}: output0 max_abs {o0.get('max_abs')}, "
                  f"numerical max rel {par['numerical_max_rel_range']}, task {json.dumps(jsonable(par['task']))[:300]}",
                  flush=True)
            del exp, yolo
        except Exception as e:  # noqa: BLE001
            rec["status"] = "error"
            rec["error"] = f"{type(e).__name__}: {e}"
            rec["traceback"] = traceback.format_exc()[-3000:]
            print(f"[{stem}] ERROR {rec['error']}", flush=True)
        finally:
            ul_log.removeHandler(cap)
            for left in work.glob(f"{stem}*"):
                if left.is_file():
                    left.unlink()
    rec["warnings"] = dedupe(cap.msgs + [f"{w.category.__name__}: {w.message}" for w in wl])
    rec["total_s"] = round(time.perf_counter() - t_all, 2)
    rec["versions"] = {"ultralytics": ul_version, "torch": torch.__version__, "onnx": _ver("onnx"),
                       "onnxruntime": _ver("onnxruntime"), "onnxslim": _ver("onnxslim"), "thop": _ver("thop"),
                       "python": platform.python_version()}
    rec["timestamp"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    gc.collect()
    return jsonable(rec)


def _ver(mod):
    try:
        return __import__(mod).__version__
    except Exception:  # noqa: BLE001
        return None


def read_manifest(path):
    if not path.exists():
        return []
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return out


def write_manifest(path, recs):
    tmp = path.with_suffix(".jsonl.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")
    os.replace(tmp, path)


def snapshot(d):
    return {p.name: (p.stat().st_size, p.stat().st_mtime_ns) for p in sorted(Path(d).iterdir()) if p.is_file()}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scales", default=",".join(SCALES))
    ap.add_argument("--tasks", default=",".join(TASKS))
    ap.add_argument("--only", default="", help="comma-separated stems, e.g. yolo26n-sem,yolo26x")
    ap.add_argument("--threads", type=int, default=6, help="torch + ORT intra-op threads for the parity runs")
    ap.add_argument("--image", default=str(DEFAULT_IMAGE))
    ap.add_argument("--work", default=tempfile.gettempdir(), help="scratch dir for the checkpoint copies")
    ap.add_argument("--manifest", default=str(MANIFEST))
    ap.add_argument("--resume", action="store_true", help="skip stems already 'ok' in the manifest (keeps it)")
    ap.add_argument("--no-verify-preprocess", dest="verify_preprocess", action="store_false")
    a = ap.parse_args()

    torch.set_num_threads(a.threads)
    scales = [s for s in a.scales.split(",") if s]
    tasks = [t for t in a.tasks.split(",") if t]
    assert all(s in SCALES for s in scales) and all(t in TASKS for t in tasks), (scales, tasks)
    todo = [(s, t) for s in SCALES if s in scales for t in TASKS if t in tasks]  # n of every task first
    if a.only:
        only = {x.strip() for x in a.only.split(",") if x.strip()}
        todo = [(s, t) for s, t in todo if stem_of(s, t) in only]
        missing = only - {stem_of(s, t) for s, t in todo}
        assert not missing, f"unknown stems {missing}"
    full = not a.only and set(scales) == set(SCALES) and set(tasks) == set(TASKS)
    manifest = Path(a.manifest)
    manifest.parent.mkdir(parents=True, exist_ok=True)
    recs = read_manifest(manifest)
    if full and not a.resume:
        recs = []
        write_manifest(manifest, recs)  # a full run starts a fresh manifest
    if a.resume:
        done = {r["stem"] for r in recs if r.get("status") == "ok"}
        todo = [(s, t) for s, t in todo if stem_of(s, t) not in done]
    work = Path(tempfile.mkdtemp(prefix="yolo26_export_", dir=a.work))
    before = snapshot(MODELS)
    print(f"{len(todo)} checkpoints, threads {a.threads}, work dir {work}, manifest {manifest} "
          f"({'fresh' if full and not a.resume else 'upsert'})", flush=True)
    t0 = time.perf_counter()
    summary = []
    for s, t in todo:
        r = run_one(s, t, a, work)
        recs = [x for x in recs if x.get("stem") != r["stem"]] + [r]
        write_manifest(manifest, recs)
        summary.append((r["stem"], r["status"], (r.get("parity") or {}).get("verdict"), r.get("total_s")))
    try:
        work.rmdir()
    except OSError:
        pass
    after = snapshot(MODELS)
    changed = sorted(k for k in set(before) | set(after) if before.get(k) != after.get(k))
    print(f"done in {time.perf_counter() - t0:.0f} s; models/ unchanged: {not changed}" +
          (f" CHANGED: {changed}" if changed else ""), flush=True)
    for row in summary:
        print("  %-18s %-6s %-5s %s s" % row)
    return 0 if not changed else 1


if __name__ == "__main__":
    sys.exit(main())
