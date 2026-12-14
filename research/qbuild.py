"""Build YOLO26 with qnative (int8 VNNI convs, dynamic activation grids) and check it against the PyTorch
emulation of the same integer arithmetic and against fp32.

  python research/qbuild.py models/yolo26n.pt --wq gptq --threads 8
"""
from __future__ import annotations

import argparse
import copy
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from qnative import BuildOptions, NativeModel, compile_graph, frontend, zoo  # noqa: E402
from quant import ptq  # noqa: E402


def load_image(path: str, size=640) -> np.ndarray:
    """RGB float32 [1, 3, H, W] in [0, 1], plain bilinear resize; size: int or (H, W)"""
    from PIL import Image
    h, w = (size, size) if isinstance(size, int) else (int(size[0]), int(size[1]))
    im = Image.open(path).convert("RGB").resize((w, h), Image.BILINEAR)
    a = np.asarray(im, dtype=np.float32) / 255.0
    return np.ascontiguousarray(a.transpose(2, 0, 1)[None])


def split_d2s_codes(quant: dict, wnames: set) -> dict:
    """ConvTranspose2d(k2, s2) codes [4*Cout, Cin, 1, 1] (rows (dy, dx, o), ptq.gptq_codes) -> the two lowered 1x1
    convs <W>_d2s0 / <W>_d2s1 of frontend._conv_t2 (rows dy = 0 and dy = 1, same per-row scales)"""
    out = {}
    for k, (Q, s) in quant.items():
        if k not in wnames and f"{k}_d2s0" in wnames and f"{k}_d2s1" in wnames:
            h = Q.shape[0] // 2
            out[f"{k}_d2s0"] = (np.ascontiguousarray(Q[:h]), np.ascontiguousarray(s[:h]))
            out[f"{k}_d2s1"] = (np.ascontiguousarray(Q[h:]), np.ascontiguousarray(s[h:]))
        else:
            out[k] = (Q, s)
    return out


def match(ref: np.ndarray, out: np.ndarray, conf: float = 0.25):
    r, o = ref[ref[:, 4] > conf], out[out[:, 4] > conf]
    if len(r) != len(o):
        return len(r), len(o), float("inf")
    r = r[np.lexsort((r[:, 0], r[:, 5], -r[:, 4]))]
    o = o[np.lexsort((o[:, 0], o[:, 5], -o[:, 4]))]
    return len(r), len(o), float(np.abs(r - o).max()) if len(r) else 0.0


def load_codes(path: str) -> dict:
    """quant dict {name: (Q int8, s float32)} from a codes.npz written by qbuild.py"""
    z = np.load(path)
    names = sorted({k[:-3] for k in z.files if k.endswith("__Q")})
    return {k: (z[k + "__Q"], z[k + "__s"]) for k in names}


def weight_codes(model, method: str, bits: int = 8, imgsz=640, mode: str = "letterbox") -> dict:
    """GPTQ: Hessians from 32 coco128 train images at the task's input size (letterboxed; classify: center crop)"""
    if method == "gptq":
        if (imgsz, mode) == (640, "letterbox") or (tuple(np.atleast_1d(imgsz)) == (640, 640) and mode == "letterbox"):
            Hs = ptq.calibrate_hessians(model, 32)  # the detection builds' call, unchanged
        else:
            Hs = ptq.calibrate_hessians(model, 32, imgsz=imgsz, mode=mode)
        return ptq.gptq_codes(model, Hs, bits)
    return ptq.rtn_codes(model, bits)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("weights", nargs="?", default=os.path.join(ROOT, "models", "yolo26n.pt"))
    ap.add_argument("--wq", default="gptq", choices=["gptq", "rtn"])
    ap.add_argument("--out", default=os.path.join(ROOT, "artifacts", "qnative"))
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--fp32", action="store_true", help="build the unquantized engine (pt2native path) instead")
    ap.add_argument("--cflags", default="", help="extra C compiler flags, e.g. -DQ8_EXACT_SILU")
    ap.add_argument("--suffix", default="", help="suffix for the artifact name")
    ap.add_argument("--taps", action="store_true", help="per-tap exact K x K consumers")
    ap.add_argument("--no-upcommute", action="store_true", help="disable the conv1x1/upsample commute rewrite")
    ap.add_argument("--codes", default=None, help="reuse int8 weight codes from a codes.npz (skips GPTQ)")
    ap.add_argument("--attn", type=int, default=0, help="int8 activation x activation matmuls with K >= this (0 = off)")
    ap.add_argument("--no-head", action="store_true", help="disable the exact head rewrite (sigmoid after max/gather)")
    ap.add_argument("--spec", type=int, default=1 << 30,
                    help="per-layer specialized tasks for int8 convs with max(IC, OC) <= this (0 = shared tasks)")
    ap.add_argument("--rfw", action="store_true",
                    help="receptive-field row windows for tensors read only by 3x3 pad-1 int8 convs (round 13)")
    ap.add_argument("--wino", action="store_true",
                    help="carry-sparse Winograd body for the measured 3x3 shapes (q8plan.plan_wino, runtime/q8_wino.h)")
    ap.add_argument("--band", action="store_true",
                    help="letterbox band reuse: rows whose receptive field is padding come from a reference run "
                         "(round 13b, qnative/band.py, runtime/q8_band.h)")
    ap.add_argument("--sparse", default=None, metavar="ROWS,CONF",
                    help="contract-exact sparse box branch (round 18): compute only the box tiles of the rows a "
                         "validator reads (conf > CONF among the first ROWS, e.g. 300,0.001); other rows' boxes are 0")
    ap.add_argument("--transpose", action="store_true",
                    help="build the transposed twin for portrait inputs (round 15, qnative/orient.py): kernels "
                         "transposed, box channels permuted; needs --codes (the original's codes are transposed)")
    ap.add_argument("--twin", default=None,
                    help="artifact dir of this build's --transpose twin (same flags): embed its weights as a second "
                         "set in this library, chosen by pt2n_select (one thread pool for both)")
    ap.add_argument("--max-det", type=int, default=1000,
                    help="rows of the end2end head's top-k: 1000 = the ONNX export contract (Ultralytics 8.4.234 "
                         "exports with PREDICT_MAX_DET = 1000; artifacts/tasks/onnx/*.onnx are [1, 1000, D]); "
                         "300 = the validator's default max_det (a top-k prefix: the first 300 of the 1000 rows)")
    ap.add_argument("--imgsz", default=None,
                    help="static input size H[,W] (default: the task's export size, zoo.TASK_IMGSZ)")
    ap.add_argument("--name", default=None, help="artifact name (default <stem>_q8<wq><suffix> / <stem>_fp32<suffix>)")
    a = ap.parse_args()
    torch.set_num_threads(8)

    base = os.path.splitext(os.path.basename(a.weights))[0]
    name = a.name or ((f"{base}_fp32" if a.fp32 else f"{base}_q8{a.wq}") + a.suffix)
    task = zoo.task_of(a.weights)
    if a.imgsz:
        hw = [int(v) for v in str(a.imgsz).split(",")]
        H, W = (hw[0], hw[-1])
    else:
        H, W = zoo.TASK_IMGSZ[task]
    imgsz = 640 if (H, W) == (640, 640) else (H, W)
    print(f"task {task}, input [1, 3, {H}, {W}], max_det {a.max_det}")
    if task != "detect":  # letterbox / contract-specific detection features, not validated on the other heads
        bad = [f for f, on in (("--band", a.band), ("--sparse", a.sparse), ("--transpose", a.transpose),
                               ("--twin", a.twin)) if on]
        if bad:
            sys.exit(f"qbuild: {' '.join(bad)}: detection checkpoints only (this one is {task})")
    model = zoo.load_ultralytics(a.weights, imgsz=imgsz, max_det=a.max_det)
    box_names = []
    if a.transpose:
        assert a.codes or a.fp32, "--transpose: give the original's --codes (GPTQ on the twin would differ)"
        from qnative.orient import transpose_model
        box_names = transpose_model(model)
        print(f"transposed twin: box convs permuted {box_names}")
    t0 = time.time()
    if a.codes and not a.fp32:
        quant = load_codes(a.codes)
        if a.transpose:
            from qnative.orient import transpose_quant
            quant = transpose_quant(quant, box_names)
        codes = {k[: -len("_weight")]: (torch.from_numpy(Q.astype(np.float32)), torch.from_numpy(s)) for k, (Q, s) in quant.items()}
        codes = {next(n for n, _ in model.named_modules() if n.replace(".", "_") == k): v for k, v in codes.items()}
    else:
        # calibration images (coco128) at the task's input size, with the task predictor's preprocessing
        codes = {} if a.fp32 else weight_codes(model, a.wq, imgsz=imgsz,
                                                 mode={"classify": "crop", "depth": "stretch"}.get(task, "letterbox"))
        quant = {k.replace(".", "_") + "_weight": (Q.numpy().astype(np.int8), s.numpy().astype(np.float32))
                 for k, (Q, s) in codes.items()}
    print(f"weight conversion ({a.wq}): {len(quant)} convs in {time.time() - t0:.1f}s")
    out_dir = os.path.join(a.out, name)
    os.makedirs(out_dir, exist_ok=True)
    if codes:
        np.savez_compressed(os.path.join(out_dir, "codes.npz"),
                            **{k + "__Q": v[0] for k, v in quant.items()}, **{k + "__s": v[1] for k, v in quant.items()})

    x = torch.zeros(1, 3, H, W)
    ep = frontend.export_module(model, (x,))
    g = frontend.import_exported(ep)
    wnames = {t.name for t in g.tensors() if t.is_const}
    quant = split_d2s_codes(quant, wnames)
    missing = [k for k in quant if k not in wnames]
    assert not missing, f"quantized weights not found in the IR: {missing[:5]}"
    cflags = a.cflags.split()
    twin_name = None
    if a.twin:
        assert not a.transpose, "--twin embeds a twin into the ORIGINAL model's build"
        twin_name = os.path.basename(os.path.normpath(a.twin))
        twin_bin = os.path.abspath(os.path.join(a.twin, twin_name + ".weights.bin")).replace("\\", "/")
        assert os.path.exists(twin_bin), twin_bin
        cflags.append(f'-DPT2N_TWIN_PATH="{twin_bin}"')
    lib = compile_graph(g, out_dir, name, BuildOptions(quant=quant, extra_cflags=cflags, q8_taps=a.taps,
                                                    q8_upcommute=not a.no_upcommute, q8_attn=a.attn,
                                                    q8_head=not a.no_head, q8_spec=a.spec, q8_rfw=a.rfw,
                                                    q8_wino=a.wino, q8_band=a.band,
                                                    q8_sparse=(tuple(t(v) for t, v in zip((int, float), a.sparse.split(",")))
                                                               if a.sparse else None)))
    if twin_name:  # the twin's weights must sit at the same offsets: same generated code, same blob size
        with open(os.path.join(out_dir, name + ".c")) as f:
            mine = f.read()
        with open(os.path.join(a.twin, twin_name + ".c")) as f:
            theirs = f.read().replace(twin_name, name)
        assert mine == theirs, f"--twin: {twin_name}.c differs from {name}.c (rebuild the twin with the same flags)"
        sz = [os.path.getsize(os.path.join(d, n + ".weights.bin")) for d, n in ((out_dir, name), (a.twin, twin_name))]
        assert sz[0] == sz[1], f"--twin: weight blobs of {sz[0]} and {sz[1]} bytes"
        print(f"twin: {twin_name} embedded as weight set 1 (same code, {sz[0]} bytes of weights)")
    nm = NativeModel(lib, threads=a.threads)

    img = os.path.join(os.path.dirname(__import__("ultralytics").__file__), "assets", "bus.jpg")
    if task != "detect":  # other tasks: every output against the PyTorch export-mode forward (research/tasks_check.py
        xi = torch.from_numpy(load_image(img, (H, W)))  # has the task-level fidelity metrics)
        outs = nm.run(xi.numpy())
        with torch.no_grad():
            ref = model(xi)
        ref = list(ref) if isinstance(ref, (list, tuple)) else [ref]
        for k, (o, r) in enumerate(zip(outs, ref)):
            r = r.numpy()
            err = np.abs(o.astype(np.float64) - r.astype(np.float64))
            print(f"output {k} {list(o.shape)} {o.dtype}: max |native - torch| = {err.max():.4g}, "
                  f"mean = {err.mean():.4g}, equal = {np.mean(o == r) * 100:.2f}%")
        print("lib:", lib)
        return
    xi = torch.from_numpy(load_image(img))
    out = nm.run(xi.numpy())[0][0]
    with torch.no_grad():
        ref = model(xi).numpy()[0]
        if codes:
            emu = copy.deepcopy(model)
            ptq.apply_int8(emu, None, a_mode="rtile", stem_image=True,
                           wdq_override={k: Q * s.reshape(-1, 1, 1, 1) for k, (Q, s) in codes.items()})
            emu_out = emu(xi).numpy()[0]
    print("native vs fp32  (n_ref, n_out, max err):", match(ref, out))
    if codes:
        print("native vs emu   (n_ref, n_out, max err):", match(emu_out, out))
        print("emu    vs fp32  (n_ref, n_out, max err):", match(ref, emu_out))
    print("top detections native:\n", np.round(out[:5], 2))
    print("lib:", lib)


if __name__ == "__main__":
    main()
