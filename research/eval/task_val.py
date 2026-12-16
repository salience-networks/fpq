"""Accuracy of every YOLO26 task family with three engines through Ultralytics' own validators.

Engines -- everything but the forward pass is the same Ultralytics code:
  torch   the .pt checkpoint (Ultralytics PyTorchBackend), fp32
  ort     the ONNX export under ONNX Runtime (CPU EP, intra-op threads pinned to --threads)
  native  the SAME ONNX file loaded by Ultralytics, with ONNX Runtime's session.run() replaced by a call into a compiled
          native library that implements the ONNX export's I/O contract (research/eval/native_engine.py)

Hook: Ultralytics' validator builds `ultralytics.engine.validator.AutoBackend(model=...)`. That module-level name is
replaced by a subclass whose ONNX backend (a) creates the ORT session with --threads intra-op threads and (b) for
`native` swaps `backend.session` for a NativeSession. ONNXBackend.forward still runs its own
`self.session.run(self.output_names, {input: im.cpu().numpy()})`, so AutoBackend's batch handling and every pre- and
post-processing step stay untouched.

Settings, identical across engines for a task: imgsz = the ONNX input [H, W] (also forced for .pt: Ultralytics' val
would squash [H, W] to max(H, W)), rect=False, batch 1 (exports are static batch 1; --batch only applies to torch),
the head the ONNX was exported with (metadata end2end -> nms=False: the one-to-one top-k head without NMS; otherwise
nms=None: one-to-many head + Ultralytics NMS), Ultralytics' task defaults for conf/iou/max_det unless overridden, no
TTA unless --augment (torch only), plots off, fp32, CPU. --subset N uses Ultralytics' own per-split count
(fraction=[1, N, 1]): the first N images in sorted order for YOLO-format datasets (COCO keeps its official
annotation-file scoring), N evenly spaced samples for classification folders.

  python research/eval/task_val.py --task detect --engine ort --onnx artifacts/tasks/onnx/yolo26n.onnx \
      --data research/eval/coco_val.yaml --tag full_det_n_ort
  python research/eval/task_val.py --task detect --engine native --onnx artifacts/tasks/onnx/yolo26n.onnx \
      --lib artifacts/qnative/yolo26n_q8gptq_r13rfw/yolo26n_q8gptq_r13rfw.dll --native-check 8 --tag det_n_native
  python research/eval/task_val.py --task semantic --engine torch --onnx artifacts/tasks/onnx/yolo26n-sem.onnx \
      --tag sem_n_torch          (torch takes imgsz and head from the ONNX metadata)
  python research/eval/task_val.py --task detect --engine native --onnx X.onnx --lib X.dll --contract-only
  python research/eval/task_val.py --task semantic --engine native --lib @ort --native-check 4 --tag sem_loop
      (self-test of the native path with a second ONNX Runtime session as the "library": must equal --engine ort)
"""
from __future__ import annotations

import argparse
import ast
import datetime
import json
import os
import platform
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)

TASKS = ("detect", "segment", "pose", "obb", "classify", "semantic", "depth")
SUFFIX = {"detect": "", "segment": "-seg", "pose": "-pose", "obb": "-obb", "classify": "-cls", "semantic": "-sem",
          "depth": "-depth"}
SMOKE_DATA = {"detect": "coco8.yaml", "segment": "coco8-seg.yaml", "pose": "coco8-pose.yaml", "obb": "dota8.yaml",
              "classify": "imagenet10", "semantic": "cityscapes8.yaml", "depth": "depth8.yaml"}
E2E_TASKS = {"detect", "segment", "pose", "obb"}


def parse_hw(s) -> tuple[int, int] | None:
    """'640' -> (640, 640); '1024,2048' or '1024x2048' -> (1024, 2048)."""
    if s is None:
        return None
    v = [int(t) for t in str(s).lower().replace("x", ",").split(",") if t.strip()]
    if len(v) == 1:
        v *= 2
    if len(v) != 2:
        raise SystemExit(f"--imgsz {s!r}: give H or H,W")
    return v[0], v[1]


def resolve(p: str | None) -> str | None:
    """A path relative to the cwd or the workspace root, made absolute; dataset names (coco8.yaml) pass through."""
    if not p:
        return None
    for c in (p, os.path.join(ROOT, p)):
        if os.path.exists(c):
            return os.path.abspath(c)
    return p


def rel(p: str | None) -> str | None:
    """Workspace-relative path for the record (absolute if outside the workspace)."""
    if not p or not os.path.isabs(p):
        return p
    r = os.path.relpath(p, ROOT)
    return p if r.startswith("..") else r.replace("\\", "/")


def jsonable(x):
    """Recursively convert numpy / torch scalars and arrays to JSON types."""
    import numpy as np

    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return jsonable(x.tolist())
    if hasattr(x, "item") and callable(x.item) and getattr(x, "ndim", 0) == 0:
        return x.item()
    if isinstance(x, float) and x != x:
        return None
    if isinstance(x, (str, int, float, bool)) or x is None:
        return x
    return str(x)


def onnx_contract(path: str) -> dict:
    """The ONNX export's contract: Ultralytics metadata (task, imgsz, batch, head) and static I/O specs."""
    import onnxruntime as ort
    from native_engine import onnx_io
    from ultralytics.nn.backends.base import BaseBackend

    md = BaseBackend.read_metadata(path)
    if not md:
        raise SystemExit(f"{path}: no Ultralytics metadata (export it with Ultralytics' exporter, not torch.onnx)")

    def lit(k, default=None):
        v = md.get(k, default)
        return ast.literal_eval(v) if isinstance(v, str) and (v[:1] in "[{(" or v in ("True", "False")) else v

    args = lit("args", {}) or {}
    sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    ins, outs = onnx_io(sess)
    del sess
    fmt = lambda v: [[n, list(s), str(d)] for n, s, d in v]  # noqa: E731
    return {
        "path": path, "task": md.get("task"), "head": md.get("head"), "version": md.get("version"),
        "imgsz": [int(v) for v in lit("imgsz")], "batch": int(md.get("batch", 1)),
        "end2end": bool(lit("end2end", False) or args.get("nms")), "nms": args.get("nms"),
        "dynamic": bool(args.get("dynamic", False)), "inputs": fmt(ins), "outputs": fmt(outs),
        "kpt_shape": lit("kpt_shape"), "nc": len(lit("names", {}) or {}),
    }


def ckpt_imgsz(weights: str) -> tuple[int, int]:
    import torch

    ck = torch.load(weights, map_location="cpu", weights_only=False)
    s = (ck.get("train_args") or {}).get("imgsz", 640)
    return parse_hw(",".join(map(str, s)) if isinstance(s, (list, tuple)) else s)


class OvProxySession:
    """Drop-in for the onnxruntime.InferenceSession held by Ultralytics' ONNXBackend, for an OpenVINO IR of the same
    graph (YOLO-family study, 2026-12-14). OpenVINO lives in its own Python (toolchain/ov, no onnxruntime), so run()
    hands each input to a worker there (research/eval/ov_val_worker.py) through .npy/.npz files and returns its
    outputs in the ONNX output order; get_inputs()/get_outputs() and the rest come from the ONNX Runtime session."""

    def __init__(self, ort_session, xml: str, threads: int, ov_python: str):
        import atexit
        import subprocess
        import tempfile

        self.ort = ort_session
        self.input_name = ort_session.get_inputs()[0].name
        self.names = [o.name for o in ort_session.get_outputs()]
        self.dir = tempfile.mkdtemp(prefix="ov_val_")
        self.x_path, self.y_path = os.path.join(self.dir, "x.npy"), os.path.join(self.dir, "y.npz")
        worker = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ov_val_worker.py")
        self.p = subprocess.Popen([ov_python, worker, xml, str(threads)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  text=True, bufsize=1)
        line = self.p.stdout.readline()
        if not line.startswith("READY "):
            raise RuntimeError(f"OpenVINO worker failed to start: {line!r}")
        self.info = json.loads(line[6:])
        if sorted(self.info["outputs"]) != sorted(self.names) and len(self.info["outputs"]) != len(self.names):
            raise RuntimeError(f"OpenVINO outputs {self.info['outputs']} do not match the ONNX outputs {self.names}")
        self.calls = 0
        atexit.register(self.close)

    def run(self, output_names, input_feed, run_options=None):
        import numpy as np

        np.save(self.x_path, np.ascontiguousarray(input_feed[self.input_name]))
        self.p.stdin.write(f"{self.x_path} {self.y_path}\n")
        self.p.stdin.flush()
        reply = self.p.stdout.readline().strip()
        if reply != "ok":
            raise RuntimeError(f"OpenVINO worker: {reply!r}")
        with np.load(self.y_path) as z:
            got = {k: z[k] for k in z.files}
        self.calls += 1
        ov_names = self.info["outputs"]
        by_name = {n: got[f"o{i}"] for i, n in enumerate(ov_names)}
        out = []
        for i, n in enumerate(output_names or self.names):  # by name when the IR kept the ONNX names, else by order
            out.append(by_name[n] if n in by_name else got[f"o{self.names.index(n)}"])
        return out

    def close(self):
        import shutil

        if getattr(self, "p", None) is not None and self.p.poll() is None:
            try:
                self.p.stdin.write("quit\n")
                self.p.stdin.flush()
                self.p.wait(timeout=30)
            except Exception:  # noqa: BLE001
                self.p.kill()
        self.p = None
        shutil.rmtree(getattr(self, "dir", ""), ignore_errors=True)

    def __getattr__(self, k):
        return getattr(self.ort, k)


def install_hook(engine: str, threads: int, lib_path: str | None, task: str, check_calls: int, state: dict,
                 q_model: str | None = None, ov_python: str | None = None) -> None:
    """Replace the AutoBackend the validators build with one whose ONNX backend pins ORT threads and, for `native`,
    runs the native library behind the ONNX Runtime session's interface; for `ortq`, an ONNX Runtime session on the
    quantized model q_model; for `ov`, an OpenVINO IR (q_model) through OvProxySession."""
    import onnxruntime as ort
    import ultralytics.engine.validator as uv
    from native_engine import NativeSession, open_lib
    from ultralytics.nn.autobackend import AutoBackend
    from ultralytics.nn.backends import ONNXBackend

    class HarnessONNXBackend(ONNXBackend):
        def __init__(self, weight, device, fp16=False, format="onnx", session_options=None, cuda_options=None):
            if session_options is None:
                session_options = ort.SessionOptions()
                session_options.intra_op_num_threads = threads
                session_options.inter_op_num_threads = 1
            super().__init__(weight, device, fp16, format, session_options, cuda_options)
            state["providers"] = self.session.get_providers()
            state["intra_op_num_threads"] = session_options.intra_op_num_threads
            if engine == "native":
                lib = open_lib(lib_path, threads=threads, onnx_path=str(weight))
                state["lib"] = lib.describe()
                self.session = NativeSession(self.session, lib, task, bool(self.end2end), check_calls)
                state["session"] = self.session
            elif engine == "ortq":
                fp32_out = [o.name for o in self.session.get_outputs()]
                self.session = ort.InferenceSession(q_model, session_options, providers=["CPUExecutionProvider"])
                got = [o.name for o in self.session.get_outputs()]
                if got != fp32_out:
                    raise RuntimeError(f"{q_model}: outputs {got} differ from the ONNX export's {fp32_out}")
            elif engine == "ov":
                self.session = OvProxySession(self.session, q_model, threads, ov_python)
                state["ov"] = self.session.info

    class HarnessAutoBackend(AutoBackend):
        _BACKEND_MAP = {**AutoBackend._BACKEND_MAP, "onnx": HarnessONNXBackend}

    uv.AutoBackend = HarnessAutoBackend


def harness_validator(base, hw: tuple[int, int], holder: dict):
    """The task's own validator class with the exact [H, W] input for every engine, and its stats kept."""

    class HarnessValidator(base):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.args.imgsz = list(hw)  # BaseValidator squashes a list to max(H, W) for .pt; ONNX resets it to [H, W]
            holder["validator"] = self

        def __call__(self, *args, **kwargs):
            holder["stats"] = super().__call__(*args, **kwargs)
            return holder["stats"]

    HarnessValidator.__name__ = HarnessValidator.__qualname__ = base.__name__
    return HarnessValidator


def contract_only(a, onnx_path: str, contract: dict) -> None:
    """Load the ONNX export and the library, print the I/O mapping and native-vs-ORT differences on two inputs."""
    import numpy as np
    import onnxruntime as ort
    from native_engine import NativeSession, open_lib
    from ultralytics.utils import ASSETS

    so = ort.SessionOptions()
    so.intra_op_num_threads, so.inter_op_num_threads = a.threads, 1
    sess = NativeSession(ort.InferenceSession(onnx_path, so, providers=["CPUExecutionProvider"]),
                         open_lib(a.lib if a.lib == "@ort" else resolve(a.lib), threads=a.threads, onnx_path=onnx_path),
                         a.task, contract["end2end"], check_calls=2)
    print("ONNX inputs ", contract["inputs"], "\nONNX outputs", contract["outputs"])
    print("library     ", sess.lib.describe())
    print("plan        ", json.dumps(sess.adapter.plan), *sess.adapter.notes(), sep="\n  ")
    _, h, w = contract["inputs"][0][1][1:]
    import cv2

    im = cv2.imread(str(ASSETS / "bus.jpg"))[..., ::-1]
    r = min(h / im.shape[0], w / im.shape[1])
    nh, nw = round(im.shape[0] * r), round(im.shape[1] * r)
    canvas = np.full((h, w, 3), 114, np.uint8)
    canvas[(h - nh) // 2:(h - nh) // 2 + nh, (w - nw) // 2:(w - nw) // 2 + nw] = cv2.resize(im, (nw, nh))
    xs = [canvas.transpose(2, 0, 1)[None].astype(np.float32) / 255,
          np.random.default_rng(0).random((1, 3, h, w), dtype=np.float32)]
    for x in xs:
        sess.run(None, {sess.input_name: np.ascontiguousarray(x)})
    print("check (bus.jpg letterboxed, random):", json.dumps(sess.check.summary(), indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--task", required=True, choices=TASKS)
    ap.add_argument("--engine", required=True, choices=("torch", "ort", "native", "ortq", "ov"),
                    help="ortq: ONNX Runtime on --q-model (a statically quantized ONNX of the same graph); ov: OpenVINO "
                         "on --q-model (an IR .xml of the same graph), served by a worker in --ov-python")
    ap.add_argument("--q-model", default=None, help="ortq / ov: the quantized model run in place of --onnx (whose "
                    "metadata and I/O stay the contract)")
    ap.add_argument("--ov-python", default=os.path.join(ROOT, "toolchain", "ov", "Scripts", "python.exe"))
    ap.add_argument("--weights", default=None, help=".pt checkpoint for torch (default models/yolo26n<suffix>.pt)")
    ap.add_argument("--onnx", default=None,
                    help="the Ultralytics ONNX export = the contract (default artifacts/tasks/onnx/<weights stem>.onnx "
                         "if present); ort/native run it, torch takes imgsz and head from it")
    ap.add_argument("--lib", default=None, help="native library (DLL) implementing the ONNX contract; '@ort' runs a "
                    "second ONNX Runtime session through the native path (harness self-test, must equal --engine ort)")
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--data", default=None, help="dataset YAML/name (default: the task's tiny Ultralytics set)")
    ap.add_argument("--imgsz", default=None, help="H or H,W; only without an ONNX (must equal its input otherwise)")
    ap.add_argument("--subset", type=int, default=0, help="first N images (N >= 2), deterministic")
    ap.add_argument("--batch", type=int, default=1, help="torch only; ONNX exports are static batch 1")
    ap.add_argument("--conf", type=float, default=None, help="default: Ultralytics val (0.001, obb 0.01)")
    ap.add_argument("--iou", type=float, default=None, help="default: Ultralytics val (0.7)")
    ap.add_argument("--max-det", type=int, default=None, help="default: Ultralytics val (300, raised to the dataset max)")
    ap.add_argument("--augment", action="store_true", help="TTA (torch only; Ultralytics ignores it for exports)")
    ap.add_argument("--split", default="val")
    ap.add_argument("--native-check", type=int, default=0, metavar="K",
                    help="native: also run ONNX Runtime on the first K inferences and record the output differences")
    ap.add_argument("--contract-only", action="store_true",
                    help="native: print the ONNX/library I/O mapping and differences on two inputs, then exit")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--out", default=os.path.join(ROOT, "research", "results", "task_val.jsonl"))
    ap.add_argument("--keep-json", action="store_true",
                    help="keep the predictions.json Ultralytics writes for COCO-style sets (~100 MB per COCO run)")
    ap.add_argument("--verbose", action="store_true")
    a = ap.parse_args()

    os.environ["YOLO_AUTOINSTALL"] = "false"  # never pip-install from inside a measurement
    os.environ["OMP_NUM_THREADS"] = str(a.threads)
    import torch

    torch.set_num_threads(a.threads)
    import onnxruntime as ort
    import ultralytics
    from ultralytics import YOLO

    weights = resolve(a.weights) or os.path.join(ROOT, "models", f"yolo26n{SUFFIX[a.task]}.pt")
    stem = os.path.splitext(os.path.basename(weights))[0]
    onnx_path = resolve(a.onnx)
    if onnx_path is None and os.path.exists(p := os.path.join(ROOT, "artifacts", "tasks", "onnx", stem + ".onnx")):
        onnx_path = p
    if a.engine in ("ort", "native", "ortq", "ov") and not (onnx_path and os.path.isfile(onnx_path)):
        raise SystemExit(f"--engine {a.engine} needs --onnx (none given and {stem}.onnx not in artifacts/tasks/onnx)")
    if a.engine == "native" and not a.lib:
        raise SystemExit("--engine native needs --lib")
    q_model = resolve(a.q_model)
    if a.engine in ("ortq", "ov") and not (q_model and os.path.isfile(q_model)):
        raise SystemExit(f"--engine {a.engine} needs --q-model (a file; got {a.q_model})")
    lib_path = resolve(a.lib)
    if a.subset == 1:
        raise SystemExit("--subset must be >= 2 (Ultralytics reads a count of 1 as 'all')")

    contract = onnx_contract(onnx_path) if onnx_path else None
    if contract:
        if contract["task"] != a.task:
            raise SystemExit(f"{onnx_path} is a '{contract['task']}' export, not '{a.task}'")
        if contract["dynamic"] or contract["batch"] != 1:
            raise SystemExit(f"{onnx_path}: export with dynamic=False, batch=1 (the native contract is fixed-shape)")
    if a.contract_only:
        if not (contract and lib_path):
            raise SystemExit("--contract-only needs --onnx and --lib")
        return contract_only(a, onnx_path, contract)

    hw = tuple(contract["imgsz"]) if contract else (parse_hw(a.imgsz) or ckpt_imgsz(weights))
    if contract and a.imgsz and parse_hw(a.imgsz) != hw:
        raise SystemExit(f"--imgsz {a.imgsz} != the ONNX input {list(hw)}")
    warnings = []
    embedded_nms = bool(contract and contract["nms"])
    e2e = (contract["end2end"] and not embedded_nms) if contract else a.task in E2E_TASKS
    if embedded_nms:
        warnings.append("ONNX has embedded NMS (export nms=True): torch runs the validator's NMS, not identical")
    nms = False if (e2e and a.task in E2E_TASKS) else None
    head = ("e2e" if e2e else "nms") if a.task in E2E_TASKS else None
    data = resolve(a.data) or SMOKE_DATA[a.task]
    splits = ("train", "val", "test")
    fraction = 1.0
    if a.subset:
        fraction = [1.0, 1.0, 1.0]
        fraction[splits.index(a.split)] = a.subset
    tag = a.tag or f"{stem}_{a.task}_{a.engine}"

    state, holder = {}, {}
    if a.engine in ("ort", "native", "ortq", "ov"):
        install_hook(a.engine, a.threads, lib_path, a.task, a.native_check if a.engine == "native" else 0, state,
                     q_model=q_model, ov_python=a.ov_python)
    model = YOLO(weights if a.engine == "torch" else onnx_path, task=a.task)
    validator = harness_validator(model.task_map[a.task]["validator"], hw, holder)
    val_args = dict(data=data, imgsz=max(hw), batch=a.batch, rect=False, conf=a.conf, iou=a.iou, max_det=a.max_det,
                    nms=nms, augment=a.augment, split=a.split, fraction=fraction, single_cls=False, device="cpu",
                    workers=0, plots=False, save_json=False, verbose=a.verbose, exist_ok=True,
                    project=os.path.join(ROOT, "research", "results", "runs", "task_val"), name=tag)
    print(f"[task_val] {a.task} / {a.engine}: {rel(weights) if a.engine == 'torch' else rel(onnx_path)} "
          f"imgsz={list(hw)} head={head} data={data} subset={a.subset or 'all'} threads={a.threads}", flush=True)
    t0 = time.time()
    metrics = model.val(validator=validator, **val_args)
    wall = time.time() - t0

    v = holder["validator"]
    stats = holder.get("stats") or {}
    va = v.args
    pred_json = os.path.join(str(v.save_dir), "predictions.json")  # COCO sets force save_json (official scoring)
    if os.path.exists(pred_json) and not a.keep_json:
        os.remove(pred_json)
        pred_json = None
    elif not os.path.exists(pred_json):
        pred_json = None
    max_det = getattr(va, "max_det", None)
    session = state.get("session")
    if contract and e2e and a.task in E2E_TASKS and max_det and contract["outputs"][0][1][1] < max_det:
        warnings.append(f"the export's {contract['outputs'][0][1][1]} top-k rows < max_det={max_det}: the ONNX/native "
                        f"contract caps detections, torch's head does not")
    if session is not None and session.adapter.pad_rows and max_det and max_det > session.adapter.pad_rows:
        warnings.append(f"native rows zero-padded from {session.adapter.pad_rows}: not exact at max_det={max_det}")
    rec = {
        "time": datetime.datetime.now().isoformat(timespec="seconds"),
        "tag": tag, "task": a.task, "engine": a.engine,
        "weights": rel(weights) if a.engine == "torch" else None, "onnx": rel(onnx_path), "lib": rel(lib_path),
        "q_model": rel(q_model), "ov": state.get("ov"),
        "data": rel(data), "split": a.split, "subset": a.subset, "images": int(v.num_images),
        "settings": jsonable({
            "imgsz": va.imgsz, "batch": va.batch, "rect": va.rect, "conf": va.conf, "iou": va.iou, "max_det": max_det,
            "nms": va.nms, "head": head, "augment": va.augment, "quantize": va.quantize, "single_cls": va.single_cls,
            "fraction": va.fraction, "agnostic_nms": va.agnostic_nms, "threads": a.threads, "device": "cpu",
            "providers": state.get("providers"), "ort_intra_op_threads": state.get("intra_op_num_threads"),
        }),
        "contract": jsonable({k: contract[k] for k in ("task", "head", "imgsz", "end2end", "inputs", "outputs")})
        if contract else None,
        "metrics": jsonable(stats),
        "results": jsonable(getattr(metrics, "results_dict", {})),
        "speed_ms": jsonable(v.speed),
        "predictions_json": rel(pred_json),
        "warnings": warnings,
        "wall_s": round(wall, 1),
        "versions": {"ultralytics": ultralytics.__version__, "torch": torch.__version__,
                     "onnxruntime": ort.__version__, "python": platform.python_version()},
    }
    if session is not None:
        rec["native"] = {"lib": state.get("lib"), "calls": session.calls, "adapter": session.adapter.plan,
                         "adapter_notes": session.adapter.notes()}
        if session.check is not None:
            rec["native_check"] = jsonable(session.check.summary())
    for w in warnings:
        print("[task_val] WARNING:", w)
    if rec.get("native_check"):
        print("[task_val] native vs ORT:", json.dumps(rec["native_check"]))
    print("[task_val] RESULT", json.dumps({"tag": tag, "images": rec["images"], "wall_s": rec["wall_s"],
                                           **{k: round(x, 5) if isinstance(x, float) else x
                                              for k, x in rec["metrics"].items()}}), flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")


if __name__ == "__main__":
    main()
