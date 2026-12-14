"""Native-engine side of the task accuracy harness (research/eval/task_val.py).

Contract: a compiled native library (the pt2n_* C API, the same calls as research/qnative/compiler.py NativeModel)
takes exactly the ONNX export's input -- float32 [1, 3, H, W], RGB in [0, 1], letterboxed exactly as Ultralytics
feeds the ONNX model -- and returns exactly the ONNX export's outputs: same order, shapes, dtypes and meaning (for
the end2end heads the top-k rows sorted by descending score, the semantic head's uint8 class map, the depth head's
4x-upsampled metric depth, the classifier's softmax).

NativeSession stands in for the onnxruntime.InferenceSession inside Ultralytics' ONNXBackend: get_inputs() /
get_outputs() are the real ONNX Runtime session's (the contract), run() executes the native library. Everything
else in Ultralytics -- dataloader, letterbox, AutoBackend, postprocess, metrics -- is the same code for `ort` and
`native`.

Kept free of research/qnative imports on purpose (that package is under active development by another agent); the C
calls mirror qnative.compiler.NativeModel.
"""
from __future__ import annotations

import ctypes
import json
import os

import numpy as np

NP_DTYPE = {"f32": np.float32, "i64": np.int64, "i32": np.int32, "bool": np.bool_, "u8": np.uint8}
ORT_DTYPE = {
    "tensor(float)": np.float32,
    "tensor(float16)": np.float16,
    "tensor(double)": np.float64,
    "tensor(uint8)": np.uint8,
    "tensor(int8)": np.int8,
    "tensor(int32)": np.int32,
    "tensor(int64)": np.int64,
    "tensor(bool)": np.bool_,
}
E2E_TASKS = {"detect", "segment", "pose", "obb"}  # heads whose end2end output is [B, max_det, 6 + extra]


class ContractError(RuntimeError):
    """The native library's inputs/outputs do not implement the ONNX export's contract."""


class NativeLib:
    """ctypes wrapper of a compiled model library (pt2n_* C API, as qnative.compiler.NativeModel)."""

    def __init__(self, path: str, threads: int = 0, spin_us: int = -1):
        self.path = os.path.abspath(path)
        if not os.path.isfile(self.path):
            raise FileNotFoundError(self.path)
        lib = self.lib = ctypes.CDLL(self.path)
        lib.pt2n_run.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_void_p)]
        lib.pt2n_run.restype = ctypes.c_int
        lib.pt2n_init_spin.argtypes = [ctypes.c_int, ctypes.c_longlong]
        lib.pt2n_init_spin.restype = ctypes.c_int
        lib.pt2n_signature.restype = ctypes.c_char_p
        self.sig = json.loads(lib.pt2n_signature().decode())
        self.threads = lib.pt2n_init_spin(int(threads), int(spin_us))
        self.inputs = [(s["name"], tuple(s["shape"]), np.dtype(NP_DTYPE[s["dtype"]])) for s in self.sig["inputs"]]
        self.outputs = [(s["name"], tuple(s["shape"]), np.dtype(NP_DTYPE[s["dtype"]])) for s in self.sig["outputs"]]
        self._outs = [np.empty(shape, dt) for _, shape, dt in self.outputs]
        self._out_ptrs = (ctypes.c_void_p * len(self._outs))(*[o.ctypes.data for o in self._outs])
        self._in_ptrs = (ctypes.c_void_p * len(self.inputs))()

    def run(self, *xs: np.ndarray) -> list[np.ndarray]:
        """Run once; returns copies (Ultralytics keeps views of the outputs past the next call)."""
        if len(xs) != len(self.inputs):
            raise ContractError(f"{len(xs)} inputs given, the library takes {len(self.inputs)}")
        keep = []
        for i, (x, (name, shape, dt)) in enumerate(zip(xs, self.inputs)):
            x = np.ascontiguousarray(x, dtype=dt)
            if x.shape != shape:
                raise ContractError(f"input {i} ({name}): the library takes {list(shape)}, got {list(x.shape)}")
            keep.append(x)
            self._in_ptrs[i] = x.ctypes.data
        rc = self.lib.pt2n_run(self._in_ptrs, self._out_ptrs)
        if rc != 0:
            raise RuntimeError(f"pt2n_run failed: {rc}")
        return [o.copy() for o in self._outs]

    def describe(self) -> dict:
        return {"path": self.path, "threads": self.threads,
                "inputs": [[n, list(s), str(d)] for n, s, d in self.inputs],
                "outputs": [[n, list(s), str(d)] for n, s, d in self.outputs]}


class OrtLoopbackLib(NativeLib):
    """Harness self-test (`--lib @ort`): a second ONNX Runtime session behind the NativeLib interface. It drives the
    whole native path -- contract checks, output adapter, NativeSession, --native-check -- for tasks that have no
    native build yet; its metrics must equal the `ort` engine's exactly."""

    def __init__(self, onnx_path: str, threads: int = 0):  # noqa: super().__init__ would load a DLL
        import onnxruntime as ort

        so = ort.SessionOptions()
        so.intra_op_num_threads, so.inter_op_num_threads = int(threads), 1
        self.path = "@ort:" + os.path.abspath(onnx_path)
        self.threads = int(threads)
        self.sess = ort.InferenceSession(os.path.abspath(onnx_path), so, providers=["CPUExecutionProvider"])
        self.inputs, self.outputs = onnx_io(self.sess)

    def run(self, *xs: np.ndarray) -> list[np.ndarray]:
        if len(xs) != len(self.inputs):
            raise ContractError(f"{len(xs)} inputs given, the library takes {len(self.inputs)}")
        feed = {}
        for i, (x, (name, shape, dt)) in enumerate(zip(xs, self.inputs)):
            x = np.ascontiguousarray(x, dtype=dt)
            if x.shape != shape:
                raise ContractError(f"input {i} ({name}): the library takes {list(shape)}, got {list(x.shape)}")
            feed[name] = x
        return [np.array(y, copy=True) for y in self.sess.run(None, feed)]


def open_lib(path: str, threads: int = 0, onnx_path: str | None = None) -> NativeLib:
    """The native library at `path`, or the ONNX Runtime loopback self-test for path '@ort' (needs onnx_path)."""
    if path == "@ort":
        if not onnx_path:
            raise ValueError("--lib @ort needs the ONNX file")
        return OrtLoopbackLib(onnx_path, threads)
    return NativeLib(path, threads=threads)


def onnx_io(session) -> tuple[list, list]:
    """(inputs, outputs) of an onnxruntime session as [(name, shape tuple, numpy dtype)]; static shapes only."""
    def spec(v):
        shape = tuple(v.shape)
        if not all(isinstance(d, int) for d in shape):
            raise ContractError(f"{v.name} has a dynamic shape {list(shape)}: export with dynamic=False, the native "
                                f"contract is a fixed shape")
        return v.name, shape, np.dtype(ORT_DTYPE[v.type])
    return [spec(v) for v in session.get_inputs()], [spec(v) for v in session.get_outputs()]


def _ints(dt: np.dtype) -> bool:
    return np.issubdtype(dt, np.integer) or dt == np.bool_


class OutputAdapter:
    """Maps the library's outputs onto the ONNX export's output contract.

    Allowed, recorded adaptations (anything else is a ContractError):
      * outputs matched by position, or -- if position fails -- by a unique exact shape/dtype match;
      * end2end detection-family tensor [B, K, C] vs ONNX [B, N, C]: rows are top-k sorted by descending score, so
        K > N takes the first N rows (top-K[:N] == top-N); K < N zero-pads, which is exact only while the
        validator's max_det <= K (checked by the harness after the run);
      * integer/bool class map of another integer dtype: cast with a range check.
    """

    def __init__(self, task: str, end2end: bool, onnx_outputs: list, lib_outputs: list):
        self.task, self.end2end = task, end2end
        self.names = [n for n, _, _ in onnx_outputs]
        if len(lib_outputs) != len(onnx_outputs):
            raise ContractError(f"the library returns {len(lib_outputs)} outputs, the ONNX export {len(onnx_outputs)}: "
                                f"{[(n, list(s)) for n, s, _ in lib_outputs]} vs "
                                f"{[(n, list(s)) for n, s, _ in onnx_outputs]}")
        order = list(range(len(onnx_outputs)))
        if not all(self._step(j, o, lib_outputs[j]) for j, o in enumerate(onnx_outputs)):
            order = []
            for o in onnx_outputs:  # unique exact match by shape and dtype
                hits = [i for i, l in enumerate(lib_outputs) if l[1] == o[1] and l[2] == o[2]]
                if len(hits) != 1:
                    raise ContractError(self._mismatch(onnx_outputs, lib_outputs))
                order.append(hits[0])
            if sorted(order) != list(range(len(order))):
                raise ContractError(self._mismatch(onnx_outputs, lib_outputs))
        self.plan = []
        for j, (o, i) in enumerate(zip(onnx_outputs, order)):
            step = self._step(j, o, lib_outputs[i])
            if step is None:
                raise ContractError(self._mismatch(onnx_outputs, lib_outputs))
            step["src"] = i
            self.plan.append(step)
        padded = [s["lib_rows"] for s in self.plan if s["rows"] is not None and s["lib_rows"] < s["rows"]]
        self.pad_rows = min(padded) if padded else None  # zero-padding is exact only while max_det <= pad_rows

    def _step(self, j: int, onnx_out: tuple, lib_out: tuple) -> dict | None:
        name, shape, dt = onnx_out
        lname, lshape, ldt = lib_out
        step = {"onnx": name, "lib": lname, "shape": list(shape), "dtype": str(dt), "lib_shape": list(lshape),
                "lib_dtype": str(ldt), "rows": None, "lib_rows": None, "cast": None}
        if lshape != shape:
            e2e_rows = (self.end2end and self.task in E2E_TASKS and j == 0 and len(shape) == 3 == len(lshape)
                        and shape[0] == lshape[0] and shape[2] == lshape[2])
            if not e2e_rows:
                return None
            step["rows"], step["lib_rows"] = shape[1], lshape[1]
        if ldt != dt:
            if not (_ints(dt) and _ints(ldt)):
                return None
            step["cast"] = str(dt)
        return step

    @staticmethod
    def _mismatch(onnx_outputs, lib_outputs) -> str:
        fmt = lambda v: [(n, list(s), str(d)) for n, s, d in v]  # noqa: E731
        return f"library outputs {fmt(lib_outputs)} do not implement the ONNX outputs {fmt(onnx_outputs)}"

    def notes(self) -> list[str]:
        out = []
        for s in self.plan:
            if s["rows"] is not None and s["lib_rows"] > s["rows"]:
                out.append(f"{s['onnx']}: first {s['rows']} of the library's {s['lib_rows']} top-k rows")
            elif s["rows"] is not None:
                out.append(f"{s['onnx']}: library's {s['lib_rows']} rows zero-padded to {s['rows']} (exact only if "
                           f"max_det <= {s['lib_rows']})")
            if s["cast"]:
                out.append(f"{s['onnx']}: {s['lib_dtype']} cast to {s['cast']} (range-checked)")
        return out

    def __call__(self, ys: list[np.ndarray]) -> dict[str, np.ndarray]:
        out = {}
        for s in self.plan:
            y = ys[s["src"]]
            if s["rows"] is not None:
                n, k = s["rows"], y.shape[1]
                y = y[:, :n] if k >= n else np.concatenate([y, np.zeros((y.shape[0], n - k, *y.shape[2:]), y.dtype)], 1)
            if s["cast"]:
                info = np.iinfo(np.dtype(s["cast"])) if s["cast"] != "bool" else None
                if info is not None and y.size and (y.min() < info.min or y.max() > info.max):
                    raise ContractError(f"{s['onnx']}: values [{y.min()}, {y.max()}] do not fit {s['cast']}")
                y = y.astype(s["cast"])
            out[s["onnx"]] = np.ascontiguousarray(y)
        return out


class OutputCheck:
    """Native vs ONNX Runtime on the same input tensors (the first K inferences of a run).

    Per output: max / mean |difference| (float) or the fraction of differing elements (integer class maps), and the
    number of bit-identical calls. For end2end detection tensors also a rank-swap-robust comparison: the ONNX rows
    with score >= `conf` (at most 100 per image), in descending score order, are matched one-to-one to native rows of
    the same class whose box lies within max(`tol` px, `rel_tol` x the box's longer side) in L-inf over the 4 box
    values, taking the highest-scoring such row. (The nearest box would often be a near-zero-score duplicate from a
    neighbouring anchor, which the one-to-one head also emits, and would report a false score error.) Reported:
    matched / unmatched counts, the worst box error and the worst and mean score error of the matches, the worst
    error of the columns after the class (`match_extra_max`: segment mask coefficients, pose keypoints x/y in pixels
    and visibility, obb angle in radians), and
    `unsorted`, the number of images whose native rows are not in descending score order (the validator keeps the
    first max_det rows that pass conf, so unsorted top-k rows silently lose detections). For classifiers, top-1
    agreement.
    """

    def __init__(self, task: str, end2end: bool, conf: float = 0.25, tol: float = 2.0, rel_tol: float = 0.05):
        self.task, self.end2end, self.conf, self.tol, self.rel_tol = task, end2end, conf, tol, rel_tol
        self.stats: dict[str, dict] = {}

    def update(self, ref: dict[str, np.ndarray], out: dict[str, np.ndarray]) -> None:
        for j, (name, r) in enumerate(ref.items()):
            o = out[name]
            s = self.stats.setdefault(name, {"calls": 0, "equal_calls": 0})
            s["calls"] += 1
            s["equal_calls"] += int(r.shape == o.shape and np.array_equal(r, o))
            if r.shape != o.shape:
                s["shape_mismatch"] = [list(r.shape), list(o.shape)]
                continue
            if _ints(r.dtype):
                s["mismatch_frac_max"] = max(s.get("mismatch_frac_max", 0.0), float(np.mean(r != o)))
            else:
                d = np.abs(r.astype(np.float64) - o.astype(np.float64))
                s["max_abs"] = max(s.get("max_abs", 0.0), float(d.max()) if d.size else 0.0)
                s["mean_abs_max"] = max(s.get("mean_abs_max", 0.0), float(d.mean()) if d.size else 0.0)
            if self.task == "classify" and r.ndim == 2:
                s["top1_agree"] = s.get("top1_agree", 0) + int(np.array_equal(r.argmax(1), o.argmax(1)))
            if self.end2end and self.task in E2E_TASKS and j == 0 and r.ndim == 3:
                self._match(s, r, o)

    def _match(self, s: dict, r: np.ndarray, o: np.ndarray) -> None:
        for b in range(r.shape[0]):
            ob = o[b]
            s["unsorted"] = s.get("unsorted", 0) + int(bool(np.any(np.diff(ob[:, 4]) > 0)))
            rr = r[b][r[b, :, 4] >= self.conf]
            rr = rr[np.argsort(-rr[:, 4], kind="stable")][:100]
            s["ref_rows"] = s.get("ref_rows", 0) + len(rr)
            used = np.zeros(len(ob), dtype=bool)
            for row in rr:
                side = max(row[2], row[3]) if self.task == "obb" else max(row[2] - row[0], row[3] - row[1])  # xywhr
                dist = np.abs(ob[:, :4] - row[:4]).max(1)
                cand = np.flatnonzero((ob[:, 5] == row[5]) & (dist <= max(self.tol, self.rel_tol * float(side))) & ~used)
                if not len(cand):
                    s["unmatched"] = s.get("unmatched", 0) + 1
                    continue
                k = cand[int(np.argmax(ob[cand, 4]))]  # the native detection of this box, not a zero-score duplicate
                used[k] = True
                dc = float(abs(ob[k, 4] - row[4]))
                s["matched"] = s.get("matched", 0) + 1
                s["match_box_max"] = max(s.get("match_box_max", 0.0), float(dist[k]))
                s["match_conf_max"] = max(s.get("match_conf_max", 0.0), dc)
                s["_conf_sum"] = s.get("_conf_sum", 0.0) + dc
                if ob.shape[1] > 6:  # extra columns of the segment / pose / obb rows
                    s["match_extra_max"] = max(s.get("match_extra_max", 0.0), float(np.abs(ob[k, 6:] - row[6:]).max()))
            s.setdefault("matched", 0)
            s.setdefault("unmatched", 0)

    def summary(self) -> dict:
        out = {}
        for name, st in self.stats.items():
            st = dict(st)
            conf_sum = st.pop("_conf_sum", None)
            if conf_sum is not None and st.get("matched"):
                st["match_conf_mean"] = conf_sum / st["matched"]
            out[name] = st
        return out


class NativeSession:
    """Drop-in for the onnxruntime.InferenceSession held by Ultralytics' ONNXBackend (`backend.session`).

    get_inputs()/get_outputs() and anything else come from the real ONNX Runtime session (the contract); run()
    calls the native library and maps its outputs onto the ONNX outputs. With check_calls=K the first K runs also
    run ONNX Runtime and accumulate an OutputCheck.
    """

    def __init__(self, ort_session, lib: NativeLib, task: str, end2end: bool, check_calls: int = 0):
        self.ort, self.lib, self.task = ort_session, lib, task
        ins, outs = onnx_io(ort_session)
        if len(ins) != 1 or len(lib.inputs) != 1:
            raise ContractError(f"one image input expected: ONNX {ins}, library {lib.inputs}")
        if (lib.inputs[0][1], lib.inputs[0][2]) != (ins[0][1], ins[0][2]):
            raise ContractError(f"input: the ONNX export takes {list(ins[0][1])} {ins[0][2]}, the library "
                                f"{list(lib.inputs[0][1])} {lib.inputs[0][2]}")
        self.input_name = ins[0][0]
        self.adapter = OutputAdapter(task, end2end, outs, lib.outputs)
        self.check = OutputCheck(task, end2end) if check_calls > 0 else None
        self.check_left = int(check_calls)
        self.calls = 0

    def run(self, output_names, input_feed, run_options=None):
        x = input_feed[self.input_name]
        out = self.adapter(self.lib.run(x))
        self.calls += 1
        names = list(output_names or self.adapter.names)
        if self.check_left > 0:
            self.check_left -= 1
            ref = self.ort.run(names, input_feed)
            self.check.update(dict(zip(names, ref)), out)
        return [out[n] for n in names]

    def __getattr__(self, name):
        if name == "ort":  # not yet set during __init__
            raise AttributeError(name)
        return getattr(self.ort, name)
