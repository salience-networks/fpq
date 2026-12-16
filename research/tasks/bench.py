r"""Latency harness for the YOLO26 task models (research/tasks/export_all.py artifacts): engines interleaved round by
round inside one worker process per (model, threads), so slow drifts and foreign load hit every engine alike.
Meant for a QUIET machine; numbers from a busy one are not latency claims (--smoke labels a functional check).

  python research/tasks/bench.py --models yolo26n,yolo26n-seg --engines torch,ort,native --threads 1,8 \
      --native yolo26n=artifacts/qnative/yolo26n_fp32/yolo26n_fp32.dll --rounds 20 --iters 10 --gate
  python research/tasks/bench.py --models n --engines torch,ort,ov --threads 1,8      # all 7 n-scale models
  python research/tasks/bench.py --smoke --models yolo26n,yolo26n-cls --threads 1,6   # tiny functional run

Engines (fp32, batch 1, the static input size of export_all.IMGSZ; the input is the parity image preprocessed as
Ultralytics does, or uniform noise with --input random):
  torch   eager PyTorch, torch.set_num_threads(T), torch.inference_mode(). Default --torch-mode export: the module
          Ultralytics' ONNX exporter traces (export_all.export_mode_model, checked bit-identical to Exporter.model):
          fused, one-to-one end2end head with its top-k (max_det 1000), semantic upsample + ArgMax, depth x4
          upsample, classify softmax - the same work as the ONNX graph. --torch-mode plain: the module as YOLO()
          loads it (unfused, eval) and its ordinary inference forward (one-to-many head for detect-type tasks, no
          top-k, no export upsampling) - not the same work, reported for reference only.
  ort     ONNX Runtime CPU EP on artifacts/tasks/onnx/<stem>.onnx: intra_op_num_threads=T, inter_op_num_threads=1,
          ORT_SEQUENTIAL, ORT_ENABLE_ALL, sess.run per call (default spinning).
  native  a compiled DLL of our engine (--native stem=path, or --native-dir with <stem>.dll / <stem>/<stem>.dll),
          called through ctypes like research/qbench_ab.py and research/bitexact.py do (qnative NativeModel):
          pt2n_init_spin(T, spin_us) sizes the pool (pt2n_init(T) on libraries without it), pt2n_run(inputs,
          outputs) on caller-owned contiguous buffers, shapes from pt2n_signature(). Models without a DLL skip it.
  ov      optional: OpenVINO CPU in toolchain/ov's own Python (subprocess, same pinning; latency hint, 1 stream,
          INFERENCE_NUM_THREADS=T, INFERENCE_PRECISION_HINT=f32, P-cores only when pinned; the ONNX file is compiled
          directly, as research/ov/ov_bench.py configures OpenVINO). Its CPU time counts as ours in the load gate.
          OpenVINO 2026.5.1 rejects the segment / pose / obb files (its CPU pipeline drops the constant Slice in
          front of the box GatherElements, then fails its own shape check on the result); for those the original
          file is tried first, then a temporary copy in which each such Slice is a Gather of the same elements (a
          pure copy: bit-identical outputs in ONNX Runtime) - recorded in engine_info.rewrite.

Method: pinning like research/qbench_ab.py (T=1: CPU 10; T<=8: the first T of P-cores 1,10,11,12,13,22,23,0;
more: unpinned); one fresh worker process per (model, threads), killed with its children after --worker-timeout,
with its own temporary directory under --work that the coordinator removes afterwards;
--warmup untimed runs per engine (at most --warmup-s seconds, at least one run); every engine's output is compared
with ONNX Runtime's (output_check; the leading 10 rows for end2end heads, whose later top-k rows can swap at
near-tie scores); then --rounds rounds, each running every engine for --iters timed inferences (engine order
rotated every round and reversed every other round; --pause-ms sleep before each block, longer than Intel
OpenMP's 200 ms spin so torch workers park, plus one untimed wake-up run for engines whose warm median is at most
--wake-max-ms). The foreign CPU load of every block (system busy time minus this worker's process tree, in cores)
is always recorded; --gate (qbench_ab's gate) also waits before each round until it stays below 1.5 cores for
0.3 s, and while another process runs a --gate-procs script (default native_map.py; this run's own processes do
not count), and adds statistics over the quiet rounds (every block < 2.5 cores). Per engine: min / median / p90 /
mean over all timed inferences, per-round medians, and the median over rounds of the paired per-round median ratio
to the reference engine (ort when present). One JSON line per (model, threads, engine) is appended to
research/results/tasks_bench.jsonl with machine info and settings.
"""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import platform
import queue
import shutil
import subprocess
import sys
import tempfile
import threading
import time

import numpy as np
import psutil

# the environment before torch / Ultralytics (cv2 prepends to PATH, sets OMP_NUM_THREADS=1) / onnxruntime are imported:
# the OpenVINO sub-worker gets this one
ORIG_ENV = dict(os.environ)
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
HERE = os.path.dirname(os.path.abspath(__file__))
ONNX_DIR = os.path.join(ROOT, "artifacts", "tasks", "onnx")
OUT = os.path.join(ROOT, "research", "results", "tasks_bench.jsonl")
OV_PYTHON = os.path.join(ROOT, "toolchain", "ov", "Scripts", "python.exe")
P_CORES = [int(c) for c in os.environ.get("FPQ_P_CORES", "1,10,11,12,13,22,23,0").split(",")]  # as research/qbench_ab.py: CPU 0 (interrupts) last
SINGLE_CORE = int(os.environ.get("FPQ_SINGLE_CORE", "10"))  # FPQ_P_CORES / FPQ_SINGLE_CORE override (docs/GUIDE.md, "Timing")
QUIET = 2.5  # cores: a round is quiet if every block saw less foreign load (research/qbench_ab.py)
GATE_THR = 1.5  # cores: --gate waits for the foreign load to stay below this for 0.3 s before each round
SCALES = ("n", "s", "m", "l", "x")
TASK_SUFFIX = (("detect", ""), ("segment", "-seg"), ("semantic", "-sem"), ("depth", "-depth"), ("classify", "-cls"),
               ("pose", "-pose"), ("obb", "-obb"))
SMOKE_LABEL = "SMOKE TEST - functional check on a shared machine, not a latency measurement"


def task_of(stem: str) -> str:
    for task, suf in sorted(TASK_SUFFIX, key=lambda ts: -len(ts[1])):
        if suf and stem.endswith(suf):
            return task
    return "detect"


def expand_models(spec: str) -> list[str]:
    out = []
    for tok in [t.strip() for t in spec.split(",") if t.strip()]:
        if tok == "all":
            out += [f"yolo26{s}{suf}" for s in SCALES for _, suf in TASK_SUFFIX]
        elif tok in SCALES:
            out += [f"yolo26{tok}{suf}" for _, suf in TASK_SUFFIX]
        else:
            out.append(tok)
    return list(dict.fromkeys(out))


def pin_cpus(threads: int, pin: bool):
    if not pin or threads > len(P_CORES):
        return None
    return [SINGLE_CORE] if threads == 1 else P_CORES[:threads]


def kill_tree(p):
    """kill a subprocess.Popen and all its descendants (a venv python.exe is a launcher with the interpreter as a
    child)"""
    try:
        for ch in psutil.Process(p.pid).children(recursive=True):
            try:
                ch.kill()
            except psutil.Error:
                pass
    except psutil.Error:
        pass
    p.kill()


# ----------------------------------------------------------------------------------------------- foreign-load gate

def busy() -> float:
    c = psutil.cpu_times()
    return c.user + c.system + getattr(c, "interrupt", 0.0) + getattr(c, "dpc", 0.0)


def own_cpu(me) -> float:
    """CPU seconds of this worker and its children (the OpenVINO sub-worker)"""
    t = sum(me.cpu_times()[:2])
    for ch in me.children(recursive=True):
        try:
            t += sum(ch.cpu_times()[:2])
        except psutil.Error:
            pass
    return t


def foreign(me, dt=0.3) -> float:
    b0, o0, w0 = busy(), own_cpu(me), time.perf_counter()
    time.sleep(dt)
    b1, o1, w1 = busy(), own_cpu(me), time.perf_counter()
    return ((b1 - b0) - (o1 - o0)) / (w1 - w0)


def gate_procs_running(patterns):
    """the first process (pid, cmdline) running a script named in patterns (an argument whose file name equals it),
    outside this run's own process family (our --gate-procs argument would otherwise match our own launchers)"""
    if not patterns:
        return None
    me = psutil.Process()
    family = {me.pid}
    try:
        family |= {p.pid for p in me.parents()} | {p.pid for p in me.children(recursive=True)}
    except psutil.Error:
        pass
    pats = {p.lower() for p in patterns}
    for p in psutil.process_iter(["pid", "cmdline"]):
        try:
            if p.info["pid"] in family:
                continue
            args = p.info["cmdline"] or []
            for i, arg in enumerate(args):
                # (another bench.py run names the scripts after --gate-procs: that is not the script running)
                named = os.path.basename(arg.replace("\\", "/")).lower() in pats
                if named and (i == 0 or args[i - 1] != "--gate-procs"):
                    return p.info["pid"], " ".join(args)[:200]
        except (psutil.Error, TypeError):
            pass
    return None


def wait_quiet(me, max_s, patterns, procs_max_s) -> float:
    """research/qbench_ab.py's gate: wait while a gate process runs (bounded here by procs_max_s), then up to max_s
    seconds until the foreign load stays below GATE_THR cores for 0.3 s; returns the seconds waited"""
    t0 = time.perf_counter()
    while (hit := gate_procs_running(patterns)) and time.perf_counter() - t0 < procs_max_s:
        log(f"gate: waiting while pid {hit[0]} runs ({hit[1]})")
        time.sleep(10)
    t1 = time.perf_counter()
    while time.perf_counter() - t1 < max_s:
        if foreign(me) < GATE_THR:
            break
        time.sleep(0.7)
    return time.perf_counter() - t0


# ----------------------------------------------------------------------------------------------- engines

class Engine:
    name = "?"
    info: dict = {}

    def run(self):
        raise NotImplementedError

    def block(self, k: int) -> list[float]:
        ts = []
        for _ in range(k):
            t0 = time.perf_counter()
            self.run()
            ts.append((time.perf_counter() - t0) * 1e3)
        return ts

    def outputs(self) -> list[np.ndarray]:
        return []

    def close(self):
        pass


class TorchEngine(Engine):
    name = "torch"

    def __init__(self, stem, task, imgsz, x, threads, mode):
        import torch

        sys.path.insert(0, HERE)
        from export_all import MODELS, export_mode_model, load_yolo

        torch.set_num_threads(threads)
        pt = MODELS / f"{stem}.pt"
        if mode == "export":
            self.model = export_mode_model(pt, task, imgsz)
        else:
            self.model = load_yolo(pt).model.float().eval()
            for p in self.model.parameters():
                p.requires_grad = False
        self.torch = torch
        self.x = torch.from_numpy(x)
        self.y = None
        self.info = {"mode": mode, "torch": torch.__version__, "num_threads": torch.get_num_threads(),
                     "forward": ("export-mode module (what the ONNX exporter traces)" if mode == "export"
                                 else "YOLO().model eval forward (unfused, no export flags)"),
                     "parallel": torch.__config__.parallel_info().splitlines()[:6]}

    def run(self):
        with self.torch.inference_mode():
            self.y = self.model(self.x)

    def outputs(self):
        from export_all import flatten

        return [t.numpy() for t in flatten(self.y)] if self.y is not None else []


def family_common():
    """research/families/common.py (model-family study, 2026-12-13), loaded by path; None if absent"""
    import importlib.util
    path = os.path.join(ROOT, "research", "families", "common.py")
    if not os.path.exists(path):
        return None
    spec = importlib.util.spec_from_file_location("families_common", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TvTorchEngine(Engine):
    """a torchvision CNN of the family study in eager PyTorch: the wrapped module every engine runs
    (research/families/common.load_tv: BatchNorm folded, Normalize inside, [0, 1] input)"""
    name = "torch"

    def __init__(self, fam, stem, x, threads):
        import torch

        torch.set_num_threads(threads)
        self.model = fam.load_tv(stem)
        self.torch = torch
        self.x = torch.from_numpy(x)
        self.y = None
        self.info = {"mode": "torchvision", "torch": torch.__version__, "num_threads": torch.get_num_threads(),
                     "forward": "research/families/common.load_tv module, torch.inference_mode()",
                     "parallel": torch.__config__.parallel_info().splitlines()[:6]}

    def run(self):
        with self.torch.inference_mode():
            self.y = self.model(self.x)

    def outputs(self):
        return [self.y.numpy()] if self.y is not None else []


class OrtEngine(Engine):
    name = "ort"

    def __init__(self, onnx_path, x, threads):
        import onnxruntime as ort

        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        so.inter_op_num_threads = 1
        so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.sess = ort.InferenceSession(onnx_path, so, providers=["CPUExecutionProvider"])
        self.feed = {self.sess.get_inputs()[0].name: x}
        self.y = None
        self.info = {"onnxruntime": ort.__version__, "onnx": os.path.relpath(onnx_path, ROOT).replace("\\", "/"),
                     "intra_op_num_threads": threads, "inter_op_num_threads": 1, "execution_mode": "ORT_SEQUENTIAL",
                     "graph_optimization_level": "ORT_ENABLE_ALL", "providers": self.sess.get_providers()}

    def run(self):
        self.y = self.sess.run(None, self.feed)

    def outputs(self):
        return list(self.y or [])


class NativeEngine(Engine):
    """ctypes binding of a compiled model library: the C API research/qnative's NativeModel uses for
    research/qbench_ab.py and research/bitexact.py (copied, so qnative is not imported)"""
    name = "native"
    NP = {"f32": np.float32, "i64": np.int64, "i32": np.int32, "bool": np.bool_, "u8": np.uint8}

    def __init__(self, dll, x, threads, spin_us=-1):
        self.path = os.path.abspath(dll)
        lib = self.lib = ctypes.CDLL(self.path)
        lib.pt2n_run.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_void_p)]
        lib.pt2n_run.restype = ctypes.c_int
        lib.pt2n_signature.restype = ctypes.c_char_p
        self.sig = json.loads(lib.pt2n_signature().decode())
        if hasattr(lib, "pt2n_init_spin"):
            lib.pt2n_init_spin.argtypes = [ctypes.c_int, ctypes.c_longlong]
            lib.pt2n_init_spin.restype = ctypes.c_int
            self.threads = lib.pt2n_init_spin(int(threads), int(spin_us))
        else:
            lib.pt2n_init.argtypes = [ctypes.c_int]
            lib.pt2n_init.restype = ctypes.c_int
            self.threads = lib.pt2n_init(int(threads))
        flops = None
        if hasattr(lib, "pt2n_flops"):
            lib.pt2n_flops.restype = ctypes.c_longlong
            flops = int(lib.pt2n_flops())
        spec = self.sig["inputs"][0]
        self.x = np.ascontiguousarray(x, dtype=self.NP[spec["dtype"]])
        if tuple(self.x.shape) != tuple(spec["shape"]):
            raise ValueError(f"{dll}: expects input {spec['shape']}, got {list(x.shape)}")
        self.outs = [np.empty(o["shape"], self.NP[o["dtype"]]) for o in self.sig["outputs"]]
        self.out_ptrs = (ctypes.c_void_p * len(self.outs))(*[o.ctypes.data for o in self.outs])
        self.in_ptrs = (ctypes.c_void_p * len(self.sig["inputs"]))(self.x.ctypes.data)
        self.info = {"dll": os.path.relpath(self.path, ROOT).replace("\\", "/"), "threads": self.threads,
                     "spin_us": spin_us, "flops": flops, "signature": self.sig}

    def run(self):
        rc = self.lib.pt2n_run(self.in_ptrs, self.out_ptrs)
        if rc != 0:
            raise RuntimeError(f"pt2n_run failed: {rc}")

    def outputs(self):
        return self.outs

    def close(self):
        if hasattr(self.lib, "pt2n_shutdown"):
            self.lib.pt2n_shutdown()


class OvEngine(Engine):
    """OpenVINO in toolchain/ov's Python: a sub-worker that times its own inferences and answers over a pipe. Its
    stdout/stderr are drained by reader threads (no pipe-full stalls) and every answer has a timeout."""
    name = "ov"

    def __init__(self, onnx_path, x, threads, cpus, ov_python, work, start_timeout=300.0, reply_timeout=600.0):
        self.ov_python, self.threads, self.cpus, self.work = ov_python, threads, cpus, work
        self.start_timeout, self.reply_timeout, self.p, self.tmp = start_timeout, reply_timeout, None, []
        self.npy = self._tmpfile(".npy")
        np.save(self.npy, x)
        try:
            try:
                self._start(onnx_path)
                rewrite = None
            except RuntimeError as e:
                # the original file first; the Slice -> Gather copy only when OpenVINO rejects a GatherElements
                if "GatherElements" not in str(e):
                    raise
                fixed = self._tmpfile(".onnx")
                done = ov_slice_to_gather(onnx_path, fixed)
                if not done:
                    raise
                self._start(fixed)
                rewrite = {"why": "OpenVINO rejected the original file: " + str(e).split("While validating node")[-1]
                           .strip()[:240], "what": "GatherElements data Slice -> Gather of the same elements (pure "
                           "copy, outputs bit-identical); run on a rewritten temporary copy", "slices": done}
        except Exception:
            self.close()
            raise
        self.info["onnx"] = os.path.relpath(onnx_path, ROOT).replace("\\", "/")
        if rewrite:
            self.info["rewrite"] = rewrite

    def _tmpfile(self, suffix):
        fd, path = tempfile.mkstemp(suffix=suffix, prefix="bench_ov_", dir=self.work)
        os.close(fd)
        self.tmp.append(path)
        return path

    def _start(self, path):
        if self.p is not None:
            self._stop()
        cmd = [self.ov_python, os.path.abspath(__file__), "--ov-worker", path, str(self.threads),
               json.dumps(self.cpus or []), self.npy]
        self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                  text=True, bufsize=1, env=ORIG_ENV)
        self.lines, self.err = queue.Queue(), []
        threading.Thread(target=self._drain_out, args=(self.p, self.lines), daemon=True).start()
        threading.Thread(target=lambda p=self.p, err=self.err: err.extend(p.stderr), daemon=True).start()
        line = self._next(self.start_timeout, "start")
        if not line.startswith("READY "):
            raise RuntimeError(f"OpenVINO worker failed to start: {line.strip()} {''.join(self.err)[-2000:]}")
        self.info = json.loads(line[6:])

    @staticmethod
    def _drain_out(p, lines):
        for line in iter(p.stdout.readline, ""):
            lines.put(line)
        lines.put(None)  # EOF

    def _next(self, timeout, what):
        try:
            line = self.lines.get(timeout=timeout)
        except queue.Empty:
            kill_tree(self.p)
            raise RuntimeError(f"OpenVINO worker: no answer to {what} within {timeout:.0f} s; stderr: "
                               f"{''.join(self.err)[-2000:]}") from None
        if line is None:
            try:
                rc = self.p.wait(timeout=10)
            except subprocess.TimeoutExpired:
                rc = None
            time.sleep(0.2)  # let the stderr reader finish
            raise RuntimeError(f"OpenVINO worker exited (rc {rc}): {''.join(self.err)[-2000:]}")
        return line

    def _ask(self, cmd):
        self.p.stdin.write(cmd + "\n")
        self.p.stdin.flush()
        return json.loads(self._next(self.reply_timeout, cmd))

    def run(self):
        self._ask("run 1")

    def block(self, k):
        return self._ask(f"run {k}")

    def outputs(self):
        npz = self._tmpfile(".npz")
        with np.load(self._ask(f"out {npz}")) as z:
            return [z[f"arr_{i}"] for i in range(len(z.files))]

    def _stop(self):
        try:
            if self.p.poll() is None:
                self.p.stdin.write("quit\n")
                self.p.stdin.flush()
            self.p.wait(timeout=30)
        except Exception:  # noqa: BLE001
            kill_tree(self.p)

    def close(self):
        if self.p is not None:
            self._stop()
        for f in self.tmp:
            try:
                os.remove(f)
            except OSError:
                pass


def ov_worker(path, threads, cpus, npy):
    """runs in toolchain/ov's Python: compile, report READY, then serve 'run k' / 'out file.npz' / 'quit' on stdin"""
    if cpus:
        psutil.Process().cpu_affinity(cpus)
    import openvino as ov

    core = ov.Core()
    cfg = {"INFERENCE_NUM_THREADS": threads, "PERFORMANCE_HINT": "LATENCY", "NUM_STREAMS": 1,
           "SCHEDULING_CORE_TYPE": "PCORE_ONLY" if cpus else "ANY_CORE", "INFERENCE_PRECISION_HINT": "f32"}
    cm = core.compile_model(path, "CPU", cfg)
    req = cm.create_infer_request()
    req.set_input_tensor(ov.Tensor(np.load(npy)))
    got = {k: str(cm.get_property(k)) for k in ("INFERENCE_NUM_THREADS", "NUM_STREAMS", "INFERENCE_PRECISION_HINT",
                                                "SCHEDULING_CORE_TYPE", "PERFORMANCE_HINT")}
    print("READY " + json.dumps({"openvino": ov.get_version(), "config": cfg, "compiled": got,
                                 "onnx": os.path.relpath(path, ROOT).replace("\\", "/")}), flush=True)
    while True:
        cmd = sys.stdin.readline().strip().split(maxsplit=1)
        if not cmd or cmd[0] == "quit":  # EOF (coordinator gone) or quit
            break
        if cmd[0] == "run":
            ts = []
            for _ in range(int(cmd[1])):
                t0 = time.perf_counter()
                req.infer()
                ts.append((time.perf_counter() - t0) * 1e3)
            print(json.dumps(ts), flush=True)
        elif cmd[0] == "out":  # outputs of the last inference, in graph output order, to an .npz
            np.savez(cmd[1], *[req.get_output_tensor(i).data.copy() for i in range(len(cm.outputs))])
            print(json.dumps(cmd[1]), flush=True)


def ov_slice_to_gather(src, dst) -> list:
    """OpenVINO 2026.5.1 cannot compile the end2end segment / pose / obb exports: its CPU pipeline drops the constant
    Slice (last axis, [0:4]) in front of the box GatherElements and then rejects the GatherElements it made
    ([1, N, C] data with [1, 1000, 4] indices). Rewrite each GatherElements whose data comes from a single-axis,
    unit-step constant Slice as a Gather of the same elements (constant indices start..end-1 on that axis): a pure
    copy, so the outputs are bit-identical. Writes dst; returns the rewritten Slice names (empty: nothing to do)."""
    import onnx
    from onnx import helper, numpy_helper

    m = onnx.load(src)
    g = m.graph
    inits = {i.name: numpy_helper.to_array(i) for i in g.initializer}
    consts = {n.output[0]: numpy_helper.to_array(n.attribute[0].t) for n in g.node
              if n.op_type == "Constant" and n.attribute and n.attribute[0].name == "value"}
    val = {**consts, **inits}
    prod = {o: n for n in g.node for o in n.output}
    shapes = {vi.name: [d.dim_value for d in vi.type.tensor_type.shape.dim]
              for vi in list(onnx.shape_inference.infer_shapes(m).graph.value_info) + list(g.input)}
    done = []
    for n in list(g.node):
        if n.op_type != "GatherElements":
            continue
        s = prod.get(n.input[0])
        if s is None or s.op_type != "Slice" or any(i not in val for i in s.input[1:] if i):
            continue
        p = [val[i].ravel().tolist() if i else None for i in list(s.input[1:]) + [""] * (5 - len(s.input))]
        starts, ends, axes, steps = p[0], p[1], p[2] or [0], p[3] or [1]
        dims = shapes.get(s.input[0])
        if len(starts) != 1 or steps != [1] or not dims or not all(dims):
            continue
        ax = axes[0] % len(dims)
        lo, hi = (min(max(v + dims[ax] if v < 0 else v, 0), dims[ax]) for v in (starts[0], ends[0]))
        idx = f"{s.name}_gather_idx"
        g.initializer.append(numpy_helper.from_array(np.arange(lo, hi, dtype=np.int64), idx))
        out = f"{s.name}_gather_out"
        g.node.insert(list(g.node).index(n), helper.make_node("Gather", [s.input[0], idx], [out], axis=ax,
                                                              name=f"{s.name}_as_gather"))
        n.input[0] = out
        done.append(s.name)
    if done:
        onnx.save(m, dst)
    return done


# ----------------------------------------------------------------------------------------------- worker

def stats(rounds_ms) -> dict | None:
    rounds_ms = [r for r in rounds_ms if len(r)]
    if not rounds_ms:
        return None
    v = np.concatenate([np.asarray(r, float) for r in rounds_ms])
    rmed = [float(np.median(r)) for r in rounds_ms]
    return {"n": int(v.size), "rounds": len(rounds_ms), "min_ms": float(v.min()), "median_ms": float(np.median(v)),
            "p90_ms": float(np.percentile(v, 90)), "mean_ms": float(v.mean()),
            "median_of_round_medians_ms": float(np.median(rmed)), "round_medians_ms": [round(t, 4) for t in rmed]}


def find_native(stem, a):
    for kv in a.native or []:
        k, _, v = kv.partition("=")
        if k == stem:
            return v if os.path.isabs(v) else os.path.join(ROOT, v)
    if a.native_dir:
        for cand in (os.path.join(a.native_dir, f"{stem}.dll"), os.path.join(a.native_dir, stem, f"{stem}.dll")):
            if os.path.exists(cand):
                return cand
    return None


def log(msg):
    """worker progress on stderr (the coordinator shows its tail when a worker fails or times out)"""
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", file=sys.stderr, flush=True)


def warm_up(e, n, max_s):
    """n untimed runs, but stop after max_s seconds (at least 1 run); returns their times"""
    ts, t0 = [], time.perf_counter()
    for _ in range(max(1, n)):
        ts += e.block(1)
        if time.perf_counter() - t0 > max_s:
            break
    return ts


def worker(a):
    stem, threads = a.worker[0], int(a.worker[1])
    sys.path.insert(0, HERE)
    os.environ["YOLO_OFFLINE"] = "1"
    os.environ["YOLO_AUTOINSTALL"] = "false"
    log(f"worker {stem} T={threads}: importing")
    import export_all as ea  # torch, Ultralytics helpers (preprocess, export_mode_model, IMGSZ)

    fam = family_common()  # model-family study (2026-12-13): torchvision CNNs
    tv = fam is not None and stem in fam.TV_STEMS
    task = "classify" if tv else task_of(stem)
    imgsz = (224, 224) if tv else ea.IMGSZ[task]
    me = psutil.Process()
    cpus = pin_cpus(threads, a.pin)
    if cpus:
        me.cpu_affinity(cpus)
    if a.input == "random":
        x = np.random.default_rng(0).random((1, 3, *imgsz), dtype=np.float32)
        input_desc = "random uniform [0, 1), seed 0"
    elif tv:
        x = fam.tv_preprocess(stem, str(ea.DEFAULT_IMAGE))
        input_desc = (f"{ea.rel(ea.DEFAULT_IMAGE)} with the torchvision weights' resize + centre crop, [0, 1] "
                      "(research/families/common.tv_preprocess; Normalize is inside the model)")
    else:
        x = ea.preprocess(task, imgsz, ea.DEFAULT_IMAGE)
        input_desc = f"{ea.rel(ea.DEFAULT_IMAGE)} preprocessed as Ultralytics does (export_all.preprocess)"
    onnx_path = os.path.join(ONNX_DIR, f"{stem}.onnx")
    engines, skipped = [], {}
    for name in [e.strip() for e in a.engines.split(",") if e.strip()]:
        log(f"building engine {name}")
        try:
            if name == "torch":
                engines.append(TvTorchEngine(fam, stem, x, threads) if tv
                               else TorchEngine(stem, task, imgsz, x, threads, a.torch_mode))
            elif name == "ort":
                if not os.path.exists(onnx_path):
                    raise FileNotFoundError(onnx_path)
                engines.append(OrtEngine(onnx_path, x, threads))
            elif name == "native" or name.startswith("native_"):
                # native_<label>: a second library of the same model, --native <stem>:<label>=path
                dll = find_native(stem if name == "native" else f"{stem}:{name[len('native_'):]}", a)
                if not dll:
                    skipped[name] = "no DLL given or found"
                    continue
                e = NativeEngine(dll, x, threads, a.spin_us)
                e.name = name
                engines.append(e)
            elif name == "ov":
                if not os.path.exists(a.ov_python):
                    raise FileNotFoundError(a.ov_python)
                engines.append(OvEngine(onnx_path, x, threads, cpus, a.ov_python, a.work))
            elif name in ("ortq", "ovq"):  # static int8 baselines of the YOLO-family study (research/ov/*_fam.py)
                qp = (os.path.join(ROOT, "artifacts", "ort_fam", f"{stem}_int8.onnx") if name == "ortq"
                      else os.path.join(ROOT, "artifacts", "ov_fam", f"{stem}_int8", "model.xml"))
                if not os.path.exists(qp):
                    raise FileNotFoundError(qp)
                e = (OrtEngine(qp, x, threads) if name == "ortq"
                     else OvEngine(qp, x, threads, cpus, a.ov_python, a.work))
                e.name = name
                engines.append(e)
            else:
                raise ValueError(f"unknown engine {name}")
        except Exception as e:  # noqa: BLE001
            skipped[name] = f"{type(e).__name__}: {e}"
    if not engines:
        return {"stem": stem, "threads": threads, "error": "no engine available", "skipped": skipped}
    try:
        return measure(a, stem, task, imgsz, threads, cpus, input_desc, me, engines, skipped)
    finally:  # also on errors: stop the OpenVINO sub-worker, delete temporary files
        for e in engines:
            e.close()


def compare_outputs(task, outs, ref) -> dict | None:
    """per output: max |out - ref| (end2end output0: its first 10 rows only, as later top-k rows can swap at near-tie
    scores), or the agreeing fraction for the semantic class map"""
    if not outs or not ref:
        return None
    res = []
    for i, (u, v) in enumerate(zip(outs, ref)):
        u, v = np.asarray(u), np.asarray(v)
        r = {"output": i, "shape": list(u.shape)}
        if u.shape != v.shape:
            res.append({**r, "ref_shape": list(v.shape), "error": "shape mismatch"})
            continue
        if i == 0 and u.ndim == 3 and task in ("detect", "segment", "pose", "obb"):
            u, v, r["rows"] = u[:, :10], v[:, :10], "first 10"
        if task == "semantic" and u.dtype.kind in "iu":
            r["agree_frac"] = float((u == v).mean())
        else:
            r["max_abs"] = float(np.abs(u.astype(np.float64) - v.astype(np.float64)).max()) if u.size else 0.0
        res.append(r)
    return {"n_outputs": len(outs), "n_ref_outputs": len(ref), "outputs": res}


def measure(a, stem, task, imgsz, threads, cpus, input_desc, me, engines, skipped) -> dict:
    """one worker's warm-up, output check and interleaved timed rounds"""
    import torch

    torch.set_num_threads(threads)  # Ultralytics helpers may have changed it
    warm = {}
    for e in engines:
        log(f"warm-up {e.name}")
        ts = warm_up(e, a.warmup, a.warmup_s)
        warm[e.name] = float(np.median(ts[len(ts) // 2:]))
    # one untimed wake-up run before each block only where it is cheap: it re-wakes a parked pool, which matters
    # for short inferences and is noise for long ones
    wake = {e.name: a.wake and warm[e.name] <= a.wake_max_ms for e in engines}
    k = a.iters
    if a.block_ms > 0:
        k = int(min(50, max(1, round(a.block_ms / max(warm.values())))))
    log(f"warm medians {warm}; {k} timed runs per block")
    # output sanity vs the reference engine, on the outputs of the last warm-up run
    ref_name = "ort" if any(e.name == "ort" for e in engines) else engines[0].name
    ref = next(e for e in engines if e.name == ref_name)
    r_out = ref.outputs()
    check = {e.name: compare_outputs(task, e.outputs(), r_out) for e in engines}
    nb = len(engines)
    ts = [[[] for _ in range(a.rounds)] for _ in engines]
    fl = np.full((a.rounds, nb), np.nan)
    waited, t_start = 0.0, time.perf_counter()
    for r in range(a.rounds):
        if a.gate:  # --gate-budget > 0 caps this worker's total waiting; once spent, rounds start at once
            left = a.gate_wait if a.gate_budget <= 0 else max(0.0, min(a.gate_wait, a.gate_budget - waited))
            waited += wait_quiet(me, left, a.gate_procs, a.gate_procs_wait)
        order = [(r + j) % nb for j in range(nb)]
        if r % 2:
            order = order[::-1]
        log(f"round {r + 1}/{a.rounds} order {[engines[j].name for j in order]}")
        for j in order:
            e = engines[j]
            time.sleep(a.pause_ms / 1e3)
            if wake[e.name]:
                e.run()  # wake the pool, untimed
            b0, o0, w0 = busy(), own_cpu(me), time.perf_counter()
            ts[j][r] = e.block(k)
            b1, o1, w1 = busy(), own_cpu(me), time.perf_counter()
            fl[r, j] = ((b1 - b0) - (o1 - o0)) / (w1 - w0)
    wall = time.perf_counter() - t_start
    quiet = [r for r in range(a.rounds) if np.nanmax(fl[r]) < QUIET]
    ri = engines.index(ref)

    def paired(j, sel):
        rr = [np.median(ts[j][r]) / np.median(ts[ri][r]) for r in sel if ts[j][r] and ts[ri][r]]
        return float(np.median(rr)) if rr else None

    res = []
    for j, e in enumerate(engines):
        row = {"engine": e.name, "engine_info": e.info, "warm_median_ms": warm[e.name], "wake_run": wake[e.name],
               "stats_all": stats(ts[j]), f"paired_ratio_vs_{ref_name}_all": paired(j, range(a.rounds)),
               "foreign_load_cores": {"median": float(np.nanmedian(fl[:, j])), "max": float(np.nanmax(fl[:, j]))},
               "output_check": check.get(e.name)}
        if a.gate:
            row["stats_quiet"] = stats([ts[j][r] for r in quiet])
            row[f"paired_ratio_vs_{ref_name}_quiet"] = paired(j, quiet)
        res.append(row)
    return {"stem": stem, "task": task, "imgsz": list(imgsz), "threads": threads, "pinned_cpus": cpus,
            "input": input_desc, "iters_per_block": k, "quiet_rounds": len(quiet), "rounds": a.rounds,
            "gate_waited_s": round(waited, 1), "wall_s": round(wall, 1), "reference_engine": ref_name,
            "engines": res, "skipped": skipped}


# ----------------------------------------------------------------------------------------------- coordinator

def run_worker(cmd, timeout):
    """run one worker; on timeout kill its whole process tree (the venv launcher, the interpreter, an OpenVINO
    sub-worker). Returns (returncode or None on timeout, stdout, stderr)."""
    # ORIG_ENV: not the environment machine_info()'s Ultralytics import changed (it sets OMP_NUM_THREADS=1 etc.)
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, stdin=subprocess.DEVNULL, text=True,
                         env=ORIG_ENV)
    try:
        out, err = p.communicate(timeout=timeout)
        return p.returncode, out, err
    except subprocess.TimeoutExpired:
        kill_tree(p)
        out, err = p.communicate()
        return None, out, err


def machine_info() -> dict:
    info = {"os": platform.platform(), "python": platform.python_version(), "logical_cpus": psutil.cpu_count(),
            "physical_cores": psutil.cpu_count(logical=False),
            "ram_gib": round(psutil.virtual_memory().total / 2**30, 1), "numpy": np.__version__}
    try:
        import winreg

        k = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
        info["cpu"] = winreg.QueryValueEx(k, "ProcessorNameString")[0].strip()
    except Exception:  # noqa: BLE001
        info["cpu"] = platform.processor()
    try:
        sys.path.insert(0, os.path.join(ROOT, "scripts"))
        from cpuinfo import p_cores

        info["p_cores"] = p_cores()
    except Exception:  # noqa: BLE001
        info["p_cores"] = None
    for mod in ("torch", "onnxruntime", "ultralytics"):
        try:
            info[mod] = __import__(mod).__version__
        except Exception:  # noqa: BLE001
            info[mod] = None
    return info


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", default="yolo26n", help="stems, a scale letter (n..x) for its 7 models, or 'all'")
    ap.add_argument("--engines", default="torch,ort,native")
    ap.add_argument("--threads", default="1,8")
    ap.add_argument("--warmup", type=int, default=10, help="untimed runs per engine (stopped after --warmup-s)")
    ap.add_argument("--warmup-s", type=float, default=10, help="warm-up time cap per engine, seconds (>= 1 run)")
    ap.add_argument("--rounds", type=int, default=20)
    ap.add_argument("--iters", type=int, default=10, help="timed inferences per engine per round")
    ap.add_argument("--block-ms", type=float, default=0, help="> 0: pick --iters so the slowest engine's block "
                                                                "lasts about this long (1..50)")
    ap.add_argument("--pause-ms", type=float, default=250)
    ap.add_argument("--no-wake", dest="wake", action="store_false")
    ap.add_argument("--wake-max-ms", type=float, default=100,
                    help="the untimed wake-up run before a block only for engines whose warm median is <= this")
    ap.add_argument("--worker-timeout", type=float, default=7200, help="seconds per (model, threads) worker")
    ap.add_argument("--no-pin", dest="pin", action="store_false")
    ap.add_argument("--gate", action="store_true", help="research/qbench_ab.py's foreign-load gate")
    ap.add_argument("--gate-wait", type=float, default=60, help="max seconds to wait for quiet before a round")
    ap.add_argument("--gate-budget", type=float, default=0,
                    help="max total seconds of gate waiting per (model, threads) worker (0: no cap)")
    ap.add_argument("--gate-procs", default="native_map.py", help="comma list: wait while such a process runs")
    ap.add_argument("--gate-procs-wait", type=float, default=1800)
    ap.add_argument("--input", choices=("image", "random"), default="image")
    ap.add_argument("--torch-mode", choices=("export", "plain"), default="export")
    ap.add_argument("--native", action="append", help="stem=path/to/model.dll (repeatable)")
    ap.add_argument("--native-dir", default=None)
    ap.add_argument("--spin-us", type=int, default=-1, help="native pool spin (-1: library default)")
    ap.add_argument("--ov-python", default=OV_PYTHON)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--label", default="")
    ap.add_argument("--smoke", action="store_true", help="tiny settings, records labelled as a smoke test")
    ap.add_argument("--work", default=tempfile.gettempdir())
    ap.add_argument("--worker", nargs=2, help=argparse.SUPPRESS)
    ap.add_argument("--ov-worker", nargs=4, help=argparse.SUPPRESS)
    a = ap.parse_args()
    a.gate_procs = [p for p in a.gate_procs.split(",") if p]
    if a.ov_worker:
        ov_worker(a.ov_worker[0], int(a.ov_worker[1]), json.loads(a.ov_worker[2]), a.ov_worker[3])
        return
    if a.worker:
        print("RESULT " + json.dumps(worker(a)), flush=True)
        return
    if a.smoke:
        a.label = SMOKE_LABEL
        a.warmup, a.rounds, a.iters = min(a.warmup, 2), min(a.rounds, 3), min(a.iters, 3)
    models = expand_models(a.models)
    run_id = time.strftime("%Y%m%dT%H%M%S")
    mach = machine_info()
    settings = {"engines": a.engines, "warmup": a.warmup, "warmup_s": a.warmup_s, "rounds": a.rounds,
                "iters": a.iters, "block_ms": a.block_ms, "pause_ms": a.pause_ms, "wake": a.wake,
                "wake_max_ms": a.wake_max_ms, "pin": a.pin, "gate": a.gate,
                "gate_wait_s": a.gate_wait, "gate_budget_s": a.gate_budget, "gate_procs": a.gate_procs, "quiet_cores": QUIET,
                "gate_threshold_cores": GATE_THR, "input": a.input, "torch_mode": a.torch_mode,
                "spin_us": a.spin_us, "order": "rotated each round, reversed every other round",
                "p90": "numpy percentile 90 (linear)"}
    print(("*** " + SMOKE_LABEL + " ***\n") if a.smoke else "", end="")
    print(f"run {run_id}: {len(models)} models x threads {a.threads}, engines {a.engines}, {a.rounds} rounds x "
          f"{a.iters} iters, gate {a.gate}", flush=True)
    passthru = ["--engines", a.engines, "--warmup", str(a.warmup), "--warmup-s", str(a.warmup_s),
                "--rounds", str(a.rounds), "--iters", str(a.iters), "--block-ms", str(a.block_ms),
                "--pause-ms", str(a.pause_ms), "--wake-max-ms", str(a.wake_max_ms), "--gate-wait", str(a.gate_wait),
                "--gate-budget", str(a.gate_budget),
                "--gate-procs", ",".join(a.gate_procs), "--gate-procs-wait", str(a.gate_procs_wait),
                "--input", a.input, "--torch-mode", a.torch_mode, "--spin-us", str(a.spin_us),
                "--ov-python", a.ov_python]
    passthru += [] if a.wake else ["--no-wake"]
    passthru += [] if a.pin else ["--no-pin"]
    passthru += ["--gate"] if a.gate else []
    for kv in a.native or []:
        passthru += ["--native", kv]
    if a.native_dir:
        passthru += ["--native-dir", a.native_dir]
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    for t in [int(v) for v in a.threads.split(",") if v]:
        for stem in models:
            # a temporary directory per worker, removed afterwards even if the worker had to be killed
            wdir = tempfile.mkdtemp(prefix="bench_w_", dir=a.work)
            cmd = [sys.executable, os.path.abspath(__file__), "--worker", stem, str(t), "--work", wdir] + passthru
            try:
                rc, out, err = run_worker(cmd, a.worker_timeout)
            finally:
                shutil.rmtree(wdir, ignore_errors=True)
            line = next((ln for ln in out.splitlines()[::-1] if ln.startswith("RESULT ")), None)
            if line is None:
                why = f"worker timed out after {a.worker_timeout:.0f} s" if rc is None else f"worker rc {rc}"
                print(f"{stem} T={t}: {why}:\n{err[-3000:]}", flush=True)
                res = {"stem": stem, "threads": t, "error": why, "stderr": err[-3000:]}
                rows = [res]
            else:
                res = json.loads(line[7:])
                rows = [{k: v for k, v in res.items() if k != "engines"} | e for e in res.get("engines", [])] or [res]
            with open(a.out, "a", encoding="utf-8") as f:
                for row in rows:
                    rec = {"run_id": run_id, "label": a.label, "smoke": a.smoke,
                           "time": time.strftime("%Y-%m-%dT%H:%M:%S"), **row, "settings": settings, "machine": mach}
                    f.write(json.dumps(rec) + "\n")
            for e in res.get("engines", []):
                s = e.get("stats_quiet") or e.get("stats_all") or {}
                tag = "quiet" if e.get("stats_quiet") else "all"
                print(f"  {stem:16s} T={t:<2d} {e['engine']:6s} [{tag} n={s.get('n')}] min {s.get('min_ms', 0):8.2f}  "
                      f"median {s.get('median_ms', 0):8.2f}  p90 {s.get('p90_ms', 0):8.2f} ms  "
                      f"foreign load {e['foreign_load_cores']['median']:.1f} cores", flush=True)
            for name, why in (res.get("skipped") or {}).items():
                print(f"  {stem:16s} T={t:<2d} {name:6s} skipped: {why}", flush=True)
    print(f"appended to {a.out}" + (" (labelled smoke test)" if a.smoke else ""), flush=True)


if __name__ == "__main__":
    main()
