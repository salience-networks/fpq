"""Public API: compile a torch.nn.Module ahead of time into a native shared library."""
from __future__ import annotations

import ctypes
import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass, field

import numpy as np
import torch

from . import frontend, passes
from .codegen import CodeGen, annotate_scratch
from .ir import NP_DTYPE, Graph
from .layout import plan_layout
from .memplan import plan_memory
from .q8plan import plan_rfw, plan_shadows, plan_wino

RUNTIME_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "runtime")
SHLIB_EXT = ".dll" if sys.platform == "win32" else (".dylib" if sys.platform == "darwin" else ".so")


@dataclass
class BuildOptions:
    march: str = "native"  # e.g. native, x86-64-v3, alderlake, znver4
    opt: str = "-O3"
    extra_cflags: list[str] = field(default_factory=list)
    keep_ir: bool = True
    debug_outputs: list[str] = field(default_factory=list)  # IR tensor names exposed as extra outputs
    profile: bool = False  # per-node timers, read with NativeModel.profile()
    winograd: bool = True  # F(4x4,3x3) for eligible 3x3 stride-1 convs
    quant: dict | None = None  # weight name -> (int8 codes [OC,IC,KH,KW], scale [OC]): run on the int8 VNNI path
    q8_once: bool = True  # quantize-once: producers write u8 codes + per-pixel steps (q8plan)
    q8_taps: bool = False  # K x K consumers of u8 codes: per-tap exact split-K instead of re-grid
    q8_upcommute: bool = True  # exact rewrite conv1x1(cat(up2(x), y)) -> conv1x1(y) + up2(conv1x1(x)) (int8 convs)
    q8_attn: int = 0  # > 0: activation x activation matmuls with K >= q8_attn on int8 VNNI (dynamic row/column grids)
    q8_head: bool = True  # exact rewrite: detection-head sigmoid after the class max and the gathers (int8 builds)
    q8_head_lazy: bool = True  # exact rewrite: decode only the selected boxes (with q8_head)
    q8_spec: int = 1 << 30  # int8 convs with max(IC, OC) <= q8_spec get their own compile-time specialized task (0 = off)
    q8_rfw: bool = False  # receptive-field row windows for tensors read only by 3x3 pad-1 convs (q8plan.plan_rfw)
    q8_wino: bool = False  # carry-sparse Winograd body for the measured 3x3 shapes (q8plan.plan_wino, runtime/q8_wino.h)
    q8_band: bool = False  # letterbox band reuse: rows of pad-only receptive fields from a reference run (band.py)
    # contract-exact sparse box branch (rows, conf): only the box tiles the validator's visible rows read
    # (passes.sparse_box_head, runtime/q8_sparse.h); the boxes of the other rows are 0
    q8_sparse: tuple | None = None
    # activations whose certified floor makes a conv a quantize-once producer (q8plan.ACT_FLOOR); the YOLO26 builds
    # use SiLU only, the model-family study adds relu, relu6, hardswish, sigmoid, hardsigmoid
    q8_floor_acts: tuple = ("silu",)


def compiler_cmd() -> list[str]:
    cc = os.environ.get("PT2N_CC")
    if cc:
        return cc.split()
    return [sys.executable, "-m", "ziglang", "cc"]


def build_shared(c_path: str, out_path: str, opts: BuildOptions, log=print) -> None:
    cmd = compiler_cmd() + [opts.opt, f"-march={opts.march}", "-std=gnu11", "-fno-math-errno",
                            "-fno-trapping-math", "-shared", "-o", out_path, c_path, f"-I{RUNTIME_DIR}"]
    if sys.platform != "win32":
        cmd += ["-fPIC", "-lpthread", "-lm"]
    cmd += opts.extra_cflags
    t0 = time.time()
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"C compilation failed ({' '.join(cmd)}):\n{r.stdout}\n{r.stderr}")
    if log:
        log(f"build: {os.path.basename(out_path)} in {time.time() - t0:.1f}s ({os.path.getsize(out_path) / 2**20:.1f} MiB)")


def lower(g: Graph, log=print, winograd: bool = True, quant: dict | None = None,
          q8_once: bool = True, q8_taps: bool = False, q8_upcommute: bool = True,
          q8_head: bool = True, q8_head_lazy: bool = True, q8_rfw: bool = False,
          q8_wino: bool = False, q8_sparse: tuple | None = None, q8_floor_acts: tuple = ("silu",)) -> tuple[Graph, int]:
    kd = passes.fuse_dense_heads(g)  # Depth / SemanticSegment export tails -> q8_dense.h kernels
    if any(kd.values()) and log:
        log("dense heads: " + ", ".join(f"{v} {k}" for k, v in kd.items() if v))
    if quant and q8_head:
        kf = passes.flatten_head_cat(g)  # task heads (mask coefficients, keypoints, angle): the Detect pattern
        if kf and log:
            log(f"head: {kf} nested concatenation(s) of the end2end head flattened")
        k = passes.commute_sigmoid_head(g)
        k2 = passes.fuse_head_topk(g) if k else 0
        k3 = passes.fuse_box_decode(g)
        k4 = passes.lazy_box_decode(g) if q8_head_lazy else 0
        g.dce()
        g.check()
        if log:
            log(f"head: {k} sigmoid(cls) moved after the class max and the gathers, {k2} gather+sigmoid+topk fused, "
                f"{k3} box decode fused, {k4} decoded after the gather")
    passes.optimize(g, log=log)
    if quant and q8_upcommute:
        k = passes.commute_upsample_conv(g, quant)
        g.dce()
        g.check()
        if log:
            log(f"upsample-commute: {k} conv1x1(cat(up2(x), y)) rewritten")
    if quant:
        k = passes.split_wide_convs(g, quant)
        if k and log:
            log(f"wide int8 convs: {k} split along output channels (<= {passes.Q8_MAX_OC_CHUNK} per part)")
    if quant and q8_head and q8_head_lazy and q8_sparse:
        k = passes.sparse_box_head(g, quant, *q8_sparse)
        assert k, "q8_sparse: the box branch pattern was not found"
        g.dce()
        g.check()
        if log:
            log(f"sparse box head: {k} scales moved after the selection, contract rows {q8_sparse}")
    plan_layout(g, log=log)
    annotate_scratch(g, winograd=winograd, quant=quant)
    if q8_once:
        shadows = plan_shadows(g, quant or {}, log=log, taps=q8_taps, acts=q8_floor_acts)
        if q8_wino and not q8_taps:  # before plan_rfw: Winograd layers keep per-pixel codes in and out
            plan_wino(g, log=log)
        if q8_rfw and not q8_taps:
            plan_rfw(g, shadows, log=log)
    arena = plan_memory(g, log=log)
    return g, arena


def compile_graph(g: Graph, out_dir: str, name: str, opts: BuildOptions | None = None, log=print) -> str:
    opts = opts or BuildOptions()
    os.makedirs(out_dir, exist_ok=True)
    if opts.debug_outputs:
        names = set(opts.debug_outputs)
        extra = [t for t in g.tensors() if t.name in names]
        g.outputs = g.outputs + extra
    g, arena = lower(g, log=log, winograd=opts.winograd, quant=opts.quant, q8_once=opts.q8_once,
                     q8_taps=opts.q8_taps, q8_upcommute=opts.q8_upcommute, q8_head=opts.q8_head,
                     q8_head_lazy=opts.q8_head_lazy, q8_rfw=opts.q8_rfw, q8_wino=opts.q8_wino,
                     q8_sparse=opts.q8_sparse, q8_floor_acts=opts.q8_floor_acts)
    # -DQ8W_CHECK (Winograd debug builds) runs the direct references in network: keep their packed weights
    cg = CodeGen(g, arena, name, quant=opts.quant, q8_attn=opts.q8_attn, q8_spec=opts.q8_spec,
                 q8_rfw=opts.q8_rfw and not opts.q8_taps,
                 q8_wino_ref=any(f.startswith("-DQ8W_CHECK") for f in opts.extra_cflags),
                 q8_band=opts.q8_band and bool(opts.quant))
    src = cg.gen(profile=opts.profile, log=log)
    if cg.band is not None:  # the band-reuse plan, for research/band_check.py
        with open(os.path.join(out_dir, f"{name}.band.json"), "w") as f:
            json.dump(cg.band.to_json(), f)
    bin_path = os.path.abspath(os.path.join(out_dir, f"{name}.weights.bin"))
    with open(bin_path, "wb") as f:
        f.write(cg.blob.tobytes())
    src = src.replace('#include "pt2n_runtime.h"\n', '#include "pt2n_runtime.h"\n' + cg.weights_asm(bin_path), 1)
    c_path = os.path.join(out_dir, f"{name}.c")
    with open(c_path, "w") as f:
        f.write(src)
    if opts.keep_ir:
        with open(os.path.join(out_dir, f"{name}.ir.txt"), "w") as f:
            f.write(g.dump())
    meta = json.loads(json.loads(src.split("pt2n_signature(void) { return ")[1].split("; }")[0]))
    meta["flops"] = cg.flops
    meta["arena_bytes"] = arena
    meta["weights_bytes"] = cg.blob.size
    with open(os.path.join(out_dir, f"{name}.json"), "w") as f:
        json.dump(meta, f, indent=1)
    lib_path = os.path.join(out_dir, f"{name}{SHLIB_EXT}")
    build_shared(c_path, lib_path, opts, log=log)
    if log:
        log(f"model: {cg.flops / 1e9:.2f} GFLOP, weights {cg.blob.size / 2**20:.1f} MiB, arena {arena / 2**20:.1f} MiB")
    return lib_path


def compile_module(model: torch.nn.Module, example_inputs: tuple, out_dir: str, name: str = "model",
                   opts: BuildOptions | None = None, log=print) -> "NativeModel":
    t0 = time.time()
    ep = frontend.export_module(model, example_inputs)
    g = frontend.import_exported(ep)
    if log:
        log(f"export+import: {len(g.nodes)} nodes in {time.time() - t0:.1f}s")
    lib = compile_graph(g, out_dir, name, opts, log=log)
    return NativeModel(lib)


class NativeModel:
    """ctypes wrapper around a compiled model library."""

    def __init__(self, lib_path: str, threads: int = 0, spin_us: int = -1):
        self.path = os.path.abspath(lib_path)
        self.lib = ctypes.CDLL(self.path)
        self.lib.pt2n_run.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_void_p)]
        self.lib.pt2n_run.restype = ctypes.c_int
        self.lib.pt2n_init_spin.argtypes = [ctypes.c_int, ctypes.c_longlong]
        self.lib.pt2n_signature.restype = ctypes.c_char_p
        self.lib.pt2n_flops.restype = ctypes.c_longlong
        self.sig = json.loads(self.lib.pt2n_signature().decode())
        self.flops = self.lib.pt2n_flops()
        self.set_threads(threads, spin_us)
        self._outs = [np.empty(o["shape"], NP_DTYPE[o["dtype"]]) for o in self.sig["outputs"]]
        self._out_ptrs = (ctypes.c_void_p * len(self._outs))(*[o.ctypes.data for o in self._outs])
        self._in_ptrs = (ctypes.c_void_p * len(self.sig["inputs"]))()

    def set_threads(self, threads: int = 0, spin_us: int = -1) -> int:
        self.threads = self.lib.pt2n_init_spin(int(threads), int(spin_us))
        return self.threads

    @property
    def has_twin(self) -> bool:
        """built with a second weight set (round 15: -DPT2N_TWIN_PATH, the transposed twin)"""
        return hasattr(self.lib, "pt2n_select")

    def select(self, k: int) -> int:
        """weight set of the next runs: 0 the model, 1 its twin (input transposed, boxes x/y swapped)"""
        return self.lib.pt2n_select(int(k))

    def run(self, *inputs: np.ndarray, copy: bool = True) -> list[np.ndarray]:
        keep = []
        for i, (x, spec) in enumerate(zip(inputs, self.sig["inputs"])):
            x = np.ascontiguousarray(x, dtype=NP_DTYPE[spec["dtype"]])
            if tuple(x.shape) != tuple(spec["shape"]):
                raise ValueError(f"input {i}: expected shape {spec['shape']}, got {x.shape}")
            keep.append(x)
            self._in_ptrs[i] = x.ctypes.data
        rc = self.lib.pt2n_run(self._in_ptrs, self._out_ptrs)
        if rc != 0:
            raise RuntimeError(f"pt2n_run failed: {rc}")
        return [o.copy() for o in self._outs] if copy else self._outs

    __call__ = run

    def profile(self, reset: bool = True) -> list[dict]:
        """Per-node accumulated time (ms) if the library was built with BuildOptions(profile=True)."""
        if not hasattr(self.lib, "pt2n_profile_nodes"):
            raise RuntimeError("library was not built with profile=True")
        self.lib.pt2n_profile_nodes.restype = ctypes.c_char_p
        nodes = json.loads(self.lib.pt2n_profile_nodes().decode())
        ms = (ctypes.c_double * max(1, len(nodes)))()
        self.lib.pt2n_profile(ms, int(reset))
        for i, nd in enumerate(nodes):
            nd["ms"] = ms[i]
        return nodes

    def close(self) -> None:
        self.lib.pt2n_shutdown()
