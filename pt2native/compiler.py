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


def lower(g: Graph, log=print, winograd: bool = True) -> tuple[Graph, int]:
    passes.optimize(g, log=log)
    plan_layout(g, log=log)
    annotate_scratch(g, winograd=winograd)
    arena = plan_memory(g, log=log)
    return g, arena


def compile_graph(g: Graph, out_dir: str, name: str, opts: BuildOptions | None = None, log=print) -> str:
    opts = opts or BuildOptions()
    os.makedirs(out_dir, exist_ok=True)
    if opts.debug_outputs:
        names = set(opts.debug_outputs)
        extra = [t for t in g.tensors() if t.name in names]
        g.outputs = g.outputs + extra
    g, arena = lower(g, log=log, winograd=opts.winograd)
    cg = CodeGen(g, arena, name)
    src = cg.gen(profile=opts.profile)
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
