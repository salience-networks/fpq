"""Indicative timings of runtime/q8_dense.h vs the PyTorch ops at the YOLO26 Depth / SemanticSegment head shapes.

    python research/kernels/dense_bench.py <dense_test.dll> [--dumps DIR] [--reps 60] [--threads 1,8]

The parent prints the machine load and runs one child process per (implementation, thread count). The process
affinity is set before each child starts (1 thread: CPU 10; 8 threads: P-cores 0,1,10,11,12,13,22,23) and
PT2N_PIN=1 pins the pool's workers in mask order. Our kernels are timed inside C (dt_bench_*: no ctypes overhead);
torch ops are timed around the Python call (what a torch user pays). Each line: median and min over --reps after
warm-up. The machine is shared (other agents, a WSL llama-server): treat every number as indicative.
Real tensors (dense_dump.py) are used when --dumps is given (depth_n_0, sem_n_0); the semantic dominance shortcut's
speed depends on the data, so random logits are not representative for it.
"""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import subprocess
import sys
import time

import numpy as np
import psutil

P_CORES = [0, 1, 10, 11, 12, 13, 22, 23]
F32 = np.float32


def inputs(dumps):
    rng = np.random.default_rng(3)
    d = {}
    dd = os.path.join(dumps, "depth_n_0") if dumps else None
    sd = os.path.join(dumps, "sem_n_0") if dumps else None
    if dd and os.path.isdir(dd):
        for k in ("up1_x", "up1_r", "up2_x", "up2_r", "ct_x", "ct_w", "ct_b", "tail_x", "cal"):
            d[k] = np.load(os.path.join(dd, k + ".npy"))
    else:
        d.update(up1_x=rng.standard_normal((1, 256, 24, 24)), up1_r=rng.standard_normal((1, 256, 48, 48)),
                 up2_x=rng.standard_normal((1, 256, 48, 48)), up2_r=rng.standard_normal((1, 256, 96, 96)),
                 ct_x=rng.standard_normal((1, 128, 96, 96)), ct_w=rng.standard_normal((128, 128, 2, 2)) * 0.05,
                 ct_b=rng.standard_normal(128), tail_x=rng.uniform(-1, 2, (1, 1, 192, 192)),
                 cal=np.array([1.0, -0.19384765625]))
    if sd and os.path.isdir(sd):
        d["logits"] = np.load(os.path.join(sd, "logits.npy"))
    else:
        d["logits"] = rng.standard_normal((1, 19, 128, 256)) * 3
    return {k: np.ascontiguousarray(v, F32) for k, v in d.items()}


def nhwc(x):
    return np.ascontiguousarray(x.transpose(0, 2, 3, 1))


def stats(ts):
    ts = np.asarray(ts) * 1e3
    return float(np.median(ts)), float(ts.min())


def child_ours(dll, T, dumps, reps):
    FP = ctypes.POINTER(ctypes.c_float)
    lib = ctypes.CDLL(os.path.abspath(dll))
    lib.dt_init.argtypes = [ctypes.c_int]
    nt = lib.dt_init(T)
    D = inputs(dumps)
    fp = lambda a: a.ctypes.data_as(FP) if a is not None else None  # noqa: E731
    times = (ctypes.c_double * reps)()
    res = []

    def run(name, fn, *args):
        fn(*args, 3, times)  # warm-up
        fn(*args, reps, times)
        res.append((name, *stats(list(times))))

    ci, cd, cf = ctypes.c_int, ctypes.c_double, ctypes.c_float
    B = lib.dt_bench_bilinear
    B.argtypes = [FP, ci, ci, ci, ci, FP, ci, ci, FP, ci, cd, ci, ci, ctypes.POINTER(cd)]
    for k, H, order in (("up1", 24, 1), ("up2", 48, 0)):
        x, r = nhwc(D[k + "_x"]), nhwc(D[k + "_r"])
        y = np.empty_like(r)
        run(f"depth {k}: x2 bilinear ac + add, 256x{H}x{H} ({'CL' if order else 'G'})", B, fp(x), 1, 256, H, H, fp(y),
            2 * H, 2 * H, fp(r), 1, 2.0, order)
    CT = lib.dt_bench_convT
    CT.argtypes = [FP, ci, ci, ci, ci, FP, FP, ci, ci, FP, ci, ci, ctypes.POINTER(cd)]
    x = nhwc(D["ct_x"])
    y = np.empty((1, 192, 192, 128), F32)
    run("depth convT 128->128 k2s2 96x96: 1x1 conv to 512 + d2s", CT, fp(x), 1, 96, 96, 128, fp(D["ct_w"]),
        fp(D["ct_b"]), 128, 2, fp(y), 0)
    run("depth convT 128->128 k2s2 96x96: 2 strided 1x1 convs (zero-copy)", CT, fp(x), 1, 96, 96, 128, fp(D["ct_w"]),
        fp(D["ct_b"]), 128, 2, fp(y), 1)
    S = lib.dt_bench_d2s
    S.argtypes = [FP, ci, ci, ci, ci, ci, FP, ci, ctypes.POINTER(cd)]
    z = np.ascontiguousarray(np.random.default_rng(0).standard_normal((1, 96, 96, 512)), F32)
    run("  (d2s alone [96,96,512] -> [192,192,128])", S, fp(z), 1, 96, 96, 128, 2, fp(y))
    DT = lib.dt_bench_depth_tail
    DT.argtypes = [FP, ci, ci, ci, FP, ci, ci, cf, cf, cf, cf, ci, cd, ci, ctypes.POINTER(cd)]
    yt = np.empty((1, 1, 768, 768), F32)
    a, b = D["cal"]
    run("depth tail: clamp, exp(a x + b), x4 bilinear ac, 192->768", DT, fp(D["tail_x"]), 1, 192, 192, fp(yt), 768, 768,
        -4.0, 5.0, float(a), float(b), 1, 4.0)
    UA = lib.dt_bench_upargmax
    UA.argtypes = [FP, ci, ci, ci, ci, ctypes.POINTER(ctypes.c_uint8), ci, ci, ci, cd, ci, ci, ctypes.POINTER(cd)]
    lg = nhwc(D["logits"])
    m = np.empty((1, 1024, 2048), np.uint8)
    mp = m.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
    run("sem: fused x8 bilinear + argmax -> u8, 19x128x256 (dominance on)", UA, fp(lg), 1, 19, 128, 256, mp, 1024, 2048,
        0, 8.0, 1)
    run("sem: fused x8 bilinear + argmax -> u8 (dominance off)", UA, fp(lg), 1, 19, 128, 256, mp, 1024, 2048, 0, 8.0, 0)
    big = np.empty((1, 1024, 2048, 19), F32)
    run("sem unfused: x8 bilinear G 19 ch -> 1024x2048 fp32 (159 MB)", B, fp(lg), 1, 19, 128, 256, fp(big), 1024, 2048,
        None, 0, 8.0, 0)
    AM = lib.dt_bench_argmax
    AM.argtypes = [FP, ci, ci, ci, ci, ctypes.POINTER(ctypes.c_uint8), ci, ctypes.POINTER(cd)]
    run("sem unfused: argmax_u8 over the 159 MB tensor", AM, fp(big), 1, 19, 1024, 2048, mp)
    return nt, res


def child_torch(T, dumps, reps):
    import torch
    import torch.nn.functional as F

    torch.set_num_threads(T)
    D = {k: torch.from_numpy(v) for k, v in inputs(dumps).items()}
    res = []

    def run(name, f):
        with torch.inference_mode():
            for _ in range(3):
                f()
            ts = []
            for _ in range(reps):
                t0 = time.perf_counter()
                f()
                ts.append(time.perf_counter() - t0)
        res.append((name, *stats(ts)))

    for k, H in (("up1", 24), ("up2", 48)):
        x, r = D[k + "_x"], D[k + "_r"]
        run(f"depth {k}: x2 bilinear ac + add, 256x{H}x{H}",
            lambda: F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=True) + r)
    ct = torch.nn.ConvTranspose2d(128, 128, 2, stride=2)
    with torch.no_grad():
        ct.weight.copy_(D["ct_w"]), ct.bias.copy_(D["ct_b"])
    run("depth convT 128->128 k2s2 96x96 (nn.ConvTranspose2d)", lambda: ct(D["ct_x"]))
    a, b = D["cal"][0:1], D["cal"][1:2]
    xt = D["tail_x"]
    run("depth tail: clamp, exp(a x + b), x4 bilinear ac",
        lambda: F.interpolate(torch.exp(a * xt.clamp(-4.0, 5.0) + b), scale_factor=4.0, mode="bilinear",
                              align_corners=True))
    lg = D["logits"]
    run("sem: interpolate x8 + argmax + to(uint8)",
        lambda: F.interpolate(lg, scale_factor=8, mode="bilinear", align_corners=False).argmax(1).to(torch.uint8))
    up = F.interpolate(lg, scale_factor=8, mode="bilinear", align_corners=False)
    run("  (interpolate x8 alone)", lambda: F.interpolate(lg, scale_factor=8, mode="bilinear", align_corners=False))
    run("  (argmax alone)", lambda: up.argmax(1))
    return T, res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dll")
    ap.add_argument("--dumps", default=None)
    ap.add_argument("--reps", type=int, default=60)
    ap.add_argument("--threads", default="1,8")
    ap.add_argument("--child", default=None)
    ap.add_argument("--nthreads", type=int, default=1)
    a = ap.parse_args()
    if a.child:
        if a.child == "ours":
            nt, res = child_ours(a.dll, a.nthreads, a.dumps, a.reps)
        else:
            nt, res = child_torch(a.nthreads, a.dumps, a.reps)
        print(json.dumps({"threads": nt, "res": res}))
        return
    me = psutil.Process()
    allc = list(range(psutil.cpu_count()))
    print(f"machine load before: {sum(psutil.cpu_percent(interval=1.0, percpu=True)) / 100:.2f} logical CPUs busy "
          f"(of {len(allc)})", flush=True)
    env = dict(os.environ, PT2N_PIN="1")
    for T in [int(t) for t in a.threads.split(",")]:
        aff = [10] if T == 1 else P_CORES[:T] if T <= 8 else allc
        for impl in ("ours", "torch"):
            me.cpu_affinity(aff)  # inherited by the child
            cmd = [sys.executable, os.path.abspath(__file__), a.dll, "--child", impl, "--nthreads", str(T),
                   "--reps", str(a.reps)] + (["--dumps", a.dumps] if a.dumps else [])
            r = subprocess.run(cmd, env=env, capture_output=True, text=True)
            me.cpu_affinity(allc)
            if r.returncode:
                print(r.stderr)
                continue
            out = json.loads(r.stdout.strip().splitlines()[-1])
            print(f"\n== {impl}, {out['threads']} thread(s), affinity {aff}  [median ms | min ms]")
            for name, med, mn in out["res"]:
                print(f"  {name:72s} {med:9.3f} | {mn:9.3f}", flush=True)
    print(f"\nmachine load after: {sum(psutil.cpu_percent(interval=1.0, percpu=True)) / 100:.2f} logical CPUs busy")


if __name__ == "__main__":
    main()
