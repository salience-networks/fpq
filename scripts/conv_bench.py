"""Micro-benchmark single conv layers through pt2native (profile build) to isolate kernel efficiency."""
import argparse
import os
import sys

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from pt2native import BuildOptions, NativeModel, compile_module  # noqa: E402

CASES = {
    "stem_3_64_s2": (3, 64, 3, 2, 640, False),
    "stem_3_16_s2": (3, 16, 3, 2, 640, False),
    "b3x3_128_40_res": (128, 128, 3, 1, 40, True),
    "b3x3_128_40": (128, 128, 3, 1, 40, False),
    "b3x3_256_80_64": (256, 64, 3, 1, 80, False),
    "c1x1_128_160": (128, 128, 1, 1, 160, False),
    "c1x1_32_160": (32, 32, 1, 1, 160, False),
    "c3x3_16_8_160": (16, 8, 3, 1, 160, False),
    "c3x3_8_16_160": (8, 16, 3, 1, 160, False),
    "c1x1_768_40_512": (768, 512, 1, 1, 40, False),
    "s2_256_160": (256, 256, 3, 2, 160, False),
}


class One(nn.Module):
    def __init__(self, c1, c2, k, s, res):
        super().__init__()
        self.pre = nn.Conv2d(c1, c1, 1) if c1 > 3 else None
        self.conv = nn.Conv2d(c1, c2, k, s, k // 2)
        self.res = res

    def forward(self, x):
        if self.pre is not None:
            x = torch.nn.functional.silu(self.pre(x))
        y = torch.nn.functional.silu(self.conv(x))
        return y + x if self.res else y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cases", nargs="*")
    ap.add_argument("--affinity", default="0")
    ap.add_argument("--threads", type=int, default=1)
    a = ap.parse_args()
    if a.affinity:
        import psutil
        psutil.Process().cpu_affinity([int(c) for c in a.affinity.split(",")])
    for name, (c1, c2, k, s, hw, res) in CASES.items():
        if a.cases and name not in a.cases:
            continue
        m = One(c1, c2, k, s, res).eval()
        x = torch.randn(1, c1, hw, hw)
        nm = compile_module(m, (x,), os.path.join("artifacts", "convbench", name), name,
                            BuildOptions(profile=True), log=None)
        nm.set_threads(a.threads)
        xn = x.numpy()
        for _ in range(3):
            nm(xn)
        nm.profile(reset=True)
        iters = 10
        for _ in range(iters):
            nm(xn)
        for p in nm.profile():
            if p["op"].startswith("conv") and p["in"][1] == c1 and p["shape"][1] == c2 and (c1 == 3 or p["op"].split()[1] != "1x1" or k == 1):
                ms = p["ms"] / iters
                print(f"{name:20s} {p['op']:30s} {ms:8.3f} ms {p['flops'] / 1e9 / (ms / 1e3):7.1f} GF/s")
        nm.close()


if __name__ == "__main__":
    main()
