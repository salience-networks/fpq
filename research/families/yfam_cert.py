"""YOLO-family study (2026-12-14): per-model Lean bias certificates for the detectors of the other six generations
(YOLO26 n/s/m already have theirs, proofs/Proofs/Cert/Yolo26{n,s,m}.lean, from their final builds).

Per model: the int8 graph is lowered and its C code generated exactly as the family build does it (build.py: the
build's own GPTQ codes, int8 attention, row windows, carry-sparse Winograd for m), with PT2N_FP_CERT set, so the code
generator writes every quantize-once consumer's binary32 bias data (no C compiler run). The bound eps_b is the
smallest k/10^7 at least the largest error found and bmax the smallest integer at least the largest |b_s|;
research/fp_cert_lean.py then re-checks every channel in exact integer arithmetic and writes the Lean module
proofs/Proofs/Cert/<Name>.lean, whose `ok` the Lean kernel decides (`lake build`).

  python research/families/yfam_cert.py [--stems yolov8n,...]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..")))
import common  # noqa: E402
import fp_cert_lean as FL  # noqa: E402
from yfam_pipeline import stems  # noqa: E402
from qnative import frontend  # noqa: E402
from qnative.codegen import CodeGen  # noqa: E402
from qnative.compiler import lower  # noqa: E402

PY = os.path.join(common.ROOT, "toolchain", "py", "Scripts", "python.exe")
CERT_DIR = os.path.join(common.ROOT, "research", "families", "results", "certs")
LEAN_DIR = os.path.join(common.ROOT, "proofs", "Proofs", "Cert")


def lean_name(stem: str) -> str:
    return stem[0].upper() + stem[1:]


def dump(stem: str, path: str) -> None:
    z = np.load(os.path.join(common.ROOT, "artifacts", "families", f"{stem}_q8", "codes.npz"))
    quant = {k[:-3]: (z[k], z[k[:-3] + "__s"]) for k in z.files if k.endswith("__Q")}
    model, shape = common.load(stem)
    g = frontend.import_exported(frontend.export_module(model, (torch.zeros(*shape),)))
    quiet = lambda *a, **k: None  # noqa: E731
    wino = stem.endswith("m") or stem.endswith("mu")
    g, arena = lower(g, log=quiet, winograd=True, quant=quant, q8_once=True, q8_rfw=True, q8_wino=wino,
                     q8_floor_acts=("silu",))
    if os.path.exists(path):
        os.remove(path)
    os.environ["PT2N_FP_CERT"] = path
    try:
        CodeGen(g, arena, f"{stem}_q8", quant=quant, q8_attn=1, q8_rfw=True).gen(log=quiet)
    finally:
        del os.environ["PT2N_FP_CERT"]


def bounds(path: str) -> tuple[int, int, int, float, float, int, int]:
    worst, bs_max, nch, nl = 0.0, 0.0, 0, 0
    for line in open(path, encoding="utf-8"):
        r = json.loads(line)
        if not r.get("lean"):
            continue
        nl += 1
        for x in r["lean"]:
            ok, err = FL.check(1, 1, 10 ** 9, x)  # permissive bounds: just the error
            assert ok, (r["node"], x)
            worst = max(worst, err)
            bs_max = max(bs_max, abs(FL.z(x[0])) / 2 ** 149)
            nch += 1
    en, ed = max(1, math.ceil(worst * 1e7)), 10 ** 7
    return en, ed, max(1, math.ceil(bs_max)), worst, bs_max, nl, nch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stems", default=",".join(s for s in stems("nsm") if not s.startswith("yolo26")))
    a = ap.parse_args()
    os.makedirs(CERT_DIR, exist_ok=True)
    summary = os.path.join(CERT_DIR, "summary.json")
    res = json.load(open(summary, encoding="utf-8")) if os.path.exists(summary) else {}
    for st in [s for s in a.stems.split(",") if s]:
        t0 = time.time()
        path = os.path.join(CERT_DIR, f"{st}_q8.cert.jsonl")
        dump(st, path)
        en, ed, bmax, worst, bs_max, nl, nch = bounds(path)
        out = os.path.join(LEAN_DIR, lean_name(st) + ".lean")
        r = subprocess.run([PY, os.path.join(common.ROOT, "research", "fp_cert_lean.py"), path, out, lean_name(st),
                            str(en), str(ed), str(bmax)], capture_output=True, text=True)
        assert r.returncode == 0, r.stderr[-2000:]
        res[st] = {"module": f"Proofs.Cert.{lean_name(st)}", "layers": nl, "channels": nch, "eps_b": f"{en}/{ed}",
                   "worst_eps_b": worst, "bmax": bmax, "max_abs_bs": bs_max, "lean_bytes": os.path.getsize(out),
                   "seconds": round(time.time() - t0, 1)}
        with open(summary, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=1)
        print(f"[cert] {st}: {nl} consumers, {nch} channels, eps_b {en}/{ed} (worst {worst:.3g}), |bs| <= {bmax} "
              f"(max {bs_max:.3g}), {os.path.getsize(out) / 1e6:.2f} MB, {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
