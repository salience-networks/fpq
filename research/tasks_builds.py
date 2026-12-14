"""Build, check and record the qnative task engines (fp32 _f32t and FPQ int8 _q8t) of YOLO26 checkpoints.

  python research/tasks_builds.py yolo26n-pose yolo26s-seg ... [--only f32|q8] [--rebuild] [--no-check]

Per stem: research/qbuild.py models/<stem>.pt --fp32 --name <stem>_f32t, then the int8 engine
(qbuild.py models/<stem>.pt <flags> --name <stem>_q8t; GPTQ codes reused from the build directory, or for the
detection checkpoints from their earlier rounds), then research/tasks_check.py (fp32 vs the PyTorch export-mode
forward on 10 images, int8 vs fp32 on 20 images), appended as one JSON line to research/results/tasks_builds.jsonl.
Flags: exact, input-independent features only: --attn 1 --rfw (n, s), + --wino on m, l, x (the measured-shape rule
of research/kernels/wcs_select.py: only measured shape classes run Winograd). Each build's stdout is kept as
artifacts/qnative/<name>/build_stdout.txt.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
PY = sys.executable
ART = os.path.join(ROOT, "artifacts", "qnative")
JSONL = os.path.join(HERE, "results", "tasks_builds.jsonl")
FLAGS = {"n": ["--attn", "1", "--rfw"], "s": ["--attn", "1", "--rfw"],
         "m": ["--attn", "1", "--wino", "--rfw"], "l": ["--attn", "1", "--wino", "--rfw"],
         "x": ["--attn", "1", "--wino", "--rfw"]}
# GPTQ codes of the detection checkpoints from the FPQ rounds (same calibration: coco128, 32 images, 640 letterbox)
DET_CODES = {"yolo26n": "yolo26n_q8gptq_r13b", "yolo26s": "yolo26s_q8gptq_r13bw", "yolo26m": "yolo26m_q8gptq_r13bw"}


def run(cmd: list[str], out_txt: str) -> tuple[int, str, float]:
    t0 = time.time()
    p = subprocess.run(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                       encoding="utf-8", errors="replace")
    dt = time.time() - t0
    os.makedirs(os.path.dirname(out_txt), exist_ok=True)
    with open(out_txt, "w", encoding="utf-8") as f:
        f.write(" ".join(cmd) + "\n\n" + p.stdout)
    return p.returncode, p.stdout, dt


def grab(pat: str, text: str, cast=str, default=None):
    m = re.search(pat, text)
    return cast(m.group(1)) if m else default


def build_info(text: str) -> dict:
    """the facts of a qbuild.py log worth recording"""
    info = {"compile_s": grab(r"build: \S+ in ([\d.]+)s", text, float),
            "dll_mib": grab(r"build: \S+ in [\d.]+s \(([\d.]+) MiB\)", text, float),
            "gflop": grab(r"model: ([\d.]+) GFLOP", text, float),
            "weights_mib": grab(r"weights ([\d.]+) MiB", text, float),
            "arena_mib": grab(r"arena ([\d.]+) MiB,? ", text, float),
            "gptq_s": grab(r"weight conversion \(gptq\): \d+ convs in ([\d.]+)s", text, float)}
    for key, pat in (("head", r"head: (\d+ sigmoid.*)"), ("quantize_once", r"q8 quantize-once: (.*)"),
                     ("wide_split", r"wide int8 convs: (.*)"), ("wino", r"(q8 wino.*|winograd.*)"),
                     ("rfw", r"(q8 rfw:.*|rfw: \d+.*windows.*)"), ("flatten", r"head: (\d+ nested.*)")):
        v = grab(pat, text)
        if v:
            info[key] = v.strip()
    return info


def verdict(res: dict) -> str:
    """ok: the fp32 engine reproduces the export-mode forward (detection-style heads: every confident row matched,
    matched rows within 5e-3; dense outputs: max relative error <= 1e-4, class maps >= 99.99% equal) and the
    contract equals the ONNX export's; otherwise the reasons"""
    f, why = res["f32_vs_torch"], []
    if res["task"] in ("detect", "segment", "pose", "obb"):
        if f.get("match_rate") != 1.0 or (f.get("row_max_abs") or 0) > 5e-3:
            why.append(f"fp32 rows: match {f.get('match_rate')}, max {f.get('row_max_abs')}")
        if res["task"] == "segment" and (f.get("out1_max_rel") or 0) > 1e-4:
            why.append(f"fp32 proto rel {f.get('out1_max_rel')}")
    else:
        for k, v in f.items():
            if k.endswith("_max_rel") and v > 1e-4:
                why.append(f"fp32 {k} {v}")
            if k.endswith("_equal") and v < 0.9999:
                why.append(f"fp32 {k} {v}")
    o = res.get("f32_vs_onnx")
    if o and "contract_equal" in o and not o["contract_equal"]:
        why.append("contract differs from the ONNX export")
    return "ok" if not why else "check: " + "; ".join(why)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stems", nargs="+")
    ap.add_argument("--only", choices=["f32", "q8"], default=None)
    ap.add_argument("--rebuild", action="store_true", help="rebuild even if the DLL exists")
    ap.add_argument("--no-check", action="store_true")
    ap.add_argument("--flags", default=None, help="override the int8 flags (space separated)")
    ap.add_argument("--n-ref", type=int, default=10)
    ap.add_argument("--n-q8", type=int, default=20)
    a = ap.parse_args()
    for stem in a.stems:
        w = os.path.join(ROOT, "models", stem + ".pt")
        scale = stem[len("yolo26")]
        flags = a.flags.split() if a.flags else FLAGS[scale]
        rec = {"stem": stem, "time": time.strftime("%Y-%m-%d %H:%M:%S"), "flags": " ".join(flags)}
        dll = {}
        for kind in ("f32", "q8"):
            name = f"{stem}_{kind}t"
            d = os.path.join(ART, name)
            dll[kind] = os.path.join(d, name + ".dll")
            if a.only and a.only != kind:
                continue
            if os.path.exists(dll[kind]) and not a.rebuild:
                print(f"{name}: exists", flush=True)
                txt = os.path.join(d, "build_stdout.txt")
                if os.path.exists(txt):
                    rec[f"{kind}_build"] = build_info(open(txt, encoding="utf-8").read())
                continue
            cmd = [PY, "-u", os.path.join(HERE, "qbuild.py"), w, "--name", name]
            if kind == "f32":
                cmd.append("--fp32")
            else:
                cmd += flags
                codes = os.path.join(d, "codes.npz")
                if not os.path.exists(codes) and stem in DET_CODES:
                    codes = os.path.join(ART, DET_CODES[stem], "codes.npz")
                if os.path.exists(codes):
                    cmd += ["--codes", codes]
                    rec["codes"] = os.path.relpath(codes, ROOT)
            print(f"{name}: building", flush=True)
            rc, out, dt = run(cmd, os.path.join(d, "build_stdout.txt"))
            rec[f"{kind}_build"] = dict(build_info(out), wall_s=round(dt, 1), rc=rc)
            if rc != 0:
                rec["status"] = f"{kind} build failed (rc {rc}): " + out.strip().splitlines()[-1][:300]
                print(rec["status"], flush=True)
                break
            print(f"{name}: built in {dt:.0f}s", flush=True)
        rec["dll_f32"] = os.path.relpath(dll["f32"], ROOT)
        rec["dll_q8"] = os.path.relpath(dll["q8"], ROOT)
        if "status" not in rec and not a.no_check and os.path.exists(dll["f32"]):
            js = os.path.join(ART, f"{stem}_q8t", "check.json")
            cmd = [PY, "-u", os.path.join(HERE, "tasks_check.py"), w, "--f32", dll["f32"], "--json", js,
                   "--n-ref", str(a.n_ref), "--n-q8", str(a.n_q8)]
            if os.path.exists(dll["q8"]):
                cmd += ["--q8", dll["q8"]]
            rc, out, dt = run(cmd, os.path.join(ART, f"{stem}_q8t", "check_stdout.txt"))
            if rc != 0:
                rec["status"] = "check failed: " + out.strip().splitlines()[-1][:300]
            else:
                res = json.load(open(js))
                rec.update(task=res["task"], imgsz=res["imgsz"], contract=res["contract"],
                           f32_vs_torch=res["f32_vs_torch"], f32_vs_onnx=res.get("f32_vs_onnx"),
                           q8_vs_f32=res.get("q8_vs_f32"))
                rec["status"] = verdict(res)
        print(json.dumps(rec), flush=True)
        with open(JSONL, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")


if __name__ == "__main__":
    main()
