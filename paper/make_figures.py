"""Draw the paper's comparison figures from the measurement records.

Every plotted value is recomputed from research/results (and research/families/results) the way the summary
scripts compute it, then checked against the value printed in the paper's tables; a mismatch stops the script.

  python paper/make_figures.py                  # paper/figures/*.pdf and docs/img/*-{light,dark}.svg
  python paper/make_figures.py --check-only     # only recompute and check the values
  python paper/make_figures.py --preview DIR    # also write PNG previews to DIR

Figures (paper label, file name):
  fig:latency      latency-engines    YOLO26n latency of each engine at 1, 8 and 16 threads (Tables 3 and 4)
  fig:accuracy     accuracy-loss      mAP50-95 lost against fp32 by each int8 engine, YOLO26n/s/m (Table 2)
  fig:progress     speed-progress     YOLO26n latency after each step (Table 6)
  fig:tasks        tasks-speed-acc    speed-up and accuracy change on the 35 YOLO26 task models (Tables 10, 11)
  fig:families     families-speed-acc speed-up and accuracy change on 12 older detectors and 6 CNNs (Table 12)
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import re
import sys
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import PathPatch  # noqa: E402
from matplotlib.path import Path  # noqa: E402
from matplotlib.ticker import FixedLocator, FuncFormatter, MaxNLocator  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RES = os.path.join(ROOT, "research", "results")
FAM = os.path.join(ROOT, "research", "families", "results")
MINUS = "−"

# Colours: the validated default palette of the dataviz method (categorical slots 1-2, the blue ordinal ramp,
# a neutral context grey, and the chart chrome), stepped separately for the light and the dark surface.
THEMES = {
    "light": dict(surface="#ffffff", ink="#191919", ink2="#666666", grid="#e7e7e7", axis="#c2c2c2",
                  accent="#257de0", second="#f47230", context="#949494",
                  ramp=["#84b9f3", "#519ced", "#257de0", "#1b64be", "#0f4a96"]),
    "dark": dict(surface="#191919", ink="#efefef", ink2="#9c9c9c", grid="#303030", axis="#474747",
                 accent="#338ced", second="#e76624", context="#707070",
                 ramp=["#1757ac", "#2370cd", "#338ced", "#6aabf1", "#9dc8f7"]),
}
FS = 7.5        # tick and label text, pt (the figures are drawn at the paper's 6.5 in text width)
FS_TITLE = 8.0
W = 6.5         # figure width, in

CHECKS = []


def check(name, value, expected, decimals):
    """The recomputed value must round to the value the paper prints."""
    ok = abs(value - expected) <= 0.5 * 10 ** -decimals + 1e-9
    CHECKS.append((name, value, expected, ok))
    if not ok:
        raise SystemExit(f"MISMATCH {name}: records give {value!r}, the paper prints {expected}")
    return value


def jl(path):
    return [json.loads(x) for x in open(path, encoding="utf-8") if x.strip()]


def gmean(xs):
    xs = [x for x in xs if x and x > 0]
    return math.exp(sum(map(math.log, xs)) / len(xs))


def neg(s):
    return s.replace("-", MINUS)


# ----------------------------------------------------------------------------------------------- data
def data_toolchains():
    """Table 3: one shared harness and session, square input, median ms."""
    ort = {}
    for r in jl(os.path.join(RES, "ort_bench.jsonl")):
        k = ("int8" if "int8" in r["model"] else "fp32", r["threads"])
        ort.setdefault(k, r["median_ms"])
    ov = {}
    for r in jl(os.path.join(RES, "ov_bench.jsonl")):  # the first n records are the Table 3 session
        if "yolo26n_" in r["model"] and r["threads"] in (1, 8, 16):
            ov.setdefault(("int8" if "int8" in r["model"] else "fp32", r["threads"]), r["median_ms"])
    txt = open(os.path.join(RES, "raw", "console", "round05_ov_and_fpq_n.txt"), encoding="utf-8").read()
    fpq = {int(t): float(v) for t, v in re.findall(r"yolo26n_q8gptq_r4\.dll\s+T=\s*(\d+)\s+median\s+([\d.]+) ms", txt)}
    rows = [("ONNX Runtime fp32", [ort[("fp32", t)] for t in (1, 8, 16)], [46.95, 9.90, 9.16]),
            ("ONNX Runtime int8", [ort[("int8", t)] for t in (1, 8, 16)], [24.29, 8.41, 8.25]),
            ("OpenVINO fp32", [ov[("fp32", t)] for t in (1, 8, 16)], [46.46, 7.66, 8.71]),
            ("OpenVINO int8", [ov[("int8", t)] for t in (1, 8, 16)], [21.68, 4.05, 5.53]),
            ("FPQ int8", [fpq[t] for t in (1, 8, 16)], [16.02, 2.76, 2.32])]
    for name, vals, exp in rows:
        for t, v, e in zip((1, 8, 16), vals, exp):
            check(f"Table 3 {name} {t}T", v, e, 2)
    return [(n, v, [f"{x:.2f}" for x in v]) for n, v, _ in rows]


def data_torch():
    """Table 4: the fastest PyTorch fp32 and int8 configurations (fastest of 30) and FPQ's final build."""
    tc = jl(os.path.join(RES, "torch_round16_wsl.jsonl"))  # rows: fp32 freezing, PT2E+AOTI, PT2E+compile
    f32 = [tc[0]["latency_ms"][str(t)]["min"] for t in (1, 8, 16)]
    i8 = [tc[1]["latency_ms"][str(t)]["min"] for t in (1, 8, 16)]
    txt = open(os.path.join(RES, "raw", "console", "round18_sparse_n.txt"), encoding="utf-8").read()
    txt = re.sub(r"\n(?=\s)", "", txt)  # the console wrapped long lines
    fpq = {}
    for t, body in re.findall(r"> (\d+) threads,(.*?)(?=> \d+ threads,|\Z)", txt, re.S):
        quiet = body.split("[quiet rounds")[1]
        m = re.search(r"all\s+100 images:\s+\S+\s+([\d.]+) ms\s+\S+\s+([\d.]+) ms", quiet)
        fpq[int(t)] = float(m.group(2))
    rows = [("torch.compile fp32", f32, [57.2, 16.5, 15.6], 1), ("PT2E int8, AOTInductor", i8, [24.8, 5.97, 7.00], 2),
            ("FPQ int8", [fpq[t] for t in (1, 8, 16)], [11.80, 1.92, 1.65], 2)]
    for name, vals, exp, _ in rows:
        for t, v, e in zip((1, 8, 16), vals, exp):
            check(f"Table 4 {name} {t}T", v, e, 1 if e >= 10 and name != "FPQ int8" else 2)
    lab = lambda v, fpq_row: f"{v:.2f}" if fpq_row else f"{v:#.3g}"  # noqa: E731  (as printed in Table 4)
    return [(n, v, [lab(x, n == "FPQ int8") for x in v]) for n, v, _, _ in rows]


def data_accuracy():
    """Table 2: COCO val2017 mAP50-95 (5,000 images) of fp32 and each int8 engine."""
    mp = {r["variant"]: r["map50_95"] for r in jl(os.path.join(RES, "map.jsonl")) if "variant" in r}
    pt2e = jl(os.path.join(RES, "torch_round16_wsl.jsonl"))[2]["map50_95"]
    fp32 = {"n": mp["e2e_fp32_torch"], "s": mp["s_e2e_fp32_torch"], "m": mp["m_e2e_fp32_torch"]}
    eng = {"n": [("FPQ int8", mp["r18sparse"], 0.40176), ("OpenVINO + NNCF int8", mp["e2e_openvino_nncf_int8"], 0.39326),
                 ("PyTorch PT2E int8", pt2e, 0.39016), ("ONNX Runtime static int8", mp["e2e_ort_qdq_int8"], 0.37335)],
           "s": [("FPQ int8", mp["s_r18sparse"], 0.47648), ("OpenVINO + NNCF int8", mp["s_openvino_nncf_int8"], 0.46364)],
           "m": [("FPQ int8", mp["m_r18sparse"], 0.52437), ("OpenVINO + NNCF int8", mp["m_openvino_nncf_int8"], 0.51216)]}
    for s, e in (("n", 0.40278), ("s", 0.47730), ("m", 0.52506)):
        check(f"Table 2 fp32 {s}", fp32[s], e, 5)
    out = []
    for s in "nsm":
        rows = []
        for name, v, e in eng[s]:
            check(f"Table 2 {name} {s}", v, e, 5)
            rows.append((name, (fp32[s] - v) * 100))
        out.append((f"YOLO26{s}", rows))
    return out


PROGRESS = [  # Table 6, as printed: (label in the figure, label in the table, 1 thread, 8 threads)
    ("torch.compile fp32, no freezing", "torch.compile fp32, no freezing", "78.2", "33.3"),
    ("Our AOT compiler, fp32", "our ahead-of-time compiler, fp32", "37.6", "6.5"),
    ("int8 VNNI, dynamic grid per consumer", "int8 VNNI, a dynamic grid per consumer", "21.8", "3.59"),
    ("FPQ: floor-pinned grids, written once", "FPQ: floor-pinned grids written once by the producer", "21.3", "3.40"),
    ("+ certified SiLU, small-channel path, commute", "+ grid-certified SiLU, small-channel path, upsample commute",
     "17.6", "2.96"),
    ("+ stem and pointwise loops", "+ stem and pointwise loops", "16.0", "2.73"),
    ("+ scheduler, int8 attention, head, tiles", "+ scheduler, int8 attention, head rewrites, two-phase tiles, "
     "per-layer tasks", "14.03--14.10", "2.36--2.51"),
    ("+ receptive-field row windows", "+ receptive-field row windows", "13.51--13.57", "2.13--2.14"),
    ("+ band reuse, finer tasks", "letterboxed stream: + band reuse, finer tasks", "12.53", "1.98"),
    ("+ transposed twin", "+ transposed twin", "12.30", "1.98"),
    ("+ sparse box head", "+ sparse box head", "11.80", "1.92"),
]


def data_progress():
    """Table 6 rows; each must appear verbatim in the paper source next to this script."""
    tex = open(os.path.join(ROOT, "paper", "main.tex"), encoding="utf-8").read()
    rng = lambda s: tuple(float(x) for x in s.split("--")) if "--" in s else (float(s), float(s))  # noqa: E731
    out = []
    for short, full, a, b in PROGRESS:
        row = f"{full} & {a} & {b} &"
        CHECKS.append((f"Table 6 row '{full[:40]}'", row in tex, True, row in tex))
        if row not in tex:
            raise SystemExit(f"MISMATCH Table 6: row not found in paper/main.tex: {row}")
        out.append((short, rng(a), rng(b), a.replace("--", "–"), b.replace("--", "–")))
    return out


TASKS = [("detect", "", "Detection"), ("segment", "-seg", "Instance segmentation"),
         ("semantic", "-sem", "Semantic segmentation"), ("depth", "-depth", "Depth"),
         ("classify", "-cls", "Classification"), ("pose", "-pose", "Pose"), ("obb", "-obb", "Oriented boxes")]
TASK_METRIC = {"detect": ("metrics/mAP50-95(B)", 100), "segment": ("metrics/mAP50-95(M)", 100),
               "semantic": ("metrics/mIoU", 100), "depth": ("delta1", 1), "classify": ("metrics/accuracy_top1", 100),
               "pose": ("metrics/mAP50-95(P)", 100), "obb": ("metrics/mAP50-95(B)", 100)}
T10 = {"detect": (3.74, 4.10), "segment": (3.64, 3.83), "semantic": (4.05, 5.00), "depth": (3.85, 4.24),
       "classify": (3.17, 3.48), "pose": (3.68, 3.97), "obb": (3.70, 4.13), "all": (3.68, 4.09)}
T11 = {"detect": [-0.10, -0.08, -0.05, -0.05, -0.13], "segment": [-0.08, -0.04, -0.04, -0.02, -0.04],
       "semantic": [-0.13, -0.10, 0.05, -0.02, 0.07], "depth": [-0.0001, 0.0002, 0.0002, 0.0001, 0.0001],
       "classify": [-0.17, 0.06, 0.00, 0.06, 0.00], "pose": [-0.25, -0.12, -0.16, 0.03, -0.03],
       "obb": [-0.01, -0.01, -0.07, 0.08, -0.08]}


def data_tasks():
    """Tables 10 and 11, recomputed as research/tasks/summarize_bench.py and summarize_val.py do."""
    med = {}
    for r in jl(os.path.join(RES, "tasks_bench.jsonl")):
        if r.get("smoke") or not str(r.get("label", "")).startswith("tasks_sweep_"):
            continue
        med[(r["stem"], r["threads"], r["engine"])] = r["stats_all"]["median_ms"]
    recs = {}
    for path in sorted(glob.glob(os.path.join(RES, "task_val_sweep_*.jsonl"))):
        for r in jl(path):
            recs[(r["task"], r["tag"].split("_")[2], r["engine"])] = r

    def pick(metrics, key):
        if key in metrics:
            return metrics[key]
        cands = [k for k in metrics if key.lower() in k.lower()]
        return metrics[cands[0]] if cands else None

    out, allsp = [], defaultdict(list)
    for task, suf, name in TASKS:
        sp = {1: [], 8: []}
        acc = []
        for i, sc in enumerate("nsmlx"):
            stem = f"yolo26{sc}{suf}"
            for T in (1, 8):
                v = med[(stem, T, "ort")] / med[(stem, T, "native")]
                sp[T].append(v)
                allsp[T].append(v)
            key, mul = TASK_METRIC[task]
            d = (pick(recs[(task, sc, "native")]["results"], key) - pick(recs[(task, sc, "ort")]["results"], key)) * mul
            check(f"Table 11 {name} {sc}", d, T11[task][i], 4 if mul == 1 else 2)
            acc.append(d * 100 if mul == 1 else d)  # depth delta1 as percentage points
        for j, T in enumerate((1, 8)):
            check(f"Table 10 {name} {T}T", gmean(sp[T]), T10[task][j], 2)
        out.append((name, sp[1], sp[8], acc))
    g = (check("Table 10 all 1T", gmean(allsp[1]), T10["all"][0], 2), check("Table 10 all 8T", gmean(allsp[8]), T10["all"][1], 2))
    return out, g


FAM_YOLO_N = ["yolov5nu", "yolov8n", "yolov9t", "yolov10n", "yolo11n", "yolo12n"]
FAM_YOLO_S = ["yolov5su", "yolov8s", "yolov9s", "yolov10s", "yolo11s", "yolo12s"]
FAM_TV = ["resnet18", "resnet50", "mobilenet_v2", "mobilenet_v3_large", "efficientnet_b0", "convnext_tiny"]
FAM_NAME = {"yolov5nu": "YOLOv5nu", "yolov8n": "YOLOv8n", "yolov9t": "YOLOv9t", "yolov10n": "YOLOv10n",
            "yolo11n": "YOLO11n", "yolo12n": "YOLO12n", "yolov5su": "YOLOv5su", "yolov8s": "YOLOv8s",
            "yolov9s": "YOLOv9s", "yolov10s": "YOLOv10s", "yolo11s": "YOLO11s", "yolo12s": "YOLO12s",
            "resnet18": "ResNet-18", "resnet50": "ResNet-50", "mobilenet_v2": "MobileNetV2",
            "mobilenet_v3_large": "MobileNetV3-Large", "efficientnet_b0": "EfficientNet-B0",
            "convnext_tiny": "ConvNeXt-Tiny"}
T12 = {  # Table 12: int8 - fp32 (points), speed-up over ONNX Runtime fp32 at 1 / 8 threads
    "yolov5nu": (-0.03, 3.15, 4.17), "yolov8n": (-0.07, 3.50, 4.70), "yolov9t": (-0.01, 3.15, 4.68),
    "yolov10n": (-0.04, 3.42, 5.08), "yolo11n": (-0.00, 3.38, 4.73), "yolo12n": (0.01, 2.65, 3.51),
    "yolov5su": (0.02, 3.40, 3.60), "yolov8s": (-0.03, 3.65, 3.82), "yolov9s": (-0.02, 3.39, 4.07),
    "yolov10s": (-0.03, 3.56, 4.03), "yolo11s": (-0.01, 3.62, 3.95), "yolo12s": (-0.00, 2.88, 3.17),
    "resnet18": (-0.01, 2.71, 2.82), "resnet50": (-0.09, 2.92, 2.02), "mobilenet_v2": (-0.12, 1.78, 1.67),
    "mobilenet_v3_large": (-0.20, 1.71, 1.70), "efficientnet_b0": (-0.12, 1.87, 1.98),
    "convnext_tiny": (0.01, 2.42, 2.22)}


def data_families():
    """Table 12, recomputed as research/families/summarize.py does."""
    med = {}
    for r in jl(os.path.join(FAM, "bench.jsonl")):
        if r.get("smoke") or not str(r.get("label", "")).startswith("fam_sweep_"):
            continue
        use_q = (r.get("quiet_rounds") or 0) * 2 >= (r.get("rounds") or 8) and (r.get("stats_quiet") or {}).get("n")
        med[(r["stem"], r["threads"], r["engine"])] = (r["stats_quiet"] if use_q else r["stats_all"])["median_ms"]
    mp = {}
    for r in jl(os.path.join(FAM, "task_val.jsonl")):
        t = r["tag"]
        if r.get("subset") or not t.startswith("fam_"):
            continue
        stem, eng = t[4:].rsplit("_", 1)
        mp[(stem, eng)] = r["metrics"]["metrics/mAP50-95(B)"] * 100
    im = {}
    for r in jl(os.path.join(FAM, "imagenet.jsonl")):
        if r["n"] != 10000:
            continue
        kind = r["engine"] if r["engine"] != "native" else \
            os.path.basename(os.path.dirname(r.get("lib", "")))[len(r["stem"]) + 1:]
        im[(r["stem"], kind)] = r["top1"]
    groups = []
    for title, stems in (("Detectors, n scale", FAM_YOLO_N), ("Detectors, s scale", FAM_YOLO_S),
                         ("Classifiers", FAM_TV)):
        rows = []
        for s in stems:
            d = (im[(s, "q8")] - im[(s, "ort")]) if s in FAM_TV else (mp[(s, "q8")] - mp[(s, "ort")])
            sp = [med[(s, T, "ort")] / med[(s, T, "native")] for T in (1, 8)]
            check(f"Table 12 {s} accuracy", d, T12[s][0], 2)
            check(f"Table 12 {s} 1T", sp[0], T12[s][1], 2)
            check(f"Table 12 {s} 8T", sp[1], T12[s][2], 2)
            rows.append((FAM_NAME[s], sp[0], sp[1], d))
        groups.append((title, rows))
    return groups


# ---------------------------------------------------------------------------------------------- drawing
def new_fig(h, th):
    return plt.figure(figsize=(W, h), facecolor=th["surface"])


def add_ax(fig, th, left, bottom, width, height):
    """An axes placed in inches from the figure's lower left corner."""
    fw, fh = fig.get_size_inches()
    ax = fig.add_axes((left / fw, bottom / fh, width / fw, height / fh), facecolor=th["surface"])
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(th["axis"])
        ax.spines[s].set_linewidth(0.75)
    ax.tick_params(axis="both", labelsize=FS, labelcolor=th["ink2"], color=th["axis"], width=0.6, length=2.5)
    ax.tick_params(axis="y", length=0, pad=5, labelcolor=th["ink"])
    ax.set_axisbelow(True)
    return ax


def xgrid(ax, th):
    ax.grid(axis="x", color=th["grid"], linewidth=0.6, linestyle="-")
    ax.grid(axis="y", visible=False)


def per_point(ax):
    """Data units per point along x and y (the axes' limits and position must be final)."""
    fig = ax.figure
    fw, fh = fig.get_size_inches()
    pos = ax.get_position()
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    return abs(x1 - x0) / (pos.width * fw * 72), abs(y1 - y0) / (pos.height * fh * 72)


def hbar(ax, y, x1, thick_pt, color, x0=0.0, r_pt=3.0, z=3):
    """A horizontal bar from the baseline x0 to x1, square at the baseline, rounded at the data end."""
    dx, dy = per_point(ax)
    hh = thick_pt * dy / 2
    s = 1 if x1 >= x0 else -1
    rx, ry = min(r_pt * dx, abs(x1 - x0)), min(r_pt * dy, hh)
    k = 0.5523
    yt, yb = y - hh, y + hh
    v = [(x0, yt), (x1 - s * rx, yt), (x1 - s * rx + s * k * rx, yt), (x1, yt + ry - k * ry), (x1, yt + ry),
         (x1, yb - ry), (x1, yb - ry + k * ry), (x1 - s * rx + s * k * rx, yb), (x1 - s * rx, yb), (x0, yb), (x0, yt)]
    c = [Path.MOVETO, Path.LINETO, Path.CURVE4, Path.CURVE4, Path.CURVE4, Path.LINETO, Path.CURVE4, Path.CURVE4,
         Path.CURVE4, Path.LINETO, Path.CLOSEPOLY]
    ax.add_patch(PathPatch(Path(v, c), facecolor=color, edgecolor="none", zorder=z))


def end_label(ax, th, y, x, text, side=1, pad_pt=3.0):
    dx, _ = per_point(ax)
    ax.text(x + side * pad_pt * dx, y, text, ha="left" if side > 0 else "right", va="center", fontsize=FS,
            color=th["ink"], zorder=5)


def dots(ax, th, xs, ys, color, marker="o", size=34):
    ax.scatter(xs, ys, s=size if marker == "o" else size * 0.8, marker=marker, color=color, edgecolors=th["surface"],
               linewidths=1.1, zorder=4, clip_on=False)


def ref_line(ax, th, x, label, ha="center"):
    """A dashed reference line over the whole plot height, named (with its number) just above the plot."""
    ax.axvline(x, color=th["ink2"], linewidth=1.1, linestyle=(0, (4.5, 3)), zorder=2)
    _, dy = per_point(ax)
    ax.text(x, min(ax.get_ylim()) - 2.0 * dy, label, ha=ha, va="bottom", fontsize=FS - 0.5, color=th["ink2"],
            zorder=5)


def times(v, _=None):
    return f"{v:g}×"


def signed(v, _=None):
    return "0" if abs(v) < 1e-9 else neg(f"{v:+g}")


def legend(fig, th, x, y, items, anchor="lower left"):
    hs = [Line2D([], [], linestyle="", marker=m, markersize=6.2 if m == "o" else 5.6, markerfacecolor=c,
                 markeredgecolor=th["surface"], markeredgewidth=0.9, label=lab) for m, c, lab in items]
    fw, fh = fig.get_size_inches()
    fig.legend(handles=hs, loc=anchor, bbox_to_anchor=(x / fw, y / fh), ncol=len(hs), frameon=False, fontsize=FS,
               labelcolor=th["ink2"], handletextpad=0.25, columnspacing=1.1, borderaxespad=0, borderpad=0,
               handlelength=1.0)


# ---------------------------------------------------------------------------------------------- figures
def fig_latency(th, torch_rows, tool_rows):
    pitch, thick = 0.19, 8.5  # row pitch (in), bar thickness (pt)
    lab_w, gap, col_w = 1.42, 0.16, 1.54
    top_m, title_h, row_gap, bot_m = 0.26, 0.22, 0.20, 0.42
    ha, hb = len(torch_rows) * pitch, len(tool_rows) * pitch
    H = top_m + title_h + ha + row_gap + title_h + hb + bot_m
    fig = new_fig(H, th)
    xmax = [max(r[1][j] for r in torch_rows + tool_rows) * 1.27 for j in range(3)]
    yb0 = bot_m
    ya0 = bot_m + hb + title_h + row_gap
    for row_i, (rows, y0, h, title) in enumerate((
            (torch_rows, ya0, ha, "(a) Against PyTorch: letterboxed images, PyTorch under WSL"),
            (tool_rows, yb0, hb, "(b) One shared harness and session with ONNX Runtime and OpenVINO: square input"))):
        fig.text(0.02 / W, (y0 + h + 0.07) / H, title, fontsize=FS_TITLE, color=th["ink"], ha="left", va="bottom")
        for j, T in enumerate((1, 8, 16)):
            ax = add_ax(fig, th, lab_w + j * (col_w + gap), y0, col_w, h)
            ax.set_xlim(0, xmax[j])
            ax.set_ylim(len(rows) - 0.5, -0.5)
            ax.xaxis.set_major_locator(MaxNLocator(nbins=4, steps=[1, 2, 2.5, 5, 10]))
            xgrid(ax, th)
            ax.set_yticks(range(len(rows)))
            ax.set_yticklabels([r[0] for r in rows] if j == 0 else [])
            if row_i == 0:
                ax.tick_params(axis="x", labelbottom=False, length=0)
                ax.set_title(f"{T} thread{'s' if T > 1 else ''}", fontsize=FS_TITLE, color=th["ink"], pad=19)
            for i, (name, vals, labs) in enumerate(rows):
                c = th["accent"] if name.startswith("FPQ") else th["context"]
                hbar(ax, i, vals[j], thick, c)
                end_label(ax, th, i, vals[j], labs[j])
    fig.text((lab_w + 1.5 * col_w + gap) / W, 0.04 / H, "Latency (ms); shorter is faster", fontsize=FS,
             color=th["ink2"], ha="center", va="bottom")
    return fig


def fig_accuracy(th, groups):
    pitch, thick = 0.17, 8.0
    rows = []  # (label, value or None for a header)
    for g, rs in groups:
        rows.append((g, None))
        rows += [(n, v) for n, v in rs]
    lab_w, plot_w, top_m, bot_m = 1.62, 4.55, 0.08, 0.44
    H = top_m + len(rows) * pitch + bot_m
    fig = new_fig(H, th)
    ax = add_ax(fig, th, lab_w, bot_m, plot_w, len(rows) * pitch)
    ax.set_xlim(0, 3.4)
    ax.set_ylim(len(rows) - 0.5, -0.5)
    ax.xaxis.set_major_locator(FixedLocator([0, 0.5, 1, 1.5, 2, 2.5, 3]))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    xgrid(ax, th)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([n for n, v in rows])
    for tl, (n, v) in zip(ax.get_yticklabels(), rows):
        if v is None:
            tl.set_fontweight("bold")
    for i, (n, v) in enumerate(rows):
        if v is None:
            continue
        hbar(ax, i, v, thick, th["accent"] if n.startswith("FPQ") else th["context"])
        end_label(ax, th, i, v, f"{v:.2f}")
    ax.set_xlabel("mAP50-95 points lost against fp32; shorter is better", fontsize=FS, color=th["ink2"], labelpad=4)
    return fig


def fig_progress(th, steps):
    split = next(i for i, r in enumerate(steps) if r[0].startswith("+ band reuse"))
    rows = [("Square input", None)] + [(r[0], r) for r in steps[:split]] + \
           [("Letterboxed stream", None)] + [(r[0], r) for r in steps[split:]]
    pitch = 0.19
    lab_w, plot_w, top_m, bot_m = 2.64, 3.76, 0.30, 0.42
    H = top_m + len(rows) * pitch + bot_m
    fig = new_fig(H, th)
    ax = add_ax(fig, th, lab_w, bot_m, plot_w, len(rows) * pitch)
    ax.set_xscale("log")
    ax.set_xlim(1.45, 120)
    ax.set_ylim(len(rows) - 0.5, -0.5)
    ax.xaxis.set_major_locator(FixedLocator([2, 5, 10, 20, 50, 100]))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.xaxis.set_minor_locator(FixedLocator([]))
    xgrid(ax, th)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([n for n, _ in rows])
    for tl, (n, r) in zip(ax.get_yticklabels(), rows):
        if r is None:
            tl.set_fontweight("bold")
    ys = [i for i, (_, r) in enumerate(rows) if r is not None]
    data = [r for _, r in rows if r is not None]
    for k, (color, marker) in ((1, (th["accent"], "o")), (2, (th["second"], "s"))):
        mids = [math.sqrt(r[k][0] * r[k][1]) for r in data]  # a range in the table: the dot at its middle
        ax.plot(mids, ys, color=color, linewidth=1.5, zorder=3, solid_joinstyle="round", solid_capstyle="round")
        dots(ax, th, mids, ys, color, marker)
        for j in (0, len(data) - 1):
            ax.text(mids[j] * 1.1, ys[j], data[j][k + 2], ha="left", va="center", fontsize=FS, color=th["ink"],
                    zorder=5)
    legend(fig, th, lab_w, H - 0.17, [("o", th["accent"], "1 thread"), ("s", th["second"], "8 threads")])
    ax.set_xlabel("YOLO26n latency (ms, log scale); further left is faster", fontsize=FS, color=th["ink2"], labelpad=4)
    return fig


def fig_tasks(th, rows, g):
    pitch = 0.31
    lab_w, gap, pw, top_m, bot_m = 1.33, 0.22, 1.53, 0.76, 0.30
    H = top_m + len(rows) * pitch + bot_m
    fig = new_fig(H, th)
    off = [-0.26, -0.13, 0.0, 0.13, 0.26]
    titles = ["1 thread", "8 threads", "int8 " + MINUS + " fp32, points"]
    top = bot_m + len(rows) * pitch
    for x, text in ((lab_w + pw + gap / 2, "Speed-up of FPQ int8 over ONNX Runtime fp32"),
                    (lab_w + 2 * (pw + gap) + pw / 2, "Accuracy change")):
        fig.text(x / W, (top + 0.36) / H, text, ha="center", va="bottom", fontsize=FS_TITLE, color=th["ink"])
    for p in range(3):
        ax = add_ax(fig, th, lab_w + p * (pw + gap), bot_m, pw, len(rows) * pitch)
        ax.set_ylim(len(rows) - 0.5, -0.5)
        ax.set_yticks(range(len(rows)))
        ax.set_yticklabels([r[0] for r in rows] if p == 0 else [])
        if p < 2:
            ax.set_xlim(2.0, 6.6)
            ax.xaxis.set_major_locator(FixedLocator([2, 3, 4, 5, 6]))
            ax.xaxis.set_major_formatter(FuncFormatter(times))
        else:
            ax.set_xlim(-0.32, 0.17)
            ax.xaxis.set_major_locator(FixedLocator([-0.3, -0.2, -0.1, 0, 0.1]))
            ax.xaxis.set_major_formatter(FuncFormatter(signed))
        xgrid(ax, th)
        for i in range(1, len(rows)):
            ax.axhline(i - 0.5, color=th["grid"], linewidth=0.6, zorder=1)
        ax.set_title(titles[p], fontsize=FS, color=th["ink"], pad=15, linespacing=1.15)
        if p < 2:
            ref_line(ax, th, g[p], f"all 35 models: {g[p]:.2f}×")
        else:
            ref_line(ax, th, 0.0, "no change")
        for i, r in enumerate(rows):
            vals = r[1] if p == 0 else (r[2] if p == 1 else r[3])
            for si, v in enumerate(vals):
                dots(ax, th, [v], [i + off[si]], th["ramp"][si], size=26)
    legend(fig, th, lab_w, H - 0.13, [("o", c, f"YOLO26{s}") for s, c in zip("nsmlx", th["ramp"])])
    return fig


def fig_families(th, groups):
    pitch = 0.168
    rows = []
    for title, rs in groups:
        rows.append((title, None))
        rows += rs
    lab_w, gap, pa, pb, top_m, bot_m = 1.30, 0.26, 3.02, 1.86, 0.70, 0.30
    H = top_m + len(rows) * pitch + bot_m
    fig = new_fig(H, th)
    axa = add_ax(fig, th, lab_w, bot_m, pa, len(rows) * pitch)
    axb = add_ax(fig, th, lab_w + pa + gap, bot_m, pb, len(rows) * pitch)
    for ax in (axa, axb):
        ax.set_ylim(len(rows) - 0.5, -0.5)
        ax.set_yticks(range(len(rows)))
        xgrid(ax, th)
    axa.set_yticklabels([r[0] for r in rows])
    for tl, r in zip(axa.get_yticklabels(), rows):
        if r[1] is None:
            tl.set_fontweight("bold")
    axb.set_yticklabels([])
    axa.set_xlim(1.0, 5.6)
    axa.xaxis.set_major_locator(FixedLocator([1, 2, 3, 4, 5]))
    axa.xaxis.set_major_formatter(FuncFormatter(times))
    axb.set_xlim(-0.26, 0.08)
    axb.xaxis.set_major_locator(FixedLocator([-0.2, -0.1, 0]))
    axb.xaxis.set_major_formatter(FuncFormatter(signed))
    axa.set_title("Speed-up of FPQ int8\nover ONNX Runtime fp32", fontsize=FS_TITLE, color=th["ink"], pad=15,
                  linespacing=1.15)
    axb.set_title("Accuracy change,\nint8 " + MINUS + " fp32 (points)", fontsize=FS_TITLE, color=th["ink"], pad=15,
                  linespacing=1.15)
    ref_line(axb, th, 0.0, "no change")
    for i, r in enumerate(rows):
        if r[1] is None:
            for ax in (axa, axb):
                if i:
                    ax.axhline(i - 0.5, color=th["axis"], linewidth=0.6, zorder=1)
            continue
        dots(axa, th, [r[1]], [i - 0.14], th["accent"], "o", size=26)
        dots(axa, th, [r[2]], [i + 0.14], th["second"], "s", size=26)
        dots(axb, th, [r[3]], [i], th["accent"], "o", size=26)
    legend(fig, th, lab_w, H - 0.13, [("o", th["accent"], "1 thread"), ("s", th["second"], "8 threads")])
    return fig


# ---------------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check-only", action="store_true")
    ap.add_argument("--pdf-dir", default=os.path.join(ROOT, "paper", "figures"))
    ap.add_argument("--svg-dir", default=os.path.join(ROOT, "docs", "img"))
    ap.add_argument("--preview", help="also write PNG previews (light and dark) to this folder")
    a = ap.parse_args()

    tool = data_toolchains()
    torch_rows = data_torch()
    acc = data_accuracy()
    prog = data_progress()
    tasks, g = data_tasks()
    fams = data_families()
    print(f"{len(CHECKS)} values recomputed from the records; all match the paper's tables.")
    if a.check_only:
        return

    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42, "svg.fonttype": "path",
                         "axes.unicode_minus": True, "svg.hashsalt": "fpq", "pdf.compression": 9})
    figs = {"latency-engines": lambda th: fig_latency(th, torch_rows, tool),
            "accuracy-loss": lambda th: fig_accuracy(th, acc),
            "speed-progress": lambda th: fig_progress(th, prog),
            "tasks-speed-acc": lambda th: fig_tasks(th, tasks, g),
            "families-speed-acc": lambda th: fig_families(th, fams)}
    os.makedirs(a.pdf_dir, exist_ok=True)
    os.makedirs(a.svg_dir, exist_ok=True)
    if a.preview:
        os.makedirs(a.preview, exist_ok=True)
    for name, make in figs.items():
        for mode in ("light", "dark"):
            fig = make(THEMES[mode])
            if mode == "light":
                fig.savefig(os.path.join(a.pdf_dir, name + ".pdf"), facecolor=fig.get_facecolor(),
                            metadata={"Creator": "paper/make_figures.py", "Producer": None, "CreationDate": None})
            fig.savefig(os.path.join(a.svg_dir, f"{name}-{mode}.svg"), facecolor=fig.get_facecolor(),
                        metadata={"Creator": "paper/make_figures.py", "Date": None})
            if a.preview:
                fig.savefig(os.path.join(a.preview, f"{name}-{mode}.png"), dpi=220, facecolor=fig.get_facecolor())
            plt.close(fig)
        print("wrote", name)


if __name__ == "__main__":
    sys.exit(main())
