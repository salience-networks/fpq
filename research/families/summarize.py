"""Markdown tables of the model-family study from its result files:

  research/families/results/builds.jsonl     int8 / fp32 build records (build.py via run_builds.py)
  research/families/results/task_val.jsonl   COCO val2017 mAP (run_map.py -> research/eval/task_val.py)
  research/families/results/imagenet.jsonl   ImageNetV2-MF top-1 / top-5 (run_imagenet.py -> eval_imagenet.py)
  research/families/results/bench.jsonl      latency (run_bench.py -> research/tasks/bench.py)

  python research/families/summarize.py [--label fam_sweep] [--out research/families/results/summary.md]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import common  # noqa: E402

RES = os.path.join(common.ROOT, "research", "families", "results")
YOLO = ["yolov5nu", "yolov8n", "yolov9t", "yolov10n", "yolo11n", "yolo12n",
        "yolov5su", "yolov8s", "yolov9s", "yolov10s", "yolo11s", "yolo12s"]
# official COCO mAP50-95 (Ultralytics model pages, read 2026-12-13): docs.ultralytics.com/models/<family>/
OFFICIAL_MAP = {"yolov5nu": 34.3, "yolov5su": 43.0, "yolov8n": 37.3, "yolov8s": 44.9, "yolov9t": 38.3, "yolov9s": 46.8,
                "yolov10n": 38.5, "yolov10s": 46.3, "yolo11n": 39.5, "yolo11s": 47.0, "yolo12n": 40.6, "yolo12s": 48.0}
ENGINES = ["torch", "ort", "ov", "native_f32", "native"]
ENG_NAME = {"torch": "PyTorch", "ort": "ONNX Runtime", "ov": "OpenVINO", "native_f32": "ours fp32",
            "native": "ours int8"}


def jl(name):
    p = os.path.join(RES, name)
    return [json.loads(x) for x in open(p, encoding="utf-8") if x.strip()] if os.path.exists(p) else []


def gmean(xs):
    xs = [x for x in xs if x and x > 0]
    return math.exp(sum(map(math.log, xs)) / len(xs)) if xs else float("nan")


def fmt_ms(v):
    return "-" if v is None else (f"{v:.1f}" if v >= 10 else f"{v:.2f}")


def official_tv(stem):
    w = common.tv_weights(stem)
    m = w.meta["_metrics"]["ImageNet-1K"]
    return str(w).split(".")[-1], m["acc@1"], m["acc@5"], w.meta.get("_ops"), w.meta.get("num_params")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", default="fam_sweep")
    ap.add_argument("--out", default=os.path.join(RES, "summary.md"))
    a = ap.parse_args()
    L = []
    # ---------------------------------------------------------------- builds
    builds = {}
    for r in jl("builds.jsonl"):
        builds[r["build"]] = r  # last record per build wins
    L += ["## Builds", "", "| Build | int8 layers | compile s | max abs diff vs PyTorch (bus.jpg / COCO image) | max abs ref |",
          "|---|---|---|---|---|"]
    for name in sorted(builds):
        r = builds[name]
        o = r.get("out0", {})
        L.append(f"| {name} | {r.get('int8_layers')} | {r.get('compile_s')} | {o.get('max_abs', float('nan')):.3g} | "
                 f"{o.get('max_ref', float('nan')):.3g} |")
    L.append("")
    # ---------------------------------------------------------------- COCO mAP
    mp = {}
    for r in jl("task_val.jsonl"):
        if r.get("subset"):
            continue
        t = r["tag"]  # fam_<stem>_<eng>[suffix]
        if not t.startswith("fam_"):
            continue
        stem, eng = t[4:].rsplit("_", 1) if t.count("_") >= 2 else (t[4:], "?")
        mp[(stem, eng)] = r["metrics"]
    if mp:
        L += ["## COCO val2017 (5000 images, square 640 letterbox, Ultralytics validator)", "",
              "| Model | official mAP50-95 | fp32 ORT mAP50-95 | int8 mAP50-95 | int8 - fp32 (points) | fp32 mAP50 | int8 mAP50 |",
              "|---|---|---|---|---|---|---|"]
        for stem in YOLO:
            f, q = mp.get((stem, "ort")), mp.get((stem, "q8"))
            if not f and not q:
                continue
            g = lambda m, k: m[f"metrics/{k}(B)"] if m else None  # noqa: E731
            d = (g(q, "mAP50-95") - g(f, "mAP50-95")) * 100 if f and q else None
            cell = lambda v: "-" if v is None else f"{v:.4f}"  # noqa: E731
            L.append(f"| {stem} | {OFFICIAL_MAP.get(stem, '-')} | {cell(g(f, 'mAP50-95'))} | {cell(g(q, 'mAP50-95'))} | "
                     f"{'-' if d is None else f'{d:+.2f}'} | {cell(g(f, 'mAP50'))} | {cell(g(q, 'mAP50'))} |")
        L.append("")
    # ---------------------------------------------------------------- ImageNetV2
    im = {}
    for r in jl("imagenet.jsonl"):
        if r["n"] != 10000:
            continue
        lib = r.get("lib", "")
        kind = r["engine"] if r["engine"] != "native" else os.path.basename(os.path.dirname(lib))[len(r["stem"]) + 1:]
        im[(r["stem"], kind)] = r
    if im:
        L += ["## ImageNetV2 MatchedFrequency (10,000 images; official numbers are ImageNet-1K val)", "",
              "| Model | weights | official top-1 / top-5 | fp32 ORT top-1 / top-5 | ours fp32 top-1 | int8 top-1 / top-5 | "
              "int8 - fp32 top-1 (points) |", "|---|---|---|---|---|---|---|"]
        for stem in common.TV_STEMS:
            wn, o1, o5, _, _ = official_tv(stem)
            f, n32 = im.get((stem, "ort")), im.get((stem, "f32"))
            qs = sorted(k for (s, k) in im if s == stem and k.startswith("q8"))
            for k in qs or [None]:
                q = im.get((stem, k)) if k else None
                d = q["top1"] - f["top1"] if q and f else None
                cells = [stem + ("" if k in (None, "q8") else f" ({k})"), wn, f"{o1:.2f} / {o5:.2f}",
                         f"{f['top1']:.2f} / {f['top5']:.2f}" if f else "-",
                         f"{n32['top1']:.2f}" if n32 else "-",
                         f"{q['top1']:.2f} / {q['top5']:.2f}" if q else "-",
                         "-" if d is None else f"{d:+.2f}"]
                L.append("| " + " | ".join(cells) + " |")
        L.append("")
    # ---------------------------------------------------------------- latency
    med, load, chk, runs, quiet, basis = {}, defaultdict(list), {}, set(), {}, {}
    for r in jl("bench.jsonl"):
        if r.get("smoke") or not str(r.get("label", "")).startswith(a.label + "_"):
            continue
        key = (r["stem"], r["threads"], r["engine"])
        # the quiet rounds (every block under 2.5 foreign cores; the same rounds for every engine of one model and
        # thread count) when at least half the rounds were quiet, else all rounds
        use_q = (r.get("quiet_rounds") or 0) * 2 >= (r.get("rounds") or 8) and (r.get("stats_quiet") or {}).get("n")
        med[key] = (r["stats_quiet"] if use_q else r["stats_all"])["median_ms"]
        basis[(r["stem"], r["threads"])] = "quiet" if use_q else "all"
        quiet[key] = (r.get("quiet_rounds"), r.get("rounds"))
        load[r["threads"]].append(r.get("foreign_load_cores", {}).get("median", float("nan")))
        oc = r.get("output_check") or {}
        if oc.get("outputs"):
            chk[key] = max(o.get("max_abs", 0) or 0 for o in oc["outputs"])
        runs.add(r["run_id"])
    if med:
        nq = sum(v == "quiet" for v in basis.values())
        L += ["## Latency (median ms, batch 1)", "",
              f"Medians over the quiet rounds for {nq} of {len(basis)} model / thread-count pairs (at least half of "
              f"their 8 rounds quiet), over all rounds for the rest" +
              (f": {', '.join(f'{s} {t}T' for (s, t), v in sorted(basis.items()) if v != 'quiet')}." if nq < len(basis)
               else "."),
              f"Runs: {', '.join(sorted(runs))}. 1 thread pinned to P-core 10; 8 threads pinned to the P-cores."]
        for T in sorted(load):
            ls = sorted(x for x in load[T] if x == x)
            if ls:
                L.append(f"Foreign CPU load, {T} thread(s): median {ls[len(ls) // 2]:.1f} cores, max {ls[-1]:.1f}.")
        L.append("")
        agg = defaultdict(list)
        stems = [s for s in YOLO + list(common.TV_STEMS) if any((s, T, "native") in med for T in (1, 8))]
        for T in (1, 8):
            L += [f"### {T} thread{'s' if T > 1 else ''}", "",
                  "| Model | " + " | ".join(ENG_NAME[e] for e in ENGINES) +
                  " | int8 vs ORT | int8 vs OpenVINO | int8 vs PyTorch | int8 vs ours fp32 |",
                  "|---|" + "---|" * (len(ENGINES) + 4)]
            for stem in stems:
                m = {e: med.get((stem, T, e)) for e in ENGINES}
                if not m["native"]:
                    continue
                sp = [m[e] / m["native"] if m[e] else None for e in ("ort", "ov", "torch", "native_f32")]
                fam = "tv" if common.family(stem) == "tv" else ("yolo_s" if stem in YOLO[6:] else "yolo_n")
                for e, s in zip(("ort", "ov", "torch", "native_f32"), sp):
                    agg[(fam, T, e)].append(s)
                L.append(f"| {stem} | " + " | ".join(fmt_ms(m[e]) for e in ENGINES) + " | " +
                         " | ".join(f"{s:.2f}x" if s else "-" for s in sp) + " |")
            L.append("")
        L += ["### int8 speed-up, geometric mean per family", "",
              "| Family | threads | vs ORT | vs OpenVINO | vs PyTorch | vs ours fp32 |", "|---|---|---|---|---|---|"]
        fam_name = {"yolo_n": "older YOLO, n", "yolo_s": "older YOLO, s", "tv": "torchvision CNN"}
        for fam in ("yolo_n", "yolo_s", "tv"):
            for T in (1, 8):
                if agg[(fam, T, "ort")]:
                    L.append(f"| {fam_name[fam]} | {T} | " +
                             " | ".join(f"{gmean(agg[(fam, T, e)]):.2f}x" for e in ("ort", "ov", "torch", "native_f32")) + " |")
        L.append("")
        L += ["### Quiet rounds (foreign load under 2.5 cores in every block) per model", ""]
        qs = defaultdict(list)
        for (stem, T, e), (qr, nr) in quiet.items():
            if qr is not None and nr:
                qs[T].append(qr / nr)
        for T in sorted(qs):
            L.append(f"- {T} thread(s): {sum(qs[T]) / len(qs[T]) * 100:.0f}% of rounds quiet on average.")
        L.append("")
        L += ["### Output check vs ONNX Runtime (max abs difference on the timing input)", "",
              "| Engine | worst model | max abs |", "|---|---|---|"]
        for e in ENGINES:
            vals = sorted(((v, k) for k, v in chk.items() if k[2] == e), reverse=True)
            if vals:
                L.append(f"| {ENG_NAME[e]} | {vals[0][1][0]} ({vals[0][1][1]} thr) | {vals[0][0]:.3g} |")
        L.append("")
    # ---------------------------------------------------------------- opt-in variants, interleaved A/B
    ab = {}
    for r in jl("bench.jsonl"):
        lab = str(r.get("label", ""))
        if r.get("smoke") or not lab.startswith("fam_var_"):
            continue
        q_ok = (r.get("quiet_rounds") or 0) * 2 >= (r.get("rounds") or 8) and (r.get("stats_quiet") or {}).get("n")
        st = r["stats_quiet"] if q_ok else r["stats_all"]
        ab[(lab, r["stem"], r["threads"], r["engine"])] = (
            st["median_ms"], r.get("quiet_rounds"), r.get("rounds"),
            r.get("paired_ratio_vs_native_quiet" if q_ok else "paired_ratio_vs_native_all"))
    if ab:
        def var_name(lab, stem):
            if lab == "fam_var_gate":
                return "wide two-phase gate" + (" (K x K body)" if stem == "resnet50" else "")
            return {"convnext_tiny": "GELU floor"}.get(stem, "row-crossing K x K tiles")
        L += ["## Opt-in variants vs default int8 (interleaved A/B, median ms)", "",
              "Paired ratio: median over rounds of (variant / default) round medians; quiet rounds when at least "
              "half were quiet.", "",
              "| Model | variant | threads | default | variant | paired ratio variant / default | quiet rounds |",
              "|---|---|---|---|---|---|---|"]
        for (lab, stem, T, e) in sorted(ab):
            if e != "native" or (lab, stem, T, "native_var") not in ab:
                continue
            (d, q, n, _), (v, _, _, pr) = ab[(lab, stem, T, "native")], ab[(lab, stem, T, "native_var")]
            L.append(f"| {stem} | {var_name(lab, stem)} | {T} | {fmt_ms(d)} | {fmt_ms(v)} | "
                     f"{'-' if pr is None else f'{pr:.3f}'} | {q}/{n} |")
        L.append("")
    # ---------------------------------------------------------------- the report's summary table
    if med:
        L += ["## Summary (accuracy: COCO mAP50-95 or ImageNetV2 top-1, fp32 = ONNX Runtime; speed: ours int8)", "",
              "| Model | fp32 | int8 | change (points) | int8 ms, 1 / 8 threads | vs ONNX Runtime, 1 / 8 | "
              "vs OpenVINO, 1 / 8 | vs PyTorch, 1 / 8 |", "|---|---|---|---|---|---|---|---|"]
        for stem in YOLO + list(common.TV_STEMS):
            if stem in common.TV_STEMS:
                f, q = im.get((stem, "ort")), im.get((stem, "q8"))
                fa, qa = (f["top1"] if f else None), (q["top1"] if q else None)
            else:
                f, q = mp.get((stem, "ort")), mp.get((stem, "q8"))
                fa = f["metrics/mAP50-95(B)"] * 100 if f else None
                qa = q["metrics/mAP50-95(B)"] * 100 if q else None
            nat = [med.get((stem, T, "native")) for T in (1, 8)]
            if not any(nat):
                continue

            def sp(e):
                return " / ".join(f"{med[(stem, T, e)] / med[(stem, T, 'native')]:.1f}x"
                                  if med.get((stem, T, e)) and med.get((stem, T, "native")) else "-" for T in (1, 8))
            L.append(f"| {stem} | {'-' if fa is None else f'{fa:.2f}'} | {'-' if qa is None else f'{qa:.2f}'} | "
                     f"{'-' if fa is None or qa is None else f'{qa - fa:+.2f}'} | "
                     f"{' / '.join(fmt_ms(v) for v in nat)} | {sp('ort')} | {sp('ov')} | {sp('torch')} |")
        L.append("")
    text = "\n".join(L)
    with open(a.out, "w", encoding="utf-8") as f:
        f.write(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
