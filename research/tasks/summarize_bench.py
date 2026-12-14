"""Summarise the latency sweep (research/results/tasks_bench.jsonl, labels tasks_sweep_*) as markdown tables.

  python research/tasks/summarize_bench.py [--label tasks_sweep] [--out research/results/tasks_bench_summary.md]
"""
import argparse
import json
import math
import os
from collections import defaultdict

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
TASKS = [("detect", "", "Detection"), ("segment", "-seg", "Segmentation"), ("semantic", "-sem", "Semantic"),
         ("depth", "-depth", "Depth"), ("classify", "-cls", "Classification"), ("pose", "-pose", "Pose"),
         ("obb", "-obb", "Oriented boxes")]
ENGINES = ["torch", "ort", "ov", "native"]


def gmean(xs):
    xs = [x for x in xs if x and x > 0]
    return math.exp(sum(math.log(x) for x in xs) / len(xs)) if xs else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", default="tasks_sweep")
    ap.add_argument("--out", default=os.path.join(ROOT, "research", "results", "tasks_bench_summary.md"))
    a = ap.parse_args()
    med, load, quiet, chk, runs = {}, defaultdict(list), {}, {}, set()
    for line in open(os.path.join(ROOT, "research", "results", "tasks_bench.jsonl"), encoding="utf-8"):
        r = json.loads(line)
        if r.get("smoke") or not str(r.get("label", "")).startswith(a.label + "_"):
            continue
        key = (r["stem"], r["threads"], r["engine"])
        med[key] = r["stats_all"]["median_ms"]
        quiet[key] = r.get("stats_quiet", {}).get("rounds")
        load[r["threads"]].append(r.get("foreign_load_cores", {}).get("median", float("nan")))
        oc = r.get("output_check") or {}
        if oc.get("outputs"):
            chk[key] = max(o.get("max_abs", 0) or 0 for o in oc["outputs"])
        runs.add(r["run_id"])
    lines = [f"Latency sweep: {len(med)} records from runs {', '.join(sorted(runs))}. Median of all timed runs (ms), "
             "batch 1, static input. 1 thread is pinned to P-core 10; 8 threads unpinned.", ""]
    for T in (1, 8):
        ls = sorted(x for x in load[T] if x == x)
        lines.append(f"Foreign CPU load during the {T}-thread runs (median per record, cores): median "
                     f"{ls[len(ls) // 2]:.1f}, max {ls[-1]:.1f}.")
    lines.append("")
    agg = defaultdict(list)
    for T in (1, 8):
        lines += [f"### {T} thread{'s' if T > 1 else ''}", "",
                  "| Model | PyTorch | ONNX Runtime | OpenVINO | FPQ int8 | vs ORT | vs OpenVINO | vs PyTorch |",
                  "|---|---|---|---|---|---|---|---|"]
        for task, suf, name in TASKS:
            for sc in "nsmlx":
                stem = f"yolo26{sc}{suf}"
                m = {e: med.get((stem, T, e)) for e in ENGINES}
                if not m["native"]:
                    continue
                cells = [f"{m[e]:.1f}" if m[e] and m[e] >= 10 else (f"{m[e]:.2f}" if m[e] else "-") for e in ENGINES]
                sp = [m[e] / m["native"] if m[e] else None for e in ("ort", "ov", "torch")]
                agg[(task, T, "ort")].append(sp[0])
                agg[(task, T, "ov")].append(sp[1])
                agg[(task, T, "torch")].append(sp[2])
                agg[("all", T, "ort")].append(sp[0])
                agg[("all", T, "ov")].append(sp[1])
                lines.append(f"| {stem} | " + " | ".join(cells) + " | " +
                             " | ".join(f"{s:.2f}x" if s else "-" for s in sp) + " |")
        lines.append("")
    lines += ["### FPQ int8 speed-up per kind (geometric mean over the five scales)", "",
              "| Kind | vs ORT, 1 thread | vs ORT, 8 threads | vs OpenVINO, 1 thread | vs OpenVINO, 8 threads |",
              "|---|---|---|---|---|"]
    for task, _, name in TASKS + [("all", "", "All 35 models")]:
        lines.append(f"| {name} | " + " | ".join(f"{gmean(agg[(task, T, e)]):.2f}x" for e in ("ort", "ov")
                                                  for T in (1, 8)).replace(" | ", " | ") + " |")
    # reorder columns: the loop above emits ort1, ort8, ov1, ov8 already
    lines.append("")
    for e in ("torch", "ov", "native"):
        vals = sorted(((v, k) for k, v in chk.items() if k[2] == e), reverse=True)
        if not vals:
            continue
        n_small = sum(1 for v, _ in vals if v < 1e-2)
        lines.append(f"Output check vs ONNX Runtime, engine {e} (first 10 rows of each output, benchmark image): "
                     f"{n_small}/{len(vals)} records within 1e-2 max-abs; largest {vals[0][0]:.4g} ({vals[0][1][0]}, "
                     f"{vals[0][1][1]} threads).")
    lines.append("The int8 engine reorders near-tied rows, so a positional row check overstates its differences; "
                 "its accuracy is measured on the validation sets instead.")
    open(a.out, "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
