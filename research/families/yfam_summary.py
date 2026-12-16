"""Tables of the YOLO-family study (2026-12-14) from its result files, as markdown and as JSON for the figures:

  research/families/results/task_val.jsonl     COCO val2017 mAP (yfam_pipeline.py / run_map.py; tags fam_<stem>_<eng>)
  research/families/results/bench.jsonl        latency (yfam_sweep.py -> run_bench.py; labels yfam_sweep_<group>)
  research/families/results/yfam_census.json   what the compiler sees (yfam_census.py)
  research/families/results/yfam_band_check.txt / yfam_band_bench.txt / prof_<stem>_q8_yfam.json

  python research/families/yfam_summary.py [--out research/families/results/yfam_summary.md]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import common  # noqa: E402
from yfam_pipeline import stems  # noqa: E402

RES = os.path.join(common.ROOT, "research", "families", "results")
GEN = ["YOLOv5u", "YOLOv8", "YOLOv9", "YOLOv10", "YOLO11", "YOLO12", "YOLO26"]
PREFIX = {"YOLOv5u": "yolov5", "YOLOv8": "yolov8", "YOLOv9": "yolov9", "YOLOv10": "yolov10", "YOLO11": "yolo11",
          "YOLO12": "yolo12", "YOLO26": "yolo26"}
# documented COCO val mAP50-95 at 640 (Ultralytics model pages, fetched 2026-12-14; YOLO26: end-to-end column, S-10)
DOC_MAP = {"yolov5nu": 34.3, "yolov5su": 43.0, "yolov5mu": 49.0, "yolov8n": 37.3, "yolov8s": 44.9, "yolov8m": 50.2,
           "yolov9t": 38.3, "yolov9s": 46.8, "yolov9m": 51.4, "yolov10n": 38.5, "yolov10s": 46.3, "yolov10m": 51.1,
           "yolo11n": 39.5, "yolo11s": 47.0, "yolo11m": 51.5, "yolo12n": 40.6, "yolo12s": 48.0, "yolo12m": 52.5,
           "yolo26n": 40.1, "yolo26s": 47.8, "yolo26m": 52.5}
ACC_ENG = ["ort", "q8", "ortq", "ovq", "ortg"]
LAT_ENG = ["torch", "ort", "ov", "native_f32", "ortq", "ovq", "native"]
LAT_NAME = {"torch": "PyTorch eager", "ort": "ORT fp32", "ov": "OV fp32", "native_f32": "ours fp32",
            "ortq": "ORT int8", "ovq": "OV int8", "native": "FPQ int8"}


def gen_of(stem: str) -> str:
    for g in GEN[::-1]:
        if stem.startswith(PREFIX[g]):
            return g
    raise KeyError(stem)


def scale_of(stem: str) -> str:
    return "n" if stem in ("yolov9t",) else stem.rstrip("u")[-1]


def jl(name):
    p = os.path.join(RES, name)
    return [json.loads(x) for x in open(p, encoding="utf-8") if x.strip()] if os.path.exists(p) else []


def gmean(xs):
    xs = [x for x in xs if x and x > 0 and not math.isnan(x)]
    return math.exp(sum(map(math.log, xs)) / len(xs)) if xs else float("nan")


def f(x, nd=2, plus=False):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "--"
    return f"{x:+.{nd}f}" if plus else f"{x:.{nd}f}"


def accuracy():
    acc = defaultdict(dict)
    for r in jl("task_val.jsonl"):
        tag = str(r.get("tag", ""))
        if not tag.startswith("fam_") or r.get("subset") or r.get("images") != 5000:
            continue
        stem, eng = tag[4:].rsplit("_", 1)
        m = r.get("metrics") or {}
        k = [x for x in m if "mAP50-95" in x and "(B)" in x] or [x for x in m if "mAP50-95" in x]
        k50 = [x for x in m if x.endswith("mAP50(B)")] or [x for x in m if "mAP50" in x and "95" not in x]
        if k:
            acc[stem][eng] = {"map": 100 * m[k[0]], "map50": 100 * m[k50[0]] if k50 else None}
    return acc


def latency():
    med = {}
    load = defaultdict(list)
    for r in jl("bench.jsonl"):
        if r.get("smoke") or not str(r.get("label", "")).startswith("yfam_sweep"):
            continue
        q_ok = (r.get("quiet_rounds") or 0) * 2 >= (r.get("rounds") or 8) and (r.get("stats_quiet") or {}).get("n")
        st = r["stats_quiet"] if q_ok else r["stats_all"]
        med[(r["stem"], r["engine"], r["threads"])] = st["median_ms"]
        load[r["threads"]].append((r.get("foreign_load_cores") or {}).get("median", float("nan")))
    return med, load


def band_check():
    out = {}
    p = os.path.join(RES, "yfam_band_check.txt")
    if not os.path.exists(p):
        return out
    cur = None
    for ln in open(p, encoding="utf-8", errors="replace"):
        m = re.match(r"### \S+ \S+ (\S+): band_check rc=(\d+)", ln)
        if m:
            cur = m.group(1)
            out[cur] = {"rc": int(m.group(2)), "lines": []}
            continue
        if cur and ln.strip():
            out[cur]["lines"].append(ln.rstrip())
    for st, d in out.items():
        d["ok"] = d["rc"] == 0 and any(x.strip() == "ALL OK" for x in d["lines"])
        d["identical"] = [x.strip() for x in d["lines"] if "bit-identical" in x]
    return out


def band_bench():
    """(stem, threads) -> {A, B, d_pct} from the 'all' line of the quiet section (else the first section)"""
    out = {}
    p = os.path.join(RES, "yfam_band_bench.txt")
    if not os.path.exists(p):
        return out
    cur, best_tag = None, None
    for ln in open(p, encoding="utf-8", errors="replace"):
        m = re.match(r"### \S+ \S+ \S*band_bench\.py (\d+) \d+ \S*?([a-z0-9]+)_q8\.dll", ln)
        if m:
            cur, best_tag = (m.group(2), int(m.group(1))), None
            continue
        m = re.match(r"\s+\[(.+?):", ln)
        if m and cur:
            best_tag = m.group(1)
            continue
        m = re.match(r"\s+all\s+(\d+) images:\s+\S+\s+([\d.]+) ms\s+\S+\s+([\d.]+) ms\s+\| B - A: mean ([+-][\d.]+) ms "
                     r"\(([+-][\d.]+)%\)", ln)
        if m and cur:
            rec = {"images": int(m.group(1)), "A": float(m.group(2)), "B": float(m.group(3)),
                   "d_ms": float(m.group(4)), "d_pct": float(m.group(5)), "section": best_tag}
            if cur not in out or (best_tag or "").startswith("quiet"):
                out[cur] = rec
    return out


def profiles():
    out = {}
    for st in stems("n"):
        p = os.path.join(RES, f"prof_{st}_q8_yfam.json")
        if not os.path.exists(p):
            continue
        d = json.load(open(p, encoding="utf-8"))
        cls = defaultdict(float)
        for n in d["nodes"]:
            op = n["op"].split()
            sh, ins = n["shape"], n.get("in") or []
            dfl = (len(sh) == 4 and sh[2] == 4 and ((op[0] == "softmax" and sh[1] == 16)
                                                    or (op[0] == "conv" and sh[1] == 1 and ins[1:3] == [16, 4])))
            if dfl:  # the DFL's softmax over 16 bins and its fixed 1x1 convolution (fp32): box decoding, not attention
                c = "box decoding (DFL)"
            elif op[0] == "conv":
                g = next((x for x in op if re.fullmatch(r"g\d+", x)), "g1")
                k = op[1] if len(op) > 1 else "?"
                c = "depthwise conv" if g != "g1" else ("1x1 conv" if k == "1x1" else "KxK conv")
            elif op[0] in ("matmul", "softmax"):
                c = "attention (matmul, softmax)"
            elif op[0] in ("topk", "gather", "reduce_max", "sort"):
                c = "head selection"
            else:
                c = "other"
            cls[c] += n["ms"]
        out[st] = {"total_ms": d["total_ms"], "classes": dict(cls)}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(RES, "yfam_summary.md"))
    a = ap.parse_args()
    acc = accuracy()
    med, load = latency()
    cen = json.load(open(os.path.join(RES, "yfam_census.json"), encoding="utf-8")) \
        if os.path.exists(os.path.join(RES, "yfam_census.json")) else {}
    bc, bb, prof = band_check(), band_bench(), profiles()
    ALL = stems("nsm")
    J = {"acc": acc, "lat": {f"{s}|{e}|{t}": v for (s, e, t), v in med.items()}, "census": {}, "band_check": {},
         "band_bench": {f"{s}|{t}": v for (s, t), v in bb.items()}, "profiles": prof, "doc_map": DOC_MAP}
    L = ["# YOLO-family study: tables", "", "Generated by research/families/yfam_summary.py.", ""]

    # -------------------------------------------------------------- census
    L += ["## What the compiler sees", "",
          "| Model | Params (M) | GMACs | dense conv | depthwise | attention | head | DFL | band units | band-eligible | "
          "band-skipped (100 imgs) |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for st in ALL:
        c = cen.get(st)
        if not c:
            L.append(f"| {st} | -- |")
            continue
        g, b = c["graph"], c.get("band", {})
        tot = g["total_macs"]
        sh = {k: g["macs"].get(k, 0) / tot for k in ("dense", "depthwise", "attention")}
        J["census"][st] = {"params_m": c["params_m"], "gmacs": tot / 1e9, **{f"share_{k}": v for k, v in sh.items()},
                           "end2end": c["end2end"], "dfl": c["dfl"], "band_units": b.get("band_units"),
                           "band_eligible": b.get("band_eligible_share"), "band_skip": b.get("skip_share_mean"),
                           "attn_matmuls": g["count"].get("attention", 0), "dw_convs": g["count"].get("depthwise", 0),
                           "dense_convs": g["count"].get("dense", 0)}
        L.append(f"| {st} | {c['params_m']:.2f} | {tot / 1e9:.2f} | {100 * sh['dense']:.1f}% | "
                 f"{100 * sh['depthwise']:.2f}% ({g['count'].get('depthwise', 0)}) | {100 * sh['attention']:.2f}% "
                 f"({g['count'].get('attention', 0) // 2} blocks) | {'end-to-end top-k' if c['end2end'] else 'NMS'} | "
                 f"{'yes' if c['dfl'] else 'no'} | {b.get('band_units', '--')} | "
                 f"{100 * b['band_eligible_share']:.1f}% | {100 * b['skip_share_mean']:.2f}% |"
                 if "band_eligible_share" in b else f"| {st} | (band census failed: {b.get('error')}) |")
    L.append("")

    # -------------------------------------------------------------- accuracy
    L += ["## Accuracy (COCO val2017, 5,000 images, mAP50-95 in points)", "",
          "| Model | documented | fp32 (ORT) | FPQ int8 - fp32 | ORT int8 - fp32 | OV int8 - fp32 | ORT int8 + GPTQ weights - fp32 |",
          "|---|---|---|---|---|---|---|"]
    drops = defaultdict(lambda: defaultdict(list))
    for st in ALL:
        r = acc.get(st, {})
        fp = (r.get("ort") or {}).get("map")
        d = {e: ((r.get(e) or {}).get("map") - fp) if fp is not None and r.get(e) else None
             for e in ("q8", "ortq", "ovq", "ortg")}
        for e, v in d.items():
            if v is not None:
                drops[e][gen_of(st)].append(v)
                drops[e]["all"].append(v)
        L.append(f"| {st} | {DOC_MAP.get(st, '--')} | {f(fp)} | {f(d['q8'], plus=True)} | {f(d['ortq'], plus=True)} | "
                 f"{f(d['ovq'], plus=True)} | {f(d['ortg'], plus=True)} |")
    L += ["", "Mean change per generation (points): " + "; ".join(
        f"{g}: FPQ {f(sum(drops['q8'][g]) / len(drops['q8'][g]), plus=True) if drops['q8'][g] else '--'}, "
        f"ORT {f(sum(drops['ortq'][g]) / len(drops['ortq'][g]), plus=True) if drops['ortq'][g] else '--'}, "
        f"OV {f(sum(drops['ovq'][g]) / len(drops['ovq'][g]), plus=True) if drops['ovq'][g] else '--'}, "
        f"ORT+GPTQ {f(sum(drops['ortg'][g]) / len(drops['ortg'][g]), plus=True) if drops['ortg'][g] else '--'}"
        for g in GEN), ""]
    for e in ("q8", "ortq", "ovq", "ortg"):
        v = drops[e]["all"]
        if v:
            L.append(f"- {e}: {len(v)} models, change {min(v):+.2f} to {max(v):+.2f}, mean {sum(v) / len(v):+.3f}")
    L.append("")

    # -------------------------------------------------------------- latency
    for T in (1, 8):
        L += [f"## Latency, {T} thread{'s' if T > 1 else ''} (median ms, batch 1, one COCO image)", "",
              "| Model | " + " | ".join(LAT_NAME[e] for e in LAT_ENG) + " | FPQ vs ORT int8 | FPQ vs OV int8 | "
              "FPQ vs ORT fp32 |", "|---|" + "---|" * (len(LAT_ENG) + 3)]
        for st in ALL:
            row = [med.get((st, e, T)) for e in LAT_ENG]
            q = med.get((st, "native", T))
            sp = [(med.get((st, e, T)) / q) if q and med.get((st, e, T)) else None for e in ("ortq", "ovq", "ort")]
            L.append(f"| {st} | " + " | ".join(f(x, 2 if (x or 0) < 100 else 1) for x in row) + " | " +
                     " | ".join(f(x) + ("x" if x else "") for x in sp) + " |")
        for grp in ("n", "s", "m"):
            gs = stems(grp)
            sp = {e: gmean([med.get((s, e, T), float("nan")) / med.get((s, "native", T), float("nan"))
                            for s in gs if med.get((s, "native", T))]) for e in LAT_ENG if e != "native"}
            L.append(f"| geomean {grp} | " + " | ".join("" for _ in LAT_ENG) + " | " +
                     " | ".join(f(sp[e]) + "x" for e in ("ortq", "ovq", "ort")) + " |")
        ls = sorted(x for x in load[T] if not math.isnan(x))
        if ls:
            L.append(f"\nForeign CPU load during the timed blocks, {T} thread(s): median {ls[len(ls) // 2]:.2f} cores, "
                     f"max {ls[-1]:.2f}.")
        L.append("")

    # -------------------------------------------------------------- band
    L += ["## Letterbox band reuse", "", "| Model | exact (band_check) | eligible | skipped | 1 thread A -> B | "
          "8 threads A -> B |", "|---|---|---|---|---|---|"]
    for st in ALL:
        d = bc.get(st)
        J["band_check"][st] = {"ok": d["ok"], "identical": d["identical"]} if d else None
        c = J["census"].get(st, {})
        cells = []
        for T in (1, 8):
            r = bb.get((st, T))
            cells.append(f"{r['A']:.2f} -> {r['B']:.2f} ({r['d_pct']:+.1f}%)" if r else "--")
        L.append(f"| {st} | {'ALL OK' if d and d['ok'] else ('FAILED' if d else '--')} | "
                 f"{f(100 * c['band_eligible'], 1) + '%' if c.get('band_eligible') is not None else '--'} | "
                 f"{f(100 * c['band_skip'], 2) + '%' if c.get('band_skip') is not None else '--'} | {cells[0]} | {cells[1]} |")
    L.append("")

    # -------------------------------------------------------------- profiles
    if prof:
        cls = ["KxK conv", "1x1 conv", "depthwise conv", "attention (matmul, softmax)", "head selection", "other"]
        L += ["## Where FPQ's time goes, n models, 1 thread (per-node timers, share of the total)", "",
              "| Model | total ms | " + " | ".join(cls) + " |", "|---|---|" + "---|" * len(cls)]
        for st, d in prof.items():
            L.append(f"| {st} | {d['total_ms']:.2f} | " +
                     " | ".join(f"{100 * d['classes'].get(c, 0) / d['total_ms']:.1f}%" for c in cls) + " |")
        L.append("")

    with open(a.out, "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
    with open(os.path.splitext(a.out)[0] + ".json", "w", encoding="utf-8") as fh:
        json.dump(J, fh, indent=1)
    print(f"wrote {a.out} ({len(L)} lines)")


if __name__ == "__main__":
    main()
