"""LaTeX table bodies of the YOLO-family study for the paper, from the same records and functions as yfam_summary.py:
research/families/results/yfam_tables.tex, one block per table, between '%% <name>' lines.

  python research/families/yfam_tex.py
"""
from __future__ import annotations

import json
import math
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import yfam_summary as Y  # noqa: E402

NAME = {"yolov5nu": "YOLOv5nu", "yolov5su": "YOLOv5su", "yolov5mu": "YOLOv5mu", "yolov8n": "YOLOv8n",
        "yolov8s": "YOLOv8s", "yolov8m": "YOLOv8m", "yolov9t": "YOLOv9t", "yolov9s": "YOLOv9s", "yolov9m": "YOLOv9m",
        "yolov10n": "YOLOv10n", "yolov10s": "YOLOv10s", "yolov10m": "YOLOv10m", "yolo11n": "YOLO11n",
        "yolo11s": "YOLO11s", "yolo11m": "YOLO11m", "yolo12n": "YOLO12n", "yolo12s": "YOLO12s", "yolo12m": "YOLO12m",
        "yolo26n": "YOLO26n", "yolo26s": "YOLO26s", "yolo26m": "YOLO26m"}
ORDER = ["yolov5nu", "yolov5su", "yolov5mu", "yolov8n", "yolov8s", "yolov8m", "yolov9t", "yolov9s", "yolov9m",
         "yolov10n", "yolov10s", "yolov10m", "yolo11n", "yolo11s", "yolo11m", "yolo12n", "yolo12s", "yolo12m",
         "yolo26n", "yolo26s", "yolo26m"]


def sg(x, nd=2):
    """signed, with a typographic minus; '--' for missing"""
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "--"
    s = f"{x:+.{nd}f}"
    if s in ("+0." + "0" * nd, "-0." + "0" * nd):  # rounds to zero: keep the sign of the unrounded value
        s = ("$-$" if x < 0 else "$+$") + "0." + "0" * nd
        return s
    return s.replace("-", "$-$")


def num(x, nd=2):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "--"
    return f"{x:.{nd}f}"


def ms(x):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "--"
    return f"{x:.1f}" if x >= 100 else (f"{x:.2f}" if x < 10 else f"{x:.1f}")


def main():
    acc = Y.accuracy()
    med, _ = Y.latency()
    out = []

    # ------------------------------------------------------------------ accuracy
    out.append("%% famacc")
    deltas = {e: [] for e in ("q8", "ortq", "ovq", "ortg")}
    for i, st in enumerate(ORDER):
        r = acc.get(st, {})
        fp = (r.get("ort") or {}).get("map")
        d = {e: ((r.get(e) or {}).get("map") - fp) if fp is not None and r.get(e) else None for e in deltas}
        for e, v in d.items():
            if v is not None:
                deltas[e].append(v)
        if i and i % 3 == 0:
            out.append("\\addlinespace")
        out.append(f"{NAME[st]} & {Y.DOC_MAP[st]:.1f} & {num(fp)} & \\textbf{{{sg(d['q8'])}}} & {sg(d['ortq'])} & "
                   f"{sg(d['ovq'])} & {sg(d['ortg'])}\\\\")
    out.append("\\midrule")
    mean = {e: (sum(v) / len(v) if v else None) for e, v in deltas.items()}
    out.append(f"Mean over {len(deltas['q8'])} models & & & \\textbf{{{sg(mean['q8'])}}} & {sg(mean['ortq'])} & "
               f"{sg(mean['ovq'])} & {sg(mean['ortg'])}\\\\")
    rng = {e: (f"{sg(min(v))} to {sg(max(v))}" if v else "--") for e, v in deltas.items()}
    out.append(f"%% ranges: FPQ {rng['q8']}; ORT {rng['ortq']}; OV {rng['ovq']}; ORT+GPTQ {rng['ortg']}; "
               f"n = {[len(v) for v in deltas.values()]}")

    # ------------------------------------------------------------------ latency
    out.append("%% famlat")
    for i, st in enumerate(ORDER):
        q = {T: med.get((st, "native", T)) for T in (1, 8)}

        def sp(e):
            v = [med.get((st, e, T)) / q[T] if q[T] and med.get((st, e, T)) else None for T in (1, 8)]
            return " / ".join(num(x) for x in v)
        cf = [med.get((st, "ort", T)) / med.get((st, "native_f32", T))
              if med.get((st, "ort", T)) and med.get((st, "native_f32", T)) else None for T in (1, 8)]
        if i and i % 3 == 0:
            out.append("\\addlinespace")
        out.append(f"{NAME[st]} & {ms(q[1])} / {ms(q[8])} & {sp('ort')} & {sp('ov')} & {sp('ortq')} & {sp('ovq')} & "
                   f"{' / '.join(num(x) for x in cf)}\\\\")
    out.append("\\midrule")
    for grp in ("n", "s", "m", "all"):
        gs = [s for s in ORDER if grp == "all" or Y.scale_of(s) == grp]
        cells = []
        for e in ("ort", "ov", "ortq", "ovq"):
            v = [Y.gmean([med.get((s, e, T), float("nan")) / med.get((s, "native", T), float("nan"))
                          for s in gs if med.get((s, "native", T)) and med.get((s, e, T))]) for T in (1, 8)]
            cells.append(" / ".join(num(x) for x in v))
        cf = [Y.gmean([med.get((s, "ort", T), float("nan")) / med.get((s, "native_f32", T), float("nan"))
                       for s in gs if med.get((s, "native_f32", T)) and med.get((s, "ort", T))]) for T in (1, 8)]
        lab = "all 21" if grp == "all" else grp
        out.append(f"\\emph{{Geometric mean, {lab}}} & & " + " & ".join(cells) + f" & {' / '.join(num(x) for x in cf)}\\\\")

    # ------------------------------------------------------------------ certificates
    cp = os.path.join(Y.RES, "certs", "summary.json")
    certs = json.load(open(cp, encoding="utf-8")) if os.path.exists(cp) else {}
    final = {"yolo26n": (82, 5988, "7/10^7", 21), "yolo26s": (82, 11724, "10/10^7", 28),
             "yolo26m": (92, 17916, "7/10^7", 21)}  # proofs/Proofs/Cert/Yolo26{n,s,m}.lean (final builds)
    out.append("%% certs")
    for i, st in enumerate(ORDER):
        if i and i % 3 == 0:
            out.append("\\addlinespace")
        if st in final:
            c, ch, eb, bm = final[st]
            out.append(f"{NAME[st]} (final build) & {c} & {ch:,} & ${eb.replace('10^7', '10^{7}')}$ & {bm}\\\\")
            continue
        r = certs.get(st)
        if not r:
            out.append(f"{NAME[st]} & -- & -- & -- & --\\\\")
            continue
        en, ed = r["eps_b"].split("/")
        out.append(f"{NAME[st]} & {r['layers']} & {r['channels']:,} & ${en}/10^{{{len(ed) - 1}}}$ & {r['bmax']}\\\\")

    # ------------------------------------------------------------------ band reuse
    cenp = os.path.join(Y.RES, "yfam_census.json")
    cen = json.load(open(cenp, encoding="utf-8")) if os.path.exists(cenp) else {}
    bc, bb = Y.band_check(), Y.band_bench()
    out.append("%% famband")
    for i, st in enumerate(ORDER):
        b = (cen.get(st) or {}).get("band") or {}
        if i and i % 3 == 0:
            out.append("\\addlinespace")
        ok = bc.get(st)
        okc = "--" if ok is None else ("yes" if ok["ok"] else "\\textbf{no}")
        t = [bb.get((st, T)) for T in (1, 8)]
        tc = " / ".join("--" if r is None else sg(r["d_pct"], 1) for r in t)
        if "band_eligible_share" in b:
            out.append(f"{NAME[st]} & {b['band_units']} & {100 * b['band_eligible_share']:.0f}\\% & "
                       f"{100 * b['skip_share_mean']:.1f}\\% & {okc} & {tc}\\\\")
        else:
            out.append(f"{NAME[st]} & -- & -- & -- & {okc} & {tc}\\\\")

    # ------------------------------------------------------------------ NMS
    np_ = os.path.join(Y.RES, "yfam_nms.json")
    nms = json.load(open(np_, encoding="utf-8")) if os.path.exists(np_) else {}
    out.append("%% famnms")
    for st in ORDER:
        r = nms.get(st)
        if not r:
            continue
        q1 = med.get((st, "native", 1))
        p, v = r["predict"], r["val"]
        out.append(f"{NAME[st]} & {ms(q1)} & {p['mean_ms']:.2f} & {p['candidates_mean']:.0f} & {v['mean_ms']:.2f} & "
                   f"{v['candidates_mean']:.0f}\\\\")

    p = os.path.join(Y.RES, "yfam_tables.tex")
    with open(p, "w", encoding="utf-8") as fh:
        fh.write("\n".join(out) + "\n")
    print(f"wrote {p} ({len(out)} lines)")
    numbers(acc, med, certs, nms, cen, bc, bb)


def numbers(acc, med, certs, nms, cen, bc, bb):
    """Named numbers for the paper's text (the draft's @@name@@ placeholders): results/yfam_numbers.json.
    A name is present only when every model it covers has its record."""
    N = {}
    full = [s for s in ORDER if all((acc.get(s) or {}).get(e) for e in ("ort", "q8", "ortq", "ovq", "ortg"))]
    N["n_acc"] = str(len(full))
    d = {e: {s: acc[s][e]["map"] - acc[s]["ort"]["map"] for s in full} for e in ("q8", "ortq", "ovq", "ortg")}
    if len(full) == len(ORDER):
        for e, v in d.items():
            N[f"acc_{e}_min"], N[f"acc_{e}_max"] = sg(min(v.values())), sg(max(v.values()))
            N[f"acc_{e}_mean"] = sg(sum(v.values()) / len(v))
            N[f"acc_{e}_lo"], N[f"acc_{e}_hi"] = num(-max(v.values())), num(-min(v.values()))  # as losses
            N[f"acc_{e}_meanloss"] = num(-sum(v.values()) / len(v))
            N[f"acc_{e}_worst"] = NAME[min(v, key=v.get)]
        N["acc_q8_absmax"] = num(max(abs(x) for x in d["q8"].values()))
        N["acc_q8_n_le05"] = str(sum(abs(x) <= 0.05 for x in d["q8"].values()))
        over = sorted((s for s in full if abs(d["q8"][s]) > 0.05), key=lambda s: abs(d["q8"][s]))
        N["acc_q8_over05"] = (", ".join(f"{NAME[s]} ({sg(d['q8'][s])})" for s in over[:-1]) + " and "
                               + f"{NAME[over[-1]]} ({sg(d['q8'][over[-1]])})") if len(over) > 1 else \
            (f"{NAME[over[0]]} ({sg(d['q8'][over[0]])})" if over else "none")
        N["acc_q8_n_over05"] = str(len(over))
        for e in ("ortq", "ovq", "ortg"):
            N[f"n_{e}_worse_than_q8"] = str(sum(d[e][s] < d["q8"][s] for s in full))
        mo, mg = sum(d["ortq"].values()) / len(full), sum(d["ortg"].values()) / len(full)
        N["ortg_recovered_pct"] = f"{100 * (1 - mg / mo):.0f}"
        N["n_ortg_worse"] = str(sum(d["ortg"][s] < d["ortq"][s] for s in full))
        rec = {s: 1 - d["ortg"][s] / d["ortq"][s] for s in full if d["ortq"][s] < 0}
        best = max(rec, key=rec.get)
        N["ortg_rec_max_pct"], N["ortg_rec_max_model"] = f"{100 * rec[best]:.0f}", NAME[best]
        fd = {s: acc[s]["ort"]["map"] - Y.DOC_MAP[s] for s in full}
        N["fp32_doc_min"], N["fp32_doc_max"] = sg(min(fd.values())), sg(max(fd.values()))
        N["fp32_doc_absmax"] = num(max(abs(x) for x in fd.values()), 1)
        for g in Y.GEN:
            gs = [s for s in full if Y.gen_of(s) == g]
            for e in d:
                N[f"gen_{g}_{e}"] = sg(sum(d[e][s] for s in gs) / len(gs))
        # the generation that the static flows hurt most (by mean change), its range, and the worst elsewhere
        for e in ("ortq", "ovq", "ortg"):
            gm = {g: sum(d[e][s] for s in full if Y.gen_of(s) == g) / sum(1 for s in full if Y.gen_of(s) == g)
                  for g in Y.GEN}
            gw = min(gm, key=gm.get)
            inn = [d[e][s] for s in full if Y.gen_of(s) == gw]
            out = [d[e][s] for s in full if Y.gen_of(s) != gw]
            N[f"gen_worst_{e}"] = gw
            N[f"gen_worst_{e}_lo"], N[f"gen_worst_{e}_hi"] = num(-max(inn)), num(-min(inn))
            N[f"gen_rest_{e}_max"] = num(-min(out))
            N[f"gen_rest_{e}_mean"] = num(-sum(out) / len(out))
            N[f"gen_worst_{e}_separated"] = "yes" if max(inn) < min(out) else "no"
            outd = {s: d[e][s] for s in full if Y.gen_of(s) != gw}
            N[f"gen_rest_{e}_maxmodel"] = NAME[min(outd, key=outd.get)]
            N[f"gen_rest_{e}_n_inrange"] = str(sum(v <= max(inn) for v in outd.values()))
    # latency: speed-ups of FPQ int8 over each engine, over all 21 models
    have = [s for s in ORDER if all(med.get((s, e, T)) for e in Y.LAT_ENG for T in (1, 8))]
    N["n_lat"] = str(len(have))
    if len(have) == len(ORDER):
        for T in (1, 8):
            for e in ("torch", "ort", "ov", "ortq", "ovq", "native_f32"):
                v = {s: med[(s, e, T)] / med[(s, "native", T)] for s in have}
                N[f"lat_{e}_{T}_min"], N[f"lat_{e}_{T}_max"] = num(min(v.values())), num(max(v.values()))
                N[f"lat_{e}_{T}_gm"] = num(Y.gmean(list(v.values())))
                N[f"lat_{e}_{T}_slowest"] = NAME[min(v, key=v.get)]
                N[f"lat_{e}_{T}_fastest"] = NAME[max(v, key=v.get)]
            cf = {s: med[(s, "ort", T)] / med[(s, "native_f32", T)] for s in have}
            N[f"lat_cf_{T}_min"], N[f"lat_cf_{T}_max"] = num(min(cf.values())), num(max(cf.values()))
            N[f"lat_cf_{T}_gm"] = num(Y.gmean(list(cf.values())))
            fast = {s: min(med[(s, e, T)] for e in Y.LAT_ENG if e != "native") / med[(s, "native", T)] for s in have}
            N[f"lat_best_{T}_min"], N[f"lat_best_{T}_max"] = num(min(fast.values())), num(max(fast.values()))
            for grp in ("n", "s", "m"):
                gs = [s for s in have if Y.scale_of(s) == grp]
                ms_ = [med[(s, "native", T)] for s in gs]
                N[f"lat_q8_{grp}_{T}_min"], N[f"lat_q8_{grp}_{T}_max"] = ms(min(ms_)), ms(max(ms_))
        _, load = Y.latency()
        for T in (1, 8):
            xs = sorted(x for x in load.get(T, []) if x == x)
            if xs:
                N[f"load_{T}_median"] = num(xs[len(xs) // 2], 1)
    if certs:
        allc = {**{s: (r["layers"], r["channels"]) for s, r in certs.items()},
                "yolo26n": (82, 5988), "yolo26s": (82, 11724), "yolo26m": (92, 17916)}
        if all(s in allc for s in ORDER):
            N["cert_consumers_min"] = str(min(c for c, _ in allc.values()))
            N["cert_consumers_max"] = str(max(c for c, _ in allc.values()))
            N["cert_channels_min"] = f"{min(ch for _, ch in allc.values()):,}"
            N["cert_channels_max"] = f"{max(ch for _, ch in allc.values()):,}"
    # static int8 against its own engine's fp32, and both static flows together
    if len(have) == len(ORDER):
        for T in (1, 8):
            both = []
            for q, f_ in (("ortq", "ort"), ("ovq", "ov")):
                v = [med[(s, f_, T)] / med[(s, q, T)] for s in have]
                N[f"lat_{q}gain_{T}_min"], N[f"lat_{q}gain_{T}_max"] = num(min(v)), num(max(v))
                N[f"lat_{q}gain_{T}_worst"] = NAME[have[v.index(min(v))]]
                N[f"lat_{q}gain_{T}_nslower"] = str(sum(x < 1 for x in v))
                both += v
            N[f"lat_staticgain_{T}_min"], N[f"lat_staticgain_{T}_max"] = num(min(both)), num(max(both))
    if len(full) == len(ORDER):
        both = [-x for e in ("ortq", "ovq") for x in d[e].values()]
        N["acc_static_lo"], N["acc_static_hi"] = num(min(both)), num(max(both))
    # compiler passes: quantize-once tensors, Winograd layers (passes log, yfam_passes.py)
    pp = os.path.join(Y.RES, "yfam_passes.json")
    passes = json.load(open(pp, encoding="utf-8")) if os.path.exists(pp) else {}
    once, wino = {}, {}
    for s, r in passes.items():
        for ln in r.get("log", []):
            m = re.search(r"q8 quantize-once: (\d+) shadows, .*?, (\d+) without fp32 copy", ln)
            if m:
                once[s] = (int(m.group(1)), int(m.group(2)))
            m = re.search(r"q8 winograd: (\d+) 3x3 convs", ln)
            if m:
                wino[s] = int(m.group(1))
    if all(s in once for s in ORDER):
        N["once_total_min"] = str(min(a for a, _ in once.values()))
        N["once_total_max"] = str(max(a for a, _ in once.values()))
        N["once_codeonly_min"] = str(min(b for _, b in once.values()))
        N["once_codeonly_max"] = str(max(b for _, b in once.values()))
    mst = [s for s in ORDER if Y.scale_of(s) == "m"]
    if all(s in wino for s in mst):
        for s in mst:
            N[f"wino_{s}"] = str(wino[s])
        N["wino_min"], N["wino_max"] = str(min(wino[s] for s in mst)), str(max(wino[s] for s in mst))

        def andlist(xs):
            return xs[0] if len(xs) == 1 else ", ".join(xs[:-1]) + " and " + xs[-1]
        nz, z = [s for s in mst if wino[s] > 0], [s for s in mst if wino[s] == 0]
        N["wino_nonzero"] = andlist([f"{wino[s]} in {NAME[s]}" for s in nz]) if nz else "none"
        N["wino_zero"] = andlist([NAME[s] for s in z]) if z else "none"
    # certificates: the largest bias error and |b_s| bound over the 21 modules
    if certs and all(s in certs for s in ORDER if not s.startswith("yolo26")):
        allc = dict(certs)
        allc.update({"yolo26n": {"layers": 82, "worst_eps_b": 7e-7, "bmax": 21},  # final builds' modules: bounds
                     "yolo26s": {"layers": 82, "worst_eps_b": 10e-7, "bmax": 28},  # (their worst errors lie below)
                     "yolo26m": {"layers": 92, "worst_eps_b": 7e-7, "bmax": 21}})
        w = max(allc, key=lambda s: allc[s]["worst_eps_b"])
        N["cert_eps_worst"] = f"{allc[w]['worst_eps_b'] * 1e6:.2f}\\times10^{{-6}}"
        N["cert_eps_worst_model"] = NAME[w]
        N["cert_bmax"] = str(max(r["bmax"] for r in allc.values()))
    # the peak-throughput bound of the n models: dense multiply-adds after the graph rewrites at 333 G/s (one P-core)
    nst = [s for s in ORDER if Y.scale_of(s) == "n"]
    if all("lowered" in ((cen.get(s) or {}).get("band") or {}) for s in nst):
        dg = {s: cen[s]["band"]["lowered"]["macs"]["dense"] / 1e9 for s in nst}
        N["n_dense_g_min"], N["n_dense_g_max"] = num(min(dg.values()), 1), num(max(dg.values()), 1)
        bnd = {s: dg[s] / 333 * 1e3 for s in nst}
        N["n_bound_min"], N["n_bound_max"] = num(min(bnd.values()), 1), num(max(bnd.values()), 1)
        if all(med.get((s, "native", 1)) for s in nst):
            rt = {s: med[(s, "native", 1)] / bnd[s] for s in nst}
            N["n_ratio_min"], N["n_ratio_max"] = num(min(rt.values())), num(max(rt.values()))
    # one-thread profiles of the n models (yfam_sweep.py step 5)
    prof = Y.profiles()
    nst = [s for s in ORDER if Y.scale_of(s) == "n"]
    if all(s in prof for s in nst):
        conv = {s: 100 * sum(v for k, v in prof[s]["classes"].items() if k in ("1x1 conv", "KxK conv"))
                / prof[s]["total_ms"] for s in nst}
        N["prof_conv_min"], N["prof_conv_max"] = f"{min(conv.values()):.0f}", f"{max(conv.values()):.0f}"
        rest = [conv[s] for s in nst if s != "yolo12n"]  # the six n models without area attention
        N["prof_conv_rest_min"], N["prof_conv_rest_max"] = f"{min(rest):.0f}", f"{max(rest):.0f}"
        N["prof_conv_yolo12n"] = f"{conv['yolo12n']:.0f}"
        att = {s: 100 * prof[s]["classes"].get("attention (matmul, softmax)", 0.0) / prof[s]["total_ms"] for s in nst}
        N["prof_attn_yolo12n"] = f"{att['yolo12n']:.0f}"
        N["prof_attn_rest_max"] = f"{max(v for s, v in att.items() if s != 'yolo12n'):.1f}"
        dw = {s: 100 * prof[s]["classes"].get("depthwise conv", 0.0) / prof[s]["total_ms"] for s in nst}
        N["prof_dw_max"], N["prof_dw_maxmodel"] = f"{max(dw.values()):.0f}", NAME[max(dw, key=dw.get)]
    # band reuse: census (eligible and skipped shares), exactness checks, timing
    bands = {s: (cen.get(s) or {}).get("band") or {} for s in ORDER}
    if all("band_eligible_share" in b for b in bands.values()):
        sk = {s: 100 * b["skip_share_mean"] for s, b in bands.items()}
        el = {s: 100 * b["band_eligible_share"] for s, b in bands.items()}
        N["band_skip_min"], N["band_skip_max"] = num(min(sk.values()), 1), num(max(sk.values()), 1)
        N["band_elig_min"], N["band_elig_max"] = f"{min(el.values()):.0f}", f"{max(el.values()):.0f}"
        N["band_units_min"] = str(min(b["band_units"] for b in bands.values()))
        N["band_units_max"] = str(max(b["band_units"] for b in bands.values()))
        for g in Y.GEN:
            gs = [s for s in ORDER if Y.gen_of(s) == g]
            N[f"band_skip_{g}_min"] = num(min(sk[s] for s in gs), 1)
            N[f"band_skip_{g}_max"] = num(max(sk[s] for s in gs), 1)
            N[f"band_elig_{g}_min"] = f"{min(el[s] for s in gs):.0f}"
            N[f"band_elig_{g}_max"] = f"{max(el[s] for s in gs):.0f}"
        # the generations whose plan runs up to SPPF's max pools (checked with the planner: maxpool ends them)
        sppf = [s for s in ORDER if Y.gen_of(s) in ("YOLOv5u", "YOLOv8", "YOLO11", "YOLO26")]
        N["band_elig_sppf_min"] = f"{min(el[s] for s in sppf):.0f}"
        N["band_elig_sppf_max"] = f"{max(el[s] for s in sppf):.0f}"
    b0 = bands.get("yolo26n") or {}
    if b0.get("images_with_bands"):  # the same 100 images for every model
        N["band_images_with"] = str(b0["images_with_bands"])
        N["band_images"] = str(b0["images"])
        N["band_pad_rows"] = f"{b0['pad_rows_mean'] * b0['images'] / b0['images_with_bands']:.0f}"
    if all(s in bc for s in ORDER):
        N["band_check_ok"] = str(sum(bc[s]["ok"] for s in ORDER))
    if all((s, T) in bb for s in ORDER for T in (1, 8)):
        for T in (1, 8):
            v = {s: bb[(s, T)]["d_pct"] for s in ORDER}
            N[f"band_dt_{T}_min"], N[f"band_dt_{T}_max"] = sg(min(v.values()), 1), sg(max(v.values()), 1)
            N[f"band_dt_{T}_best"] = NAME[min(v, key=v.get)]
            if max(v.values()) < 0:  # faster on every model: the cut as positive percentages
                N[f"band_cut_{T}_lo"], N[f"band_cut_{T}_hi"] = num(-max(v.values()), 1), num(-min(v.values()), 1)
            for g in Y.GEN:
                gs = [s for s in ORDER if Y.gen_of(s) == g]
                N[f"band_dt_{g}_{T}_min"] = sg(min(v[s] for s in gs), 1)
                N[f"band_dt_{g}_{T}_max"] = sg(max(v[s] for s in gs), 1)
    # NMS after the network (five generations with an NMS head)
    nstems = [s for s in ORDER if Y.gen_of(s) not in ("YOLOv10", "YOLO26")]
    if nms and all(s in nms for s in nstems):
        pv = {s: nms[s]["predict"]["mean_ms"] for s in nstems}
        vv = {s: nms[s]["val"]["mean_ms"] for s in nstems}
        N["nms_pred_min"], N["nms_pred_max"] = num(min(pv.values())), num(max(pv.values()))
        N["nms_val_min"], N["nms_val_max"] = num(min(vv.values()), 1), num(max(vv.values()), 1)
        N["nms_pred_cand_min"] = f"{min(nms[s]['predict']['candidates_mean'] for s in nstems):.0f}"
        N["nms_pred_cand_max"] = f"{max(nms[s]['predict']['candidates_mean'] for s in nstems):.0f}"
        N["nms_val_cand_min"] = f"{min(nms[s]['val']['candidates_mean'] for s in nstems):.0f}"
        N["nms_val_cand_max"] = f"{max(nms[s]['val']['candidates_mean'] for s in nstems):.0f}"
        if all("outside_cores_median" in nms[s] for s in nstems):  # other processes' busy cores during the runs
            ol = [nms[s]["outside_cores_median"] for s in nstems]
            N["nms_load_min"], N["nms_load_max"] = f"{min(ol):.1f}", f"{max(ol):.1f}"
        if all(med.get((s, "native", 1)) for s in nstems):
            sh = {s: pv[s] / med[(s, "native", 1)] * 100 for s in nstems}
            N["nms_pred_share_max"] = num(max(sh.values()), 1)
            N["nms_pred_share_maxmodel"] = NAME[max(sh, key=sh.get)]
            shv = {s: vv[s] / med[(s, "native", 1)] * 100 for s in nstems}
            N["nms_val_share_min"], N["nms_val_share_max"] = f"{min(shv.values()):.0f}", f"{max(shv.values()):.0f}"
            N["nms_val_share_minmodel"] = NAME[min(shv, key=shv.get)]
            N["nms_val_share_maxmodel"] = NAME[max(shv, key=shv.get)]
            nsh = [shv[s] for s in nstems if Y.scale_of(s) == "n"]  # the five n models
            N["nms_val_share_n_min"], N["nms_val_share_n_max"] = f"{min(nsh):.0f}", f"{max(nsh):.0f}"
    N.update(lean_counts())
    p = os.path.join(Y.RES, "yfam_numbers.json")
    json.dump(N, open(p, "w", encoding="utf-8"), indent=1, sort_keys=True)
    print(f"wrote {p} ({len(N)} names)")


def lean_counts():
    """The paper's counting rule: theorem and lemma declarations, with or without attributes, in the modules that
    the library root proofs/Proofs.lean imports; certificate modules (Proofs.Cert.*) counted apart."""
    root = os.path.join(Y.common.ROOT, "proofs")
    mods = re.findall(r"^import (Proofs\.\S+)", open(os.path.join(root, "Proofs.lean"), encoding="utf-8").read(), re.M)
    decl = re.compile(r"^\s*(?:@\[[^\]]*\]\s*)?(?:private\s+|protected\s+)?(?:theorem|lemma)\s", re.M)
    tot = cert = cert_lines = hand_lines = 0
    ncert = 0
    for m in mods:
        txt = open(os.path.join(root, *m.split(".")) + ".lean", encoding="utf-8").read()
        k = len(decl.findall(txt))
        tot += k
        if m.startswith("Proofs.Cert."):
            cert += k
            ncert += 1
            cert_lines += txt.count("\n")
        else:
            hand_lines += txt.count("\n")
    return {"lean_total": str(tot), "lean_cert": str(cert), "lean_core": str(tot - cert), "lean_modules": str(len(mods)),
            "lean_cert_modules": str(ncert), "lean_hand_modules": str(len(mods) - ncert), "lean_cert_lines": f"{cert_lines:,}", "lean_hand_lines": f"{hand_lines:,}"}


if __name__ == "__main__":
    main()
