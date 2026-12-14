"""Summarise the accuracy sweep: ONNX Runtime fp32 vs FPQ int8 per task and scale, with the official numbers.

Reads research/results/task_val_sweep_*.jsonl (one file per run_val_all.py driver) and writes
research/results/task_val_summary.md.
"""
import json
import os

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
RES = os.path.join(ROOT, "research", "results")
OUT = os.path.join(RES, "task_val_summary.md")

# task -> (title, data note, [(label, metric-key matcher, scale factor, docs values n..x or None)])
SPEC = {
    "detect": ("Detection", "COCO val2017, 5000 images, 640x640 (rect=False)",
               [("mAP50-95", "metrics/mAP50-95(B)", 100, [40.1, 47.8, 52.5, 54.4, 56.9]),
                ("mAP50", "metrics/mAP50(B)", 100, None)]),
    "segment": ("Instance segmentation", "COCO val2017, 5000 images, 640x640 (rect=False)",
                [("mask mAP50-95", "metrics/mAP50-95(M)", 100, [33.9, 40.0, 44.1, 45.5, 47.0]),
                 ("box mAP50-95", "metrics/mAP50-95(B)", 100, [39.6, 47.3, 52.5, 54.4, 56.5])]),
    # Official values only where the protocol matches ours (COCO val2017); see the report for the others.
    "semantic": ("Semantic segmentation", "cityscapes8: 4 Cityscapes train-split frames, 1024x2048 (pipeline check "
                 "only; the docs use Cityscapes val, which is gated)",
                 [("mIoU", "metrics/mIoU", 100, None),
                  ("pixel acc", "pixel", 100, None)]),
    "depth": ("Depth estimation", "NYU Depth V2 Eigen test, 654 images, 768x768, single-scale, per-image median "
              "alignment (the docs table uses multi-scale + flip TTA)",
              [("delta1", "delta1", 1, None),
               ("AbsRel", "abs", 1, None),
               ("RMSE", "rmse", 1, None)]),
    "classify": ("Classification", "ImageNetV2 matched-frequency, 10000 images, 224 (stand-in for the gated "
                 "ImageNet val; expect 11-14 points lower)",
                 [("top-1", "metrics/accuracy_top1", 100, None),
                  ("top-5", "metrics/accuracy_top5", 100, None)]),
    "pose": ("Pose", "COCO val2017 keypoints, 2346 images with people, 640x640 (rect=False)",
             [("pose mAP50-95", "metrics/mAP50-95(P)", 100, [57.2, 63.0, 68.8, 70.4, 71.6]),
              ("pose mAP50", "metrics/mAP50(P)", 100, None)]),
    "obb": ("Oriented boxes", "DOTAv1 val, first 2000 of 5297 crops, 1024x1024 (the docs use the test split)",
            [("mAP50-95", "metrics/mAP50-95(B)", 100, None),
             ("mAP50", "metrics/mAP50(B)", 100, None)]),
}


def load(name):
    recs = {}
    path = os.path.join(RES, name)
    if os.path.exists(path):
        for line in open(path, encoding="utf-8"):
            r = json.loads(line)
            recs[(r["task"], r["tag"].split("_")[2], r["engine"])] = r  # tag full_<task>_<scale>_<engine>[...]
    return recs


def signed(d, dec):
    """d with an explicit sign, but a plain 0 when it rounds to zero (no '-0.00')."""
    s = f"{d:+.{dec}f}"
    return f"{0:.{dec}f}" if float(s) == 0 else s


def pick(metrics, key):
    if key in metrics:
        return metrics[key]
    cands = [k for k in metrics if key.lower() in k.lower()]
    return metrics[cands[0]] if cands else None


def main():
    import glob
    recs = {}
    for path in sorted(glob.glob(os.path.join(RES, "task_val_sweep_*.jsonl"))):  # one file per driver
        recs.update(load(os.path.basename(path)))
    out = ["Accuracy sweep: ONNX Runtime fp32 (the official export) vs FPQ int8 (our engine), same Ultralytics "
           "validator, same preprocessing and settings for both engines. Delta = int8 - fp32.", ""]
    # Overview: the primary metric's int8 - fp32 change per kind and scale.
    out += ["### Overview: change from fp32 to int8 on each kind's main metric", "",
            "| Kind | Metric (data) | n | s | m | l | x |", "|---|---|---|---|---|---|---|"]
    for task, (title, note, mets) in SPEC.items():
        label, key, mul, _ = mets[0]
        cells = []
        for sc in "nsmlx":
            f, q = recs.get((task, sc, "ort")), recs.get((task, sc, "native"))
            fv = pick(f["results"], key) if f else None
            qv = pick(q["results"], key) if q else None
            if fv is None or qv is None:
                cells.append("-")
            else:
                cells.append(signed((qv - fv) * mul, 4 if mul == 1 else 2))
        out.append(f"| {title} | {label} ({note.split(',')[0].split(':')[0]}) | " + " | ".join(cells) + " |")
    out.append("")
    for task, (title, note, mets) in SPEC.items():
        rows = []
        for i, sc in enumerate("nsmlx"):
            f = recs.get((task, sc, "ort"))
            q = recs.get((task, sc, "native"))
            if not f and not q:
                continue
            cells = []
            for label, key, mul, docs in mets:
                fv = pick(f["results"], key) if f else None
                qv = pick(q["results"], key) if q else None
                d = (qv - fv) * mul if fv is not None and qv is not None else None
                fmt = "{:.3f}" if mul == 1 else "{:.1f}"
                cells += [fmt.format(fv * mul) if fv is not None else "-",
                          fmt.format(qv * mul) if qv is not None else "-",
                          signed(d, 4 if mul == 1 else 2) if d is not None else "-"]
                if docs:
                    cells.append(fmt.format(docs[i]))
            rows.append(f"| {sc} | " + " | ".join(cells) + " |")
        if not rows:
            continue
        head = "| Scale | " + " | ".join(f"{l} fp32 | {l} int8 | delta" + (" | docs" if docs else "")
                                         for l, _, _, docs in mets) + " |"
        ncol = 1 + sum(4 if docs else 3 for _, _, _, docs in mets)
        out += [f"### {title}", "", f"Data: {note}.", "", head, "|" + "---|" * ncol, *rows, ""]
    open(OUT, "w", encoding="utf-8").write("\n".join(out) + "\n")
    print("\n".join(out))
    missing = [(t, s, e) for t in SPEC for s in "nsmlx" for e in ("ort", "native") if (t, s, e) not in recs]
    print(f"\n{70 - len(missing)}/70 runs present; missing: {len(missing)}")


if __name__ == "__main__":
    main()
