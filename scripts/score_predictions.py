"""Rescore COCO val2017 detection predictions (the release asset or your own runs) with the official COCO metric.

Scoring is the one the Ultralytics validator runs on COCO (faster-coco-eval, bbox, all 5,000 val2017 images), so
the result reproduces the map50_95 / map50 recorded in research/results/map.jsonl and in the asset's MANIFEST.csv.

    python scripts/score_predictions.py fpq-coco-predictions-v1.0.0.zip              # every run in the asset
    python scripts/score_predictions.py fpq-coco-predictions-v1.0.0.zip r18sparse e2e_fp32_torch
    python scripts/score_predictions.py research/results/runs/<tag>/predictions.json  # one file

Needs datasets/coco/annotations/instances_val2017.json (docs/GUIDE.md, "Data") and faster-coco-eval.
"""
import argparse
import csv
import io
import json
import os
import sys
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ANNO = os.path.join(ROOT, "datasets", "coco", "annotations", "instances_val2017.json")


def score(coco, preds: list) -> tuple:
    from faster_coco_eval import COCOeval_faster
    res = coco.loadRes([dict(p) for p in preds])
    ev = COCOeval_faster(coco, res, iouType="bbox", print_function=lambda *a, **k: None)
    ev.params.imgIds = coco.getImgIds()
    ev.evaluate()
    ev.accumulate()
    ev.summarize()
    return ev.stats_as_dict["AP_all"], ev.stats_as_dict["AP_50"]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("source", help="the asset zip, or one predictions JSON file")
    ap.add_argument("tags", nargs="*", help="runs to score from the zip (default: all)")
    ap.add_argument("--anno", default=ANNO, help="COCO val2017 instances annotations")
    a = ap.parse_args()
    from faster_coco_eval import COCO
    coco = COCO(a.anno)
    if len(coco.getImgIds()) != 5000:
        print(f"warning: {a.anno} has {len(coco.getImgIds())} images, not the 5,000 of val2017")
    runs, manifest = [], {}
    if a.source.endswith(".zip"):
        z = zipfile.ZipFile(a.source)
        for row in csv.DictReader(io.StringIO(z.read("MANIFEST.csv").decode("utf-8"))):
            manifest[row["tag"]] = row
        for tag in a.tags or list(manifest):
            runs.append((tag, lambda t=tag: json.loads(z.read(f"predictions/{t}.json"))))
    else:
        runs.append((os.path.basename(os.path.dirname(os.path.abspath(a.source))),
                     lambda: json.load(open(a.source, encoding="utf-8"))))
    worst = 0.0
    print(f"{'run':36s} {'mAP50-95':>9s} {'mAP50':>8s}  recorded")
    for tag, load in runs:
        m, m50 = score(coco, load())
        rec = manifest.get(tag, {}).get("map50_95", "")
        if rec:
            worst = max(worst, abs(m - float(rec)))
        print(f"{tag:36s} {m:9.5f} {m50:8.5f}  {rec}", flush=True)
    if manifest:
        print(f"largest difference from the recorded mAP50-95: {worst:.1e}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
