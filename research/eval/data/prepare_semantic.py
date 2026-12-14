"""Prepare semantic-segmentation evaluation data: the public cityscapes8 sample and a street-scene fidelity set.

Cityscapes itself (the docs benchmark: val, 500 images, 1024x2048, 19 classes) needs a registered account at
cityscapes-dataset.com and is not obtained here. Two substitutes are prepared instead:

1. cityscapes8 (smoke test with ground truth). Source: the archive Ultralytics' cityscapes8.yaml (the semantic
   TASK2DATA default) downloads, https://github.com/ultralytics/assets/releases/download/v0.0.0/cityscapes8.zip
   (17,548,180 bytes): 4 train + 4 val Cityscapes images (aachen) at 1024x2048 with labelId masks.
   Output: datasets/cityscapes8/{images,masks}/{train,val}, research/eval/data/cityscapes8-val.yaml.

2. street-fidelity (no ground truth): 200 COCO val2017 street scenes cropped to the Cityscapes aspect (H:W = 1:2),
   for comparing int8 against fp32 class maps. Selection, deterministic, from landscape images using the COCO
   annotations, filled in tier order and by COCO image id within a tier:
     tier 1: at least one car, one traffic light and one person (only 58 images in val2017 qualify);
     tier 2: any vehicle (car, motorcycle, bus, truck) plus street furniture (traffic light, stop sign, fire hydrant,
             parking meter);
     tier 3: car and person, with vehicle boxes covering at least 5% of the image.
   The crop keeps the full width (or full height for images wider than 2:1) and slides to keep the most box area
   of street objects (the classes above plus bicycles and persons); images whose crop keeps less than 70% of that
   area are skipped. Crops are saved losslessly (PNG) at native resolution (mostly 640x320), not upscaled; run them
   at imgsz 1024 or 2048 with rect=True to get 512x1024 or 1024x2048 inputs without padding.
   Output: datasets/street-fidelity/images/*.png, datasets/street-fidelity/sources.csv,
   research/eval/data/street-fidelity-200.txt (paths relative to the repository root, one per line).

  toolchain/py/Scripts/python.exe -I research/eval/data/prepare_semantic.py
"""

from __future__ import annotations

import csv
import json
import os
import shutil
import sys
import urllib.request
import zipfile
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("YOLO_OFFLINE", "true")
os.environ.setdefault("YOLO_AUTOINSTALL", "false")

ROOT = Path(__file__).resolve().parents[3]
DATASETS = ROOT / "datasets"
URL = "https://github.com/ultralytics/assets/releases/download/v0.0.0/cityscapes8.zip"
ZIP = DATASETS / "_downloads" / "cityscapes8" / "cityscapes8.zip"
ZIP_SIZE = 17_548_180
CS8 = DATASETS / "cityscapes8"
FID = DATASETS / "street-fidelity"
COCO = DATASETS / "coco"
YAML_DIR = ROOT / "research" / "eval" / "data"
N_FIDELITY = 200
MIN_KEEP = 0.70
STREET = {1: "person", 2: "bicycle", 3: "car", 4: "motorcycle", 6: "bus", 8: "truck", 10: "traffic light",
          11: "fire hydrant", 13: "stop sign", 14: "parking meter"}  # COCO category ids
VEHICLES = {3, 4, 6, 8}
FURNITURE = {10, 11, 13, 14}


def tier(cats: set[int], vehicle_area_share: float) -> int | None:
    """Return the selection tier (1 best) of an image from its COCO category ids, or None if not a street scene."""
    if {1, 3, 10} <= cats:
        return 1
    if cats & VEHICLES and cats & FURNITURE:
        return 2
    if {1, 3} <= cats and vehicle_area_share >= 0.05:
        return 3
    return None


def fetch(url: str, dst: Path, size: int) -> None:
    """Download url to dst unless a file of the expected size is already there."""
    if dst.is_file() and dst.stat().st_size == size:
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    part = dst.with_name(dst.name + ".part")
    with urllib.request.urlopen(url) as r, open(part, "wb") as f:
        shutil.copyfileobj(r, f, 1 << 20)
    if part.stat().st_size != size:
        raise RuntimeError(f"{url}: got {part.stat().st_size} bytes, expected {size}")
    part.replace(dst)


def prepare_cityscapes8() -> dict:
    """Extract cityscapes8 (validated relative paths) and write its data YAML with an absolute path."""
    from ultralytics.utils import ROOT as UROOT

    if not (CS8 / "masks" / "val").is_dir():  # the archive is only needed (and fetched) for extraction
        fetch(URL, ZIP, ZIP_SIZE)
        with zipfile.ZipFile(ZIP) as z:
            for m in z.infolist():
                rel = Path(m.filename).relative_to("cityscapes8")
                if rel.is_absolute() or ".." in rel.parts:
                    raise ValueError(f"unsafe member {m.filename}")
                if m.is_dir():
                    continue
                out = CS8 / rel
                out.parent.mkdir(parents=True, exist_ok=True)
                with z.open(m) as src, open(out, "wb") as f:
                    shutil.copyfileobj(src, f)
    text = (UROOT / "cfg" / "datasets" / "cityscapes8.yaml").read_text(encoding="utf-8")
    out = [
        "# cityscapes8: 4 train + 4 val Cityscapes images (1024x2048) with labelId masks, 19 train classes.",
        "# Built by research/eval/data/prepare_semantic.py from Ultralytics' cityscapes8.zip; a pipeline smoke test,",
        "# not a benchmark (the docs mIoU is on the 500-image Cityscapes val split, which needs registration).",
        "# All 8 images are aachen_* frames, i.e. from the Cityscapes TRAIN split (val is frankfurt/lindau/munster):",
        "# the 'val' images are likely in the model's training data.",
    ]
    for line in text.splitlines():
        if line.startswith("#") and not line.startswith("# Map source"):
            continue
        if line.startswith("path:"):
            line = f"path: {CS8.as_posix()}"
        if line.startswith("download:"):
            break
        out.append(line)
    (YAML_DIR / "cityscapes8-val.yaml").write_text("\n".join(out).rstrip() + "\n", encoding="utf-8")
    return {
        "cityscapes8_val_images": len(list((CS8 / "images" / "val").iterdir())),
        "cityscapes8_val_masks": len(list((CS8 / "masks" / "val").iterdir())),
        "cityscapes8_train_images": len(list((CS8 / "images" / "train").iterdir())),
    }


def best_crop(w: int, h: int, boxes: list[list[float]]) -> tuple[int, int, int, int, float]:
    """Return the 1:2 (H:W) crop (x0, y0, cw, ch) that keeps the most box area, and the kept share."""
    if 2 * h <= w:  # wider than 2:1: keep full height, slide horizontally
        ch, cw = h, 2 * h
        offsets = [(x, 0) for x in range(0, w - cw + 1, 4)] or [(0, 0)]
    else:  # keep full width, slide vertically
        cw, ch = w, w // 2
        offsets = [(0, y) for y in range(0, h - ch + 1, 4)] or [(0, 0)]
        if offsets[-1][1] != h - ch:
            offsets.append((0, h - ch))
    total = sum(bw * bh for _, _, bw, bh in boxes) or 1.0
    best = None
    for x0, y0 in offsets:
        kept = 0.0
        for bx, by, bw, bh in boxes:
            iw = max(0.0, min(bx + bw, x0 + cw) - max(bx, x0))
            ih = max(0.0, min(by + bh, y0 + ch) - max(by, y0))
            kept += iw * ih
        if best is None or kept > best[4] * total + 1e-9:
            best = (x0, y0, cw, ch, kept / total)
    return best


def prepare_fidelity() -> dict:
    """Select and crop the street-scene fidelity images from COCO val2017."""
    from PIL import Image

    d = json.loads((COCO / "annotations" / "instances_val2017.json").read_text(encoding="utf-8"))
    imgs = {im["id"]: im for im in d["images"]}
    anns = defaultdict(list)
    for a in d["annotations"]:
        if a["category_id"] in STREET:
            anns[a["image_id"]].append(a)
    cand, skipped_crop = [], 0
    for iid in sorted(anns):
        im, a = imgs[iid], anns[iid]
        cats = {x["category_id"] for x in a}
        veh_share = sum(x["bbox"][2] * x["bbox"][3] for x in a if x["category_id"] in VEHICLES) / (
            im["width"] * im["height"]
        )
        t = tier(cats, veh_share)
        if t is None or im["width"] < im["height"]:
            continue
        x0, y0, cw, ch, keep = best_crop(im["width"], im["height"], [x["bbox"] for x in a])
        if keep < MIN_KEEP:
            skipped_crop += 1
            continue
        cand.append((t, iid, im, a, (x0, y0, cw, ch, keep)))
    cand.sort(key=lambda c: (c[0], c[1]))
    sel = cand[:N_FIDELITY]
    (FID / "images").mkdir(parents=True, exist_ok=True)
    rows, paths = [], []
    for t, iid, im, a, (x0, y0, cw, ch, keep) in sel:
        out = FID / "images" / f"{iid:012d}_crop.png"
        if not out.is_file():
            with Image.open(COCO / "images" / "val2017" / im["file_name"]) as src:
                src.convert("RGB").crop((x0, y0, x0 + cw, y0 + ch)).save(out)
        count = lambda c: sum(x["category_id"] == c for x in a)  # noqa: E731
        rows.append({"file": out.name, "tier": t, "coco_id": iid, "coco_file": im["file_name"], "orig_w": im["width"],
                     "orig_h": im["height"], "crop_x0": x0, "crop_y0": y0, "crop_w": cw, "crop_h": ch,
                     "street_area_kept": round(keep, 3), "cars": count(3), "persons": count(1),
                     "traffic_lights": count(10), "buses": count(6), "trucks": count(8)})
        paths.append(out.relative_to(ROOT).as_posix())  # repository-relative
    with open(FID / "sources.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    lst = "".join(f"{p}\n" for p in paths)
    (FID / "street-fidelity-200.txt").write_text(lst, encoding="utf-8")
    (YAML_DIR / "street-fidelity-200.txt").write_text(lst, encoding="utf-8")
    sizes, tiers = defaultdict(int), defaultdict(int)
    for r in rows:
        sizes[f"{r['crop_w']}x{r['crop_h']}"] += 1
        tiers[r["tier"]] += 1
    stale = [p for p in (FID / "images").glob("*.png") if p.as_posix() not in set(paths)]
    for p in stale:  # crops left by an earlier selection rule
        p.unlink()
    return {"fidelity_candidates": len(cand), "fidelity_skipped_low_keep": skipped_crop, "fidelity_selected": len(sel),
            "fidelity_per_tier": dict(tiers), "fidelity_crop_sizes": dict(sizes), "fidelity_removed_stale": len(stale),
            "fidelity_mean_area_kept": round(sum(r["street_area_kept"] for r in rows) / len(rows), 3),
            "fidelity_cars_persons_lights": [sum(r[k] for r in rows) for k in ("cars", "persons", "traffic_lights")]}


def main() -> int:
    stats = prepare_cityscapes8()
    stats.update(prepare_fidelity())
    print(json.dumps(stats, indent=1))
    return 0 if stats["fidelity_selected"] == N_FIDELITY and stats["cityscapes8_val_masks"] == 4 else 1


if __name__ == "__main__":
    sys.exit(main())
