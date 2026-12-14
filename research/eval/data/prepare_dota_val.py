"""Prepare DOTAv1 validation data for Ultralytics OBB evaluation: the 458 val images and their 1024x1024 crops.

Source: the archive Ultralytics' own DOTAv1.yaml downloads,
  https://github.com/ultralytics/assets/releases/download/v0.0.0/DOTAv1.zip (1,988,510,024 bytes)
It is a combined archive (images/{train,val,test}, labels/{train,val} in YOLO OBB format, labels/*_original in DOTA
format with the 'difficult' flag). It has to be downloaded whole; only the val members are extracted.

Output:
  datasets/DOTAv1/images/val/*.png            458 full-size val images (353 to 13,383 px per side)
  datasets/DOTAv1/labels/val/*.txt            YOLO OBB labels 'cls x1 y1 ... x4 y4' (normalized, difficult flag dropped)
  datasets/DOTAv1/labels/val_original/*.txt   original DOTA labels (pixel corners, class name, difficult)
  datasets/DOTAv1-split/images/val/*.jpg      1024x1024 crops, gap 200 (stride 824), single scale (rate 1.0): the
                                              defaults of ultralytics.data.split_dota.split_trainval
  datasets/DOTAv1-split/labels/val/*.txt      crop labels (objects kept at IoF >= 0.7, clipped to the crop)
  research/eval/data/dota-val.yaml            points at DOTAv1-split, val: images/val

The docs' OBB number (52.4 mAP50-95 for n) is on the DOTAv1 test split, multi-scale, scored by the DOTA server
after merging crop results; val crops scored by Ultralytics' own validator are a different measurement.

  toolchain/py/Scripts/python.exe -I research/eval/data/prepare_dota_val.py
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

os.environ.setdefault("YOLO_OFFLINE", "true")
os.environ.setdefault("YOLO_AUTOINSTALL", "false")

ROOT = Path(__file__).resolve().parents[3]
DATASETS = ROOT / "datasets"
DOTA = DATASETS / "DOTAv1"
SPLIT = DATASETS / "DOTAv1-split"
URL = "https://github.com/ultralytics/assets/releases/download/v0.0.0/DOTAv1.zip"
ZIP = DATASETS / "_downloads" / "dota" / "DOTAv1.zip"
ZIP_SIZE = 1_988_510_024
YAML_PATH = ROOT / "research" / "eval" / "data" / "dota-val.yaml"
KEEP = ("DOTAv1/images/val/", "DOTAv1/labels/val/", "DOTAv1/labels/val_original/")
CROP, GAP = 1024, 200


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


def extract_val() -> int:
    """Extract only the val members (validated relative paths) into datasets/DOTAv1."""
    n = 0
    with zipfile.ZipFile(ZIP) as z:
        for m in z.infolist():
            if m.is_dir() or not m.filename.startswith(KEEP):
                continue
            rel = Path(m.filename).relative_to("DOTAv1")
            if rel.is_absolute() or ".." in rel.parts:
                raise ValueError(f"unsafe member {m.filename}")
            out = DOTA / rel
            out.parent.mkdir(parents=True, exist_ok=True)
            with z.open(m) as src, open(out, "wb") as f:
                shutil.copyfileobj(src, f)
            n += 1
    return n


def count_rows(folder: Path) -> tuple[int, int, int]:
    """Return (files, rows, max rows per file) of the label files in folder."""
    files = rows = mx = 0
    for f in folder.glob("*.txt"):
        k = sum(1 for r in f.read_text(encoding="utf-8").splitlines() if r.strip())
        files, rows, mx = files + 1, rows + k, max(mx, k)
    return files, rows, mx


def main() -> int:
    from ultralytics.data.split_dota import split_images_and_labels
    from ultralytics.utils import ROOT as UROOT
    from ultralytics.utils import YAML

    if not (DOTA / "images" / "val").is_dir():  # the archive is only needed (and fetched) for extraction
        fetch(URL, ZIP, ZIP_SIZE)
        print("extracted", extract_val(), "files")
    if not (SPLIT / "images" / "val").is_dir():
        split_images_and_labels(str(DOTA), str(SPLIT), split="val", crop_sizes=(CROP,), gaps=(GAP,))
    names = YAML.load(UROOT / "cfg" / "datasets" / "DOTAv1.yaml")["names"]
    YAML_PATH.write_text(
        "\n".join(
            [
                "# DOTAv1 val, 15 classes, split into 1024x1024 crops (gap 200, rate 1.0) by",
                "# research/eval/data/prepare_dota_val.py with ultralytics.data.split_dota. Source: Ultralytics DOTAv1.zip.",
                "# Not the docs benchmark (DOTAv1 test, multi-scale, DOTA-server scoring of merged results).",
                f"path: {SPLIT.as_posix()}",
                "train: images/val  # placeholder: validation-only dataset, Ultralytics requires a train key",
                "val: images/val",
                "names:",
                *[f"  {i}: {n}" for i, n in names.items()],
                "",
            ]
        ),
        encoding="utf-8",
    )
    from PIL import Image

    Image.MAX_IMAGE_PIXELS = None
    sizes = []
    for p in (DOTA / "images" / "val").iterdir():
        with Image.open(p) as im:
            sizes.append(im.size)
    lf, lr, lmax = count_rows(DOTA / "labels" / "val")
    of, orows, _ = count_rows(DOTA / "labels" / "val_original")
    sf, sr, smax = count_rows(SPLIT / "labels" / "val")
    difficult = sum(
        r.split()[-1] == "1"
        for f in (DOTA / "labels" / "val_original").glob("*.txt")
        for r in f.read_text(encoding="utf-8").splitlines()
        if len(r.split()) >= 10
    )
    stats = {
        "val_images": len(sizes),
        "val_label_files": lf,
        "val_instances": lr,
        "val_instances_original_format": orows,
        "val_difficult_instances": difficult,
        "max_instances_per_image": lmax,
        "image_side_min_max": [min(min(s) for s in sizes), max(max(s) for s in sizes)],
        "crops": len(list((SPLIT / "images" / "val").glob("*.jpg"))),
        "crop_label_files": sf,
        "crop_instances": sr,
        "max_instances_per_crop": smax,
    }
    print(json.dumps(stats, indent=1))
    return 0 if stats["val_images"] == 458 and stats["crops"] > 0 else 1


if __name__ == "__main__":
    sys.exit(main())
