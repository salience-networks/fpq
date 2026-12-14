"""Prepare datasets/coco-seg: COCO val2017 instance-segmentation labels for Ultralytics, with hard-linked images.

Source (already on disk, no download): datasets/coco/annotations/instances_val2017.json, the official COCO 2017
instance annotations (polygons for ordinary objects, RLE only for iscrowd=1 objects, which YOLO labels skip).

Output:
  datasets/coco-seg/images/val2017/*.jpg   NTFS hard links to datasets/coco/images/val2017 (no extra disk space)
  datasets/coco-seg/labels/val2017/*.txt   'cls x1 y1 x2 y2 ...' normalized polygons, written by Ultralytics'
                                           convert_coco(use_segments=True, cls91to80=True); one line per non-crowd
                                           instance, multi-part objects joined into one polygon
  datasets/coco-seg/annotations/instances_val2017.json  hard link; with a list named val2017.txt it makes Ultralytics
                                           score boxes and masks against the official COCO annotations (as the docs do)
  datasets/coco-seg/val2017.txt            all 5000 images, same order as datasets/coco/val2017.txt
  datasets/coco-seg/val2017_yololabels.txt the same list under a name that turns the COCO-JSON path off, so the
                                           metrics come from the converted polygon labels (label check)
  research/eval/data/coco-seg-val.yaml, research/eval/data/coco-seg-val-yololabels.yaml

datasets/coco/labels (box-only labels) and datasets/coco/images are never modified.

  toolchain/py/Scripts/python.exe -I research/eval/data/prepare_coco_seg.py
"""

from __future__ import annotations

import json
import os
import sys
from collections import Counter
from pathlib import Path

os.environ.setdefault("YOLO_OFFLINE", "true")  # no telemetry or online checks from this process
os.environ.setdefault("YOLO_AUTOINSTALL", "false")  # never pip-install anything

ROOT = Path(__file__).resolve().parents[3]
DATASETS = ROOT / "datasets"
COCO = DATASETS / "coco"
DST = DATASETS / "coco-seg"
STAGING = DATASETS / "_staging" / "coco-seg-annotations"
ANN = COCO / "annotations" / "instances_val2017.json"
YAML_DIR = ROOT / "research" / "eval" / "data"


def hardlink(src: Path, dst: Path) -> bool:
    """Create dst as a hard link to src. Return False if dst already is that link; raise if dst is another file."""
    if dst.exists():
        if os.path.samefile(src, dst):
            return False
        raise FileExistsError(f"{dst} exists and is not a hard link to {src}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    os.link(src, dst)
    return True


def convert_labels() -> None:
    """Run Ultralytics' COCO converter on instances_val2017.json only (staged alone so no other JSON is picked up)."""
    from ultralytics.data.converter import convert_coco

    if DST.exists():
        raise FileExistsError(f"{DST} exists but has no complete labels; move it away and rerun")
    hardlink(ANN, STAGING / ANN.name)
    try:
        convert_coco(labels_dir=str(STAGING), save_dir=str(DST), use_segments=True, use_keypoints=False, cls91to80=True)
    finally:
        (STAGING / ANN.name).unlink()
        STAGING.rmdir()
        if not any(STAGING.parent.iterdir()):
            STAGING.parent.rmdir()
    if not (DST / "labels" / "val2017").is_dir():
        raise RuntimeError("convert_coco did not write labels/val2017 (save_dir was incremented?)")


def check_labels(images: list[str]) -> dict:
    """Validate the polygon labels and compare their classes and extents with the existing box-only COCO labels."""
    seg_dir, box_dir = DST / "labels" / "val2017", COCO / "labels" / "val2017"
    files = sorted(seg_dir.glob("*.txt"))
    stats = Counter()
    ious = []
    for f in files:
        rows = [r.split() for r in f.read_text(encoding="utf-8").splitlines() if r.strip()]
        for r in rows:
            vals = [float(x) for x in r[1:]]
            ok = len(r) >= 7 and len(vals) % 2 == 0 and all(-1e-6 <= v <= 1 + 1e-6 for v in vals) and 0 <= int(r[0]) < 80
            stats["instances"] += 1
            stats["bad_rows"] += not ok
        bf = box_dir / f.name
        if not bf.is_file():
            stats["no_box_label"] += 1
            continue
        brows = [r.split() for r in bf.read_text(encoding="utf-8").splitlines() if r.strip()]
        if [r[0] for r in rows] == [r[0] for r in brows]:
            stats["images_same_class_sequence"] += 1
            for r, b in zip(rows, brows):  # polygon extent vs the COCO box of the same instance
                xy = [float(x) for x in r[1:]]
                xs, ys = xy[0::2], xy[1::2]
                cx, cy, w, h = (float(x) for x in b[1:5])
                bx1, by1, bx2, by2 = cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2
                px1, py1, px2, py2 = min(xs), min(ys), max(xs), max(ys)
                iw = max(0.0, min(bx2, px2) - max(bx1, px1))
                ih = max(0.0, min(by2, py2) - max(by1, py1))
                inter = iw * ih
                union = (bx2 - bx1) * (by2 - by1) + (px2 - px1) * (py2 - py1) - inter
                ious.append(inter / union if union > 0 else 0.0)
        elif Counter(r[0] for r in rows) == Counter(r[0] for r in brows):
            stats["images_same_class_multiset"] += 1
        else:
            stats["images_class_mismatch"] += 1
    ious.sort()
    n = len(ious)
    stats = dict(stats)
    stats.update(
        label_files=len(files),
        images=len(images),
        background_images=len(images) - len(files),
        box_vs_polygon_extent_iou={
            "n": n,
            "median": round(ious[n // 2], 4) if n else None,
            "p05": round(ious[int(0.05 * n)], 4) if n else None,
            "share_ge_0.9": round(sum(i >= 0.9 for i in ious) / n, 4) if n else None,
        },
    )
    return stats


def write_yaml(path: Path, val_list: str, note: str, names: dict) -> None:
    """Write an Ultralytics data YAML for the hard-linked COCO-seg folder."""
    lines = [
        "# COCO val2017 instance segmentation, 80 classes (built by research/eval/data/prepare_coco_seg.py)",
        "# Labels: Ultralytics polygons from datasets/coco/annotations/instances_val2017.json (convert_coco).",
        "# Images: NTFS hard links to datasets/coco/images/val2017 (5000 images, 48 without objects).",
        f"# {note}",
        f"path: {DST.as_posix()}",
        f"train: {val_list}  # placeholder: validation-only dataset, Ultralytics requires a train key",
        f"val: {val_list}",
        "names:",
        *[f"  {i}: {n}" for i, n in names.items()],
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    from ultralytics.utils import ROOT as UROOT
    from ultralytics.utils import YAML

    images = [Path(x).name for x in (COCO / "val2017.txt").read_text(encoding="utf-8").split()]
    assert len(images) == 5000, len(images)
    if not (DST / "labels" / "val2017").is_dir():
        convert_labels()
    linked = sum(hardlink(COCO / "images" / "val2017" / n, DST / "images" / "val2017" / n) for n in images)
    hardlink(ANN, DST / "annotations" / ANN.name)
    lst = "".join(f"./images/val2017/{n}\n" for n in images)
    (DST / "val2017.txt").write_text(lst, encoding="utf-8")
    (DST / "val2017_yololabels.txt").write_text(lst, encoding="utf-8")

    names = YAML.load(UROOT / "cfg" / "datasets" / "coco.yaml")["names"]
    write_yaml(
        YAML_DIR / "coco-seg-val.yaml",
        "val2017.txt",
        "List named val2017.txt + annotations/instances_val2017.json: scored against the official COCO JSON (docs path).",
        names,
    )
    write_yaml(
        YAML_DIR / "coco-seg-val-yololabels.yaml",
        "val2017_yololabels.txt",
        "List not named val2017.txt: scored against the converted polygon labels (label check, no COCO JSON).",
        names,
    )
    stats = check_labels(images)
    stats["new_hard_links"] = linked
    d = json.loads(ANN.read_text(encoding="utf-8"))
    stats["json_noncrowd_instances"] = sum(not a.get("iscrowd") for a in d["annotations"])
    print(json.dumps(stats, indent=1))
    return 0 if stats.get("bad_rows", 0) == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
