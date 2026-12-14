"""Prepare datasets/coco-pose: COCO val2017 person keypoints for Ultralytics, with hard-linked images.

Source: the labels archive Ultralytics' own coco-pose.yaml downloads,
  https://github.com/ultralytics/assets/releases/download/v0.0.0/coco2017labels-pose.zip (39,493,254 bytes)
which holds YOLO keypoint labels for train2017/val2017, the image lists and the official
annotations/person_keypoints_val2017.json. Only the val2017 members are extracted; the COCO train images that
coco-pose.yaml would also download (19 GB) are not needed and not downloaded.

Output:
  datasets/coco-pose/images/val2017/*.jpg   hard links to datasets/coco/images/val2017 (the 2346 listed images)
  datasets/coco-pose/labels/val2017/*.txt   'cls cx cy w h' + 17 x (x y visibility), normalized
  datasets/coco-pose/annotations/person_keypoints_val2017.json   official COCO keypoint annotations
  datasets/coco-pose/val2017.txt            2346 images (Ultralytics' list: val images with labeled persons)
  datasets/coco-pose/val2017_yololabels.txt same list under a name that turns the COCO-JSON scoring off
  research/eval/data/coco-pose-val.yaml, research/eval/data/coco-pose-val-yololabels.yaml

  toolchain/py/Scripts/python.exe -I research/eval/data/prepare_coco_pose.py
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import urllib.request
import zipfile
from collections import Counter
from pathlib import Path

os.environ.setdefault("YOLO_OFFLINE", "true")
os.environ.setdefault("YOLO_AUTOINSTALL", "false")

ROOT = Path(__file__).resolve().parents[3]
DATASETS = ROOT / "datasets"
COCO = DATASETS / "coco"
DST = DATASETS / "coco-pose"
URL = "https://github.com/ultralytics/assets/releases/download/v0.0.0/coco2017labels-pose.zip"
ZIP = DATASETS / "_downloads" / "coco-pose" / "coco2017labels-pose.zip"
ZIP_SIZE = 39_493_254
YAML_DIR = ROOT / "research" / "eval" / "data"
KEEP = ("coco-pose/labels/val2017/", "coco-pose/val2017.txt", "coco-pose/annotations/person_keypoints_val2017.json")


def hardlink(src: Path, dst: Path) -> bool:
    """Create dst as a hard link to src. Return False if dst already is that link; raise if dst is another file."""
    if dst.exists():
        if os.path.samefile(src, dst):
            return False
        raise FileExistsError(f"{dst} exists and is not a hard link to {src}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    os.link(src, dst)
    return True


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


def extract_val(zip_path: Path) -> int:
    """Extract only the val2017 members (validated relative paths) from the labels archive into DST."""
    n = 0
    with zipfile.ZipFile(zip_path) as z:
        for m in z.infolist():
            name = m.filename
            if m.is_dir() or not name.startswith(KEEP):
                continue
            rel = Path(name).relative_to("coco-pose")
            if rel.is_absolute() or ".." in rel.parts:
                raise ValueError(f"unsafe member {name}")
            out = DST / rel
            out.parent.mkdir(parents=True, exist_ok=True)
            with z.open(m) as src, open(out, "wb") as f:
                shutil.copyfileobj(src, f)
            n += 1
    return n


def write_yaml(path: Path, val_list: str, note: str) -> None:
    """Write an Ultralytics pose data YAML (same keypoint metadata as Ultralytics' coco-pose.yaml)."""
    from ultralytics.utils import ROOT as UROOT
    from ultralytics.utils import YAML

    ref = YAML.load(UROOT / "cfg" / "datasets" / "coco-pose.yaml")
    lines = [
        "# COCO val2017 person keypoints, 17 keypoints (built by research/eval/data/prepare_coco_pose.py)",
        "# Labels: Ultralytics coco2017labels-pose.zip (val2017 part). Images: hard links to datasets/coco/images/val2017.",
        f"# {note}",
        f"path: {DST.as_posix()}",
        f"train: {val_list}  # placeholder: validation-only dataset, Ultralytics requires a train key",
        f"val: {val_list}",
        f"kpt_shape: {ref['kpt_shape']}",
        f"flip_idx: {ref['flip_idx']}",
        "names:",
        "  0: person",
        "kpt_names:",
        "  0:",
        *[f"    - {k}" for k in ref["kpt_names"][0]],
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    if not (DST / "val2017.txt").is_file():  # the archive is only needed (and fetched) for extraction
        fetch(URL, ZIP, ZIP_SIZE)
        print("extracted", extract_val(ZIP), "files")
    lst = (DST / "val2017.txt").read_text(encoding="utf-8").split()
    names = [Path(x).name for x in lst]
    linked = sum(hardlink(COCO / "images" / "val2017" / n, DST / "images" / "val2017" / n) for n in names)
    (DST / "val2017_yololabels.txt").write_text("".join(f"{x}\n" for x in lst), encoding="utf-8")
    write_yaml(YAML_DIR / "coco-pose-val.yaml", "val2017.txt",
               "List named val2017.txt + annotations/person_keypoints_val2017.json: scored against the official COCO JSON.")
    write_yaml(YAML_DIR / "coco-pose-val-yololabels.yaml", "val2017_yololabels.txt",
               "List not named val2017.txt: scored against the YOLO keypoint labels (label check, no COCO JSON).")

    stats = Counter()
    for f in sorted((DST / "labels" / "val2017").glob("*.txt")):
        stats["label_files"] += 1
        for r in f.read_text(encoding="utf-8").splitlines():
            v = r.split()
            if not v:
                continue
            stats["persons"] += 1
            vals = [float(x) for x in v[1:]]
            ok = len(v) == 5 + 17 * 3 and v[0] == "0" and all(-1e-6 <= x <= 1 + 1e-6 for x in vals[:4])
            stats["bad_rows"] += not ok
            stats["labeled_keypoints"] += sum(1 for x in vals[4 + 2 :: 3] if x > 0)
    labels = {f.stem for f in (DST / "labels" / "val2017").glob("*.txt")}
    stats["listed_images"] = len(names)
    stats["listed_without_label"] = sum(Path(n).stem not in labels for n in names)
    stats["new_hard_links"] = linked
    kp = json.loads((DST / "annotations" / "person_keypoints_val2017.json").read_text(encoding="utf-8"))
    stats["json_persons_with_keypoints"] = sum(a["num_keypoints"] > 0 and not a["iscrowd"] for a in kp["annotations"])
    stats["json_images_with_keypoints"] = len({a["image_id"] for a in kp["annotations"] if a["num_keypoints"] > 0})
    print(json.dumps(stats, indent=1))
    return 0 if stats["bad_rows"] == 0 and stats["listed_without_label"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
