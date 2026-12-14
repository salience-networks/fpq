"""Prepare datasets/imagenetv2-mf: ImageNetV2 MatchedFrequency (10,000 images, 1000 ImageNet classes) as a
public stand-in for ImageNet val, laid out the way Ultralytics' classification validator reads it.

Why a substitute: Ultralytics' ImageNet.yaml runs data/scripts/get_imagenet.sh, which wgets
https://image-net.org/data/ILSVRC/2012/ILSVRC2012_img_val.tar (6.3 GB). image-net.org gives ILSVRC2012 downloads
only to logged-in users who accept its terms of access, so the official val set is not obtained here.

Source: ImageNetV2 (Recht, Roelofs, Schmidt, Shankar, ICML 2019), MatchedFrequency test set, from the location the
authors' repository (github.com/modestyachts/ImageNetV2) links to:
  https://huggingface.co/datasets/vaishaal/ImageNetV2/resolve/main/imagenetv2-matched-frequency.tar.gz
(1,264,079,360 bytes; despite the name it is a plain tar). It holds 1000 folders named 0..999 by standard ImageNet
class index, 10 images each. Image data are Flickr images, usable on the same terms as ImageNet (repository README).

Layout written:
  datasets/imagenetv2-mf/val/<wnid>/<image>.jpeg   10,000 images; folder i of the archive -> wnid of model class i
  datasets/imagenetv2-mf/train/<wnid>/              1000 empty folders plus one synthetic gray placeholder image,
                                                    only because check_cls_dataset() demands a non-empty train split
  datasets/imagenetv2-mf/README.txt
  research/eval/data/imagenetv2-mf-classmap.csv     index, archive folder, wnid, Ultralytics name, torchvision name

Class-order checks (all must hold): the yolo26n-cls.pt class list is 1000 wnids in sorted order; it equals the key
order of Ultralytics' ImageNet.yaml map; the ImageNet.yaml simple names agree, index by index, with torchvision's
ImageNet category list (the standard 0..999 index order that ImageNetV2's folder numbers follow).

  toolchain/py/Scripts/python.exe -I research/eval/data/prepare_imagenetv2.py
"""

from __future__ import annotations

import csv
import json
import os
import re
import shutil
import sys
import tarfile
import urllib.request
from pathlib import Path

os.environ.setdefault("YOLO_OFFLINE", "true")
os.environ.setdefault("YOLO_AUTOINSTALL", "false")

ROOT = Path(__file__).resolve().parents[3]
DATASETS = ROOT / "datasets"
DST = DATASETS / "imagenetv2-mf"
URL = "https://huggingface.co/datasets/vaishaal/ImageNetV2/resolve/main/imagenetv2-matched-frequency.tar.gz"
TAR = DATASETS / "_downloads" / "imagenetv2" / "imagenetv2-matched-frequency.tar.gz"
TAR_SIZE = 1_264_079_360
TOP = "imagenetv2-matched-frequency-format-val"
CLASSMAP = ROOT / "research" / "eval" / "data" / "imagenetv2-mf-classmap.csv"
MODEL = ROOT / "models" / "yolo26n-cls.pt"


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


def norm(s: str) -> str:
    """Normalize a class name for loose comparison across naming conventions."""
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()


def class_order_checks() -> tuple[list[str], dict[str, str], list[str], dict]:
    """Return model wnids, the ImageNet.yaml map, torchvision categories, and the check results."""
    import torch
    from torchvision.models._meta import _IMAGENET_CATEGORIES as TV

    from ultralytics import YOLO
    from ultralytics.utils import ROOT as UROOT
    from ultralytics.utils import YAML

    raw = torch.load(MODEL, map_location="cpu", weights_only=False)["model"].names  # trusted local checkpoint
    wnids = [raw[i] for i in range(len(raw))]  # the checkpoint stores wnids
    shown = YOLO(str(MODEL)).names  # Ultralytics maps them to ImageNet.yaml simple names on load
    imap = YAML.load(UROOT / "cfg" / "datasets" / "ImageNet.yaml")["map"]
    exact = sum(norm(imap[w]) == norm(t) for w, t in zip(wnids, TV))
    loose = sum(  # word overlap catches 'crane_(bird)' vs 'crane', 'tabby' vs 'tabby cat'
        bool(set(norm(imap[w]).split()) & set(norm(t).split())) for w, t in zip(wnids, TV)
    )
    shifted = sum(norm(imap[w]) == norm(t) for w, t in zip(wnids, TV[1:] + TV[:1]))
    checks = {
        "model_classes": len(wnids),
        "model_wnids_sorted": wnids == sorted(wnids),
        "model_order_equals_ImageNet_yaml_map": wnids == list(imap),
        "loaded_names_equal_map_names": all(shown[i] == imap[w] for i, w in enumerate(wnids)),
        "ImageNet_yaml_names_unique": len(set(imap.values())) == len(imap),
        "torchvision_name_exact_matches": exact,
        "torchvision_name_word_overlap_matches": loose,
        "torchvision_exact_matches_if_shifted_by_one": shifted,
    }
    return wnids, imap, list(TV), checks


def extract(wnids: list[str]) -> dict[str, int]:
    """Extract the archive into val/<wnid>/ with validated member names; return images per wnid."""
    counts = {w: 0 for w in wnids}
    pat = re.compile(rf"^{TOP}/(\d{{1,3}})/([A-Za-z0-9_.-]+\.(?:jpe?g|png))$", re.IGNORECASE)
    with tarfile.open(TAR, "r:*") as tf:
        for m in tf:
            if m.isdir():
                continue
            hit = pat.match(m.name)
            if not m.isfile() or not hit or int(hit.group(1)) >= len(wnids):
                raise ValueError(f"unexpected archive member {m.name!r}")
            w = wnids[int(hit.group(1))]
            out = DST / "val" / w / hit.group(2)
            out.parent.mkdir(parents=True, exist_ok=True)
            with tf.extractfile(m) as src, open(out, "wb") as f:
                shutil.copyfileobj(src, f)
            counts[w] += 1
    return counts


def main() -> int:
    from PIL import Image

    wnids, imap, tv, checks = class_order_checks()
    ok = (checks["model_classes"] == 1000 and checks["model_wnids_sorted"]
          and checks["model_order_equals_ImageNet_yaml_map"] and checks["ImageNet_yaml_names_unique"]
          and checks["loaded_names_equal_map_names"]
          and checks["torchvision_name_word_overlap_matches"] >= 950)
    if not ok:
        print(json.dumps(checks, indent=1))
        raise SystemExit("class-order checks failed; not building the dataset")
    if not (DST / "val").is_dir():  # the archive is only needed (and fetched) for extraction
        fetch(URL, TAR, TAR_SIZE)
        counts = extract(wnids)
    else:
        counts = {w: len(list((DST / "val" / w).glob("*"))) for w in wnids}
    for w in wnids:
        (DST / "train" / w).mkdir(parents=True, exist_ok=True)
    placeholder = DST / "train" / wnids[0] / "_placeholder_not_training_data.png"
    if not placeholder.is_file():
        Image.new("RGB", (32, 32), (128, 128, 128)).save(placeholder)

    with open(CLASSMAP, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["index", "imagenetv2_folder", "wnid", "ultralytics_name", "torchvision_name", "images"])
        for i, wn in enumerate(wnids):
            w.writerow([i, str(i), wn, imap[wn], tv[i], counts[wn]])
    (DST / "README.txt").write_text(
        "ImageNetV2 MatchedFrequency (Recht et al., ICML 2019), 10,000 images, 10 per ImageNet-1k class.\n"
        "Public stand-in for the ImageNet val set (which needs an image-net.org account). Built by\n"
        "research/eval/data/prepare_imagenetv2.py from the authors' archive (huggingface.co/datasets/vaishaal/ImageNetV2).\n"
        "val/<wnid>/: archive folder i -> wnid of class i of models/yolo26n-cls.pt (sorted wnids, standard order).\n"
        "train/: 1000 empty folders + one synthetic gray PNG. Ultralytics' check_cls_dataset() requires a non-empty\n"
        "train split; it is NOT training data and must not be used for training.\n"
        "Use: YOLO('models/yolo26n-cls.pt').val(data='datasets/imagenetv2-mf', split='val', imgsz=224).\n"
        "Accuracy on ImageNetV2-MF is typically several points below ImageNet val for the same model;\n"
        "do not compare it directly with ImageNet-val numbers.\n",
        encoding="utf-8",
    )
    checks.update(
        val_images=sum(counts.values()),
        classes_with_10_images=sum(c == 10 for c in counts.values()),
        min_per_class=min(counts.values()),
        max_per_class=max(counts.values()),
    )
    print(json.dumps(checks, indent=1))
    return 0 if checks["val_images"] == 10000 and checks["classes_with_10_images"] == 1000 else 1


if __name__ == "__main__":
    sys.exit(main())
