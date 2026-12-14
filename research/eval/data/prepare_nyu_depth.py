"""Prepare datasets/nyu-depth-png: the NYU Depth V2 Eigen test split (654 images) for Ultralytics depth validation.

Source: the archive Ultralytics' own nyu-depth.yaml downloads,
  https://github.com/ultralytics/assets/releases/download/v0.0.0/nyu-depth-png.zip (441,534,962 bytes)
It holds images/{train,val} (RGB) and depth/{train,val} (uint16 PNG, millimetres, depth_scale 1000). The val split is
the 654-image Eigen test split. The archive is combined, so it is downloaded whole, but only the val members are
extracted (the 795 train images are not kept).

Output:
  datasets/nyu-depth-png/images/val/*   654 RGB images
  datasets/nyu-depth-png/depth/val/*    654 uint16 depth PNGs (Ultralytics swaps /images/ -> /depth/)
  research/eval/data/nyu-depth-val.yaml (same keys as Ultralytics' nyu-depth.yaml: nc 1, depth_scale 1000, no
  max_depth, so DepthMetrics uses its default 0.001-100 m valid range and per-image median alignment)

  toolchain/py/Scripts/python.exe -I research/eval/data/prepare_nyu_depth.py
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
DST = DATASETS / "nyu-depth-png"
URL = "https://github.com/ultralytics/assets/releases/download/v0.0.0/nyu-depth-png.zip"
ZIP = DATASETS / "_downloads" / "nyu-depth" / "nyu-depth-png.zip"
ZIP_SIZE = 441_534_962
YAML_PATH = ROOT / "research" / "eval" / "data" / "nyu-depth-val.yaml"
KEEP = ("nyu-depth-png/images/val/", "nyu-depth-png/depth/val/")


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
    """Extract only images/val and depth/val (validated relative paths) into DST."""
    n = 0
    with zipfile.ZipFile(zip_path) as z:
        for m in z.infolist():
            if m.is_dir() or not m.filename.startswith(KEEP):
                continue
            rel = Path(m.filename).relative_to("nyu-depth-png")
            if rel.is_absolute() or ".." in rel.parts:
                raise ValueError(f"unsafe member {m.filename}")
            out = DST / rel
            out.parent.mkdir(parents=True, exist_ok=True)
            with z.open(m) as src, open(out, "wb") as f:
                shutil.copyfileobj(src, f)
            n += 1
    return n


def main() -> int:
    import numpy as np
    from PIL import Image

    if not (DST / "images" / "val").is_dir():  # the archive is only needed (and fetched) for extraction
        fetch(URL, ZIP, ZIP_SIZE)
        print("extracted", extract_val(ZIP), "files")
    ims = sorted((DST / "images" / "val").iterdir())
    deps = {p.stem: p for p in (DST / "depth" / "val").iterdir()}
    missing = [p.name for p in ims if p.stem not in deps]
    sizes, dmin, dmax, valid = set(), [], [], []
    for p in ims:
        with Image.open(p) as im:
            sizes.add((im.width, im.height, im.mode))
        d = np.asarray(Image.open(deps[p.stem]))
        assert d.dtype == np.uint16 and d.ndim == 2, (p, d.dtype, d.shape)
        m = d[d > 0] / 1000.0
        dmin.append(float(m.min()))
        dmax.append(float(m.max()))
        valid.append(float((d > 0).mean()))
    YAML_PATH.write_text(
        "\n".join(
            [
                "# NYU Depth V2, Eigen test split (654 images), built by research/eval/data/prepare_nyu_depth.py",
                "# Source: Ultralytics nyu-depth-png.zip (val part only). Depth PNGs are uint16 millimetres.",
                "# Same keys as Ultralytics' nyu-depth.yaml; no max_depth, so DepthMetrics scores gt in (0.001, 100) m",
                "# with per-image median scale alignment (docs single-scale protocol).",
                f"path: {DST.as_posix()}",
                "train: images/val  # placeholder: validation-only dataset, Ultralytics requires a train key",
                "val: images/val",
                "nc: 1",
                "names:",
                "  0: depth",
                "channels: 3",
                "depth_scale: 1000",
                "",
            ]
        ),
        encoding="utf-8",
    )
    stats = {
        "images": len(ims),
        "depth_maps": len(deps),
        "images_without_depth": missing,
        "image_sizes_modes": sorted(sizes),
        "depth_m_min": round(min(dmin), 3),
        "depth_m_max": round(max(dmax), 3),
        "valid_pixel_share_mean": round(sum(valid) / len(valid), 4),
    }
    print(json.dumps(stats, indent=1))
    return 0 if len(ims) == 654 and not missing else 1


if __name__ == "__main__":
    sys.exit(main())
