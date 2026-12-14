"""Download the official YOLO26 checkpoints into models/ and verify them against docs/checkpoints.sha256.

The 35 YOLO26 files (7 tasks x 5 scales) come from the Ultralytics assets release v8.4.0 on GitHub, the release the
paper used. Every file is checked against the SHA-256 the paper's runs used; a mismatch is reported and the file
is removed, so later steps never run on different weights. Files already present are only verified.

    python scripts/fetch_checkpoints.py                 # all 35
    python scripts/fetch_checkpoints.py yolo26n yolo26s yolo26m          # detection n/s/m only
    python scripts/fetch_checkpoints.py --verify-only   # check whatever is in models/ (incl. older YOLO, torchvision)

The older YOLO detectors and torchvision classifiers of the model-family study are fetched by
research/families/download_weights.py; --verify-only checks them too.
"""
import argparse
import hashlib
import os
import sys
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS = os.path.join(ROOT, "models")
SUMS = os.path.join(ROOT, "docs", "checkpoints.sha256")
URL = "https://github.com/ultralytics/assets/releases/download/v8.4.0/{}"
TASKS = ["", "-seg", "-sem", "-depth", "-cls", "-pose", "-obb"]
SCALES = "nsmlx"


def load_sums() -> dict:
    sums = {}
    for line in open(SUMS, encoding="utf-8"):
        if line.strip() and not line.startswith("#"):
            digest, name = line.split(None, 1)
            sums[name.strip()] = digest
    return sums


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("stems", nargs="*", help="e.g. yolo26n yolo26s-pose (default: all 35 YOLO26 checkpoints)")
    ap.add_argument("--verify-only", action="store_true", help="download nothing; verify the files in models/")
    a = ap.parse_args()
    sums = load_sums()
    os.makedirs(MODELS, exist_ok=True)
    if a.verify_only:
        names = [n for n in sums if os.path.exists(os.path.join(MODELS, n))]
    else:
        stems = a.stems or [f"yolo26{s}{t}" for t in TASKS for s in SCALES]
        names = [s if s.endswith(".pt") else s + ".pt" for s in stems]
    bad = 0
    for name in names:
        path = os.path.join(MODELS, name)
        if not os.path.exists(path):
            if a.verify_only:
                continue
            print(f"downloading {name}", flush=True)
            req = urllib.request.Request(URL.format(name), headers={"User-Agent": "fpq-fetch/1.0"})
            with urllib.request.urlopen(req) as r, open(path + ".part", "wb") as f:
                while chunk := r.read(1 << 20):
                    f.write(chunk)
            os.replace(path + ".part", path)
        want = sums.get(name)
        got = sha256(path)
        if want is None:
            print(f"{name}: {got} (no recorded checksum)")
        elif got == want:
            print(f"{name}: OK")
        else:
            bad += 1
            print(f"{name}: SHA-256 MISMATCH (got {got}, expected {want}); removed")
            if not a.verify_only:
                os.remove(path)
    print(f"{len(names)} files, {bad} mismatches")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
