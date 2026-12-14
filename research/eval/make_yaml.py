"""Write a val-only COCO dataset config pointing at the local val2017 copy."""
import os

import ultralytics
import yaml

src = os.path.join(os.path.dirname(ultralytics.__file__), "cfg", "datasets", "coco.yaml")
d = yaml.safe_load(open(src, encoding="utf-8"))
out = {"path": "datasets/coco", "train": "val2017.txt", "val": "val2017.txt",  # relative: run from the repo root
       "names": d["names"]}
dst = os.path.join(os.path.dirname(os.path.abspath(__file__)), "coco_val.yaml")
with open(dst, "w", encoding="utf-8") as f:
    yaml.safe_dump(out, f, sort_keys=False)
print(len(out["names"]), "classes ->", dst)
