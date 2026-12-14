"""Check common.load_tv (BatchNorm folded, ConvNeXt layer scale folded, Normalize inside the graph, [0, 1] input)
against the untouched torchvision model fed by the weights' own transform, on 4 COCO val images.

  python research/families/check_tv_wrap.py
"""
from __future__ import annotations

import glob
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import common  # noqa: E402


def main():
    import torchvision.models as tvm
    from PIL import Image
    torch.set_num_threads(6)
    torch.hub.set_dir(common.TORCH_HUB)
    imgs = sorted(glob.glob(os.path.join(common.ROOT, "datasets", "coco", "images", "val2017", "*.jpg")))[:4]
    for stem in common.TV_STEMS:
        w = common.tv_weights(stem)
        ref_net = tvm.get_model(stem, weights=w).eval()
        model = common.load_tv(stem)
        t = w.transforms()
        worst, same = 0.0, 0
        for p in imgs:
            with torch.no_grad():
                r = ref_net(t(Image.open(p).convert("RGB"))[None])
                o = model(torch.from_numpy(common.tv_preprocess(stem, p)))
            worst = max(worst, float((r - o).abs().max()))
            same += int(r.argmax() == o.argmax())
        print(f"{stem}: max |wrapped - torchvision| logits {worst:.3g}, top-1 equal {same}/{len(imgs)}", flush=True)


if __name__ == "__main__":
    main()
