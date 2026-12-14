"""MAC slots the int8 K x K microkernel wastes because its 6-pixel tiles stay inside one output row (OW not a
multiple of 6), per model: sum over dense K x K convs of OC*IC*KH*KW*OH*(6*ceil(OW/6) - OW), relative to all dense
conv MACs (pointwise tiles run across rows and waste at most 5 pixels per layer).

  python research/families/tile_waste.py
"""
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import common  # noqa: E402


def main():
    stems = sys.argv[1:] or ["yolov5nu", "yolov8n", "yolov9t", "yolov10n", "yolo11n", "yolo12n"] + list(common.TV_STEMS)
    print("| Model | dense conv GMAC | K x K share | wasted slots (% of dense MACs) | worst layers |")
    print("|---|---|---|---|---|")
    for stem in stems:
        model, shape = common.load(stem)
        recs = []

        def hook(m, x, y):
            if m.groups != 1:
                return
            oc, oh, ow = y.shape[1:]
            ic = x[0].shape[1]
            kh, kw = m.kernel_size
            mac = oc * ic * kh * kw * oh * ow
            if (kh, kw) == (1, 1) and m.stride == (1, 1):
                waste = 0
            else:
                tpr = -(-ow // 6)
                waste = oc * ic * kh * kw * oh * (6 * tpr - ow)
            recs.append((mac, waste, (kh, kw), (oh, ow), ic, oc))

        hs = [m.register_forward_hook(hook) for m in model.modules() if isinstance(m, torch.nn.Conv2d)]
        with torch.no_grad():
            model(torch.zeros(*shape))
        for h in hs:
            h.remove()
        tot = sum(r[0] for r in recs)
        kxk = sum(r[0] for r in recs if r[2] != (1, 1))
        w = sum(r[1] for r in recs)
        worst = sorted(recs, key=lambda r: -r[1])[:2]
        ws = "; ".join(f"{r[2][0]}x{r[2][1]} {r[4]}->{r[5]} @{r[3][0]}x{r[3][1]}: +{100 * r[1] / r[0]:.0f}%" for r in worst if r[1])
        print(f"| {stem} | {tot / 1e9:.2f} | {100 * kxk / tot:.0f}% | {100 * w / tot:.1f}% | {ws} |", flush=True)


if __name__ == "__main__":
    main()
