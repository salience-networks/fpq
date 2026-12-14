"""COCO val2017 mAP for YOLO26 with ultralytics' standard validator.

The converted-weight method is evaluated by swapping each Conv's forward for a bit-exact emulation
(registered in VARIANTS); the validator, pre/post-processing and metrics are ultralytics' own.

  python research/eval/coco_map.py --weights models/yolo26n.pt --variant fp32 --threads 8
"""
import argparse
import json
import os
import sys
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "research"))


def apply_fp32(model):
    return model


def _fused(model):
    model.fuse(verbose=False)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def apply_int8_minmax(model):
    from quant import ptq
    _fused(model)
    return ptq.apply_int8(model, ptq.calibrate(model, 64))


def apply_int8_p9999(model):
    from quant import ptq
    _fused(model)
    return ptq.apply_int8(model, ptq.calibrate(model, 64, percentile=99.99))


def _ptq(**kw):
    def f(model):
        from quant import ptq
        _fused(model)
        stats = ptq.calibrate(model, 64) if kw.get("a_mode", "tensor") in ("tensor", "mixed_tensor3") else None
        return ptq.apply_int8(model, stats, **kw)
    return f


def _gptq(bits=8, a_mode="none"):
    def f(model):
        from quant import ptq
        _fused(model)
        wdq = ptq.gptq_weights(model, ptq.calibrate_hessians(model, 32), bits)
        stats = ptq.calibrate(model, 64) if a_mode in ("tensor", "mixed_tensor3") else None
        return ptq.apply_int8(model, stats, w_bits=bits, a_mode=a_mode, wdq_override=wdq)
    return f


def _chan(w_mode, q=None):
    def f(model):
        from quant import ptq
        _fused(model)
        Hs = ptq.calibrate_hessians(model, 32) if w_mode == "gptq" else None
        return ptq.apply_chan(model, ptq.calibrate_channels(model, 64, q=q), w_mode=w_mode, Hs=Hs)
    return f


VARIANTS = {"fp32": apply_fp32, "gptq8_only": _gptq(8, "none"), "gptq8_a8pixel": _gptq(8, "pixel"), "int8_minmax": apply_int8_minmax, "int8_p9999": apply_int8_p9999,
            "w8_only": _ptq(w_bits=8, a_mode="none"),
            "a8tensor_only": _ptq(w_bits=None, a_mode="tensor"),
            "a8pixel_only": _ptq(w_bits=None, a_mode="pixel"),
            "w8_a8pixel": _ptq(w_bits=8, a_mode="pixel"),
            "w10_a8pixel": _ptq(w_bits=10, a_mode="pixel"),
            "w12_a8pixel": _ptq(w_bits=12, a_mode="pixel"),
            "w10_only": _ptq(w_bits=10, a_mode="none"),
            "a8tile_only": _ptq(w_bits=None, a_mode="tile"),
            "a8row_only": _ptq(w_bits=None, a_mode="row"),
            "a8mixt3_only": _ptq(w_bits=None, a_mode="mixed_tensor3"),
            "gptq8_a8tile": _gptq(8, "tile"),
            "a8chan_only": _chan(None), "a8chanq_only": _chan(None, q=0.9999),
            "w8_a8chan": _chan("rtn"), "gptq8_a8chan": _chan("gptq"), "gptq8_a8chanq": _chan("gptq", q=0.9999)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=os.path.join(ROOT, "models", "yolo26n.pt"))
    ap.add_argument("--variant", default="fp32")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--subset", type=int, default=0, help="evaluate only the first N val2017 images (0 = all 5000)")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--rect", type=int, default=1)
    ap.add_argument("--out", default=os.path.join(ROOT, "research", "results", "map.jsonl"))
    a = ap.parse_args()
    import torch
    torch.set_num_threads(a.threads)
    from ultralytics import YOLO

    yolo = YOLO(a.weights)
    t0 = time.time()
    if a.variant != "fp32":
        VARIANTS[a.variant](yolo.model)
    data = os.path.join(ROOT, "research", "eval", "coco_val.yaml")
    if a.subset:
        import yaml
        coco = os.path.join(ROOT, "datasets", "coco")
        lines = open(os.path.join(coco, "val2017.txt")).read().split()[: a.subset]
        lst = os.path.join(coco, f"val2017_first{a.subset}.txt")
        open(lst, "w").write("\n".join(lines) + "\n")
        d = yaml.safe_load(open(data, encoding="utf-8"))
        d["val"] = d["train"] = os.path.basename(lst)
        data = os.path.join(ROOT, "research", "eval", f"coco_val_first{a.subset}.yaml")
        yaml.safe_dump(d, open(data, "w", encoding="utf-8"), sort_keys=False)
    from ultralytics.models.yolo.detect import DetectionValidator

    args = dict(model=a.weights, data=data, imgsz=640, batch=a.batch, save_json=not a.subset, device="cpu",
                rect=bool(a.rect), workers=0, plots=False, verbose=False, half=False, mode="val",
                project=os.path.join(ROOT, "research", "results", "runs"), name=a.variant, exist_ok=True)
    validator = DetectionValidator(args=args)
    stats = validator(model=yolo.model)  # COCO-API numbers (faster-coco-eval) replace mAP keys when save_json
    m = validator.metrics
    row = {"weights": os.path.basename(a.weights), "variant": a.variant, "images": a.subset or 5000, "rect": a.rect,
           "map50_95": float(m.box.map), "map50": float(m.box.map50),
           "coco_map50_95": float(stats.get("metrics/mAP50-95(B)", float("nan"))) if not a.subset else None,
           "seconds": round(time.time() - t0, 1)}
    print(json.dumps(row))
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "a") as f:
        f.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
