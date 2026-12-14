"""torch.compile baselines for YOLO26n under WSL (round 16): fp32 and PT2E int8 (torchao X86InductorQuantizer, static
per-tensor u8 activations, per-channel s8 weights, lowered by Inductor to oneDNN int8 kernels).

  research/eval/run_tc.sh -- --mode int8 --threads 1,8,16 [--map] [--out rows.jsonl]   (see docs/GUIDE.md)

Latency: one letterboxed COCO image, torch.set_num_threads(T), 15 warm-up runs, then the min and median of --runs runs.
mAP: ultralytics' DetectionValidator on COCO val2017 (square 640 letterbox, rect=False), the same way as
research/eval/native_map.py, with a WSL copy of the label files (the Windows label cache is not touched).
"""
import argparse
import importlib.util
import json
import os
import statistics
import sys
import time

import cv2
import numpy as np
import torch

WIN = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repository root (e.g. /mnt/c/... under WSL)
spec = importlib.util.spec_from_file_location("zoo", WIN + "/research/qnative/zoo.py")
zoo = importlib.util.module_from_spec(spec)
spec.loader.exec_module(zoo)


def letterbox(path, size=640):
    im = cv2.imread(path)
    h, w = im.shape[:2]
    r = min(size / h, size / w)
    nh, nw = int(round(h * r)), int(round(w * r))
    if (nh, nw) != (h, w):
        im = cv2.resize(im, (nw, nh), interpolation=cv2.INTER_LINEAR)
    out = np.full((size, size, 3), 114, np.uint8)
    top, left = (size - nh) // 2, (size - nw) // 2
    out[top:top + nh, left:left + nw] = im
    return torch.from_numpy(out[:, :, ::-1].transpose(2, 0, 1).copy()).float()[None] / 255.0


def val_images(n):
    base = WIN + "/datasets/coco"
    with open(base + "/val2017.txt") as f:
        return [base + "/" + ln.strip()[2:] for ln in f if ln.strip()][:n]


def build(mode, calib):
    model = zoo.load_ultralytics(WIN + "/models/yolo26n.pt", imgsz=640)
    x = letterbox(val_images(1)[0])
    with torch.no_grad():  # caches Detect's anchors and strides: make_anchors calls .item() on the strides, which
        model(x)           # breaks torch.export / Inductor lowering (unbacked float zuf0, _local_scalar_dense)
    import torch._inductor.config as ic
    ic.freezing = True
    if mode == "fp32":
        with torch.no_grad():
            return torch.compile(model), x
    from torchao.quantization.pt2e.quantize_pt2e import convert_pt2e, prepare_pt2e
    import torchao.quantization.pt2e.quantizer.x86_inductor_quantizer as xiq
    try:
        import torchao.quantization.pt2e.inductor_passes.x86  # noqa: F401  (registers the int8 lowerings)
    except Exception as e:  # older layouts register them on import of the quantizer
        print("note: no torchao inductor_passes.x86 module:", type(e).__name__)
    # ultralytics shares ONE nn.SiLU instance (Conv.default_act) across every Conv; the quantizer groups nodes by
    # source module, so that one SiLU "partition" has dozens of outputs ("Input partition has more than one output
    # node"). A private SiLU per Conv changes no arithmetic.
    n_act = 0
    for m in model.modules():
        if hasattr(m, "act") and isinstance(m.act, torch.nn.SiLU):
            m.act = torch.nn.SiLU()
            n_act += 1
    print(f"{n_act} private SiLU modules")
    if os.environ.get("TC_NO_BINARY") == "1":  # fallback: skip conv + add fusion annotations only
        for nm in ("_annotate_conv2d_binary", "_annotate_conv2d_binary_unary"):
            setattr(xiq.X86InductorQuantizer, nm, lambda self, *a, **k: None)
    with torch.no_grad():
        ep = torch.export.export(model, (x,)).module()
        q = xiq.X86InductorQuantizer()
        q.set_global(xiq.get_default_x86_inductor_quantization_config())
        pm = prepare_pt2e(ep, q)
        t0 = time.time()
        for p in val_images(calib):
            pm(letterbox(p))
        print(f"calibrated on {calib} images in {time.time() - t0:.1f} s")
        cm = convert_pt2e(pm)
        if os.environ.get("TC_AOTI") == "1":  # AOTInductor on a re-export (no Dynamo re-trace of the GraphModule)
            ep2 = torch.export.export(cm, (x,))
            pkg = torch._inductor.aoti_compile_and_package(
                ep2, package_path=os.path.expanduser("~/tc_int8_yolo26n.pt2"))
            return torch._inductor.aoti_load_package(pkg), x
        return torch.compile(cm), x


def latency(fn, x, threads, runs):
    out = {}
    for T in threads:
        torch.set_num_threads(T)
        with torch.no_grad():
            for _ in range(15):
                fn(x)
            ts = []
            for _ in range(runs):
                t0 = time.perf_counter()
                fn(x)
                ts.append((time.perf_counter() - t0) * 1e3)
        out[T] = (min(ts), statistics.median(ts))
        print(f"  {T:2d} threads: min {min(ts):7.2f} ms  median {statistics.median(ts):7.2f} ms")
    return out


def wsl_dataset():
    """~/coco_wsl: images -> symlink to the Windows images, labels -> a copy (ultralytics writes its cache there)"""
    home = os.path.expanduser("~/coco_wsl")
    base = WIN + "/datasets/coco"
    if not os.path.exists(home + "/labels/val2017"):
        os.makedirs(home + "/images", exist_ok=True)
        os.makedirs(home + "/labels", exist_ok=True)
        if not os.path.exists(home + "/images/val2017"):
            os.symlink(base + "/images/val2017", home + "/images/val2017")
        import shutil
        shutil.copytree(base + "/labels/val2017", home + "/labels/val2017")
        shutil.copy(base + "/val2017.txt", home + "/val2017.txt")
    yaml = home + "/coco_val_wsl.yaml"
    with open(WIN + "/research/eval/coco_val.yaml") as f:
        txt = "\n".join("path: " + home if ln.startswith("path:") else ln for ln in f.read().splitlines()) + "\n"
    with open(yaml, "w") as f:
        f.write(txt)
    return yaml


def stub_torchvision():
    """tcenv's torchvision 0.29 does not load with torch 2.15 (torchvision::nms missing) and no matching wheel exists.
    The end2end YOLO26 output needs no NMS; the validator only imports torchvision. A stub with a plain-torch NMS
    (greedy, for any code path that still calls it) stands in."""
    import types
    try:
        import torchvision  # noqa: F401
        return
    except Exception:
        for k in [k for k in sys.modules if k.startswith("torchvision")]:
            del sys.modules[k]
    tv = types.ModuleType("torchvision")
    tv.__version__ = "0.0.0+stub"
    ops = types.ModuleType("torchvision.ops")

    def nms(boxes, scores, iou_threshold):
        order = scores.argsort(descending=True)
        keep = []
        while order.numel():
            i = order[0]
            keep.append(i)
            if order.numel() == 1:
                break
            b = boxes[order[1:]]
            xx1 = torch.maximum(boxes[i, 0], b[:, 0])
            yy1 = torch.maximum(boxes[i, 1], b[:, 1])
            xx2 = torch.minimum(boxes[i, 2], b[:, 2])
            yy2 = torch.minimum(boxes[i, 3], b[:, 3])
            inter = (xx2 - xx1).clamp(min=0) * (yy2 - yy1).clamp(min=0)
            a = (boxes[i, 2] - boxes[i, 0]) * (boxes[i, 3] - boxes[i, 1])
            ab = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
            order = order[1:][inter / (a + ab - inter) <= iou_threshold]
        return torch.stack(keep) if keep else torch.zeros(0, dtype=torch.long)

    ops.nms = nms
    tv.ops = ops
    sys.modules["torchvision"] = tv
    sys.modules["torchvision.ops"] = ops
    print("torchvision stubbed (end2end output, no NMS)")


def coco_map(fn, threads, tag):
    stub_torchvision()
    from ultralytics import YOLO
    from ultralytics.models.yolo.detect import DetectionValidator
    torch.set_num_threads(threads)
    yolo = YOLO(WIN + "/models/yolo26n.pt")

    def forward(xb, *args, **kwargs):
        with torch.no_grad():
            return torch.cat([fn(xb[i:i + 1].float()) for i in range(xb.shape[0])], 0)

    yolo.model.forward = forward
    args = dict(model=WIN + "/models/yolo26n.pt", data=wsl_dataset(), imgsz=640, batch=16, save_json=False,
                device="cpu", rect=False, workers=0, plots=False, verbose=False, half=False, mode="val",
                project=os.path.expanduser("~/runs_wsl"), name=tag, exist_ok=True)
    v = DetectionValidator(args=args)
    v(model=yolo.model)
    return float(v.metrics.box.map), float(v.metrics.box.map50)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["fp32", "int8"], required=True)
    ap.add_argument("--threads", default="1,8,16")
    ap.add_argument("--runs", type=int, default=50)
    ap.add_argument("--calib", type=int, default=64)
    ap.add_argument("--map", action="store_true")
    ap.add_argument("--map-threads", type=int, default=6)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    t0 = time.time()
    fn, x = build(a.mode, a.calib)
    with torch.no_grad():
        fn(x)
    print(f"{a.mode}: built and compiled in {time.time() - t0:.1f} s")
    lat = latency(fn, x, [int(v) for v in a.threads.split(",")], a.runs)
    row = {"engine": "torch.compile", "mode": a.mode, "torch": torch.__version__,
           "latency_ms": {str(k): {"min": round(v[0], 3), "median": round(v[1], 3)} for k, v in lat.items()}}
    if a.map:
        row["map50_95"], row["map50"] = coco_map(fn, a.map_threads, f"tc_{a.mode}")
    print(json.dumps(row))
    if a.out:
        with open(a.out, "a") as f:
            f.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
