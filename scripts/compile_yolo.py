"""Compile an Ultralytics YOLO26 checkpoint to a native library and verify it against PyTorch."""
import argparse
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from pt2native import BuildOptions, NativeModel, compile_graph, frontend, refeval, zoo  # noqa: E402


def load_image(path: str, size: int = 640) -> np.ndarray:
    """Letterbox-free resize to size x size, RGB, [0,1], NCHW float32."""
    from PIL import Image
    im = Image.open(path).convert("RGB").resize((size, size), Image.BILINEAR)
    a = np.asarray(im, dtype=np.float32) / 255.0
    return np.ascontiguousarray(a.transpose(2, 0, 1)[None])


def match_detections(ref: np.ndarray, out: np.ndarray, conf: float = 0.25):
    """Compare end2end detections [N, 6] above a confidence threshold, order-independently."""
    r = ref[ref[:, 4] > conf]
    o = out[out[:, 4] > conf]
    if len(r) != len(o):
        return len(r), len(o), float("inf")
    r = r[np.lexsort((r[:, 0], r[:, 5], -r[:, 4]))]
    o = o[np.lexsort((o[:, 0], o[:, 5], -o[:, 4]))]
    return len(r), len(o), float(np.abs(r - o).max()) if len(r) else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("weights", nargs="?", default="models/yolo26n.pt")
    ap.add_argument("--out", default="artifacts/yolo")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--march", default="native")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--image", default=None)
    a = ap.parse_args()

    name = os.path.splitext(os.path.basename(a.weights))[0]
    model = zoo.load_ultralytics(a.weights, imgsz=a.imgsz)
    x = torch.zeros(1, 3, a.imgsz, a.imgsz)
    t0 = time.time()
    ep = frontend.export_module(model, (x,))
    g = frontend.import_exported(ep)
    debug = "permute" if any(t.name == "permute" for t in g.tensors()) else None
    opts = BuildOptions(march=a.march, debug_outputs=[debug] if debug else [])
    lib = compile_graph(g, os.path.join(a.out, name), name, opts)
    print(f"total compile time {time.time() - t0:.1f}s -> {lib}")

    nm = NativeModel(lib, threads=a.threads)
    print(f"threads: {nm.threads}")
    img = a.image or os.path.join(os.path.dirname(__import__("ultralytics").__file__), "assets", "bus.jpg")
    xi = torch.from_numpy(load_image(img, a.imgsz))
    with torch.no_grad():
        ref = model(xi).numpy()
    ref_g = frontend.import_exported(ep)
    _, env = refeval.run_graph(ref_g, [xi], keep=True)
    outs = nm(xi.numpy())
    det = outs[0][0]
    nr, no, err = match_detections(ref[0], det)
    print(f"detections (conf>0.25): torch={nr} native={no} max_abs_err={err:.3e}")
    if debug:
        dref = [v for t, v in ((t, env.get(id(t))) for t in ref_g.tensors()) if v is not None and t.name == debug][0]
        d = np.abs(dref.numpy() - outs[1]).max()
        print(f"decoded predictions [1,8400,84]: max_abs_err={d:.3e} (max |ref|={np.abs(dref.numpy()).max():.1f})")
    for row in det[det[:, 4] > 0.25][:10]:
        print("  box=[%.1f %.1f %.1f %.1f] score=%.3f cls=%d" % (*row[:5], int(row[5])))


if __name__ == "__main__":
    main()
