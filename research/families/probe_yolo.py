"""Probe: can qnative import and compile (fp32) the older Ultralytics detectors? Every output is compared with the
PyTorch export-mode forward on one real image.

  python research/families/probe_yolo.py yolov8n yolo11n ...
"""
from __future__ import annotations

import os
import sys
import time
import traceback

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "research"))

from qnative import BuildOptions, NativeModel, compile_graph, frontend, zoo  # noqa: E402
from qbuild import load_image  # noqa: E402


def main():
    torch.set_num_threads(6)
    img = os.path.join(os.path.dirname(__import__("ultralytics").__file__), "assets", "bus.jpg")
    xi = torch.from_numpy(load_image(img, 640))
    for stem in sys.argv[1:]:
        t0 = time.time()
        try:
            model = zoo.load_ultralytics(os.path.join(ROOT, "models", stem + ".pt"), imgsz=640, max_det=1000)
            with torch.no_grad():
                ref = model(xi)
            ref = list(ref) if isinstance(ref, (list, tuple)) else [ref]
            ep = frontend.export_module(model, (torch.zeros(1, 3, 640, 640),))
            g = frontend.import_exported(ep)
            print(f"{stem}: imported {len(g.nodes)} nodes, outputs {[tuple(r.shape) for r in ref]}")
            out_dir = os.path.join(ROOT, "artifacts", "families", f"{stem}_f32probe")
            lib = compile_graph(g, out_dir, f"{stem}_f32probe", BuildOptions(), log=None)
            nm = NativeModel(lib, threads=6)
            outs = nm.run(xi.numpy())
            for k, (o, r) in enumerate(zip(outs, ref)):
                r = r.numpy()
                err = np.abs(o.astype(np.float64) - r.astype(np.float64))
                print(f"  output {k} {list(o.shape)}: max |native - torch| {err.max():.3g}, mean {err.mean():.3g}, "
                      f"max |torch| {np.abs(r).max():.3g}")
            print(f"  ok in {time.time() - t0:.0f}s")
        except Exception as e:  # noqa: BLE001
            print(f"{stem}: FAILED {type(e).__name__}: {str(e)[:600]}")
            traceback.print_exc(limit=3)
        sys.stdout.flush()


if __name__ == "__main__":
    main()
