"""Dump real FPQ activation codes + GPTQ weights of YOLO26n 3x3 consumers for wcs_bench.c (carry-sparse Winograd).

For each COCO val image and each requested layer (by output tensor name, e.g. silu_11 = 3x3 s2 128->128 @40x40),
runs the lowered reference graph (fp32), rebuilds the consumer's input codes on FPQ's floor-pinned per-pixel grids
(x = L + D U, D = (max(m, 0) - L) / 255, U = rne((y - L) / D), as the producer's quantize-once shadow defines them)
and writes one file per (layer, image):

    magic "WCS1", int32 H, W, C, OC, stride, float32 L,
    uint8 U[H][W][C] (NHWC codes), float32 D[H][W] (per-pixel steps), int8 W[OC][C][3][3] (GPTQ codes)

    toolchain/py/Scripts/python.exe research/kernels/wcs_dump.py <out_dir> [n_images] [layers] [model] [artifact]
    e.g. ... wcs_dump.py <dump dir>/wcs_data 2 silu_11,silu_6
         ... wcs_dump.py <dump dir>/wcs_m 3 silu_21,silu_24 yolo26m yolo26m_q8gptq_r12u
    (model: models/<model>.pt, default yolo26n; artifact: artifacts/qnative/<artifact>/codes.npz, default
    yolo26n_q8gptq_c12; output files are named wcs_<layer>_<image>.bin, or wcs_<model>_<layer>_<image>.bin when a
    model is given)
"""
import glob
import os
import struct
import sys

import numpy as np
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")).replace("\\", "/")
sys.path.insert(0, ROOT + "/research")
from qnative import frontend, zoo  # noqa: E402
from qnative.compiler import lower  # noqa: E402
from qnative.refeval import eval_node, to_torch  # noqa: E402


def load_codes(path):
    z = np.load(path)
    names = sorted({k[:-3] for k in z.files if k.endswith("__Q")})
    return {k: (z[k + "__Q"], z[k + "__s"]) for k in names}


def load_img(path, size=640):
    import cv2
    im = cv2.imread(path)[:, :, ::-1]
    out = cv2.resize(im, (size, size), interpolation=cv2.INTER_LINEAR)
    return torch.from_numpy(out.transpose(2, 0, 1).copy()).float().div(255).unsqueeze(0)


def slot_codes(y, L):
    """y [C,H,W] fp32 -> U [C,H,W] int32, D [H,W]"""
    m = np.maximum(y.max(0), 0.0)
    D = (m - L) / 255.0
    U = np.clip(np.rint((y - L) / D), 0, 255).astype(np.int32)
    return U, D


def main():
    out_dir = sys.argv[1]
    nimg = int(sys.argv[2]) if len(sys.argv) > 2 else 2
    layers = (sys.argv[3] if len(sys.argv) > 3 else "silu_11,silu_6").split(",")
    mname = sys.argv[4] if len(sys.argv) > 4 else "yolo26n"
    art = sys.argv[5] if len(sys.argv) > 5 else "yolo26n_q8gptq_c12"
    prefix = "wcs_" if len(sys.argv) <= 4 else f"wcs_{mname}_"
    os.makedirs(out_dir, exist_ok=True)
    torch.set_num_threads(2)
    codes_path = ROOT + f"/artifacts/qnative/{art}/codes.npz"
    model = zoo.load_ultralytics(ROOT + f"/models/{mname}.pt", imgsz=640)
    quant = load_codes(codes_path)
    ep = frontend.export_module(model, (torch.zeros(1, 3, 640, 640),))
    g = frontend.import_exported(ep)
    g, _ = lower(g, log=None, quant=quant)
    z = np.load(codes_path)
    convs = [n for n in g.nodes if n.op == "conv" and n.inputs[1].name in quant and n.attrs["groups"] == 1]
    want = {n.outputs[0].name: n for n in convs if n.outputs[0].name in layers}
    missing = [l for l in layers if l not in want]
    if missing:
        raise SystemExit(f"layers not found among the int8 convs: {missing}")
    files = sorted(glob.glob(ROOT + "/datasets/coco/images/val2017/*.jpg"))[100:100 + nimg]
    for f in files:
        env = {id(g.inputs[0]): load_img(f)}
        with torch.no_grad():
            for n in g.nodes:
                try:
                    args = [env[id(t)] if id(t) in env else to_torch(t) for t in n.inputs]
                    outs = eval_node(n, args)
                except Exception:
                    break  # the head; every conv has run by then
                for o, v in zip(n.outputs, outs):
                    env[id(o)] = v
        slotc = {}
        for n in convs:
            if "q8o" in n.attrs:
                sh, si, s0, L = n.attrs["q8o"]
                slotc[(id(sh), si)] = slot_codes(env[id(n.outputs[0])][0].numpy(), L) + (L,)
        for name, n in want.items():
            OC, IC, KH, KW = n.inputs[1].shape
            assert KH == 3 and KW == 3, name
            s = n.attrs["stride"][0]
            sh, k0, segs = n.attrs["q8i"]
            assert len(segs) == 1, (name, segs)
            a, b, si, _ = segs[0]
            p, s0, s1, _ = sh.slots[si]
            U, D, L = slotc[(id(sh), si)]
            U = U[k0 + a - s0:k0 + b - s0]
            assert U.shape[0] == IC, (name, U.shape, IC)
            W = z[n.inputs[1].name + "__Q"].astype(np.int8)
            C, H, Wd = U.shape
            path = os.path.join(out_dir, f"{prefix}{name}_{os.path.basename(f)[:-4]}.bin")
            with open(path, "wb") as fh:
                fh.write(b"WCS1")
                fh.write(struct.pack("<5if", H, Wd, C, OC, s, float(L)))
                fh.write(np.ascontiguousarray(U.transpose(1, 2, 0)).astype(np.uint8).tobytes())
                fh.write(np.ascontiguousarray(D).astype(np.float32).tobytes())
                fh.write(np.ascontiguousarray(W).tobytes())
            print(f"{path}: {C}x{H}x{Wd} -> {OC}, stride {s}, L {L:.4f}, W range [{W.min()}, {W.max()}]", flush=True)


if __name__ == "__main__":
    main()
