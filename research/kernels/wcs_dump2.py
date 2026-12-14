"""Dump one quantize-once 3x3 int8 layer with everything its epilogue needs, for the q8_wino.h harness (wcs_q8w_test.c).

Like wcs_dump.py (same lowered reference graph, same producer codes on the floor-pinned per-pixel grids), plus the
per-channel weight scales, the conv bias, the activation, the residual input and the layer's quantize-once facts:

    magic "WCS2", int32 H, W, C, OC, stride, OH, OW, act, res_pre, has_res, rup, needs_fp32, has_q8o, nseg, 0, 0,
    float32 Lin (consumer floor = qi_floor), Lout (producer floor of this layer's output = qo_floor),
    uint8 U[H][W][C], float32 D[H][W], int8 Wq[OC][C][3][3], float32 sw[OC], float32 bias[OC],
    float32 R[RH][RW][OC] (residual input, NHWC; only if has_res)

    toolchain/py/Scripts/python.exe research/kernels/wcs_dump2.py <out_dir> <n_images> <layers> <model> <artifact>
    e.g. ... wcs_dump2.py <dump dir>/q8w 2 silu_21,silu_11,silu_79,silu_24,add_4 yolo26m yolo26m_q8gptq_r12u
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

ACT = {"none": 0, "relu": 1, "silu": 2, "sigmoid": 3, "relu6": 4, "hardswish": 5, "hardsigmoid": 6}  # PT2N_ACT_*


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
    """y [C,H,W] fp32 -> U [C,H,W] int32, D [H,W] (q8_qo_flush's grid, computed in float64 here)"""
    m = np.maximum(y.max(0), 0.0)
    D = (m - L) / 255.0
    U = np.clip(np.rint((y - L) / D), 0, 255).astype(np.int32)
    return U, D


def main():
    out_dir, nimg, layers, mname, art = sys.argv[1], int(sys.argv[2]), sys.argv[3].split(","), sys.argv[4], sys.argv[5]
    os.makedirs(out_dir, exist_ok=True)
    torch.set_num_threads(2)
    codes_path = ROOT + f"/artifacts/qnative/{art}/codes.npz"
    model = zoo.load_ultralytics(ROOT + f"/models/{mname}.pt", imgsz=640)
    quant = load_codes(codes_path)
    ep = frontend.export_module(model, (torch.zeros(1, 3, 640, 640),))
    g = frontend.import_exported(ep)
    g, _ = lower(g, log=None, quant=quant)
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
            a = n.attrs
            Q, sw = quant[n.inputs[1].name]
            OC, IC, KH, KW = Q.shape
            assert KH == 3 and KW == 3 and tuple(a["padding"]) == (1, 1), name
            s = a["stride"][0]
            sh, k0, segs = a["q8i"]
            assert len(segs) == 1, (name, segs)
            s0a, s1a, si, Lin = segs[0]
            p, s0, s1, _ = sh.slots[si]
            U, D, Lp = slotc[(id(sh), si)]
            assert np.float32(Lp) == np.float32(Lin), (name, Lp, Lin)
            U = U[k0 + s0a - s0:k0 + s1a - s0]
            assert U.shape[0] == IC, (name, U.shape, IC)
            C, H, Wd = U.shape
            y = n.outputs[0]
            OH, OW = y.shape[2], y.shape[3]
            has_res = int(bool(a["has_res"]))
            rup = 1 if a.get("res_up") else 0
            if "q8o" in a:
                osh, _, _, Lout = a["q8o"]
                needs, has_q8o = int(osh.needs_fp32), 1
            else:
                Lout, needs, has_q8o = 0.0, 1, 0
            bias = np.asarray(n.inputs[2].const, np.float32).reshape(-1)
            path = os.path.join(out_dir, f"q8w_{mname}_{name}_{os.path.basename(f)[:-4]}.bin")
            with open(path, "wb") as fh:
                fh.write(b"WCS2")
                fh.write(struct.pack("<16i", H, Wd, C, OC, s, OH, OW, ACT[a["act"]], int(a["res_pre"]), has_res, rup,
                                     needs, has_q8o, len(segs), 0, 0))
                fh.write(struct.pack("<2f", float(Lin), float(Lout)))
                fh.write(np.ascontiguousarray(U.transpose(1, 2, 0)).astype(np.uint8).tobytes())
                fh.write(np.ascontiguousarray(D).astype(np.float32).tobytes())
                fh.write(np.ascontiguousarray(np.asarray(Q, np.int8)).tobytes())
                fh.write(np.ascontiguousarray(np.asarray(sw, np.float32).reshape(-1)).tobytes())
                fh.write(np.ascontiguousarray(bias).tobytes())
                if has_res:
                    R = env[id(n.inputs[3])][0].numpy().astype(np.float32)  # [OC, RH, RW]
                    fh.write(np.ascontiguousarray(R.transpose(1, 2, 0)).tobytes())
            print(f"{path}: {C}x{H}x{Wd} -> {OC}x{OH}x{OW}, s{s}, act {a['act']}, res {has_res} (pre {int(a['res_pre'])}, "
                  f"up {rup}), q8o {has_q8o} (fp32 copy {needs}), Lin {Lin:.4f} Lout {Lout:.4f}", flush=True)


if __name__ == "__main__":
    main()
