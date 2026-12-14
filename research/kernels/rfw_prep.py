"""Real activations for the RFW edge experiment (research/kernels/rfw_bench.c).

Runs the fp32 YOLO26n (Ultralytics weights, fused, as research/qnative/zoo.py loads it) on the first N COCO val2017
images (sorted names, letterboxed to 640) and records the output of model.16.m.0.cv1 (C3k cv1, 1x1 32->16 + SiLU,
80x80): the tensor x that model.16.m.0.m.0.cv1 (the producer of the edge) reads as codes, and that
model.16.m.0.m.0.cv2 (the consumer) adds as its residual. Also checks that the r12u weights blob holds the GPTQ codes
of codes.npz for both convs of the edge.

    toolchain/py/Scripts/python.exe research/kernels/rfw_prep.py <n_images> <out.bin>

out.bin: int32 header (n, H, W, C) = (n, 80, 80, 16), then n arrays of H*W*C float32 (NHWC).
"""
import glob
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repository root
sys.path.insert(0, ROOT + "/research")
from qnative import zoo  # noqa: E402

BLOB = ROOT + "/artifacts/qnative/yolo26n_q8gptq_r12u/yolo26n_q8gptq_r12u.weights.bin"
CODES = ROOT + "/artifacts/qnative/yolo26n_q8gptq_r12u/codes.npz"
# byte offsets in the blob (yolo26n_q8gptq_r12u.c, Q8_SPEC_TASK q8s_n510 / q8s_n514): w, sw, cs, b
OFFS = {"model_16_m_0_m_0_cv1": (1571968, 1574272, 1574400, 1574464),
        "model_16_m_0_m_0_cv2": (1574528, 1576832, 1576960, 1577024)}


def letterbox(path, size=640):
    import cv2
    im = cv2.imread(path)[:, :, ::-1]
    h, w = im.shape[:2]
    r = min(size / h, size / w)
    nh, nw = int(round(h * r)), int(round(w * r))
    im = cv2.resize(im, (nw, nh), interpolation=cv2.INTER_LINEAR)
    out = np.full((size, size, 3), 114, np.uint8)
    top, left = (size - nh) // 2, (size - nw) // 2
    out[top:top + nh, left:left + nw] = im
    return torch.from_numpy(out.transpose(2, 0, 1).copy()).float().div(255).unsqueeze(0)


def unpack_w(blob, off, OC=16, IC=16, K=3):
    """packed [npanels][K4][16][4] (K = (kh, kw, ic)) -> int8 [OC, K*K*IC]"""
    Kt = K * K * IC
    raw = np.frombuffer(blob, np.int8, count=Kt * 16, offset=off).reshape(Kt // 4, 16, 4)
    return raw.transpose(1, 0, 2).reshape(16, Kt)[:OC].astype(np.int64)


def check_weights():
    blob = open(BLOB, "rb").read()
    z = np.load(CODES)
    for name, (ow, osw, ocs, ob) in OFFS.items():
        W = unpack_w(blob, ow)
        Q = z[name + "_conv_weight__Q"].astype(np.int64)  # [OC, IC, KH, KW]
        Qk = Q.transpose(0, 2, 3, 1).reshape(16, -1)  # (kh, kw, ic)
        s = np.frombuffer(blob, np.float32, count=16, offset=osw)
        ok = np.array_equal(W, Qk) and np.array_equal(s, z[name + "_conv_weight__s"].astype(np.float32))
        print(f"{name}: blob codes and scales == codes.npz: {ok}")
        if not ok:
            raise SystemExit("weight mismatch")


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    out = sys.argv[2] if len(sys.argv) > 2 else "rfw_data.bin"
    check_weights()
    torch.set_num_threads(1)
    model = zoo.load_ultralytics(ROOT + "/models/yolo26n.pt", imgsz=640)
    mods = dict(model.named_modules())
    got = {}
    mods["model.16.m.0.cv1"].register_forward_hook(lambda m, i, o: got.__setitem__("x", o[0].detach().clone()))
    mods["model.16.m.0.m.0.cv1"].register_forward_hook(lambda m, i, o: got.__setitem__("in1", i[0][0].detach().clone()))
    files = sorted(glob.glob(ROOT + "/datasets/coco/images/val2017/*.jpg"))[:n]
    xs = []
    for f in files:
        with torch.no_grad():
            model(letterbox(f))
        assert torch.equal(got["x"], got["in1"]), "model.16.m.0.m.0.cv1 does not read model.16.m.0.cv1's output"
        xs.append(got["x"].permute(1, 2, 0).contiguous().numpy().astype(np.float32))
        print(os.path.basename(f), tuple(xs[-1].shape), f"max {xs[-1].max():.3f} min {xs[-1].min():.4f}")
    with open(out, "wb") as fo:
        np.array([len(xs), 80, 80, 16], np.int32).tofile(fo)
        for x in xs:
            x.tofile(fo)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
