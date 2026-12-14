"""Which fp32 operation order does this torch build use for F.interpolate(mode="bilinear")?

Reimplements torch's CPU index/lambda computation (ATen/native/UpSample.h: area_pixel_compute_scale,
area_pixel_compute_source_index, guard_index_and_lambda, compute_source_index_and_lambda) in numpy float32 and the two
CPU kernels' rounding orders (aten/src/ATen/native/cpu/UpSampleKernel.cpp):
  G  (upsample_non_separable_Nd_kernel_impl, InterpolateNonSeparable<2, ..., 2>):
        out = (x00*lw0 + x01*lw1)*lh0 + (x10*lw0 + x11*lw1)*lh1
  CL (upsample_linear_channels_last, chosen when _use_channels_last_kernel_2d: channels-last input with C > 3, or
      OH + OW <= 128; or 1 thread and C == 3):
        w00 = lh0*lw0, w01 = lh0*lw1, w10 = lh1*lw0, w11 = lh1*lw1
        channels [0, C - C % V):  out = x00*w00 + (x01*w01 + (x10*w10 + x11*w11))      (Vectorized, V = 8 on AVX2)
        tail channels:            out = ((x00*w00 + x01*w01) + x10*w10) + x11*w11      (scalar loop)
and reports, per case, whether torch's result is bit-identical to each order.

    python research/kernels/dense_torch_order.py
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

F32 = np.float32


def axis_tables(insz: int, outsz: int, align: bool, scale_factor: float | None):
    """torch's (i0, i1, lambda0, lambda1) per output index, in float32 exactly as UpSample.h computes them."""
    i0 = np.zeros(outsz, np.int64)
    i1 = np.zeros(outsz, np.int64)
    l0 = np.zeros(outsz, F32)
    l1 = np.zeros(outsz, F32)
    if align:
        scale = F32(insz - 1) / F32(outsz - 1) if outsz > 1 else F32(0)
    else:
        scale = F32(1.0 / scale_factor) if (scale_factor is not None and scale_factor > 0) else F32(insz) / F32(outsz)
    for d in range(outsz):
        if outsz == insz:
            i0[d] = i1[d] = d
            l0[d], l1[d] = F32(1), F32(0)
            continue
        if align:
            real = F32(scale * F32(d))
        else:
            real = F32(F32(scale * F32(F32(d) + F32(0.5))) - F32(0.5))
            if real < F32(0):
                real = F32(0)
        idx = min(int(np.floor(real)), insz - 1)
        lam = F32(min(max(F32(real - F32(idx)), F32(0)), F32(1)))
        i0[d] = idx
        i1[d] = idx + (1 if idx < insz - 1 else 0)
        l1[d] = lam
        l0[d] = F32(F32(1) - lam)
    return i0, i1, l0, l1


def up_G(x: np.ndarray, th, tw) -> np.ndarray:
    """x [N, C, H, W] float32 -> G order."""
    i0h, i1h, l0h, l1h = th
    i0w, i1w, l0w, l1w = tw
    r0, r1 = x[:, :, i0h, :], x[:, :, i1h, :]
    t0 = r0[..., i0w] * l0w + r0[..., i1w] * l1w
    t1 = r1[..., i0w] * l0w + r1[..., i1w] * l1w
    return t0 * l0h[:, None] + t1 * l1h[:, None]


def up_CL(x: np.ndarray, th, tw, V: int = 8) -> np.ndarray:
    i0h, i1h, l0h, l1h = th
    i0w, i1w, l0w, l1w = tw
    w00, w01 = l0h[:, None] * l0w[None, :], l0h[:, None] * l1w[None, :]
    w10, w11 = l1h[:, None] * l0w[None, :], l1h[:, None] * l1w[None, :]
    x00 = x[:, :, i0h][..., i0w]
    x01 = x[:, :, i0h][..., i1w]
    x10 = x[:, :, i1h][..., i0w]
    x11 = x[:, :, i1h][..., i1w]
    C = x.shape[1]
    cv = C - C % V
    out = np.empty(x00.shape, F32)
    out[:, :cv] = x00[:, :cv] * w00 + (x01[:, :cv] * w01 + (x10[:, :cv] * w10 + x11[:, :cv] * w11))
    out[:, cv:] = ((x00[:, cv:] * w00 + x01[:, cv:] * w01) + x10[:, cv:] * w10) + x11[:, cv:] * w11
    return out


def torch_picks_cl(C, OH, OW, channels_last, nthreads) -> bool:
    return (channels_last and C > 3) or (OH + OW <= 128) or (nthreads == 1 and C == 3)


def bits_equal(a, b) -> bool:
    return np.array_equal(np.asarray(a, F32).view(np.uint32), np.asarray(b, F32).view(np.uint32))


def main():
    rng = np.random.default_rng(1)
    cases = [  # (C, H, W, s, align, channels_last)
        (256, 24, 24, 2, True, False),   # depth up #1 (OH + OW = 96)
        (256, 48, 48, 2, True, False),   # depth up #2
        (1, 192, 192, 4, True, False),   # depth export tail
        (19, 128, 256, 8, False, False), # semantic export
        (19, 16, 16, 2, False, False),   # small output -> CL, tail of 3 channels
        (12, 40, 40, 2, True, True),     # channels-last input, C > 3 -> CL, tail 4
        (12, 40, 40, 2, True, False),    # same, NCHW -> G
        (5, 30, 34, 4, False, False),
        (3, 20, 20, 8, True, False),
        (64, 7, 9, 8, False, False),
    ]
    nt = torch.get_num_threads()
    print(f"torch {torch.__version__}, threads {nt}")
    for C, H, W, s, align, cl in cases:
        # wide dynamic range so that different operation orders round differently
        x = (rng.standard_normal((1, C, H, W)) * np.exp(rng.uniform(-3, 3, (1, C, H, W)))).astype(F32)
        xt = torch.from_numpy(x)
        if cl:
            xt = xt.contiguous(memory_format=torch.channels_last)
        for sf_kind in ("scale", "size"):
            if sf_kind == "scale":
                yt = F.interpolate(xt, scale_factor=s, mode="bilinear", align_corners=align)
                sf = float(s)
            else:
                yt = F.interpolate(xt, size=(H * s, W * s), mode="bilinear", align_corners=align)
                sf = None
            y = yt.contiguous().numpy()
            th = axis_tables(H, H * s, align, sf)
            tw = axis_tables(W, W * s, align, sf)
            g, c8 = up_G(x, th, tw), up_CL(x, th, tw)
            eg, ec = bits_equal(y, g), bits_equal(y, c8)
            pick = "CL" if torch_picks_cl(C, H * s, W * s, cl, nt) else "G"
            ndiff_g = int((y.view(np.uint32) != g.view(np.uint32)).sum())
            ndiff_c = int((y.view(np.uint32) != c8.view(np.uint32)).sum())
            print(f"C={C:3d} {H}x{W} s={s} align={int(align)} cl={int(cl)} {sf_kind:5s}: rule says {pick:2s} | "
                  f"G exact={eg} ({ndiff_g} diff)  CL exact={ec} ({ndiff_c} diff)")


if __name__ == "__main__":
    main()
