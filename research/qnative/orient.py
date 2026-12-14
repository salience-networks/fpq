"""Transposed twin of a YOLO detector, for portrait inputs (round 15).

Transposing the image (X^T[c, w, h] = X[c, h, w]) and every spatial kernel (K^T[o, i, b, a] = K[o, i, a, b]) commutes
with every operator of the network when all spatial attributes are square (kernels, strides, paddings, max pools,
nearest upsampling) and the token mixers are permutation-equivariant (global attention over H*W tokens): the twin
computes f_T(X^T) = f(X)^T, exactly in real arithmetic. The box regression channels (l, t, r, b) exchange roles under
the transpose, so the final box convs get their output channels permuted to (t, l, b, r); the twin's detections are
then the original's with x and y exchanged.

Why: a portrait photo letterboxed into the square input has its padding in COLUMNS, which the band reuse
(qnative/band.py) cannot skip; transposed, the padding becomes rows, and the twin skips them like a landscape image.

The twin is not bit-identical to the original on the same image: tiles of the int8 re-grid, receptive-field row
windows and Winograd row pairs group pixels along rows, and fp32 sums run in a different order. Its int8 weights are
the original's codes, transposed (same per-channel scales), so the quantized function is the same up to those
groupings.
"""
from __future__ import annotations

import numpy as np
import torch

BOX_PERM = [1, 0, 3, 2]  # (l, t, r, b) -> (t, l, b, r)


def _swap(v):
    return tuple(v)[::-1] if isinstance(v, (tuple, list)) else v


def transpose_model(model: torch.nn.Module) -> list[str]:
    """Turn `model` (a fused ultralytics detector from zoo.load_ultralytics) into its transposed twin in place.

    Returns the module names of the box regression convs whose output channels were permuted."""
    from ultralytics.nn.modules import Detect

    seen = set()
    for name, m in model.named_modules():
        if isinstance(m, torch.nn.Conv2d):
            if id(m.weight) in seen:
                continue
            seen.add(id(m.weight))
            m.weight.data = m.weight.data.transpose(2, 3).contiguous()
            m.kernel_size, m.stride, m.dilation = _swap(m.kernel_size), _swap(m.stride), _swap(m.dilation)
            if not isinstance(m.padding, str):
                m.padding = _swap(m.padding)
            if getattr(m, "_reversed_padding_repeated_twice", None) is not None and not isinstance(m.padding, str):
                p = m.padding
                m._reversed_padding_repeated_twice = [p[1], p[1], p[0], p[0]]
        elif isinstance(m, torch.nn.MaxPool2d):
            m.kernel_size, m.stride, m.padding, m.dilation = (_swap(m.kernel_size), _swap(m.stride), _swap(m.padding),
                                                             _swap(m.dilation))
        elif isinstance(m, torch.nn.Upsample):
            sf = m.scale_factor
            assert not isinstance(sf, (tuple, list)) or sf[0] == sf[1], "non-square upsample"
            assert m.mode == "nearest", m.mode
        elif isinstance(m, (torch.nn.AvgPool2d, torch.nn.AdaptiveAvgPool2d, torch.nn.AdaptiveMaxPool2d,
                            torch.nn.ConvTranspose2d)):
            raise NotImplementedError(f"twin: {type(m).__name__} at {name}")
    det = [m for m in model.modules() if isinstance(m, Detect)]
    assert len(det) == 1, "one Detect head expected"
    det = det[0]
    assert det.reg_max == 1, "DFL heads (reg_max > 1) would permute groups of reg_max channels"
    names = []
    by_id = {id(m): n for n, m in model.named_modules()}
    for head in (getattr(det, "one2one_cv2", None), getattr(det, "cv2", None)):
        if head is None:
            continue
        for seq in head:
            last = seq[-1]
            assert isinstance(last, torch.nn.Conv2d) and last.out_channels == 4, last
            last.weight.data = last.weight.data[BOX_PERM].contiguous()
            last.bias.data = last.bias.data[BOX_PERM].contiguous()
            names.append(by_id[id(last)])
    return names


def transpose_quant(quant: dict, box_names: list[str]) -> dict:
    """quant {name_weight: (Q int8 [oc, ic, kh, kw], s float32 [oc...])} of the original -> the twin's codes"""
    box = {n.replace(".", "_") + "_weight" for n in box_names}
    out = {}
    for k, (Q, s) in quant.items():
        Qt = np.ascontiguousarray(np.asarray(Q).transpose(0, 1, 3, 2))
        st = np.asarray(s)
        if k in box:
            Qt, st = np.ascontiguousarray(Qt[BOX_PERM]), np.ascontiguousarray(st[BOX_PERM])
        out[k] = (Qt, st)
    missing = box - set(quant)
    assert not missing, f"box convs without codes: {sorted(missing)}"
    return out


def twin_output(y: np.ndarray) -> np.ndarray:
    """detections [..., 6] (x1, y1, x2, y2, score, class) of the twin -> the original image's frame (in place)"""
    y[..., [0, 1, 2, 3]] = y[..., [1, 0, 3, 2]]
    return y


F114 = np.float32(114) / np.float32(255)  # ultralytics LetterBox fill, after .float().div(255)


def is_portrait(x: np.ndarray) -> bool:
    """x [3, H, W] (or [1, 3, H, W]) float32 letterboxed input: padding columns at both sides and no padding rows"""
    x = x.reshape(x.shape[-3:])
    pad = x == F114
    cols = pad.all(axis=(0, 1))
    rows = pad.all(axis=(0, 2))
    return bool(cols[0] and cols[-1] and not rows[0] and not rows[-1])
