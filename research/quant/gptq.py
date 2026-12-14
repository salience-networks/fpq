"""Hessian-aware (GPTQ/OBQ-style) integer rounding of conv weights.

For a conv with weight W (OC x K, K = IC*kh*kw in unfold order) and calibration inputs X (n x K im2col rows),
the output error of a quantized weight Q is ||(W - Q) X^T||^2 = tr((W-Q) H (W-Q)^T), H = X^T X.
GPTQ quantizes columns left to right and pushes each column's rounding error onto the not-yet-quantized
columns through H^{-1}, which keeps the per-row integer grid (scale) unchanged. Known technique; used here as
a component for the weight side.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


@torch.no_grad()
def conv_hessian(m: torch.nn.Conv2d, inputs: list[torch.Tensor], max_rows: int = 200_000) -> torch.Tensor:
    """H = sum_x unfold(x)^T unfold(x) over calibration inputs of this conv (float64)."""
    kh, kw = m.kernel_size
    K = m.in_channels // m.groups * kh * kw
    H = torch.zeros(K, K, dtype=torch.float64)
    n = 0
    g = torch.Generator().manual_seed(0)
    for x in inputs:
        cols = F.unfold(x.double(), (kh, kw), dilation=m.dilation, padding=m.padding, stride=m.stride)  # N,K,L
        cols = cols.transpose(1, 2).reshape(-1, K)
        if cols.shape[0] > max_rows // max(1, len(inputs)):
            idx = torch.randperm(cols.shape[0], generator=g)[: max_rows // max(1, len(inputs))]
            cols = cols[idx]
        H += cols.T @ cols
        n += cols.shape[0]
    return H / max(n, 1)


@torch.no_grad()
def gptq_quantize(W: torch.Tensor, H: torch.Tensor, scale: torch.Tensor, qmax: int, damp: float = 0.01,
                  block: int = 128) -> torch.Tensor:
    """Integer codes Q (same shape as W: OC x K) with |Q| <= qmax on the per-row grid `scale` (OC x 1)."""
    W = W.double().clone()
    OC, K = W.shape
    H = H.clone()
    dead = torch.diag(H) == 0
    H[dead, dead] = 1.0
    W[:, dead] = 0.0
    H += damp * torch.mean(torch.diag(H)) * torch.eye(K, dtype=H.dtype)
    Hinv = torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(H)), upper=True)
    s = scale.double().reshape(OC, 1)
    Q = torch.zeros_like(W)
    for i0 in range(0, K, block):
        i1 = min(i0 + block, K)
        W1 = W[:, i0:i1].clone()
        E1 = torch.zeros_like(W1)
        Hi = Hinv[i0:i1, i0:i1]
        for j in range(i1 - i0):
            w = W1[:, j:j + 1]
            q = torch.clamp(torch.round(w / s), -qmax, qmax)
            Q[:, i0 + j] = q[:, 0]
            err = (w - q * s) / Hi[j, j]
            W1[:, j:] -= err @ Hi[j:j + 1, j:]
            E1[:, j:j + 1] = err
        W[:, i1:] -= E1 @ Hinv[i0:i1, i1:]
    return Q.to(torch.float32)


def mse_scale(W: torch.Tensor, qmax: int, grid: int = 40) -> torch.Tensor:
    """Per-row scale minimising the plain rounding MSE over clipping ratios in [0.6, 1.0]."""
    amax = W.abs().amax(dim=1, keepdim=True).clamp_min(1e-12)
    best_s = amax / qmax
    best_e = torch.full_like(amax, float("inf"))
    for r in torch.linspace(0.6, 1.0, grid):
        s = amax * r / qmax
        e = ((torch.clamp(torch.round(W / s), -qmax, qmax) * s - W) ** 2).sum(dim=1, keepdim=True)
        better = e < best_e
        best_e = torch.where(better, e, best_e)
        best_s = torch.where(better, s, best_s)
    return best_s
