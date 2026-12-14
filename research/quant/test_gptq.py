"""Sanity check: GPTQ codes give lower output error tr(E H E^T) than round-to-nearest on the same grid."""
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from quant.gptq import gptq_quantize, mse_scale  # noqa: E402

torch.manual_seed(0)
torch.set_num_threads(1)
OC, K, n = 64, 288, 20000
A = torch.randn(K, K) * 0.3 + torch.eye(K)
X = torch.randn(n, K) @ A  # correlated inputs
W = torch.randn(OC, K) * 0.05
W[:, :5] *= 8  # a few heavy columns, like real conv weights
H = (X.T @ X / n).double()
for bits in (8, 6, 4):
    qmax = 2 ** (bits - 1) - 1
    s = mse_scale(W, qmax)
    rtn = torch.clamp(torch.round(W / s), -qmax, qmax) * s
    gq = gptq_quantize(W, H, s, qmax) * s
    err = lambda Wq: float(torch.trace((W - Wq).double() @ H @ (W - Wq).double().T))  # noqa: E731
    print(f"bits={bits}: output err RTN {err(rtn):.4e}  GPTQ {err(gq):.4e}  ratio {err(rtn) / err(gq):.2f}x, "
          f"codes in range: {bool((gq / s).round().abs().max() <= qmax)}")
