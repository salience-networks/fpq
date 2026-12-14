"""Op-level correctness tests: compile small modules with pt2native and compare against PyTorch."""
import os
import sys
import traceback

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import pt2native  # noqa: E402

OUT = os.path.join(os.path.dirname(__file__), "..", "artifacts", "tests")


class ConvAct(nn.Module):
    def __init__(self, c1, c2, k=3, s=1, p=None, g=1, act=True, d=1):
        super().__init__()
        p = k // 2 * d if p is None else p
        self.conv = nn.Conv2d(c1, c2, k, s, p, groups=g, dilation=d, bias=True)
        self.act = nn.SiLU() if act else nn.Identity()

    def forward(self, x):
        return self.act(self.conv(x))


class Stem(nn.Module):
    def __init__(self):
        super().__init__()
        self.a = ConvAct(3, 16, 3, 2)
        self.b = ConvAct(16, 32, 3, 2)

    def forward(self, x):
        return self.b(self.a(x))


class C2fLike(nn.Module):
    def __init__(self, c=32):
        super().__init__()
        self.cv1 = ConvAct(c, 2 * c, 1)
        self.m1a, self.m1b = ConvAct(c, c, 3), ConvAct(c, c, 3)
        self.m2a, self.m2b = ConvAct(c, c, 3), ConvAct(c, c, 3)
        self.cv2 = ConvAct(4 * c, 2 * c, 1)

    def forward(self, x):
        y = list(self.cv1(x).chunk(2, 1))
        y.append(y[-1] + self.m1b(self.m1a(y[-1])))
        y.append(y[-1] + self.m2b(self.m2a(y[-1])))
        return self.cv2(torch.cat(y, 1))


class WinoRes(nn.Module):
    """Bottleneck: two 3x3 convs (Winograd path) with a fused residual, fed from a channel slice."""

    def __init__(self, c=48):
        super().__init__()
        self.pre = ConvAct(c, 2 * c, 1)
        self.a, self.b = ConvAct(c, c, 3), ConvAct(c, c, 3)

    def forward(self, x):
        y1, y2 = self.pre(x).chunk(2, 1)
        return torch.cat([y1, y2 + self.b(self.a(y2))], 1)


class MBv3Block(nn.Module):
    """Inverted residual with hardswish, squeeze-excite (GAP -> 1x1 -> relu -> 1x1 -> hardsigmoid), relu6."""

    def __init__(self, c=24, e=72):
        super().__init__()
        self.expand = nn.Conv2d(c, e, 1)
        self.dw = nn.Conv2d(e, e, 3, 1, 1, groups=e)
        self.se1, self.se2 = nn.Conv2d(e, 18, 1), nn.Conv2d(18, e, 1)
        self.proj = nn.Conv2d(e, c, 1)

    def forward(self, x):
        y = F.hardswish(self.expand(x))
        y = F.relu6(self.dw(y))
        s = F.hardsigmoid(self.se2(F.relu(self.se1(F.adaptive_avg_pool2d(y, 1)))))
        return x + self.proj(y * s)


class GroupedRes(nn.Module):
    """RegNet-style group conv (group width 8) with a fused residual."""

    def __init__(self, c=64):
        super().__init__()
        self.a = ConvAct(c, c, 1)
        self.g = nn.Conv2d(c, c, 3, 1, 1, groups=c // 8)

    def forward(self, x):
        return F.relu(self.g(self.a(x)) + x)


class MLPHead(nn.Module):
    """Global pool -> flatten -> linear (const weights lowered to 1x1 conv) and a token MLP on [B, T, C]."""

    def __init__(self, c=40):
        super().__init__()
        self.conv = nn.Conv2d(3, c, 3, 2, 1)
        self.fc1, self.fc2 = nn.Linear(c, 50), nn.Linear(50, 10)
        self.tok = nn.Linear(c, 24)

    def forward(self, x):
        f = F.relu(self.conv(x))
        cls = self.fc2(F.gelu(self.fc1(f.mean((2, 3)))))
        tokens = self.tok(f.flatten(2).transpose(1, 2))  # [B, HW, 24]
        return cls, tokens


class DWRes(nn.Module):
    def __init__(self, c=40):
        super().__init__()
        self.dw = ConvAct(c, c, 3, 1, g=c)
        self.dw2 = ConvAct(c, c, 5, 2, g=c, act=False)
        self.pw = ConvAct(c, 24, 1)

    def forward(self, x):
        y = x + self.dw(x)
        return self.pw(self.dw2(y))


class SPPFLike(nn.Module):
    def __init__(self, c=32):
        super().__init__()
        self.cv1 = ConvAct(c, c // 2, 1)
        self.cv2 = ConvAct(c * 2, c, 1)
        self.m = nn.MaxPool2d(5, 1, 2)

    def forward(self, x):
        y = [self.cv1(x)]
        y.extend(self.m(y[-1]) for _ in range(3))
        return self.cv2(torch.cat(y, 1)) + x


class UpCat(nn.Module):
    def __init__(self):
        super().__init__()
        self.a = ConvAct(16, 32, 3, 2)
        self.up = nn.Upsample(scale_factor=2, mode="nearest")
        self.c = ConvAct(48, 16, 1)

    def forward(self, x):
        return self.c(torch.cat([self.up(self.a(x)), x], 1))


class Attn(nn.Module):
    def __init__(self, dim=64, num_heads=2, attn_ratio=0.5):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.key_dim = int(self.head_dim * attn_ratio)
        self.scale = self.key_dim ** -0.5
        h = dim + self.key_dim * num_heads * 2
        self.qkv = ConvAct(dim, h, 1, act=False)
        self.proj = ConvAct(dim, dim, 1, act=False)
        self.pe = ConvAct(dim, dim, 3, 1, g=dim, act=False)

    def forward(self, x):
        B, C, H, W = x.shape
        N = H * W
        qkv = self.qkv(x)
        q, k, v = qkv.view(B, self.num_heads, self.key_dim * 2 + self.head_dim, N).split(
            [self.key_dim, self.key_dim, self.head_dim], dim=2)
        attn = (q.transpose(-2, -1) @ k) * self.scale
        attn = attn.softmax(dim=-1)
        x = (v @ attn.transpose(-2, -1)).view(B, C, H, W) + self.pe(v.reshape(B, C, H, W))
        return self.proj(x) + x


class OddChannels(nn.Module):
    def __init__(self):
        super().__init__()
        self.a = ConvAct(7, 20, 3, 1)
        self.b = ConvAct(20, 37, 1, act=False)
        self.c = nn.Conv2d(37, 12, 3, 1, 1, groups=1)
        self.g = nn.Conv2d(12, 12, 3, 1, 2, groups=2, dilation=2)

    def forward(self, x):
        return torch.sigmoid(self.g(self.c(self.b(self.a(x)))))


class HeadLike(nn.Module):
    def __init__(self, nc=10, k=25):
        super().__init__()
        self.box = nn.ModuleList([nn.Conv2d(16, 4, 1), nn.Conv2d(16, 4, 1)])
        self.cls = nn.ModuleList([nn.Conv2d(16, nc, 1), nn.Conv2d(16, nc, 1)])
        self.nc, self.k = nc, k
        anchors = torch.rand(2, 16 * 16 + 8 * 8)
        self.register_buffer("anchors", anchors)
        self.register_buffer("strides", torch.cat([torch.full((256,), 8.0), torch.full((64,), 16.0)])[None])

    def forward(self, x):
        x2 = F.max_pool2d(x, 2)
        feats = [x, x2]
        boxes = torch.cat([self.box[i](f).view(1, 4, -1) for i, f in enumerate(feats)], -1)
        scores = torch.cat([self.cls[i](f).view(1, self.nc, -1) for i, f in enumerate(feats)], -1)
        lt, rb = boxes.chunk(2, 1)
        a = self.anchors.unsqueeze(0)
        dbox = torch.cat([a - lt, a + rb], 1) * self.strides
        y = torch.cat([dbox, scores.sigmoid()], 1).permute(0, 2, 1)
        bx, sc = y.split([4, self.nc], dim=-1)
        idx = sc.max(dim=-1)[0].topk(self.k, dim=1)[1]
        sc = sc.gather(1, idx[..., None].expand(-1, -1, self.nc))
        sc2, i2 = sc.flatten(1).topk(self.k, dim=1)
        lab = (i2 % self.nc)[..., None].float()
        bsel = bx.gather(1, idx.gather(1, i2 // self.nc)[..., None].expand(-1, -1, 4))
        return torch.cat([bsel, sc2[..., None], lab], -1), y


CASES = [
    ("conv3x3_silu", lambda: ConvAct(16, 32, 3), (1, 16, 20, 20)),
    ("stem_im2col", Stem, (1, 3, 64, 48)),
    ("c2f_inplace_cat", C2fLike, (1, 32, 24, 20)),
    ("dw_residual", DWRes, (1, 40, 17, 23)),
    ("sppf", SPPFLike, (1, 32, 20, 20)),
    ("upsample_cat", UpCat, (1, 16, 16, 16)),
    ("attention", Attn, (1, 64, 10, 10)),
    ("odd_channels_groups", OddChannels, (1, 7, 13, 11)),
    ("head_topk_gather", HeadLike, (1, 16, 16, 16)),
    ("batch2_conv", lambda: nn.Sequential(ConvAct(8, 24, 3, 2), ConvAct(24, 24, 1)), (2, 8, 15, 15)),
    ("wino_odd", lambda: ConvAct(20, 24, 3), (1, 20, 29, 22)),
    ("wino_res_b2", lambda: WinoRes(48), (2, 48, 18, 22)),
    ("wino_big", lambda: ConvAct(128, 160, 3), (1, 128, 24, 24)),
    ("mbv3_block_se", MBv3Block, (1, 24, 19, 17)),
    ("mlp_head_linear", MLPHead, (2, 3, 22, 18)),
    ("grouped_conv_res", lambda: GroupedRes(), (1, 64, 15, 13)),
]


def run_case(name, make, shape, threads=4):
    torch.manual_seed(0)
    m = make().eval()
    x = torch.randn(*shape)
    with torch.no_grad():
        ref = m(x)
    refs = list(ref) if isinstance(ref, (tuple, list)) else [ref]
    nm = pt2native.compile_module(m, (x,), os.path.join(OUT, name), name, log=None)
    nm.set_threads(threads)
    outs = nm(x.numpy())
    worst = 0.0
    for r, o in zip(refs, outs):
        r = r.numpy()
        assert r.shape == o.shape, (r.shape, o.shape)
        scale = max(1.0, float(np.abs(r).max()))
        err = float(np.abs(r - o).max()) / scale
        worst = max(worst, err)
    # repeat with 1 thread to check determinism of the parallel decomposition
    nm.set_threads(1)
    outs1 = nm(x.numpy())
    same = all(np.array_equal(a, b) for a, b in zip(outs, outs1))
    nm.close()
    return worst, same


def main():
    only = sys.argv[1:]
    failed = 0
    for name, make, shape in CASES:
        if only and name not in only:
            continue
        try:
            err, same = run_case(name, make, shape)
            ok = err < 2e-5
            failed += not ok
            print(f"{'PASS' if ok else 'FAIL'}  {name:24s} rel_err={err:.2e}  threads-invariant={same}", flush=True)
        except Exception:
            failed += 1
            print(f"ERROR {name}")
            traceback.print_exc()
    print("failed:", failed)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
