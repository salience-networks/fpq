"""Plain int8 post-training quantization emulation (the obvious, non-novel competitor).

Weights: per-output-channel symmetric int8 (|q| <= 127). Activations (every conv input): per-tensor asymmetric
uint8 with min/max (or percentile) calibrated on coco128 train images (disjoint from val2017).
Emulation: conv(dequant(q_x), dequant(q_w)) + bias in float32, i.e. the int32 accumulator scaled back.
"""
from __future__ import annotations

import glob
import os
import types

import numpy as np
import torch
import torch.nn.functional as F

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
CALIB_DIR = os.path.join(ROOT, "datasets", "coco128", "images", "train2017")


def calib_images(n: int = 64, imgsz=640, mode: str = "letterbox", files=None):
    """Letterboxed RGB float tensors in [0,1], NCHW, exactly like ultralytics' predictor preprocessing.
    imgsz: int or (H, W). mode 'crop': resize the short side to max(H, W) and center-crop (H, W), like ultralytics'
    classify preprocessing; 'stretch': resize to (H, W) ignoring the aspect ratio (LetterBox scale_fill, the depth
    predictor's preprocessing). files: image paths (default: the first n of coco128 train2017)."""
    import cv2
    from ultralytics.data.augment import LetterBox

    H, W = (imgsz, imgsz) if isinstance(imgsz, int) else (int(imgsz[0]), int(imgsz[1]))
    lb = LetterBox(new_shape=(H, W), auto=False, stride=32, scale_fill=mode == "stretch")
    files = sorted(glob.glob(os.path.join(CALIB_DIR, "*.jpg")))[:n] if files is None else list(files)[:n]
    for f in files:
        im = cv2.imread(f)
        if mode == "crop":
            h0, w0 = im.shape[:2]
            r = max(H, W) / min(h0, w0)
            im = cv2.resize(im, (max(W, round(w0 * r)), max(H, round(h0 * r))), interpolation=cv2.INTER_LINEAR)
            t, l = (im.shape[0] - H) // 2, (im.shape[1] - W) // 2
            im = im[t:t + H, l:l + W]
        else:
            im = lb(image=im)
        im = np.ascontiguousarray(im[..., ::-1].transpose(2, 0, 1))
        yield torch.from_numpy(im).float().unsqueeze(0) / 255.0


def fused_convs(model):
    return [(n, m) for n, m in model.named_modules() if isinstance(m, torch.nn.Conv2d)]


@torch.inference_mode()
def calibrate(model, n_images: int = 64, percentile: float | None = None) -> dict:
    """Per-conv input statistics: min/max (or the given two-sided percentile) of the conv input tensor."""
    stats, samples, hooks = {}, {}, []
    for name, m in fused_convs(model):
        def pre(mod, inp, name=name):
            x = inp[0].detach().float()
            lo, hi = float(x.min()), float(x.max())
            s = stats.setdefault(name, [lo, hi])
            s[0], s[1] = min(s[0], lo), max(s[1], hi)
            if percentile is not None:
                flat = x.flatten()
                idx = torch.randint(0, flat.numel(), (20000,), generator=torch.Generator().manual_seed(len(samples)))
                samples.setdefault(name, []).append(flat[idx])
        hooks.append(m.register_forward_pre_hook(pre))
    for x in calib_images(n_images):
        model(x)
    for h in hooks:
        h.remove()
    if percentile is not None:
        for name, chunks in samples.items():
            v = torch.cat(chunks)
            stats[name] = [float(torch.quantile(v, 1 - percentile / 100)), float(torch.quantile(v, percentile / 100))]
    return stats


@torch.inference_mode()
def calibrate_channels(model, n_images: int = 64, q: float | None = None) -> dict:
    """Per-conv, per-input-channel range: min/max (q=None) or the q / 1-q quantiles of each channel."""
    stats, hooks = {}, []
    for name, m in fused_convs(model):
        def pre(mod, inp, name=name):
            x = inp[0].detach().float().transpose(0, 1).reshape(inp[0].shape[1], -1)  # C x (N*H*W)
            if q is None:
                lo, hi = x.amin(1), x.amax(1)
            else:
                idx = torch.randint(0, x.shape[1], (min(x.shape[1], 20000),),
                                    generator=torch.Generator().manual_seed(0))
                xs = x[:, idx]
                lo, hi = torch.quantile(xs, 1 - q, dim=1), torch.quantile(xs, q, dim=1)
            if name in stats:
                a, b = stats[name]
                lo, hi = (torch.minimum(a, lo), torch.maximum(b, hi)) if q is None else (a + lo, b + hi)
            stats[name] = (lo, hi)
            stats.setdefault("_n_" + name, 0)
            stats["_n_" + name] += 1
        hooks.append(m.register_forward_pre_hook(pre))
    for x in calib_images(n_images):
        model(x)
    for h in hooks:
        h.remove()
    out = {}
    for name, v in stats.items():
        if name.startswith("_n_"):
            continue
        lo, hi = v
        if q is not None:  # quantiles were summed over images: average them
            lo, hi = lo / stats["_n_" + name], hi / stats["_n_" + name]
        out[name] = (lo.clamp(max=0.0), hi.clamp(min=0.0))
    return out


def chan_grid(lo: torch.Tensor, hi: torch.Tensor, qmax: int = 255):
    s = ((hi - lo) / qmax).clamp_min(1e-8)
    zp = torch.round(-lo / s)
    return s, zp


def apply_chan(model, cstats: dict, w_mode: str | None = "rtn", Hs: dict | None = None, bits: int = 8,
               skip_dw: bool = True):
    """Static per-input-channel u8 activations; the channel scales are folded into the weights before their
    per-output-channel int8 quantization (W' = W diag(s)), exactly what an integer pipeline with per-channel
    static grids computes. w_mode: 'rtn', 'gptq' (Hessian of the codes, H' = D^-1 H D^-1) or None (fp32)."""
    from quant.gptq import gptq_quantize, mse_scale

    qmax = 2 ** (bits - 1) - 1
    first = fused_convs(model)[0][0]
    for name, m in fused_convs(model):
        if m.groups > 1 and skip_dw:
            continue
        w = m.weight.data.float()
        OC, C = w.shape[:2]
        if name == first:
            s = torch.full((C,), 1.0 / 255.0)
            zp = torch.zeros(C)
        else:
            s, zp = chan_grid(*cstats[name])
        if w_mode is not None:
            wp = (w * s.reshape(1, C, 1, 1)).reshape(OC, -1)
            if w_mode == "rtn":
                sw = wp.abs().amax(1, keepdim=True).clamp_min(1e-12) / qmax
                Q = torch.clamp(torch.round(wp / sw), -qmax, qmax)
            else:
                kk = m.kernel_size[0] * m.kernel_size[1]
                dinv = (1.0 / s).repeat_interleave(kk).double()
                Hp = Hs[name] * dinv.reshape(-1, 1) * dinv.reshape(1, -1)
                sw = mse_scale(wp, qmax)
                Q = gptq_quantize(wp, Hp, sw, qmax)
            w = ((Q * sw).reshape(w.shape)) / s.reshape(1, C, 1, 1)
        m._q = dict(wdq=w, s=s.reshape(1, C, 1, 1), zp=zp.reshape(1, C, 1, 1))

        def fwd(self, x):
            q = self._q
            xq = torch.clamp(torch.round(x / q["s"]) + q["zp"], 0, 255)
            x = (xq - q["zp"]) * q["s"]
            return F.conv2d(x, q["wdq"], self.bias, self.stride, self.padding, self.dilation, self.groups)

        m.forward = types.MethodType(fwd, m)
    return model


def convt_k2s2(m) -> bool:
    """ConvTranspose2d(k=2, s=2) without padding/groups/dilation: qnative lowers it to 1x1 convs (depth-to-space)"""
    return (isinstance(m, torch.nn.ConvTranspose2d) and tuple(m.kernel_size) == (2, 2) and tuple(m.stride) == (2, 2)
            and tuple(m.padding) == (0, 0) and tuple(m.output_padding) == (0, 0) and m.groups == 1
            and tuple(m.dilation) == (1, 1))


def convt_lowered_weight(m) -> torch.Tensor:
    """[4*Cout, Cin] weight of the lowered 1x1 conv, rows (dy, dx, o): W'[(dy, dx, o), c] = W[c, o, dy, dx]"""
    return m.weight.data.float().permute(2, 3, 1, 0).reshape(4 * m.out_channels, m.in_channels)


# above this many im2col elements per hook call, sample output positions before gathering patches (high-resolution
# task inputs, e.g. semantic 1024x2048); never reached by the 640x640 detection builds, which stay bit-identical
UNFOLD_MAX_ELEMS = 1 << 26


def _sampled_cols(x: torch.Tensor, mod, rows: int, gen) -> torch.Tensor:
    """`rows` random im2col rows of conv `mod` on x (float64), without materialising the whole unfold"""
    N, C, H, W = x.shape
    kh, kw = mod.kernel_size
    sh, sw = mod.stride
    ph, pw = mod.padding
    dh, dw = mod.dilation
    OH = (H + 2 * ph - dh * (kh - 1) - 1) // sh + 1
    OW = (W + 2 * pw - dw * (kw - 1) - 1) // sw + 1
    pick = torch.randperm(N * OH * OW, generator=gen)[:rows]
    nn_, rem = pick // (OH * OW), pick % (OH * OW)
    oh, ow = rem // OW, rem % OW
    xp = F.pad(x, (pw, pw, ph, ph))
    iy = (oh * sh)[:, None] + torch.arange(kh)[None, :] * dh  # [rows, kh]
    ix = (ow * sw)[:, None] + torch.arange(kw)[None, :] * dw  # [rows, kw]
    patches = xp[nn_[:, None, None], :, iy[:, :, None], ix[:, None, :]]  # [rows, kh, kw, C]
    return patches.permute(0, 3, 1, 2).reshape(len(pick), C * kh * kw)  # F.unfold order: (c, kh, kw)


@torch.inference_mode()
def calibrate_hessians(model, n_images: int = 32, rows_per_image: int = 4096, imgsz=640, mode: str = "letterbox",
                       files=None) -> dict:
    """Per-conv input second moments H = E[u u^T] over im2col rows u (streamed, subsampled). imgsz/mode/files:
    the calibration images (calib_images); the defaults are the detection builds' (coco128 letterboxed to 640).
    ConvTranspose2d(k2, s2) layers get the Hessian of their lowered 1x1 conv (rows = input pixels)."""
    Hs, counts, hooks = {}, {}, []
    gen = torch.Generator().manual_seed(0)
    for name, m in fused_convs(model):
        if m.groups != 1:
            continue

        def pre(mod, inp, name=name):
            x = inp[0].double()
            kh, kw = mod.kernel_size
            N, C, H, W = x.shape
            OH = (H + 2 * mod.padding[0] - mod.dilation[0] * (kh - 1) - 1) // mod.stride[0] + 1
            OW = (W + 2 * mod.padding[1] - mod.dilation[1] * (kw - 1) - 1) // mod.stride[1] + 1
            if N * OH * OW * C * kh * kw > UNFOLD_MAX_ELEMS and N * OH * OW > rows_per_image:
                cols = _sampled_cols(x, mod, rows_per_image, gen)
            else:
                cols = F.unfold(x, (kh, kw), dilation=mod.dilation, padding=mod.padding, stride=mod.stride)
                cols = cols.transpose(1, 2).reshape(-1, cols.shape[1])
                if cols.shape[0] > rows_per_image:
                    cols = cols[torch.randperm(cols.shape[0], generator=gen)[:rows_per_image]]
            Hs[name] = Hs.get(name, 0) + cols.T @ cols
            counts[name] = counts.get(name, 0) + cols.shape[0]
        hooks.append(m.register_forward_pre_hook(pre))
    for name, m in model.named_modules():
        if not convt_k2s2(m):
            continue

        def pre_t(mod, inp, name=name):
            x = inp[0].double()
            cols = x.permute(0, 2, 3, 1).reshape(-1, x.shape[1])
            if cols.shape[0] > rows_per_image:
                cols = cols[torch.randperm(cols.shape[0], generator=gen)[:rows_per_image]]
            Hs[name] = Hs.get(name, 0) + cols.T @ cols
            counts[name] = counts.get(name, 0) + cols.shape[0]
        hooks.append(m.register_forward_pre_hook(pre_t))
    for x in calib_images(n_images, imgsz=imgsz, mode=mode, files=files):
        model(x)
    for h in hooks:
        h.remove()
    return {k: v / counts[k] for k, v in Hs.items()}


def gptq_codes(model, Hs: dict, bits: int = 8) -> dict:
    """GPTQ integer codes on an MSE-optimal per-output-channel grid: {conv name: (Q [OC,IC,KH,KW], s [OC])}.
    ConvTranspose2d(k2, s2) layers get the codes of their lowered 1x1 conv: Q [4*Cout, Cin, 1, 1] (rows (dy, dx, o))."""
    from quant.gptq import gptq_quantize, mse_scale

    qmax = 2 ** (bits - 1) - 1
    out = {}
    for name, m in fused_convs(model):
        if name not in Hs:
            continue
        W = m.weight.data.float().reshape(m.out_channels, -1)
        s = mse_scale(W, qmax)
        Q = gptq_quantize(W, Hs[name], s, qmax)
        out[name] = (Q.reshape(m.weight.shape), s.reshape(-1))
    for name, m in model.named_modules():
        if convt_k2s2(m) and name in Hs:
            W = convt_lowered_weight(m)
            s = mse_scale(W, qmax)
            Q = gptq_quantize(W, Hs[name], s, qmax)
            out[name] = (Q.reshape(W.shape[0], W.shape[1], 1, 1), s.reshape(-1))
    return out


def rtn_codes(model, bits: int = 8) -> dict:
    out = {}
    for name, m in fused_convs(model):
        if m.groups == 1:
            q, s = quant_weight_per_oc(m.weight.data.float(), bits)
            out[name] = (q, s.reshape(-1))
    return out


def gptq_weights(model, Hs: dict, bits: int = 8) -> dict:
    """GPTQ integer codes on an MSE-optimal per-output-channel grid; returns {conv name: dequantized weight}."""
    return {k: Q * s.reshape(-1, 1, 1, 1) for k, (Q, s) in gptq_codes(model, Hs, bits).items()}


def quant_weight_per_oc(w: torch.Tensor, bits: int = 8):
    qmax = 2 ** (bits - 1) - 1
    s = w.abs().amax(dim=(1, 2, 3), keepdim=True).clamp_min(1e-12) / qmax
    q = torch.clamp(torch.round(w / s), -qmax, qmax)
    return q, s


def act_qparams(lo: float, hi: float, bits: int = 8):
    lo, hi = min(lo, 0.0), max(hi, 0.0)
    qmax = 2 ** bits - 1
    s = max(hi - lo, 1e-8) / qmax
    zp = int(round(-lo / s))
    return s, zp


def apply_int8(model, stats: dict | None, w_bits: int | None = 8, a_bits: int | None = 8, a_mode: str = "tensor",
               skip=(), wdq_override: dict | None = None, stem_image: bool = True):
    """Swap each conv's forward for the fake-quant emulation.

    w_bits: per-output-channel symmetric weight bits (None = keep fp32).
    a_mode: 'tensor' (calibrated per-tensor asymmetric), 'pixel' (dynamic per-pixel asymmetric over channels),
            'none' (fp32 activations).
    """
    first = fused_convs(model)[0][0]
    for name, m in fused_convs(model):
        if name in skip or (a_mode in ("tensor", "mixed_tensor3") and name not in stats):
            continue
        if m.groups > 1 and a_mode in ("tile", "rtile", "row", "mixed_tensor3"):
            continue  # depthwise convs stay fp32 in the native plan (0.5% of MACs)
        w = m.weight.data.float()
        if wdq_override is not None and name in wdq_override:
            w = wdq_override[name]
        elif w_bits is not None:
            qw, sw = quant_weight_per_oc(w, w_bits)
            w = qw * sw
        mode = a_mode
        if a_mode in ("tile", "rtile", "row", "mixed_tensor3"):
            if name == first and stem_image:
                mode = "image"  # the network input is an 8-bit image: x*255 is exactly an integer
            elif m.kernel_size == (1, 1):
                mode = "pixel"
            elif a_mode == "mixed_tensor3":
                mode = "tensor"
        qd = dict(wdq=w.to(m.weight.dtype), mode=mode, qmax=2 ** (a_bits or 8) - 1)
        if mode == "tensor":
            qd["s"], qd["zp"] = act_qparams(*stats[name], bits=a_bits)
        m._q = qd

        def fwd(self, x):
            q = self._q
            if q["mode"] == "tensor":
                xq = torch.clamp(torch.round(x / q["s"]) + q["zp"], 0, q["qmax"])
                x = (xq - q["zp"]) * q["s"]
            elif q["mode"] == "image":
                x = torch.round(x * 255.0) / 255.0
            elif q["mode"] == "pixel":
                lo = x.amin(dim=1, keepdim=True).clamp(max=0.0)
                hi = x.amax(dim=1, keepdim=True).clamp(min=0.0)
                s = ((hi - lo) / q["qmax"]).clamp_min(1e-8)
                zp = torch.round(-lo / s)
                xq = torch.clamp(torch.round(x / s) + zp, 0, q["qmax"])
                x = (xq - zp) * s
            elif q["mode"] in ("tile", "rtile", "row"):
                return _rf_quant_conv(self, x, q["wdq"], q["qmax"], q["mode"])
            return F.conv2d(x, q["wdq"], self.bias, self.stride, self.padding, self.dilation, self.groups)

        m.forward = types.MethodType(fwd, m)
    return model


def _rf_quant_conv(m, x, wdq, qmax, mode, tile=6):
    """Conv whose im2col rows are quantized with one dynamic (scale, zero point) per group of output pixels.

    The range of a group is the union of its pixels' receptive fields (padding counts as 0). mode 'tile': groups
    of `tile` consecutive output pixels in row-major order (the native microkernel's tiles); 'row': one group per
    output row. Inside a group the conv is an exact integer GEMM scaled once, as in the native kernel.
    """
    N, C, H, W = x.shape
    kh, kw = m.kernel_size
    lo_p = x.amin(dim=1, keepdim=True).clamp(max=0.0)
    hi_p = x.amax(dim=1, keepdim=True).clamp(min=0.0)
    hi_rf = F.max_pool2d(hi_p, (kh, kw), m.stride, m.padding, m.dilation).clamp(min=0.0)
    lo_rf = -F.max_pool2d(-lo_p, (kh, kw), m.stride, m.padding, m.dilation).clamp(min=0.0)
    OH, OW = hi_rf.shape[2:]
    if mode == "row":
        hi_g = hi_rf.amax(dim=3, keepdim=True).expand(-1, -1, -1, OW)
        lo_g = lo_rf.amin(dim=3, keepdim=True).expand(-1, -1, -1, OW)
    elif mode == "rtile":  # tiles of `tile` pixels inside each output row (the qnative kernel)
        pad = (-OW) % tile
        hf = F.pad(hi_rf, (0, pad)).reshape(N, 1, OH, -1, tile).amax(dim=4, keepdim=True)
        lf = F.pad(lo_rf, (0, pad)).reshape(N, 1, OH, -1, tile).amin(dim=4, keepdim=True)
        hi_g = hf.expand(-1, -1, -1, -1, tile).reshape(N, 1, OH, -1)[..., :OW]
        lo_g = lf.expand(-1, -1, -1, -1, tile).reshape(N, 1, OH, -1)[..., :OW]
    else:
        P = OH * OW
        pad = (-P) % tile
        hf = F.pad(hi_rf.reshape(N, P), (0, pad)).reshape(N, -1, tile).amax(dim=2, keepdim=True)
        lf = F.pad(lo_rf.reshape(N, P), (0, pad)).reshape(N, -1, tile).amin(dim=2, keepdim=True)
        hi_g = hf.expand(-1, -1, tile).reshape(N, -1)[:, :P].reshape(N, 1, OH, OW)
        lo_g = lf.expand(-1, -1, tile).reshape(N, -1)[:, :P].reshape(N, 1, OH, OW)
    s = ((hi_g - lo_g) / qmax).clamp_min(1e-8).reshape(N, 1, OH * OW)
    zp = torch.round(-lo_g.reshape(N, 1, OH * OW) / s)
    cols = F.unfold(x, (kh, kw), dilation=m.dilation, padding=m.padding, stride=m.stride)  # N, K, L
    cq = torch.clamp(torch.round(cols / s) + zp, 0, qmax)
    cols = (cq - zp) * s
    y = torch.matmul(wdq.reshape(wdq.shape[0], -1), cols)  # N, OC, L
    if m.bias is not None:
        y = y + m.bias.reshape(1, -1, 1)
    return y.reshape(N, -1, OH, OW)
