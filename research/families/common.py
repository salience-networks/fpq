"""Model-family study (2026-12-13): loaders and int8 weight conversion for the older Ultralytics YOLO detectors and
torchvision ImageNet CNNs, shared by build.py, eval_imagenet.py and bench_families.py.

Families
  yolo  models/<stem>.pt (YOLOv5u, v8, v9, v10, 11, 12): the module Ultralytics' ONNX exporter traces
        (qnative.zoo.load_ultralytics, max_det 1000), input [1, 3, 640, 640] in [0, 1] (letterboxed RGB)
  tv    torchvision DEFAULT ImageNet weights (models/torch/hub/checkpoints): BatchNorm folded into the convs (exact up to
        fp32 rounding), the weights' own Normalize inside the graph, input [1, 3, 224, 224] in [0, 1] (the weights'
        resize + centre crop); every engine runs this same wrapped module
"""
from __future__ import annotations

import glob
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "research"))

YOLO_STEMS = ["yolov5nu", "yolov8n", "yolov9t", "yolov10n", "yolo11n", "yolo12n",
              "yolov5su", "yolov8s", "yolov9s", "yolov10s", "yolo11s", "yolo12s"]
TV_STEMS = ["resnet18", "resnet50", "mobilenet_v2", "mobilenet_v3_large", "efficientnet_b0", "convnext_tiny"]
CALIB_DIR = os.path.join(ROOT, "datasets", "coco128", "images", "train2017")
TORCH_HUB = os.path.join(ROOT, "models", "torch", "hub")
# activations whose certified floor makes an int8 conv a quantize-once producer (q8plan.ACT_FLOOR)
FLOOR_ACTS = ("silu", "relu", "relu6", "hardswish", "sigmoid", "hardsigmoid")


def family(stem: str) -> str:
    if stem in TV_STEMS:
        return "tv"
    if stem in YOLO_STEMS or os.path.exists(os.path.join(ROOT, "models", stem + ".pt")):
        return "yolo"
    raise KeyError(stem)


# ------------------------------------------------------------------ torchvision
class Normalized(torch.nn.Module):
    """x in [0, 1] -> net((x - mean) / std): torchvision's Normalize (F.normalize: sub, then div) inside the graph"""

    def __init__(self, net, mean, std):
        super().__init__()
        self.net = net
        self.register_buffer("mean", torch.tensor(mean, dtype=torch.float32).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(std, dtype=torch.float32).view(1, 3, 1, 1))

    def forward(self, x):
        return self.net((x - self.mean) / self.std)


def fuse_bn(module: torch.nn.Module) -> int:
    """Fold every BatchNorm2d into the Conv2d it follows (eval statistics): adjacent pairs inside nn.Sequential and
    the convN / bnN attribute pairs of torchvision's ResNet stem and blocks. Returns the number of folds."""
    from torch.nn.utils.fusion import fuse_conv_bn_eval
    k = 0
    for m in module.modules():
        if isinstance(m, torch.nn.Sequential):
            names = list(m._modules)
            for a, b in zip(names, names[1:]):
                ca, cb = m._modules[a], m._modules[b]
                if isinstance(ca, torch.nn.Conv2d) and isinstance(cb, torch.nn.BatchNorm2d):
                    m._modules[a] = fuse_conv_bn_eval(ca, cb)
                    m._modules[b] = torch.nn.Identity()
                    k += 1
        for i in range(1, 4):
            c, b = getattr(m, f"conv{i}", None), getattr(m, f"bn{i}", None)
            if isinstance(c, torch.nn.Conv2d) and isinstance(b, torch.nn.BatchNorm2d):
                setattr(m, f"conv{i}", fuse_conv_bn_eval(c, b))
                setattr(m, f"bn{i}", torch.nn.Identity())
                k += 1
    left = [n for n, m in module.named_modules() if isinstance(m, torch.nn.BatchNorm2d)]
    assert not left, f"BatchNorm2d left unfolded: {left[:5]}"
    return k


def fold_layer_scale(net: torch.nn.Module) -> int:
    """ConvNeXt CNBlock: layer_scale * block(x) + x with block ending in Linear -> Permute: the per-channel scale
    is folded into that Linear's rows and bias (exact algebra, one fp32 rounding per weight), and the block's
    forward becomes block(x) + x (stochastic depth is the identity in eval). Keeps the scale out of the graph, where
    qnative's affine-folding pass would otherwise meet it next to an int8 layer."""
    import types
    from torchvision.models.convnext import CNBlock
    k = 0
    for m in net.modules():
        if isinstance(m, CNBlock):
            lin = [x for x in m.block if isinstance(x, torch.nn.Linear)][-1]
            s = m.layer_scale.data.reshape(-1)
            lin.weight.data.mul_(s[:, None])
            lin.bias.data.mul_(s)
            m.forward = types.MethodType(lambda self, x: self.block(x) + x, m)
            k += 1
    return k


def tv_weights(stem: str):
    import torchvision.models as tvm
    return tvm.get_model_weights(stem).DEFAULT


def load_tv(stem: str) -> torch.nn.Module:
    import torchvision.models as tvm
    torch.hub.set_dir(TORCH_HUB)
    w = tv_weights(stem)
    net = tvm.get_model(stem, weights=w).eval().float()
    fuse_bn(net)
    fold_layer_scale(net)
    t = w.transforms()
    model = Normalized(net, t.mean, t.std).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def tv_preprocess(stem: str, path: str) -> np.ndarray:
    """[1, 3, 224, 224] float32 in [0, 1]: the weights' transform (resize with antialias, centre crop, to float)
    without its Normalize, which the wrapped graph applies itself"""
    import torchvision.transforms.functional as TF
    from PIL import Image
    t = tv_weights(stem).transforms()
    img = Image.open(path).convert("RGB")
    img = TF.resize(img, t.resize_size, interpolation=t.interpolation, antialias=t.antialias)
    img = TF.center_crop(img, t.crop_size)
    x = TF.convert_image_dtype(TF.pil_to_tensor(img), torch.float)
    return np.ascontiguousarray(x.numpy()[None])


def last_linear(model: torch.nn.Module) -> str | None:
    names = [n for n, m in model.named_modules() if isinstance(m, torch.nn.Linear)]
    return names[-1] if names else None


def quant_layers(model: torch.nn.Module, fam: str) -> list[tuple[str, torch.nn.Module]]:
    """The layers converted to int8: every groups=1 Conv2d, plus (tv) every Linear but the final classifier;
    the Ultralytics DFL box-decoding conv (fixed weights 0..15, not a learned layer) stays fp32"""
    out = []
    head = last_linear(model) if fam == "tv" else None
    for n, m in model.named_modules():
        if isinstance(m, torch.nn.Conv2d) and m.groups == 1 and not n.endswith(".dfl.conv"):
            out.append((n, m))
        elif fam == "tv" and isinstance(m, torch.nn.Linear) and n != head:
            out.append((n, m))
    return out


def calib_inputs(fam: str, stem: str, n: int = 32):
    """the first n coco128 train images (disjoint from COCO val2017 and ImageNetV2) with the family's preprocessing"""
    if fam == "yolo":
        from quant import ptq
        yield from ptq.calib_images(n, imgsz=640, mode="letterbox")
        return
    for f in sorted(glob.glob(os.path.join(CALIB_DIR, "*.jpg")))[:n]:
        yield torch.from_numpy(tv_preprocess(stem, f))


@torch.inference_mode()
def hessians(model, layers, inputs, rows_per_image: int = 4096) -> dict:
    """H = E[u u^T] over the layer's input rows u (im2col rows for convs, token rows for Linear), float64, subsampled
    to rows_per_image per call like research/quant/ptq.calibrate_hessians"""
    Hs, counts, hooks = {}, {}, []
    gen = torch.Generator().manual_seed(0)
    for name, m in layers:
        def pre(mod, inp, name=name):
            x = inp[0].double()
            if isinstance(mod, torch.nn.Linear):
                cols = x.reshape(-1, x.shape[-1])
            else:
                kh, kw = mod.kernel_size
                cols = F.unfold(x, (kh, kw), dilation=mod.dilation, padding=mod.padding, stride=mod.stride)
                cols = cols.transpose(1, 2).reshape(-1, cols.shape[1])
            if cols.shape[0] > rows_per_image:
                cols = cols[torch.randperm(cols.shape[0], generator=gen)[:rows_per_image]]
            Hs[name] = Hs.get(name, 0) + cols.T @ cols
            counts[name] = counts.get(name, 0) + cols.shape[0]
        hooks.append(m.register_forward_pre_hook(pre))
    for x in inputs:
        model(x)
    for h in hooks:
        h.remove()
    return {k: v / counts[k] for k, v in Hs.items()}


def gptq_quant(model, fam: str, stem: str, n_calib: int = 32) -> dict:
    """{weight tensor name in the IR: (Q int8 [OC, IC, KH, KW], s float32 [OC])} by GPTQ on an MSE-optimal
    per-output-channel grid (research/quant/gptq.py), Hessians from n_calib calibration images"""
    from quant.gptq import gptq_quantize, mse_scale
    layers = quant_layers(model, fam)
    Hs = hessians(model, layers, calib_inputs(fam, stem, n_calib))
    out = {}
    for name, m in layers:
        W = m.weight.data.float().reshape(m.weight.shape[0], -1)
        s = mse_scale(W, 127)
        Q = gptq_quantize(W, Hs[name], s, 127)
        shape = tuple(m.weight.shape) if W.ndim and m.weight.ndim == 4 else (W.shape[0], W.shape[1], 1, 1)
        out[name.replace(".", "_") + "_weight"] = (Q.reshape(shape).numpy().astype(np.int8),
                                                   s.reshape(-1).numpy().astype(np.float32))
    return out


# ------------------------------------------------------------------ both families
def load(stem: str) -> tuple[torch.nn.Module, tuple]:
    """(module, example input shape)"""
    if family(stem) == "tv":
        return load_tv(stem), (1, 3, 224, 224)
    from qnative import zoo
    return zoo.load_ultralytics(os.path.join(ROOT, "models", stem + ".pt"), imgsz=640, max_det=1000), (1, 3, 640, 640)


def sample_input(stem: str) -> np.ndarray:
    """one real image with the family's preprocessing (Ultralytics' bus.jpg)"""
    img = os.path.join(os.path.dirname(__import__("ultralytics").__file__), "assets", "bus.jpg")
    if family(stem) == "tv":
        return tv_preprocess(stem, img)
    from qbuild import load_image
    return load_image(img, 640)
