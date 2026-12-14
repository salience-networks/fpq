"""Reference (torch) semantics for every IR op: used for constant folding and for validating passes."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from .ir import Graph, Node, Tensor

TORCH_DTYPE = {"f32": torch.float32, "i64": torch.int64, "i32": torch.int32, "bool": torch.bool, "u8": torch.uint8}


def _bilinear(x: torch.Tensor, node: Node) -> torch.Tensor:
    """F.interpolate(mode="bilinear") as the export called it (scale factors, or the output size)"""
    a = node.attrs
    if a.get("sf"):
        return F.interpolate(x, scale_factor=a["sf"], mode="bilinear", align_corners=a["align_corners"])
    return F.interpolate(x, size=node.outputs[0].shape[2:], mode="bilinear", align_corners=a["align_corners"])


def _act(x: torch.Tensor, act: str) -> torch.Tensor:
    if act == "none":
        return x
    return UNARY[act](x)


UNARY = {
    "silu": F.silu,
    "relu": F.relu,
    "sigmoid": torch.sigmoid,
    "sigmoid_ps": torch.sigmoid,
    "tanh": torch.tanh,
    "exp": torch.exp,
    "neg": torch.neg,
    "hardswish": F.hardswish,
    "hardsigmoid": F.hardsigmoid,
    "relu6": F.relu6,
    "gelu": F.gelu,
    "abs": torch.abs,
    "sqrt": torch.sqrt,
    "log": torch.log,
    "cos": torch.cos,
    "sin": torch.sin,
}

BINARY = {
    "add": torch.add,
    "sub": torch.sub,
    "mul": torch.mul,
    "div": torch.div,
    "max": torch.maximum,
    "min": torch.minimum,
    "floordiv": lambda a, b: torch.div(a, b, rounding_mode="floor"),
    "remainder": torch.remainder,
    "pow": torch.pow,
}


def eval_node(node: Node, args: list[torch.Tensor]) -> list[torch.Tensor]:
    op, a = node.op, node.attrs
    if op == "conv":
        x, w, b = args[0], args[1], args[2] if a.get("has_bias") else None
        y = F.conv2d(x, w, b, a["stride"], a["padding"], a["dilation"], a["groups"])
        res = args[3] if a.get("has_res") else None
        if res is not None and a.get("res_up"):
            res = F.interpolate(res, scale_factor=a["res_up"], mode="nearest")
        if res is not None and a.get("res_pre"):
            y = y + res
        y = _act(y, a.get("act", "none"))
        if res is not None and not a.get("res_pre"):
            y = y + res
        return [y]
    if op == "unary":
        return [UNARY[a["fn"]](args[0])]
    if op == "binary":
        return [BINARY[a["fn"]](args[0], args[1])]
    if op == "cast":
        return [args[0].to(TORCH_DTYPE[node.outputs[0].dtype])]
    if op == "copy":
        return [args[0].reshape(node.outputs[0].shape).clone()]
    if op == "reshape":
        return [args[0].reshape(node.outputs[0].shape)]
    if op == "permute":
        return [args[0].permute(a["perm"])]
    if op == "slice":
        d, s, st = a["dim"], a["start"], a.get("step", 1)
        n = node.outputs[0].shape[d]
        return [args[0].narrow(d, s, (n - 1) * st + 1)[(slice(None),) * d + (slice(None, None, st),)]]
    if op == "expand":
        return [args[0].expand(node.outputs[0].shape)]
    if op == "cat":
        return [torch.cat(args, a["dim"])]
    if op == "maxpool":
        return [F.max_pool2d(args[0], a["kernel"], a["stride"], a["padding"], a["dilation"], a.get("ceil_mode", False))]
    if op == "avgpool_global":
        return [args[0].mean(dim=(2, 3), keepdim=True)]
    if op == "layernorm":
        return [F.layer_norm(args[0], (args[0].shape[-1],), args[1], args[2], a["eps"])]
    if op == "avgpool":
        return [F.avg_pool2d(args[0], a["kernel"], a["stride"], a["padding"], a["ceil_mode"], a["count_include_pad"],
                             a["divisor_override"] or None)]
    if op == "upsample":
        return [F.interpolate(args[0], size=node.outputs[0].shape[2:], mode="nearest")]
    if op == "upsample_bilinear":
        y = _bilinear(args[0], node)
        return [y + args[1] if a.get("has_res") else y]
    if op == "argmax":
        return [args[0].argmax(a["dim"], keepdim=a.get("keepdim", False))]
    if op == "argmax_u8":
        return [args[0].argmax(1).to(torch.uint8)]
    if op == "upargmax":
        return [_bilinear(args[0], node).argmax(1).to(torch.uint8)]
    if op == "depth_tail":
        t = args[0].clamp(a["lo"], a["hi"]) * a["a"] + a["b"]
        return [_bilinear(torch.exp(t), node)]
    if op == "matmul":
        y = torch.matmul(args[0], args[1])
        if a.get("alpha", 1.0) != 1.0:
            y = y * a["alpha"]
        return [y]
    if op == "softmax":
        return [torch.softmax(args[0], a["dim"])]
    if op == "reduce_max":
        v, i = (torch.sigmoid(args[0]) if a.get("sig") else args[0]).max(dim=a["dim"], keepdim=a.get("keepdim", False))
        return [v, i][: len(node.outputs)]
    if op == "topk":
        v, i = torch.topk(args[0], a["k"], dim=a["dim"], largest=a.get("largest", True), sorted=True)
        return [v, i]
    if op == "gather":
        return [torch.gather(args[0], a["dim"], args[1])]
    if op == "box_decode":
        b, an, s = args
        return [torch.cat([an - b[:, 0:2], an + b[:, 2:4]], dim=1) * s.reshape(1, 1, -1)]
    if op == "box_decode_gather":
        b, an, s, ai = args
        k = ai.reshape(-1)
        bg, ag, sg = b[:, :, k], an[:, :, k], s.reshape(-1)[k]
        return [(torch.cat([ag - bg[:, 0:2], ag + bg[:, 2:4]], dim=1) * sg.reshape(1, 1, -1)).permute(0, 2, 1)]
    if op == "head_topk":
        x, ti = args[0], args[1]
        s = torch.sigmoid(x[0][ti[0]]).reshape(1, -1)
        v, i = torch.topk(s, a["k"], dim=1, largest=True, sorted=True)
        return [v, i]
    raise NotImplementedError(f"eval_node: {op}")


def to_torch(t: Tensor) -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(t.const))


def run_graph(g: Graph, inputs: list[torch.Tensor], keep: bool = False):
    """Execute the IR with torch semantics. Returns outputs (and all values if keep)."""
    env: dict[int, torch.Tensor] = {}
    for t, v in zip(g.inputs, inputs):
        env[id(t)] = v
    with torch.no_grad():
        for n in g.nodes:
            args = [env[id(t)] if id(t) in env else to_torch(t) for t in n.inputs]
            outs = eval_node(n, args)
            for o, v in zip(n.outputs, outs):
                if tuple(v.shape) != o.shape:
                    raise AssertionError(f"shape mismatch in {n}: got {tuple(v.shape)}")
                env[id(o)] = v
    outs = [env[id(t)] if id(t) in env else to_torch(t) for t in g.outputs]
    return (outs, env) if keep else outs
