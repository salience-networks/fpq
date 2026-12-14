"""Reference (torch) semantics for every IR op: used for constant folding and for validating passes."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from .ir import Graph, Node, Tensor

TORCH_DTYPE = {"f32": torch.float32, "i64": torch.int64, "i32": torch.int32, "bool": torch.bool}


def _act(x: torch.Tensor, act: str) -> torch.Tensor:
    if act == "none":
        return x
    return UNARY[act](x)


UNARY = {
    "silu": F.silu,
    "relu": F.relu,
    "sigmoid": torch.sigmoid,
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
    if op == "upsample":
        return [F.interpolate(args[0], size=node.outputs[0].shape[2:], mode="nearest")]
    if op == "matmul":
        y = torch.matmul(args[0], args[1])
        if a.get("alpha", 1.0) != 1.0:
            y = y * a["alpha"]
        return [y]
    if op == "softmax":
        return [torch.softmax(args[0], a["dim"])]
    if op == "reduce_max":
        v, i = args[0].max(dim=a["dim"], keepdim=a.get("keepdim", False))
        return [v, i][: len(node.outputs)]
    if op == "topk":
        v, i = torch.topk(args[0], a["k"], dim=a["dim"], largest=a.get("largest", True), sorted=True)
        return [v, i]
    if op == "gather":
        return [torch.gather(args[0], a["dim"], args[1])]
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
