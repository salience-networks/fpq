"""Graph-level optimisation passes on the logical IR."""
from __future__ import annotations

import numpy as np
import torch

from .ir import VIEW_OPS, Graph, Node, Tensor
from .refeval import eval_node, to_torch

FUSABLE_ACTS = {"silu", "relu", "sigmoid", "relu6", "hardswish", "hardsigmoid"}
SINKABLE_UNARY = FUSABLE_ACTS
MAX_FOLD_BYTES = 64 << 20


def fold_constants(g: Graph) -> int:
    """Evaluate nodes whose inputs are all constants."""
    keep, folded = [], 0
    for n in g.nodes:
        if n.inputs and all(t.is_const for t in n.inputs) and sum(o.nbytes for o in n.outputs) < MAX_FOLD_BYTES:
            with torch.no_grad():
                vals = eval_node(n, [to_torch(t) for t in n.inputs])
            for o, v in zip(n.outputs, vals):
                o.const = v.contiguous().numpy().copy()
                o.producer = None
            folded += 1
        else:
            keep.append(n)
    g.nodes = keep
    return folded


def _single_user(users, t: Tensor, g: Graph) -> Node | None:
    us = users.get(t, [])
    if len(us) != 1 or t in g.outputs:
        return None
    return us[0]


def fold_affine_into_conv(g: Graph) -> int:
    """conv → mul/add by a per-channel constant (e.g. unfused BatchNorm) gets folded into weights/bias."""
    changed = 0
    while True:
        users = g.users()
        done = True
        for n in list(g.nodes):
            if n.op != "binary" or n.attrs["fn"] not in ("mul", "add", "sub", "div"):
                continue
            a, b = n.inputs
            if not b.is_const or a.producer is None or a.producer.op != "conv":
                continue
            conv = a.producer
            if conv.attrs["act"] != "none" or conv.attrs["has_res"] or _single_user(users, a, g) is not n:
                continue
            c = a.shape[1]
            k = np.asarray(b.const, np.float32)
            if k.size == 1:
                k = np.full(c, float(k.reshape(-1)[0]), np.float32)
            else:
                kk = k.reshape(k.shape[-3:] if k.ndim >= 3 else k.shape)
                if k.ndim < 3 or kk.shape[-2:] != (1, 1) or kk.shape[0] != c or any(s != 1 for s in k.shape[:-3]):
                    continue
                k = kk.reshape(c)
            w = conv.inputs[1].const.astype(np.float32)
            bias = conv.inputs[2].const.astype(np.float32)
            fn = n.attrs["fn"]
            if fn == "mul":
                w, bias = w * k[:, None, None, None], bias * k
            elif fn == "div":
                w, bias = w / k[:, None, None, None], bias / k
            elif fn == "add":
                bias = bias + k
            else:
                bias = bias - k
            conv.inputs[1] = Tensor(w.shape, "f32", name=conv.inputs[1].name, const=w)
            conv.inputs[2] = Tensor(bias.shape, "f32", name=conv.inputs[2].name, const=bias)
            out = n.outputs[0]
            conv.outputs = [out]
            out.producer = conv
            g.nodes.remove(n)
            changed += 1
            done = False
            break
        if done:
            return changed


def fuse_activations(g: Graph) -> int:
    users = g.users()
    fused = 0
    for n in list(g.nodes):
        if n.op != "unary" or n.attrs["fn"] not in FUSABLE_ACTS:
            continue
        src = n.inputs[0]
        p = src.producer
        if p is None or p.op != "conv" or p.attrs["act"] != "none" or _single_user(users, src, g) is not n:
            continue
        if p.attrs["has_res"]:
            p.attrs["res_pre"] = True  # act(conv + res)
        p.attrs["act"] = n.attrs["fn"]
        out = n.outputs[0]
        p.outputs = [out]
        out.producer = p
        g.nodes.remove(n)
        users = g.users()
        fused += 1
    return fused


def _root_producer_pos(t: Tensor, pos: dict[Node, int]) -> int:
    while t.producer is not None and t.producer.op in VIEW_OPS:
        t = t.producer.inputs[0]
    return -1 if t.producer is None else pos[t.producer]


def fuse_residual_add(g: Graph) -> int:
    fused = 0
    while True:
        users = g.users()
        pos = g.positions()
        hit = False
        for n in g.nodes:
            if n.op != "binary" or n.attrs["fn"] != "add":
                continue
            for c, r in ((n.inputs[0], n.inputs[1]), (n.inputs[1], n.inputs[0])):
                p = c.producer
                if (p is None or p.op != "conv" or p.attrs["has_res"] or r.is_const or r.shape != c.shape
                        or r.dtype != "f32" or _single_user(users, c, g) is not n):
                    continue
                if _root_producer_pos(r, pos) >= pos[p]:
                    continue
                # r must be fully available before the conv runs (views of it are created lazily)
                if r.producer is not None and pos[r.producer] > pos[p]:
                    # move the view chain producing r before the conv if it only depends on earlier values
                    chain, t = [], r
                    while t.producer is not None and t.producer.op in VIEW_OPS and pos[t.producer] > pos[p]:
                        chain.append(t.producer)
                        t = t.producer.inputs[0]
                    if t.producer is not None and pos[t.producer] > pos[p]:
                        continue
                    for v in chain:
                        g.nodes.remove(v)
                    idx = g.nodes.index(p)
                    for v in reversed(chain):
                        g.nodes.insert(idx, v)
                        idx += 1
                p.inputs.append(r)
                p.attrs["has_res"] = True
                p.attrs["res_pre"] = False  # residual after the (already fused) activation
                out = n.outputs[0]
                p.outputs = [out]
                out.producer = p
                g.nodes.remove(n)
                fused += 1
                hit = True
                break
            if hit:
                break
        if not hit:
            return fused


def sink_unary(g: Graph) -> int:
    """Move fusable activations above views/concats so that they can fuse into producing convs.

    sigmoid(cat(view(conv_a), view(conv_b))) -> cat(view(sigmoid(conv_a)), view(sigmoid(conv_b)))
    """
    moved = 0

    def can_reach_conv(t: Tensor, users) -> bool:
        p = t.producer
        if p is None or t in g.outputs:
            return False
        if p.op == "conv":
            return p.attrs["act"] == "none" and not p.attrs["has_res"] and len(users.get(t, [])) == 1
        if p.op in ("reshape", "permute", "slice") and len(users.get(t, [])) == 1:
            return len(users.get(p.inputs[0], [])) == 1 and can_reach_conv(p.inputs[0], users)
        if p.op == "cat" and len(users.get(t, [])) == 1:
            return all(len(users.get(x, [])) == 1 and can_reach_conv(x, users) for x in p.inputs)
        return False

    while True:
        users = g.users()
        hit = False
        for n in g.nodes:
            if n.op != "unary" or n.attrs["fn"] not in SINKABLE_UNARY:
                continue
            src = n.inputs[0]
            p = src.producer
            if p is None or p.op not in ("reshape", "permute", "slice", "cat"):
                continue
            if not can_reach_conv(src, users):
                continue
            fn = n.attrs["fn"]
            out = n.outputs[0]
            new_nodes = []
            new_inputs = []
            for x in p.inputs:
                u = Tensor(x.shape, x.dtype)
                new_nodes.append(Node("unary", [x], [u], fn=fn))
                new_inputs.append(u)
            p.inputs = new_inputs
            p.outputs = [out]
            out.producer = p
            idx = g.nodes.index(p)
            g.nodes[idx:idx] = new_nodes
            g.nodes.remove(n)
            moved += 1
            hit = True
            break
        if not hit:
            return moved


def fold_scalar_into_matmul(g: Graph) -> int:
    """matmul(view(x * s), y) -> matmul(view(x), y, alpha=s)."""
    folded = 0
    users = g.users()
    for n in g.nodes:
        if n.op != "matmul":
            continue
        for idx in (0, 1):
            t = n.inputs[idx]
            chain = []
            while t.producer is not None and t.producer.op in ("permute", "reshape", "slice", "expand") \
                    and _single_user(users, t, g) is not None:
                chain.append(t.producer)
                t = t.producer.inputs[0]
            p = t.producer
            if p is None or p.op != "binary" or p.attrs["fn"] not in ("mul", "div") or _single_user(users, t, g) is None:
                continue
            a, b = p.inputs
            if not (b.is_const and b.numel == 1):
                continue
            s = float(np.asarray(b.const).reshape(-1)[0])
            n.attrs["alpha"] = n.attrs.get("alpha", 1.0) * (s if p.attrs["fn"] == "mul" else 1.0 / s)
            consumer = chain[-1] if chain else n
            consumer.inputs = [a if x is t else x for x in consumer.inputs]
            folded += 1
            users = g.users()
    g.dce()
    return folded


def optimize(g: Graph, log=print) -> Graph:
    stats = {}
    stats["const_folded"] = fold_constants(g)
    stats["affine_folded"] = fold_affine_into_conv(g)
    stats["unary_sunk"] = sink_unary(g)
    stats["act_fused"] = fuse_activations(g)
    stats["res_fused"] = fuse_residual_add(g)
    stats["act_fused2"] = fuse_activations(g)
    stats["scalar_matmul"] = fold_scalar_into_matmul(g)
    stats["dce"] = g.dce()
    g.check()
    if log:
        log("passes: " + ", ".join(f"{k}={v}" for k, v in stats.items()))
        log("graph:  " + g.summary())
    return g
