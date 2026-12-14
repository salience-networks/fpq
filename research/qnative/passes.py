"""Graph-level optimisation passes on the logical IR."""
from __future__ import annotations

import numpy as np
import torch

from .ir import VIEW_OPS, Graph, Node, Tensor
from .refeval import eval_node, to_torch

FUSABLE_ACTS = {"silu", "relu", "sigmoid", "relu6", "hardswish", "hardsigmoid", "gelu"}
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


def commute_upsample_conv(g: Graph, quant: dict) -> int:
    """conv1x1(cat(up2(x), y...)) -> act(conv1x1(cat(y...); W_rest) + b + up2(conv1x1(x; W_up))), int8 convs only.

    Exact: a 1x1 conv is per-pixel linear and nearest 2x upsampling copies pixels, so W_up . up2(x) = up2(W_up . x)
    and the channel sum over a concatenation splits into its parts (proofs/Proofs/QOnce.lean, section 8: commute_upsample). The
    low-resolution product z = W_up . x (no bias, no activation) is added before the activation through the conv's
    residual input, read at (oh >> 1, ow >> 1) (attrs res_up = 2). The upsampled tensor is never materialised and
    the conv runs over x at a quarter of the pixels. Weight codes split along input channels with the same per-OC
    scale, so the int8 weights are unchanged."""
    done = 0
    while True:
        users = g.users()
        hit = None
        for n in g.nodes:
            if n.op != "conv" or n.attrs["has_res"] or n.attrs["groups"] != 1:
                continue
            w = n.inputs[1]
            if (w.name not in quant or tuple(w.shape[2:]) != (1, 1) or tuple(n.attrs["stride"]) != (1, 1)
                    or tuple(n.attrs["padding"]) != (0, 0) or tuple(n.attrs["dilation"]) != (1, 1)):
                continue
            ct = n.inputs[0]
            cn = ct.producer
            if cn is None or cn.op != "cat" or cn.attrs["dim"] != 1 or _single_user(users, ct, g) is not n:
                continue
            ups = [i for i, t in enumerate(cn.inputs)
                   if t.producer is not None and t.producer.op == "upsample" and t.producer.attrs.get("mode") == "nearest"
                   and t.shape[2] == 2 * t.producer.inputs[0].shape[2] and t.shape[3] == 2 * t.producer.inputs[0].shape[3]
                   and _single_user(users, t, g) is cn]
            if len(ups) != 1 or len(cn.inputs) < 2:
                continue
            hit = (n, cn, ups[0])
            break
        if hit is None:
            return done
        n, cn, iu = hit
        w, b = n.inputs[1], n.inputs[2]
        Q, sw = quant[w.name]
        Q = np.asarray(Q)
        W = np.asarray(w.const, np.float32)
        offs = np.cumsum([0] + [t.shape[1] for t in cn.inputs])
        a0, a1 = int(offs[iu]), int(offs[iu + 1])
        rest = [i for i in range(len(cn.inputs)) if i != iu]
        ridx = np.concatenate([np.arange(offs[i], offs[i + 1]) for i in rest])
        up_t = cn.inputs[iu]
        un = up_t.producer
        x = un.inputs[0]
        oc = W.shape[0]
        w_lo = Tensor((oc, a1 - a0, 1, 1), "f32", name=w.name + "_uplo", const=np.ascontiguousarray(W[:, a0:a1]))
        w_hi = Tensor((oc, len(ridx), 1, 1), "f32", name=w.name + "_uphi", const=np.ascontiguousarray(W[:, ridx]))
        z_b = Tensor((oc,), "f32", name=w.name + "_uplo_bias", const=np.zeros(oc, np.float32))
        quant[w_lo.name] = (np.ascontiguousarray(Q[:, a0:a1]), sw)
        quant[w_hi.name] = (np.ascontiguousarray(Q[:, ridx]), sw)
        z = Tensor((x.shape[0], oc, x.shape[2], x.shape[3]), "f32")
        zn = Node("conv", [x, w_lo, z_b], [z], stride=(1, 1), padding=(0, 0), dilation=(1, 1), groups=1, act="none",
                  has_bias=True, has_res=False, res_pre=False)
        if len(rest) == 1:
            xr = cn.inputs[rest[0]]
            new_cat = None
        else:
            parts = [cn.inputs[i] for i in rest]
            xr = Tensor((ct_shape := cn.outputs[0].shape)[0:1] + (len(ridx),) + ct_shape[2:], "f32")
            new_cat = Node("cat", parts, [xr], dim=1)
        idx = g.nodes.index(n)
        g.nodes[idx:idx] = [zn] + ([new_cat] if new_cat is not None else [])
        n.inputs = [xr, w_hi, b, z]
        n.attrs["has_res"] = True
        n.attrs["res_pre"] = True  # act(W_hi . y + b + up2(z))
        n.attrs["res_up"] = 2
        g.nodes.remove(cn)
        g.nodes.remove(un)
        done += 1


def flatten_head_cat(g: Graph) -> int:
    """End2end heads with per-anchor extras (Segment26 mask coefficients, Pose26 keypoints, OBB26 angle) build
        P = permute(cat([cat([boxes, sigmoid(scores)], 1), extra], 1), (0, 2, 1))
    where Detect has P = permute(cat([boxes, sigmoid(scores)], 1)). The inner concatenation (its only user the outer
    one, same dim) is merged into the outer one, so the detection head rewrites below see the Detect pattern with
    extra concatenated parts. Pure data movement: exact. Restricted to 3-D [1, C, anchors] tensors whose outer cat
    feeds exactly one permute (the head), so backbone graphs are untouched."""
    done = 0
    while True:
        users = g.users()
        outs = {id(t) for t in g.outputs}
        hit = None
        for n in g.nodes:
            if n.op != "cat" or n.attrs["dim"] != 1 or n.outputs[0].ndim != 3 or id(n.outputs[0]) in outs:
                continue
            uo = users.get(n.outputs[0], [])
            if len(uo) != 1 or uo[0].op != "permute" or tuple(uo[0].attrs["perm"]) != (0, 2, 1):
                continue
            for i, t in enumerate(n.inputs):
                p = t.producer
                if (p is not None and p.op == "cat" and p.attrs["dim"] == 1 and id(t) not in outs
                        and users.get(t) == [n] and sum(x is t for x in n.inputs) == 1):
                    hit = (n, i, p)
                    break
            if hit:
                break
        if hit is None:
            return done
        n, i, p = hit
        n.inputs = n.inputs[:i] + list(p.inputs) + n.inputs[i + 1:]
        g.nodes.remove(p)
        done += 1


UPARG_MAXC = 32  # q8_dense.h PT2N_UPARG_MAXC: classes of the fused bilinear + argmax


def fuse_dense_heads(g: Graph) -> dict:
    """The tails of the dense-prediction exports, onto the q8_dense.h kernels (exact: the same operations in torch's
    order, see that header):
      SemanticSegment: upsample_bilinear (torch's order G) -> argmax(1) -> cast u8  =>  upargmax (never materialises the
                       full-resolution logits); argmax(1) -> cast u8 alone  =>  argmax_u8
      Depth:           max(x, lo) -> min(., hi) -> mul(., a) -> add(., b) -> exp -> upsample_bilinear (G, one channel)
                       =>  depth_tail (a, b: one-element constants, the cal_a / cal_b buffers);
                       upsample_bilinear -> add(., feat)  =>  upsample_bilinear with a residual input (has_res)
    Every intermediate must have the chain's next node as its only user (and not be a graph output)."""
    users = g.users()
    outs = {id(t) for t in g.outputs}

    def sole(t, op=None):
        us = users.get(t, [])
        if len(us) != 1 or id(t) in outs:
            return None
        return us[0] if op is None or us[0].op == op else None

    def scalar(t):
        if t.is_const and np.asarray(t.const).size == 1:
            return float(np.asarray(t.const, np.float32).reshape(-1)[0])
        return None

    stats = {"upargmax": 0, "argmax_u8": 0, "depth_tail": 0}
    for n in list(g.nodes):
        if n.op == "argmax" and n.attrs["dim"] == 1 and not n.attrs.get("keepdim") and n.inputs[0].ndim == 4:
            c = sole(n.outputs[0], "cast")
            if c is None or c.outputs[0].dtype != "u8" or n.inputs[0].shape[1] > 256:
                continue
            up = n.inputs[0].producer
            if (up is not None and up.op == "upsample_bilinear" and up.attrs["order"] == "G"
                    and sole(up.outputs[0]) is n and up.inputs[0].shape[1] <= UPARG_MAXC
                    and up.outputs[0].shape[2] >= up.inputs[0].shape[2]
                    and up.outputs[0].shape[3] >= up.inputs[0].shape[3]):  # upsampling: pt2n_upargmax never refuses
                new = Node("upargmax", [up.inputs[0]], [], **dict(up.attrs))
                drop = (up, n, c)
                stats["upargmax"] += 1
            else:
                new = Node("argmax_u8", [n.inputs[0]], [])
                drop = (n, c)
                stats["argmax_u8"] += 1
            y = c.outputs[0]
            new.outputs = [y]
            y.producer = new
            i = g.nodes.index(c)
            g.nodes[i] = new
            for d in drop[:-1]:
                g.nodes.remove(d)
            continue
        if n.op == "upsample_bilinear" and n.attrs["order"] == "G" and n.inputs[0].shape[1] == 1:
            # walk back exp <- add b <- mul a <- min hi <- max lo (IEEE add / mul / min / max are commutative, so
            # the constant may be either operand)
            chain, consts, t, nxt = [], [], n.inputs[0], n
            for want in ("exp", "add", "mul", "min", "max"):
                p = t.producer
                if p is None or sole(t) is not nxt or p.outputs[0].shape != n.inputs[0].shape:
                    break
                if want == "exp":
                    if not (p.op == "unary" and p.attrs["fn"] == "exp"):
                        break
                    t = p.inputs[0]
                else:
                    if not (p.op == "binary" and p.attrs["fn"] == want):
                        break
                    k = [scalar(v) for v in p.inputs]
                    if (k[0] is None) == (k[1] is None):
                        break
                    consts.append(k[0] if k[0] is not None else k[1])
                    t = p.inputs[1] if k[0] is not None else p.inputs[0]
                chain.append(p)
                nxt = p
            if len(chain) != 5:
                continue
            b, a, hi, lo = consts
            new = Node("depth_tail", [t], [], lo=lo, hi=hi, a=a, b=b, **dict(n.attrs))
            y = n.outputs[0]
            new.outputs = [y]
            y.producer = new
            g.nodes[g.nodes.index(n)] = new
            for d in chain:
                g.nodes.remove(d)
            stats["depth_tail"] += 1
    # Depth decoder: out = interpolate(out) + feat  =>  one upsample_bilinear with the residual input (pt2n_bilinear's
    # r: torch's separate add, one rounding after the interpolation; IEEE add is commutative, so either operand order)
    stats["bilinear_add"] = 0
    users = g.users()
    for n in list(g.nodes):
        if n.op != "upsample_bilinear" or len(n.inputs) != 1:
            continue
        ad = sole(n.outputs[0], "binary")
        if ad is None or ad.attrs["fn"] != "add" or ad.outputs[0].shape != n.outputs[0].shape:
            continue
        r = ad.inputs[1] if ad.inputs[0] is n.outputs[0] else ad.inputs[0]
        if r is n.outputs[0] or r.is_const or r.shape != n.outputs[0].shape or r.dtype != "f32":
            continue
        new = Node("upsample_bilinear", [n.inputs[0], r], [], has_res=True, **dict(n.attrs))
        y = ad.outputs[0]
        new.outputs = [y]
        y.producer = new
        g.nodes[g.nodes.index(ad)] = new
        g.nodes.remove(n)
        stats["bilinear_add"] += 1
    if any(stats.values()):
        g.check()
    return stats


Q8_MAX_OC_CHUNK = 512  # q8_kernels.h: the two-phase bodies hold Q8_PW_ABUF = 32 panels (16 OC each) per tile


def split_wide_convs(g: Graph, quant: dict, max_oc: int = Q8_MAX_OC_CHUNK) -> int:
    """int8 convs with more than `max_oc` outputs (the 1280-channel Classify conv, YOLO26x's 768-channel layers)
    become ceil(OC / max_oc) convs over output-channel ranges (multiples of 16, near-equal), concatenated along
    channels; the layout planner places every part straight into the one output buffer. Exact: each output channel
    is computed by its own row of codes and its own scale, bias and activation; a residual input is sliced alike.
    For quantize-once the parts are separate producer slots (each its own per-pixel step), which 1x1 consumers read
    split-K. Weight codes split along OC (quant gets <W>_oc<k>)."""
    done = 0
    for n in list(g.nodes):
        if n.op != "conv" or n.inputs[1].name not in quant or n.attrs["groups"] != 1:
            continue
        w, b = n.inputs[1], n.inputs[2]
        oc = w.shape[0]
        if oc <= max_oc:
            continue
        k = -(-oc // max_oc)
        step = -(-oc // (16 * k)) * 16
        bounds = [(o0, min(oc, o0 + step)) for o0 in range(0, oc, step)]
        Q, sw = quant[w.name]
        Q, sw = np.asarray(Q), np.asarray(sw).reshape(-1)
        W, B = np.asarray(w.const, np.float32), np.asarray(b.const, np.float32)
        y = n.outputs[0]
        r = n.inputs[3] if n.attrs["has_res"] else None
        new, parts = [], []
        for j, (o0, o1) in enumerate(bounds):
            wj = Tensor((o1 - o0,) + tuple(w.shape[1:]), "f32", name=f"{w.name}_oc{j}",
                        const=np.ascontiguousarray(W[o0:o1]))
            bj = Tensor((o1 - o0,), "f32", name=f"{w.name}_oc{j}_bias", const=np.ascontiguousarray(B[o0:o1]))
            quant[wj.name] = (np.ascontiguousarray(Q[o0:o1]), np.ascontiguousarray(sw[o0:o1]))
            ins = [n.inputs[0], wj, bj]
            if r is not None:
                rj = Tensor((r.shape[0], o1 - o0) + tuple(r.shape[2:]), r.dtype)
                new.append(Node("slice", [r], [rj], dim=1, start=o0, step=1))
                ins.append(rj)
            yj = Tensor((y.shape[0], o1 - o0) + tuple(y.shape[2:]), y.dtype)
            new.append(Node("conv", ins, [yj], **dict(n.attrs)))
            parts.append(yj)
        cat = Node("cat", parts, [], dim=1)
        cat.outputs = [y]
        y.producer = cat
        idx = g.nodes.index(n)
        g.nodes[idx:idx + 1] = new + [cat]
        done += 1
    if done:
        g.check()
    return done


def commute_sigmoid_head(g: Graph) -> int:
    """Detection head: s = sigmoid(z) consumed only by a max-reduction (values) and by gathers, through one
    concatenation, a permute and slices. Rewritten to run on the logits z:
        reduce_max(s)  -> reduce_max(z, sig=True)  = s(max z), with the exact inversion check of the fp32 sigmoid
        gather(s, i)   -> sigmoid_ps(gather(z, i))
    so the sigmoid runs on 8400 + 1000 * 80 values instead of 80 * 8400, and the class convs stay linear.

    Exact (bit-identical) for finite logits: an elementwise map commutes with any gather, and max_c s(z_c) = s(z*)
    (z* = max_c z_c) unless some z_c < z* has s(z_c) > s(z*). For the kernel's fp32 sigmoid (pt2n_sigmoid_ps, the
    conv-epilogue sigmoid) every such inversion is between adjacent floats z_c = pred(z*) with z* in [2^-5, 2^-2),
    exhaustively over all finite inputs (research/kernels/sig_inv.c); the reduction checks exactly that case
    (proofs/Proofs/Head.lean: sup_image_inversions). The gathered values get the same pt2n_sigmoid_ps."""
    done = 0
    users = g.users()
    outs = {id(t) for t in g.outputs}
    for sn in list(g.nodes):
        if sn.op != "unary" or sn.attrs.get("fn") != "sigmoid":
            continue
        s, z = sn.outputs[0], sn.inputs[0]
        us = users.get(s, [])
        if id(s) in outs or len(us) != 1 or us[0].op != "cat" or sum(t is s for t in us[0].inputs) != 1:
            continue
        cat = us[0]
        d = cat.attrs["dim"]
        pos = [i for i, t in enumerate(cat.inputs) if t is s][0]
        off = sum(t.shape[d] for t in cat.inputs[:pos])
        ln = s.shape[d]
        co = cat.outputs[0]
        uc = users.get(co, [])
        if id(co) in outs or len(uc) != 1 or uc[0].op != "permute":
            continue
        pn = uc[0]
        po = pn.outputs[0]
        dp = list(pn.attrs["perm"]).index(d)
        ok, s_slices = id(po) not in outs, []
        for sl in users.get(po, []):
            if sl.op != "slice" or sl.attrs["dim"] != dp or sl.attrs.get("step", 1) != 1:
                ok = False
                break
            a0, a1 = sl.attrs["start"], sl.attrs["start"] + sl.outputs[0].shape[dp]
            if a1 <= off or a0 >= off + ln:
                continue  # touches only the other concatenated parts
            if (a0, a1) != (off, off + ln) or id(sl.outputs[0]) in outs:
                ok = False
                break
            s_slices.append(sl)
        if not ok or not s_slices:
            continue
        cons = [(sl, c) for sl in s_slices for c in users.get(sl.outputs[0], [])]
        for sl, c in cons:
            so = sl.outputs[0]
            if c.op == "reduce_max":
                idx_used = len(c.outputs) > 1 and (users.get(c.outputs[1]) or id(c.outputs[1]) in outs)
                ok = ok and not idx_used and c.inputs[0] is so and not c.attrs.get("sig")
            elif c.op == "gather":
                ok = ok and c.inputs[0] is so and c.inputs[1] is not so
            else:
                ok = False
        if not ok or not cons:
            continue
        # rewrite
        cat.inputs[pos] = z
        g.nodes.remove(sn)
        for sl, c in cons:
            if c.op == "reduce_max":
                c.attrs["sig"] = True
                if len(c.outputs) > 1:
                    c.outputs = c.outputs[:1]
            else:
                go = c.outputs[0]
                g2 = Tensor(go.shape, go.dtype)
                un = Node("unary", [go], [g2], fn="sigmoid_ps")
                g.replace_uses(go, g2)
                g.nodes.insert(g.nodes.index(c) + 1, un)
        done += 1
        users = g.users()
    return done


def fuse_head_topk(g: Graph) -> int:
    """YOLO end2end selection after commute_sigmoid_head:
        m = reduce_max(z, sig=True); tv, ti = topk(m, K1); s = sigmoid_ps(gather(z, ti rows)); v, i = topk(s.view(-1), K2)
    -> v, i = head_topk(z, ti, tv). Every gathered row's maximum is one of the values tv (the class max is exact), so
    at least K2 <= K1 of the K1 * L values are >= tau = tv[K2 - 1]: the K2-th largest is >= tau, and the top-K2 (with
    the index order of ties) of the values >= tau, kept in index order, is the top-K2 of all of them
    (proofs/Proofs/Head.lean: topk_filter). One parallel pass gathers, applies the sigmoid and keeps the candidates
    >= tau on the cores that read the rows; the final selection runs on the few thousand candidates."""
    done = 0
    users = g.users()
    outs = {id(t) for t in g.outputs}
    for t2 in list(g.nodes):
        if t2.op != "topk" or not t2.attrs.get("largest", True) or t2.attrs["dim"] != t2.inputs[0].ndim - 1:
            continue
        v80 = t2.inputs[0]
        rs = v80.producer
        if rs is None or rs.op != "reshape" or v80.ndim != 2 or v80.shape[0] != 1:
            continue
        s = rs.inputs[0]
        sn = s.producer
        if sn is None or sn.op != "unary" or sn.attrs.get("fn") != "sigmoid_ps":
            continue
        gt = sn.inputs[0]
        gn = gt.producer
        if gn is None or gn.op != "gather" or gn.attrs["dim"] != 1 or gt.ndim != 3 or gt.shape[0] != 1:
            continue
        x, e = gn.inputs
        en = e.producer
        if en is None or en.op != "expand" or e.shape != gt.shape:
            continue
        r1 = en.inputs[0]
        r1n = r1.producer
        if r1n is None or r1n.op != "reshape" or r1.shape != (1, gt.shape[1], 1):
            continue
        ti = r1n.inputs[0]
        t1 = ti.producer
        if t1 is None or t1.op != "topk" or len(t1.outputs) != 2 or t1.outputs[1] is not ti or t1.attrs["dim"] != 1:
            continue
        tv = t1.outputs[0]
        mn = t1.inputs[0].producer
        if mn is None or mn.op != "reduce_max" or not mn.attrs.get("sig") or mn.inputs[0] is not x or mn.attrs["dim"] != 2:
            continue
        K1, K2, L = ti.shape[1], t2.attrs["k"], x.shape[2]
        if not (t1.attrs.get("largest", True) and t1.attrs.get("sorted", True) and K2 <= K1 and gt.shape[1] == K1
                and v80.shape[1] == K1 * L):
            continue
        if any(id(t) in outs or len(users.get(t, [])) != 1 for t in (gt, s, v80)):
            continue
        hn = Node("head_topk", [x, ti, tv], list(t2.outputs), k=K2, rows=K1, L=L)
        g.nodes.insert(g.nodes.index(t2), hn)
        for n in (t2, rs, sn, gn):
            g.nodes.remove(n)
        done += 1
        users = g.users()
    return done


def fuse_box_decode(g: Graph) -> int:
    """dist2bbox (xyxy) of the YOLO end2end head in one pass:
        mul(cat([sub(A, slice(B, 0:2)), add(A, slice(B, 2:4))], dim=1), S) -> box_decode(B, A, S)
    with A the [1, 2, N] anchor points and S the [1, N] strides (constants). Same fp32 operations per element
    (a subtraction or addition, then the product), so bit-identical; three tiny parallel nodes and two
    intermediates become one pass."""
    done = 0
    users = g.users()
    for mn in list(g.nodes):
        if mn.op != "binary" or mn.attrs.get("fn") != "mul":
            continue
        y, s = mn.inputs
        m = mn.outputs[0]
        if not s.is_const or m.ndim != 3 or m.shape[1] != 4 or s.shape not in ((1, m.shape[2]), (1, 1, m.shape[2])):
            continue
        yn = y.producer
        if yn is None or yn.op != "cat" or yn.attrs["dim"] != 1 or len(yn.inputs) != 2 or len(users.get(y, [])) != 1:
            continue
        u, v = yn.inputs
        un, vn = u.producer, v.producer
        if (un is None or vn is None or un.op != "binary" or vn.op != "binary" or un.attrs.get("fn") != "sub"
                or vn.attrs.get("fn") != "add" or len(users.get(u, [])) != 1 or len(users.get(v, [])) != 1):
            continue
        a, d0 = un.inputs
        a2, d1 = vn.inputs
        if a is not a2 or not a.is_const or a.shape != (1, 2, m.shape[2]):
            continue
        s0, s1 = d0.producer, d1.producer
        if (s0 is None or s1 is None or s0.op != "slice" or s1.op != "slice" or s0.inputs[0] is not s1.inputs[0]
                or len(users.get(d0, [])) != 1 or len(users.get(d1, [])) != 1):
            continue
        b = s0.inputs[0]
        if (b.shape != m.shape or s0.attrs["dim"] != 1 or s1.attrs["dim"] != 1 or s0.attrs.get("step", 1) != 1
                or s1.attrs.get("step", 1) != 1 or s0.attrs["start"] != 0 or s1.attrs["start"] != 2
                or d0.shape[1] != 2 or d1.shape[1] != 2):
            continue
        bn = Node("box_decode", [b, a, s], [m])
        g.nodes.insert(g.nodes.index(mn), bn)
        for n in (mn, yn, un, vn, s0, s1):
            g.nodes.remove(n)
        done += 1
        users = g.users()
    return done


def lazy_box_decode(g: Graph) -> int:
    """Decode only the selected boxes. In the end2end head
        C = cat([box_decode(B, A, S), Z], dim=1); P = permute(C, (0, 2, 1))
        boxes = slice(P, 2, 0:4) -> gather(boxes, expand(reshape(ai)))      (the final detections' anchors)
        scores = slice(P, 2, 4:)                                            (the class logits, per anchor)
    the decode is per anchor (its own B, A and S columns), so it commutes with the gather: the gather becomes
    box_decode_gather(B, A, S, ai), with the same fp32 operations per element, and the scores become permute(Z).
    C, P and the decode of all N anchors then die. Bit-identical.
    Heads with per-anchor extras (after flatten_head_cat: C = cat([box_decode, Z, E1, ...], dim=1)) are handled the
    same way: every other slice of P that covers exactly one part becomes permute(that part)."""
    done = 0
    users = g.users()
    outs = {id(t) for t in g.outputs}
    for bd in list(g.nodes):
        if bd.op != "box_decode":
            continue
        m = bd.outputs[0]
        cu = users.get(m, [])
        if len(cu) != 1 or cu[0].op != "cat" or cu[0].attrs["dim"] != 1 or len(cu[0].inputs) < 2:
            continue
        cn = cu[0]
        if cn.inputs[0] is not m or id(m) in outs:
            continue
        z = cn.inputs[1]
        c = cn.outputs[0]
        pu = users.get(c, [])
        if len(pu) != 1 or pu[0].op != "permute" or tuple(pu[0].attrs["perm"]) != (0, 2, 1) or id(c) in outs:
            continue
        pn = pu[0]
        p = pn.outputs[0]
        if id(p) in outs:
            continue
        sl = users.get(p, [])
        if len(sl) != len(cn.inputs) or any(s.op != "slice" or s.attrs["dim"] != 2 or s.attrs.get("step", 1) != 1
                                            for s in sl):
            continue
        s0 = next((s for s in sl if s.attrs["start"] == 0 and s.outputs[0].shape[2] == m.shape[1]), None)
        s1 = next((s for s in sl if s.attrs["start"] == m.shape[1] and s.outputs[0].shape[2] == z.shape[1]), None)
        if s0 is None or s1 is None or id(s0.outputs[0]) in outs:
            continue
        extra, off, ok = [], m.shape[1] + z.shape[1], True  # (slice, part) of the parts after Z
        for e in cn.inputs[2:]:
            se = next((s for s in sl if s.attrs["start"] == off and s.outputs[0].shape[2] == e.shape[1]), None)
            if se is None or e.ndim != 3:
                ok = False
                break
            extra.append((se, e))
            off += e.shape[1]
        if not ok:
            continue
        gu = users.get(s0.outputs[0], [])
        if len(gu) != 1 or gu[0].op != "gather" or gu[0].attrs["dim"] != 1:
            continue
        gn = gu[0]
        e = gn.inputs[1]
        en = e.producer
        if en is None or en.op != "expand" or e.shape != gn.outputs[0].shape:
            continue
        r = en.inputs[0]
        rn = r.producer
        if rn is None or rn.op != "reshape" or r.shape != (e.shape[0], e.shape[1], 1):
            continue
        ai = rn.inputs[0]
        if ai.dtype != "i64" or ai.shape != (e.shape[0], e.shape[1]):
            continue
        b, a, sc = bd.inputs
        nd = Node("box_decode_gather", [b, a, sc, ai], list(gn.outputs))
        g.nodes.insert(g.nodes.index(gn), nd)
        g.nodes.remove(gn)
        pz = Node("permute", [z], list(s1.outputs), perm=(0, 2, 1))
        g.nodes.insert(g.nodes.index(s1), pz)
        g.nodes.remove(s1)
        for se, e in extra:  # mask coefficients / keypoints / angle: their own permuted view
            pe = Node("permute", [e], list(se.outputs), perm=(0, 2, 1))
            g.nodes.insert(g.nodes.index(se), pe)
            g.nodes.remove(se)
        done += 1
        users = g.users()
    return done


def sparse_box_head(g: Graph, quant: dict, rows: int = 300, conf: float = 0.001) -> int:
    """Contract-exact sparse box branch (round 18, opt-in BuildOptions.q8_sparse; runtime/q8_sparse.h).
    After lazy_box_decode the box branch, per scale
        y1 = conv3x3(x); y2 = conv3x3(y1); y3 = conv1x1(y2); B = cat([reshape(y3) per scale], dim=2)
    is read only by box_decode_gather(B, A, S, ai), at the anchors ai of the selected rows. The validator reads the
    rows with conf > `conf` among the first `rows` (the rows are sorted by conf, so a prefix of nv rows). This pass
    moves the box branch after the selection, inserts a box_mask node (inputs: the sorted scores and ai) that writes
    the run list of every box conv (the tiles whose outputs the visible rows' boxes read, closed under the tile and
    window grids), marks the convs with q8sparse (they compute their runs only) and box_decode_gather with contract
    (rows >= nv get the box 0). The visible rows are bit-identical to the dense build's; the scores and classes of
    every row too. Returns the number of scales rewritten (0: pattern not found, graph unchanged)."""
    bdg = [n for n in g.nodes if n.op == "box_decode_gather"]
    ht = [n for n in g.nodes if n.op == "head_topk"]
    if len(bdg) != 1 or len(ht) != 1:
        return 0
    bdg, ht = bdg[0], ht[0]
    users = g.users()
    outs = {id(t) for t in g.outputs}
    B, A, S, ai = bdg.inputs
    scores = ht.outputs[0]
    cat = B.producer
    if (cat is None or cat.op != "cat" or cat.attrs["dim"] != 2 or users.get(B) != [bdg] or id(B) in outs
            or scores.dtype != "f32" or scores.ndim != 2 or ai.dtype != "i64" or ai.shape != scores.shape):
        return 0

    def conv_ok(n, k):
        if n is None or n.op != "conv":
            return False
        a, w = n.attrs, n.inputs[1]
        return (w.name in quant and a["groups"] == 1 and tuple(w.shape[2:]) == (k, k) and tuple(a["stride"]) == (1, 1)
                and tuple(a["padding"]) == ((k - 1) // 2,) * 2 and tuple(a["dilation"]) == (1, 1)
                and not a.get("has_res"))

    scales, chain, a0 = [], [], 0
    for v in cat.inputs:
        rn = v.producer
        if rn is None or rn.op != "reshape" or users.get(v) != [cat] or id(v) in outs:
            return 0
        y3 = rn.inputs[0]
        c3 = y3.producer
        if not conv_ok(c3, 1) or users.get(y3) != [rn] or id(y3) in outs:
            return 0
        y2 = c3.inputs[0]
        c2 = y2.producer
        if not conv_ok(c2, 3) or users.get(y2) != [c3] or id(y2) in outs:
            return 0
        y1 = c2.inputs[0]
        c1 = y1.producer
        if not conv_ok(c1, 3) or users.get(y1) != [c2] or id(y1) in outs:
            return 0
        H, W = y3.shape[2], y3.shape[3]
        if y1.shape[2:] != (H, W) or y2.shape[2:] != (H, W) or v.shape[2] != H * W:
            return 0
        scales.append((H, W, a0, c1.name, c2.name, c3.name))
        chain += [c1, c2, c3, rn]
        a0 += H * W
    if a0 != B.shape[2] or A.shape[-1] != a0:
        return 0
    chain.append(cat)
    moved = sorted(chain, key=g.positions().__getitem__)
    for n in moved:
        g.nodes.remove(n)
    mask = Node("box_mask", [scores, ai], [], side_effect=True, rows=int(rows), conf=float(np.float32(conf)),
                scales=scales)
    i = g.nodes.index(bdg)
    g.nodes[i:i] = [mask] + moved
    for k, (_, _, _, n1, n2, n3) in enumerate(scales):
        for j, nm in enumerate((n1, n2, n3)):
            next(n for n in moved if n.name == nm).attrs["q8sparse"] = (mask.name, k, j)
    bdg.attrs["contract"] = mask.name
    g.check()
    return len(scales)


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
