"""torch.export → pt2native IR."""
from __future__ import annotations

import operator
from typing import Any, Callable

import numpy as np
import torch
from torch.fx.node import map_arg

from .ir import Graph, Node, Tensor

aten = torch.ops.aten

DT = {torch.float32: "f32", torch.int64: "i64", torch.int32: "i32", torch.bool: "bool", torch.uint8: "u8"}


class UnsupportedOp(NotImplementedError):
    pass


def _meta_list(n: torch.fx.Node) -> list:
    v = n.meta.get("val")
    if isinstance(v, (list, tuple)):
        return list(v)
    return [v]


class Importer:
    def __init__(self, ep: torch.export.ExportedProgram):
        self.ep = ep
        self.g = Graph()
        self.env: dict[torch.fx.Node, Any] = {}

    # ------------------------------------------------------------ helpers
    def new(self, val) -> Tensor:
        return Tensor(tuple(val.shape), DT[val.dtype])

    def const(self, arr, dtype: str = "f32") -> Tensor:
        arr = np.asarray(arr)
        if dtype == "f32":
            arr = arr.astype(np.float32)
        elif dtype == "i64":
            arr = arr.astype(np.int64)
        return Tensor(arr.shape, dtype, const=arr)

    def emit(self, op: str, inputs: list[Tensor], outs: list[Tensor], **attrs) -> list[Tensor]:
        self.g.nodes.append(Node(op, inputs, outs, **attrs))
        return outs

    def scalar_or_tensor(self, v, like_dtype: str) -> Tensor:
        if isinstance(v, Tensor):
            return v
        return self.const(np.array(v), like_dtype)

    @staticmethod
    def _leaves(args, kwargs):
        out = []
        torch.utils._pytree.tree_map(lambda v: out.append(v), (args, kwargs))
        return out

    def _all_const(self, args, kwargs) -> bool:
        leaves = self._leaves(args, kwargs)
        return all((not isinstance(v, Tensor)) or v.is_const for v in leaves)

    def _try_fold(self, n, args, kwargs):
        """Evaluate an op whose inputs are all constants (factories like arange, anchor grids, ...)."""
        if not self._all_const(args, kwargs) or n.target in (aten._assert_tensor_metadata.default,):
            return None
        to_t = lambda v: torch.from_numpy(np.ascontiguousarray(v.const)) if isinstance(v, Tensor) else v  # noqa: E731
        a, k = torch.utils._pytree.tree_map(to_t, (args, kwargs))
        try:
            with torch.no_grad():
                r = n.target(*a, **k)
        except Exception:
            return None

        def wrap(v):
            if isinstance(v, torch.Tensor):
                if v.dtype not in DT:
                    raise UnsupportedOp(f"constant of dtype {v.dtype}")
                t = self.const(v.detach().contiguous().numpy().copy(), DT[v.dtype])
                t.name = n.name
                return t
            return v
        return wrap(r) if not isinstance(r, (tuple, list)) else type(r)(wrap(v) for v in r)

    # ------------------------------------------------------------ main
    def run(self) -> Graph:
        ep = self.ep
        sig = ep.graph_signature
        lifted = {}
        lifted.update(sig.inputs_to_parameters)
        lifted.update(sig.inputs_to_buffers)
        lifted.update(sig.inputs_to_lifted_tensor_constants)
        state = dict(ep.state_dict)
        state.update(ep.constants)
        user_inputs = list(sig.user_inputs)
        for n in ep.graph.nodes:
            if n.op == "placeholder":
                if n.name in lifted:
                    v = state[lifted[n.name]]
                    v = v.detach().cpu()
                    dt = DT[v.dtype]
                    self.env[n] = self.const(v.numpy(), dt)
                    self.env[n].name = lifted[n.name].replace(".", "_")
                else:
                    t = self.new(n.meta["val"])
                    t.name = n.name
                    self.g.inputs.append(t)
                    self.env[n] = t
            elif n.op == "call_function":
                args = map_arg(n.args, lambda a: self.env[a])
                kwargs = map_arg(n.kwargs, lambda a: self.env[a])
                if n.target is operator.getitem:
                    self.env[n] = args[0][args[1]]
                    continue
                fn = HANDLERS.get(n.target)
                if fn is None or self._all_const(args, kwargs):
                    folded = self._try_fold(n, args, kwargs)
                    if folded is not None:
                        self.env[n] = folded
                        continue
                if fn is None:
                    raise UnsupportedOp(f"unsupported op {n.target} ({n.format_node()})")
                n_before = len(self.g.nodes)
                res = fn(self, n, *args, **kwargs)
                self.env[n] = res
                # name freshly produced tensors after the fx node (stable names for debugging)
                fresh = {id(o) for nd in self.g.nodes[n_before:] for o in nd.outputs}
                if isinstance(res, Tensor) and id(res) in fresh:
                    res.name = n.name
                elif isinstance(res, (list, tuple)):
                    for i, r in enumerate(res):
                        if isinstance(r, Tensor) and id(r) in fresh:
                            r.name = f"{n.name}_{i}"
            elif n.op == "output":
                outs = n.args[0]
                outs = outs if isinstance(outs, (list, tuple)) else [outs]
                self.g.outputs = [self.env[o] for o in outs]
        assert len(self.g.inputs) == len(user_inputs)
        return self.g


HANDLERS: dict[Callable, Callable] = {}


def handles(*targets):
    def deco(f):
        for t in targets:
            HANDLERS[t] = f
        return f
    return deco


# ---------------------------------------------------------------- conv / pooling
@handles(aten.conv2d.default)
def _conv2d(im: Importer, n, x, w, b=None, stride=(1, 1), padding=(0, 0), dilation=(1, 1), groups=1):
    return _conv(im, n, x, w, b, stride, padding, dilation, groups)


@handles(aten.convolution.default)
def _convolution(im, n, x, w, b, stride, padding, dilation, transposed, output_padding, groups):
    if transposed:
        return _conv_t2(im, n, x, w, b, stride, padding, output_padding, groups, dilation)
    return _conv(im, n, x, w, b, stride, padding, dilation, groups)


@handles(aten.conv_transpose2d.input)
def _conv_transpose2d(im, n, x, w, b=None, stride=(1, 1), padding=(0, 0), output_padding=(0, 0), groups=1,
                      dilation=(1, 1)):
    return _conv_t2(im, n, x, w, b, stride, padding, output_padding, groups, dilation)


def _conv_t2(im, n, x, w, b, stride, padding, output_padding, groups, dilation):
    """ConvTranspose2d with kernel 2, stride 2 (no padding, groups or dilation) as two 1x1 convs plus views:
        y[n, o, 2h + dy, 2w + dx] = b[o] + sum_c W[c, o, dy, dx] x[n, c, h, w]
    conv dy (dy = 0, 1) has the 2*Cout outputs (dx, o) of the output rows 2h + dy; reshape/permute/cat views
    interleave them, so the layout planner places both convs straight into y (each writes rows of one parity,
    channels contiguous: an NHWC view with row stride 2*yh). The weights are W'_dy[(dx, o), c] = W[c, o, dy, dx],
    named <W>_d2s<dy> (int8 codes: qbuild splits the codes of the [4*Cout, Cin, 1, 1] lowered weight)."""
    if (tuple(_pair(stride)) != (2, 2) or tuple(_pair(padding)) != (0, 0) or tuple(_pair(output_padding)) != (0, 0)
            or int(groups) != 1 or tuple(_pair(dilation)) != (1, 1) or len(x.shape) != 4 or not w.is_const
            or tuple(w.shape[2:]) != (2, 2)):
        raise UnsupportedOp("transposed convolution other than kernel 2 / stride 2")
    N, C, H, W = x.shape
    wc = np.asarray(w.const, np.float32)  # [Cin, Cout, 2, 2]
    co = wc.shape[1]
    bc = np.zeros(co, np.float32) if b is None else np.asarray(b.const, np.float32)
    y = im.new(n.meta["val"])
    assert y.shape == (N, co, 2 * H, 2 * W), (y.shape, x.shape)
    rows = []
    for dy in range(2):
        wd = np.ascontiguousarray(wc[:, :, dy, :].transpose(2, 1, 0).reshape(2 * co, C, 1, 1))  # [(dx, o), c]
        wt = im.const(wd)
        wt.name = f"{w.name}_d2s{dy}"
        bt = im.const(np.concatenate([bc, bc]))
        bt.name = f"{w.name}_d2s{dy}_bias"
        z = im.emit("conv", [x, wt, bt], [Tensor((N, 2 * co, H, W), "f32")], stride=(1, 1), padding=(0, 0),
                    dilation=(1, 1), groups=1, act="none", has_bias=True, has_res=False, res_pre=False)[0]
        z5 = im.emit("reshape", [z], [Tensor((N, 2, co, H, W), "f32")])[0]
        zp = im.emit("permute", [z5], [Tensor((N, co, H, W, 2), "f32")], perm=(0, 2, 3, 4, 1))[0]
        zr = im.emit("reshape", [zp], [Tensor((N, co, H, 2 * W), "f32")])[0]
        rows.append(im.emit("reshape", [zr], [Tensor((N, co, H, 1, 2 * W), "f32")])[0])
    t = im.emit("cat", rows, [Tensor((N, co, H, 2, 2 * W), "f32")], dim=3)[0]
    return im.emit("reshape", [t], [y])[0]


def _pair(v):
    if isinstance(v, int):
        return (v, v)
    v = list(v)
    return tuple(v * 2) if len(v) == 1 else tuple(v)


def _conv(im, n, x, w, b, stride, padding, dilation, groups):
    if isinstance(padding, str):
        raise UnsupportedOp("string padding")
    if len(x.shape) != 4:
        raise UnsupportedOp("only conv2d is supported")
    if not w.is_const:
        raise UnsupportedOp("conv with non-constant weight")
    y = im.new(n.meta["val"])
    ins = [x, w]
    if b is not None:
        ins.append(b)
    else:
        ins.append(im.const(np.zeros(w.shape[0], np.float32)))
    return im.emit("conv", ins, [y], stride=_pair(stride), padding=_pair(padding), dilation=_pair(dilation),
                   groups=int(groups), act="none", has_bias=True, has_res=False, res_pre=False)[0]


@handles(aten.max_pool2d.default)
def _maxpool(im, n, x, kernel, stride=(), padding=(0, 0), dilation=(1, 1), ceil_mode=False):
    stride = stride if stride else kernel
    y = im.new(n.meta["val"])
    return im.emit("maxpool", [x], [y], kernel=_pair(kernel), stride=_pair(stride), padding=_pair(padding),
                   dilation=_pair(dilation), ceil_mode=bool(ceil_mode))[0]


@handles(aten.max_pool2d_with_indices.default)
def _maxpool_idx(im, n, x, kernel, stride=(), padding=(0, 0), dilation=(1, 1), ceil_mode=False):
    return (_maxpool(im, n, x, kernel, stride, padding, dilation, ceil_mode), None)


@handles(aten.avg_pool2d.default)
def _avgpool(im, n, x, kernel, stride=(), padding=(0, 0), ceil_mode=False, count_include_pad=True,
             divisor_override=None):
    """F.avg_pool2d with PyTorch's window and divisor rules (YOLOv9 ADown / AConv: k2 s1 p0); output shape from the
    exported meta (ceil_mode included)"""
    stride = stride if stride else kernel
    y = im.new(n.meta["val"])
    return im.emit("avgpool", [x], [y], kernel=_pair(kernel), stride=_pair(stride), padding=_pair(padding),
                   ceil_mode=bool(ceil_mode), count_include_pad=bool(count_include_pad),
                   divisor_override=int(divisor_override or 0))[0]


@handles(aten.upsample_nearest2d.vec, aten.upsample_nearest2d.default)
def _upsample(im, n, x, *args, **kw):
    y = im.new(n.meta["val"])
    return im.emit("upsample", [x], [y], mode="nearest")[0]


@handles(aten.upsample_bilinear2d.vec, aten.upsample_bilinear2d.default)
def _upsample_bilinear(im, n, x, output_size=None, align_corners=False, scale_factors=None, *rest):
    """bilinear resize (Depth decoder / head, SemanticSegment export). attrs: align_corners, sf = the scale factors
    torch received ((sh, sw), or None when called with a size: then torch uses in / out), order = the CPU kernel
    torch runs for this NCHW-contiguous float input with more than one thread (UpSampleKernel.cpp,
    _use_channels_last_kernel_2d: 'CL' when OH + OW <= 128, else 'G'; q8_dense.h pt2n_bilin_torch_order)"""
    if n.target == aten.upsample_bilinear2d.default:  # (input, output_size, align_corners, scales_h, scales_w)
        sh = scale_factors
        sw = rest[0] if rest else None
        sf = (float(sh), float(sw)) if sh is not None and sw is not None else None
    else:
        sf = tuple(float(v) for v in scale_factors) if scale_factors is not None else None
    y = im.new(n.meta["val"])
    C, OH, OW = y.shape[1], y.shape[2], y.shape[3]
    order = "CL" if (OH + OW <= 128 or (torch.get_num_threads() == 1 and C == 3)) else "G"
    return im.emit("upsample_bilinear", [x], [y], align_corners=bool(align_corners), sf=sf, order=order)[0]


@handles(aten.argmax.default)
def _argmax(im, n, x, dim=None, keepdim=False):
    if dim is None:
        raise UnsupportedOp("argmax over all elements")
    return im.emit("argmax", [x], [im.new(n.meta["val"])], dim=dim % len(x.shape), keepdim=bool(keepdim))[0]


@handles(aten.adaptive_avg_pool2d.default)
def _adaptive_avg(im, n, x, size):
    if tuple(_pair(size)) != (1, 1):
        raise UnsupportedOp("adaptive_avg_pool2d to non-1x1")
    y = im.new(n.meta["val"])
    return im.emit("avgpool_global", [x], [y])[0]


# ---------------------------------------------------------------- elementwise
def _unary(fn):
    def h(im, n, x, *a, **k):
        return im.emit("unary", [x], [im.new(n.meta["val"])], fn=fn)[0]
    return h


for _t, _fn in [(aten.silu.default, "silu"), (aten.silu_.default, "silu"), (aten.relu.default, "relu"),
                (aten.relu_.default, "relu"), (aten.sigmoid.default, "sigmoid"), (aten.sigmoid_.default, "sigmoid"),
                (aten.tanh.default, "tanh"), (aten.exp.default, "exp"), (aten.neg.default, "neg"),
                (aten.hardswish.default, "hardswish"), (aten.hardswish_.default, "hardswish"),
                (aten.abs.default, "abs"), (aten.sqrt.default, "sqrt"),
                (aten.log.default, "log"), (aten.cos.default, "cos"), (aten.sin.default, "sin")]:
    HANDLERS[_t] = _unary(_fn)


@handles(aten.gelu.default)
def _gelu(im, n, x, approximate="none"):
    """exact (erf) GELU only: the tanh approximation is a different function (model-family study: ConvNeXt)"""
    if approximate != "none":
        raise UnsupportedOp(f"gelu(approximate={approximate!r})")
    return im.emit("unary", [x], [im.new(n.meta["val"])], fn="gelu")[0]


@handles(aten.native_layer_norm.default, aten.layer_norm.default)
def _layer_norm(im, n, x, normalized_shape, w=None, b=None, eps=1e-5, *rest):
    """LayerNorm over the last dim (ConvNeXt: channels-last blocks and LayerNorm2d); native_layer_norm's mean and
    rstd outputs are not produced (None)"""
    if len(normalized_shape) != 1 or normalized_shape[0] != x.shape[-1]:
        raise UnsupportedOp(f"layer_norm over {list(normalized_shape)} of {list(x.shape)}")
    k = int(normalized_shape[0])
    for t in (w, b):
        if t is not None and not t.is_const:
            raise UnsupportedOp("layer_norm with non-constant affine parameters")
    wc = im.const(np.ones(k, np.float32) if w is None else np.asarray(w.const, np.float32).reshape(k))
    bc = im.const(np.zeros(k, np.float32) if b is None else np.asarray(b.const, np.float32).reshape(k))
    vals = _meta_list(n)
    y = im.emit("layernorm", [x, wc, bc], [im.new(vals[0])], eps=float(eps))[0]
    return (y, None, None) if n.target is aten.native_layer_norm.default else y


HANDLERS[aten.hardsigmoid.default] = _unary("hardsigmoid")
HANDLERS[aten.relu6.default] = _unary("relu6")
HANDLERS[aten.hardsigmoid_.default] = _unary("hardsigmoid")


@handles(aten.hardtanh.default, aten.hardtanh_.default, aten.clamp.default, aten.clamp_.default)
def _clamp(im, n, x, lo=None, hi=None, *rest):
    """relu6 (clamp to [0, 6]) is a fusable activation; any other clamp lowers to max/min."""
    if n.target in (aten.hardtanh.default, aten.hardtanh_.default):
        lo = -1.0 if lo is None else lo
        hi = 1.0 if hi is None else hi
    out = im.new(n.meta["val"])
    if lo == 0 and hi == 6 and out.dtype == "f32":
        return im.emit("unary", [x], [out], fn="relu6")[0]
    y = x
    if lo is not None:
        c = im.scalar_or_tensor(lo, out.dtype)
        y = im.emit("binary", [y, c], [out if hi is None else Tensor(out.shape, out.dtype)], fn="max")[0]
    if hi is not None:
        c = im.scalar_or_tensor(hi, out.dtype)
        y = im.emit("binary", [y, c], [out], fn="min")[0]
    return y


def _binary(fn, reverse=False):
    def h(im, n, a, b, *rest, **kw):
        out = im.new(n.meta["val"])
        alpha = kw.get("alpha", rest[0] if rest else 1)
        dt = out.dtype
        a = im.scalar_or_tensor(a, dt)
        b = im.scalar_or_tensor(b, dt)
        if alpha != 1:
            b = im.emit("binary", [b, im.const(np.array(alpha), b.dtype)], [Tensor(b.shape, b.dtype)], fn="mul")[0]
        if reverse:
            a, b = b, a
        return im.emit("binary", [a, b], [out], fn=fn)[0]
    return h


for _t, _fn in [(aten.add.Tensor, "add"), (aten.add_.Tensor, "add"), (aten.add.Scalar, "add"),
                (aten.sub.Tensor, "sub"), (aten.sub.Scalar, "sub"), (aten.mul.Tensor, "mul"),
                (aten.mul_.Tensor, "mul"), (aten.mul.Scalar, "mul"), (aten.div.Tensor, "div"),
                (aten.div.Scalar, "div"), (aten.maximum.default, "max"), (aten.minimum.default, "min"),
                (aten.floor_divide.default, "floordiv"), (aten.remainder.Scalar, "remainder"),
                (aten.remainder.Tensor, "remainder"), (aten.pow.Tensor_Scalar, "pow")]:
    HANDLERS[_t] = _binary(_fn)
HANDLERS[aten.rsub.Scalar] = _binary("sub", reverse=True)


@handles(aten.div.Tensor_mode)
def _div_mode(im, n, a, b, rounding_mode=None):
    if rounding_mode == "floor":
        return _binary("floordiv")(im, n, a, b)
    if rounding_mode is None:
        return _binary("div")(im, n, a, b)
    raise UnsupportedOp(f"div rounding_mode={rounding_mode}")


@handles(aten.to.dtype, aten._to_copy.default, aten.to.dtype_layout)
def _to(im, n, x, *a, **k):
    out = im.new(n.meta["val"])
    if out.dtype == x.dtype:
        return x
    return im.emit("cast", [x], [out])[0]


@handles(aten.type_as.default)
def _type_as(im, n, x, other):
    out = im.new(n.meta["val"])
    if out.dtype == x.dtype:
        return x
    if x.is_const:
        t = im.const(np.asarray(x.const).astype(np.dtype(im_np(out.dtype))), out.dtype)
        t.name = n.name
        return t
    return im.emit("cast", [x], [out])[0]


def _factory(fill_arg: int | None, fill_value=None):
    """new_full / new_zeros / zeros_like ...: only the reference tensor's shape/dtype matter -> constant."""
    def h(im, n, *args, **kw):
        val = n.meta["val"]
        dt = DT[val.dtype]
        fill = fill_value if fill_arg is None else args[fill_arg]
        t = im.const(np.full(tuple(val.shape), fill, dtype=im_np(dt)), dt)
        t.name = n.name
        return t
    return h


HANDLERS[aten.new_full.default] = _factory(2)
HANDLERS[aten.full_like.default] = _factory(1)
for _t in (aten.new_zeros.default, aten.zeros_like.default, aten.new_empty.default, aten.empty_like.default):
    HANDLERS[_t] = _factory(None, 0)
for _t in (aten.new_ones.default, aten.ones_like.default):
    HANDLERS[_t] = _factory(None, 1)


def im_np(dt: str):
    return {"f32": np.float32, "i64": np.int64, "i32": np.int32, "bool": np.bool_}[dt]


@handles(aten.clone.default, aten.contiguous.default, aten.alias.default, aten.detach.default,
         aten.lift_fresh_copy.default, aten.dropout.default)
def _identity(im, n, x, *a, **k):
    return x


@handles(aten._assert_tensor_metadata.default, aten._assert_scalar.default)
def _ignore(im, n, *a, **k):
    return None


@handles(aten.batch_norm.default, aten._native_batch_norm_legit_no_training.default)
def _batch_norm(im, n, x, w, b, mean, var, *rest):
    if n.target is aten.batch_norm.default:
        eps = rest[2]
    else:
        eps = rest[1]
    c = x.shape[1]
    scale = w.const / np.sqrt(var.const + eps) if w is not None else 1.0 / np.sqrt(var.const + eps)
    shift = (b.const if b is not None else 0.0) - mean.const * scale
    bshape = (c,) + (1,) * (len(x.shape) - 2)
    y1 = im.emit("binary", [x, im.const(scale.reshape(bshape))], [Tensor(x.shape, "f32")], fn="mul")[0]
    y = im.emit("binary", [y1, im.const(shift.reshape(bshape))], [Tensor(x.shape, "f32")], fn="add")[0]
    if n.target is aten._native_batch_norm_legit_no_training.default:
        return (y, None, None)
    return y


# ---------------------------------------------------------------- views
@handles(aten.view.default, aten.reshape.default, aten._unsafe_view.default, aten.flatten.using_ints,
         aten.unsqueeze.default, aten.squeeze.dim, aten.squeeze.default, aten.squeeze.dims, aten.unflatten.int)
def _reshape(im, n, x, *a, **k):
    out = im.new(n.meta["val"])
    if out.shape == x.shape:
        return x
    return im.emit("reshape", [x], [out])[0]


@handles(aten.permute.default)
def _permute(im, n, x, dims):
    nd = len(x.shape)
    perm = tuple(d % nd for d in dims)
    if perm == tuple(range(nd)):
        return x
    return im.emit("permute", [x], [im.new(n.meta["val"])], perm=perm)[0]


@handles(aten.transpose.int)
def _transpose(im, n, x, d0, d1):
    nd = len(x.shape)
    perm = list(range(nd))
    d0, d1 = d0 % nd, d1 % nd
    perm[d0], perm[d1] = perm[d1], perm[d0]
    return im.emit("permute", [x], [im.new(n.meta["val"])], perm=tuple(perm))[0]


@handles(aten.t.default)
def _t(im, n, x):
    if len(x.shape) < 2:
        return x
    return im.emit("permute", [x], [im.new(n.meta["val"])], perm=(1, 0))[0]


@handles(aten.expand.default)
def _expand(im, n, x, size, *a, **k):
    out = im.new(n.meta["val"])
    if out.shape == x.shape:
        return x
    return im.emit("expand", [x], [out])[0]


def _slice_t(im, x: Tensor, dim: int, start: int, length: int, step: int = 1) -> Tensor:
    if start == 0 and length == x.shape[dim] and step == 1:
        return x
    shape = list(x.shape)
    shape[dim] = length
    return im.emit("slice", [x], [Tensor(shape, x.dtype)], dim=dim, start=start, step=step)[0]


@handles(aten.slice.Tensor)
def _slice(im, n, x, dim=0, start=None, end=None, step=1):
    dim %= len(x.shape)
    size = x.shape[dim]
    start = 0 if start is None else (start + size if start < 0 else start)
    end = size if end is None else (end + size if end < 0 else end)
    start, end = max(0, min(start, size)), max(0, min(end, size))
    length = max(0, (end - start + step - 1) // step)
    return _slice_t(im, x, dim, start, length, step)


@handles(aten.select.int)
def _select(im, n, x, dim, index):
    dim %= len(x.shape)
    index %= x.shape[dim]
    s = _slice_t(im, x, dim, index, 1)
    out = im.new(n.meta["val"])
    return im.emit("reshape", [s], [out])[0]


@handles(aten.split_with_sizes.default, aten.split_with_sizes_copy.default)
def _split_sizes(im, n, x, sizes, dim=0):
    dim %= len(x.shape)
    outs, off = [], 0
    for s in sizes:
        outs.append(_slice_t(im, x, dim, off, s))
        off += s
    return outs


@handles(aten.split.Tensor)
def _split(im, n, x, size, dim=0):
    dim %= len(x.shape)
    total = x.shape[dim]
    sizes = [size] * (total // size) + ([total % size] if total % size else [])
    return _split_sizes(im, n, x, sizes, dim)


@handles(aten.chunk.default)
def _chunk(im, n, x, chunks, dim=0):
    dim %= len(x.shape)
    total = x.shape[dim]
    size = (total + chunks - 1) // chunks
    return _split(im, n, x, size, dim)


@handles(aten.unbind.int)
def _unbind(im, n, x, dim=0):
    dim %= len(x.shape)
    outs = []
    for i, v in enumerate(_meta_list(n)):
        s = _slice_t(im, x, dim, i, 1)
        outs.append(im.emit("reshape", [s], [im.new(v)])[0])
    return outs


# ---------------------------------------------------------------- misc
@handles(aten.cat.default)
def _cat(im, n, tensors, dim=0):
    tensors = [t for t in tensors if t.numel > 0]
    out = im.new(n.meta["val"])
    if len(tensors) == 1:
        return tensors[0]
    return im.emit("cat", tensors, [out], dim=dim % len(out.shape))[0]


@handles(aten.matmul.default, aten.bmm.default, aten.mm.default)
def _matmul(im, n, a, b):
    out = im.new(n.meta["val"])
    if len(a.shape) < 2 or len(b.shape) < 2:
        raise UnsupportedOp("matmul with 1-D operand")
    return im.emit("matmul", [a, b], [out], alpha=1.0)[0]


@handles(aten.linear.default)
def _linear(im, n, x, w, b=None):
    if len(x.shape) == 1:
        raise UnsupportedOp("linear on 1-D input")
    if w.is_const and (b is None or b.is_const) and x.dtype == "f32":
        # constant weights: run as a 1x1 conv over the flattened rows (prepacked weights, fused bias/act)
        # rows map to the pixels of a single image: x[rows, K] -> [1, K, rows, 1] (free strided view)
        rows, k, oc = int(np.prod(x.shape[:-1])), x.shape[-1], w.shape[0]
        x3 = im.emit("reshape", [x], [Tensor((1, rows, 1, k), "f32")])[0]
        x4 = im.emit("permute", [x3], [Tensor((1, k, rows, 1), "f32")], perm=(0, 3, 1, 2))[0]
        w4 = im.const(np.asarray(w.const, np.float32).reshape(oc, k, 1, 1))
        w4.name = w.name  # the parameter's name: int8 codes of a Linear are looked up like a conv's (<module>_weight)
        bias = im.const(np.zeros(oc, np.float32) if b is None else np.asarray(b.const, np.float32))
        y4 = im.emit("conv", [x4, w4, bias], [Tensor((1, oc, rows, 1), "f32")], stride=(1, 1), padding=(0, 0),
                     dilation=(1, 1), groups=1, act="none", has_bias=True, has_res=False, res_pre=False)[0]
        y3 = im.emit("permute", [y4], [Tensor((1, rows, 1, oc), "f32")], perm=(0, 2, 3, 1))[0]
        return im.emit("reshape", [y3], [im.new(n.meta["val"])])[0]
    wt = im.emit("permute", [w], [Tensor((w.shape[1], w.shape[0]), w.dtype)], perm=(1, 0))[0]
    mm_shape = tuple(x.shape[:-1]) + (w.shape[0],)
    y = im.emit("matmul", [x, wt], [Tensor(mm_shape, "f32")], alpha=1.0)[0]
    if b is not None:
        y = im.emit("binary", [y, b], [im.new(n.meta["val"])], fn="add")[0]
    return y


@handles(aten.softmax.int, aten._softmax.default)
def _softmax(im, n, x, dim, *a):
    return im.emit("softmax", [x], [im.new(n.meta["val"])], dim=dim % len(x.shape))[0]


@handles(aten.max.dim)
def _max_dim(im, n, x, dim, keepdim=False):
    vals = _meta_list(n)
    return tuple(im.emit("reduce_max", [x], [im.new(vals[0]), im.new(vals[1])], dim=dim % len(x.shape),
                         keepdim=bool(keepdim)))


@handles(aten.amax.default)
def _amax(im, n, x, dims, keepdim=False):
    if len(dims) != 1:
        raise UnsupportedOp("amax over multiple dims")
    return im.emit("reduce_max", [x], [im.new(n.meta["val"])], dim=dims[0] % len(x.shape), keepdim=bool(keepdim))[0]


@handles(aten.topk.default)
def _topk(im, n, x, k, dim=-1, largest=True, sorted=True):
    vals = _meta_list(n)
    return tuple(im.emit("topk", [x], [im.new(vals[0]), im.new(vals[1])], k=int(k), dim=dim % len(x.shape),
                         largest=bool(largest)))


@handles(aten.gather.default)
def _gather(im, n, x, dim, index, sparse_grad=False):
    return im.emit("gather", [x, index], [im.new(n.meta["val"])], dim=dim % len(x.shape))[0]


@handles(aten.mean.dim)
def _mean(im, n, x, dims, keepdim=False, dtype=None):
    if sorted(d % len(x.shape) for d in dims) == [2, 3] and len(x.shape) == 4:
        y = im.emit("avgpool_global", [x], [Tensor((x.shape[0], x.shape[1], 1, 1), "f32")])[0]
        out = im.new(n.meta["val"])
        return y if out.shape == y.shape else im.emit("reshape", [y], [out])[0]
    raise UnsupportedOp("mean over non-spatial dims")


def import_exported(ep: torch.export.ExportedProgram) -> Graph:
    g = Importer(ep).run()
    g.dce()
    g.check()
    return g


def export_module(model: torch.nn.Module, example_inputs: tuple) -> torch.export.ExportedProgram:
    model = model.eval()
    with torch.no_grad():
        ep = torch.export.export(model, example_inputs, strict=False)
    # functionalize (turn in-place ops into pure ones) without decomposing anything
    ep = ep.run_decompositions({})
    return ep
