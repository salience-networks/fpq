"""pt2native intermediate representation.

The IR is a flat, topologically ordered list of nodes over static-shape tensors (logical PyTorch
dimension order). View ops (reshape/permute/slice/expand) are explicit nodes that never execute:
the layout planner turns them into (storage, offset, strides) aliases, exactly like PyTorch views.
"""
from __future__ import annotations

import itertools
from typing import Iterable

import numpy as np

DTYPE_SIZE = {"f32": 4, "i64": 8, "i32": 4, "bool": 1, "u8": 1}
CTYPE = {"f32": "float", "i64": "int64_t", "i32": "int32_t", "bool": "uint8_t", "u8": "uint8_t"}
NP_DTYPE = {"f32": np.float32, "i64": np.int64, "i32": np.int32, "bool": np.bool_, "u8": np.uint8}

VIEW_OPS = {"reshape", "permute", "slice", "expand"}
# Ops that compute on channels-last 4D tensors with the channel dim innermost (stride 1).
CHANNELS_LAST_OPS = {"conv", "maxpool", "avgpool", "upsample", "upsample_bilinear", "upargmax", "depth_tail", "argmax_u8"}
NHWC = (0, 2, 3, 1)

_ids = itertools.count()


class Tensor:
    __slots__ = ("name", "shape", "dtype", "const", "producer", "order", "strides", "offset", "storage",
                 "place", "kind", "mem_offset", "nbytes_storage")

    def __init__(self, shape: Iterable[int], dtype: str = "f32", name: str | None = None,
                 const: np.ndarray | None = None):
        self.shape = tuple(int(s) for s in shape)
        self.dtype = dtype
        self.const = const
        self.producer: Node | None = None
        self.name = name or f"t{next(_ids)}"
        # layout (filled by the layout planner)
        self.order: tuple[int, ...] | None = None  # physical dim order, outermost first
        self.strides: tuple[int, ...] | None = None  # in elements
        self.offset = 0  # in elements, relative to the storage root
        self.storage: Tensor | None = None  # root tensor owning the memory
        self.place = None  # (parent_tensor) when placed inside another tensor's memory
        self.kind = None  # 'arena' | 'input' | 'output' | 'const' for storage roots
        self.mem_offset = None  # byte offset of a storage root in its memory region
        self.nbytes_storage = 0

    @property
    def ndim(self) -> int:
        return len(self.shape)

    @property
    def numel(self) -> int:
        n = 1
        for s in self.shape:
            n *= s
        return n

    @property
    def nbytes(self) -> int:
        return self.numel * DTYPE_SIZE[self.dtype]

    @property
    def is_const(self) -> bool:
        return self.const is not None

    def __repr__(self) -> str:
        c = " const" if self.is_const else ""
        return f"%{self.name}<{self.dtype}{list(self.shape)}{c}>"


class Node:
    __slots__ = ("op", "inputs", "outputs", "attrs", "name")

    def __init__(self, op: str, inputs: list[Tensor], outputs: list[Tensor], name: str | None = None, **attrs):
        self.op = op
        self.inputs = list(inputs)
        self.outputs = list(outputs)
        self.attrs = attrs
        self.name = name or f"n{next(_ids)}"
        for o in self.outputs:
            o.producer = self

    def __repr__(self) -> str:
        a = ", ".join(f"{k}={v}" for k, v in self.attrs.items() if not isinstance(v, np.ndarray))
        return f"{self.outputs} = {self.op}({self.inputs}{', ' + a if a else ''})"


class Graph:
    def __init__(self):
        self.nodes: list[Node] = []
        self.inputs: list[Tensor] = []
        self.outputs: list[Tensor] = []

    # ---------------------------------------------------------------- queries
    def users(self) -> dict[Tensor, list[Node]]:
        u: dict[Tensor, list[Node]] = {}
        for n in self.nodes:
            for t in n.inputs:
                u.setdefault(t, []).append(n)
        return u

    def positions(self) -> dict[Node, int]:
        return {n: i for i, n in enumerate(self.nodes)}

    def tensors(self) -> list[Tensor]:
        seen: dict[int, Tensor] = {}
        for t in self.inputs:
            seen[id(t)] = t
        for n in self.nodes:
            for t in itertools.chain(n.inputs, n.outputs):
                seen.setdefault(id(t), t)
        return list(seen.values())

    # ---------------------------------------------------------------- edits
    def replace_uses(self, old: Tensor, new: Tensor, after: Node | None = None) -> None:
        """Replace every use of `old` by `new` (optionally only in nodes after `after`)."""
        active = after is None
        for n in self.nodes:
            if not active:
                active = n is after
                continue
            n.inputs = [new if t is old else t for t in n.inputs]
        self.outputs = [new if t is old else t for t in self.outputs]

    def dce(self) -> int:
        live: set[int] = {id(t) for t in self.outputs}
        keep: list[Node] = []
        for n in reversed(self.nodes):
            if any(id(o) in live for o in n.outputs) or n.attrs.get("side_effect"):
                keep.append(n)
                for t in n.inputs:
                    live.add(id(t))
        removed = len(self.nodes) - len(keep)
        self.nodes = keep[::-1]
        return removed

    def check(self) -> None:
        """Verify topological order and SSA."""
        avail = {id(t) for t in self.inputs}
        produced: set[int] = set()
        for n in self.nodes:
            for t in n.inputs:
                if not (t.is_const or id(t) in avail):
                    raise AssertionError(f"use before def: {t} in {n}")
            for o in n.outputs:
                if id(o) in produced:
                    raise AssertionError(f"tensor produced twice: {o}")
                produced.add(id(o))
                avail.add(id(o))
                if o.producer is not n:
                    raise AssertionError(f"bad producer link: {o} in {n}")
        for t in self.outputs:
            if not (t.is_const or id(t) in avail):
                raise AssertionError(f"output not produced: {t}")

    def summary(self) -> str:
        from collections import Counter
        c = Counter(n.op + (f":{n.attrs['fn']}" if "fn" in n.attrs else "") for n in self.nodes)
        return ", ".join(f"{k}={v}" for k, v in sorted(c.items(), key=lambda kv: -kv[1]))

    def dump(self) -> str:
        return "\n".join(repr(n) for n in self.nodes)


# ---------------------------------------------------------------- stride helpers

def dense_strides(shape: tuple[int, ...], order: tuple[int, ...] | None = None) -> tuple[int, ...]:
    """Strides of a dense tensor whose dims are laid out in `order` (outermost first)."""
    nd = len(shape)
    order = tuple(range(nd)) if order is None else order
    strides = [0] * nd
    acc = 1
    for d in reversed(order):
        strides[d] = acc
        acc *= shape[d]
    return tuple(strides)


def order_from_strides(shape: tuple[int, ...], strides: tuple[int, ...]) -> tuple[int, ...]:
    """Physical dim order (outermost first). Size-1 dims sort to the outside to keep orders canonical."""
    return tuple(sorted(range(len(shape)), key=lambda d: (shape[d] != 1, -strides[d], d)))


def view_strides(old_shape, old_strides, new_shape):
    """torch's computeStride: strides of `old.view(new_shape)` or None if not viewable."""
    old_shape, old_strides, new_shape = list(old_shape), list(old_strides), list(new_shape)
    numel = 1
    for s in old_shape:
        numel *= s
    if numel == 0:
        return tuple(dense_strides(tuple(new_shape)))
    newstride = [0] * len(new_shape)
    view_d = len(new_shape) - 1
    chunk_base_stride = old_strides[-1] if old_strides else 1
    tensor_numel = 1
    view_numel = 1
    for tensor_d in range(len(old_shape) - 1, -1, -1):
        tensor_numel *= old_shape[tensor_d]
        if tensor_d == 0 or (old_shape[tensor_d - 1] != 1 and
                             old_strides[tensor_d - 1] != tensor_numel * chunk_base_stride):
            while view_d >= 0 and (view_numel < tensor_numel or new_shape[view_d] == 1):
                newstride[view_d] = view_numel * chunk_base_stride
                view_numel *= new_shape[view_d]
                view_d -= 1
            if view_numel != tensor_numel:
                return None
            if tensor_d > 0:
                chunk_base_stride = old_strides[tensor_d - 1]
                tensor_numel = 1
                view_numel = 1
    if view_d != -1:
        return None
    return tuple(newstride)


def reshape_groups(old_shape, new_shape):
    """Group dims of a reshape into matching blocks [(old_dims, new_dims)], or None if not decomposable."""
    i = j = 0
    groups = []
    n_old, n_new = len(old_shape), len(new_shape)
    while i < n_old or j < n_new:
        oi, nj = [], []
        po = pn = 1
        # consume leading size-1 dims on either side as their own groups
        if i < n_old and old_shape[i] == 1 and (j >= n_new or new_shape[j] != 1):
            groups.append(([i], []))
            i += 1
            continue
        if j < n_new and new_shape[j] == 1 and (i >= n_old or old_shape[i] != 1):
            groups.append(([], [j]))
            j += 1
            continue
        if i < n_old:
            oi.append(i); po *= old_shape[i]; i += 1
        if j < n_new:
            nj.append(j); pn *= new_shape[j]; j += 1
        while po != pn:
            if po < pn:
                if i >= n_old:
                    return None
                oi.append(i); po *= old_shape[i]; i += 1
            else:
                if j >= n_new:
                    return None
                nj.append(j); pn *= new_shape[j]; j += 1
        groups.append((oi, nj))
    return groups


def map_order_through_reshape(old_shape, new_shape, new_order):
    """Given a desired physical order for the reshape *output*, derive one for the input (or None)."""
    groups = reshape_groups(old_shape, new_shape)
    if groups is None:
        return None
    new_pos = {d: k for k, d in enumerate(new_order)}
    keyed = []
    for oi, nj in groups:
        if not nj:
            keyed.append((-1, oi))  # size-1 input dims: outermost
            continue
        pos = [new_pos[d] for d in nj if new_shape[d] != 1] or [new_pos[nj[0]]]
        # new dims of a group must stay contiguous & in order for a pure split/merge
        if pos != sorted(pos) or (len(pos) > 1 and pos[-1] - pos[0] != len(pos) - 1):
            non1 = [d for d in nj if new_shape[d] != 1]
            if len(non1) > 1:
                return None
        keyed.append((min(pos), oi))
    keyed.sort(key=lambda kv: kv[0])
    order = []
    for _, oi in keyed:
        order.extend(oi)
    return tuple(order)
