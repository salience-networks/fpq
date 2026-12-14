"""Layout planning: physical strides for every tensor, zero-copy views and in-place concatenation.

Model: every tensor is (storage root, element offset, strides) like a PyTorch view.
  * conv-family outputs are channels-last (NHWC); other ops follow consumer preferences
    propagated backwards through elementwise ops, views and concats.
  * view ops never execute; if a view is not expressible on its input strides it becomes a copy.
  * cat inputs are "placed": their producers write straight into the cat output's memory
    (chunk/split producers too), so most concatenations cost nothing.
  * kernel constraints (channel stride 1 for NHWC kernels) are enforced by inserting copies.
"""
from __future__ import annotations

from .ir import (CHANNELS_LAST_OPS, NHWC, VIEW_OPS, Graph, Node, Tensor, dense_strides,
                 map_order_through_reshape, order_from_strides, view_strides)

NHWC_WRITERS = {"conv", "maxpool", "avgpool", "upsample", "upsample_bilinear"}
# ops whose output can be written with arbitrary strides (generic loops / strided kernels)
PLACEABLE = {"conv", "maxpool", "avgpool", "upsample", "upsample_bilinear", "upargmax", "argmax_u8", "depth_tail", "unary", "binary", "cast", "copy", "cat", "matmul", "softmax",
             "gather", "reduce_max", "topk", "head_topk", "box_decode", "box_decode_gather"}
IM2COL_MAX_K = 0  # im2col path removed: strided inputs are relaid out to NHWC


def view_layout(n: Node, x_strides, x_offset):
    """Strides/offset of a view node's output given its input layout (None if not viewable)."""
    x, y = n.inputs[0], n.outputs[0]
    if n.op == "permute":
        return tuple(x_strides[p] for p in n.attrs["perm"]), x_offset
    if n.op == "slice":
        d, st = n.attrs["dim"], n.attrs.get("step", 1)
        s = list(x_strides)
        off = x_offset + n.attrs["start"] * s[d]
        s[d] *= st
        return tuple(s), off
    if n.op == "expand":
        nd, xd = len(y.shape), len(x.shape)
        s = [0] * nd
        for i in range(xd):
            j = nd - xd + i
            s[j] = 0 if (x.shape[i] == 1 and y.shape[j] != 1) else x_strides[i]
        return tuple(s), x_offset
    if n.op == "reshape":
        s = view_strides(x.shape, x_strides, y.shape)
        return (None, None) if s is None else (s, x_offset)
    raise AssertionError(n.op)


def inverse_view(n: Node, y_strides, y_offset):
    """Given the desired layout of a view's output, the layout its input must have (None if impossible)."""
    x, y = n.inputs[0], n.outputs[0]
    if n.op == "permute":
        s = [0] * len(x.shape)
        for i, p in enumerate(n.attrs["perm"]):
            s[p] = y_strides[i]
        return tuple(s), y_offset
    if n.op == "slice":
        if n.attrs.get("step", 1) != 1:
            return None, None
        d = n.attrs["dim"]
        return tuple(y_strides), y_offset - n.attrs["start"] * y_strides[d]
    if n.op == "reshape":
        s = view_strides(y.shape, y_strides, x.shape)
        return (None, None) if s is None else (s, y_offset)
    return None, None


class LayoutPlanner:
    def __init__(self, g: Graph, log=print):
        self.g = g
        self.log = log or (lambda *a: None)
        self.stats = {"views": 0, "view_copies": 0, "cat_inputs_inplace": 0, "cat_inputs_copied": 0,
                      "relayout_copies": 0, "output_copies": 0}

    # ------------------------------------------------------------------ preferences
    def compute_prefs(self) -> dict[int, tuple]:
        pref: dict[int, tuple] = {}
        hard: set[int] = set()

        def setp(t: Tensor, order, is_hard=False):
            if t.is_const or order is None:
                return
            k = id(t)
            if k not in pref or (is_hard and k not in hard):
                pref[k] = tuple(order)
                if is_hard:
                    hard.add(k)

        for n in reversed(self.g.nodes):
            out = n.outputs[0] if n.outputs else None
            po = pref.get(id(out)) if out is not None else None
            ph = out is not None and id(out) in hard
            if n.op in CHANNELS_LAST_OPS and n.inputs[0].ndim == 4:
                setp(n.inputs[0], NHWC, True)
                if n.op == "conv" and n.attrs["has_res"]:
                    setp(n.inputs[3], NHWC, True)
                if n.op == "upsample_bilinear" and n.attrs.get("has_res"):  # pt2n_bilinear's residual r
                    setp(n.inputs[1], NHWC, True)
            elif n.op == "head_topk":  # scores [1, anchors, classes]: class rows contiguous (op_head_topk)
                setp(n.inputs[0], tuple(range(n.inputs[0].ndim)))
            elif n.op in ("unary", "binary", "cast", "box_decode") and po:
                for t in n.inputs:
                    if t.shape == out.shape:
                        setp(t, po, ph)
            elif n.op == "cat" and po:
                for t in n.inputs:
                    setp(t, po, ph)
            elif n.op == "permute" and po:
                perm = n.attrs["perm"]
                setp(n.inputs[0], tuple(perm[d] for d in po), ph)
            elif n.op == "slice" and po:
                setp(n.inputs[0], po, ph)
            elif n.op == "reshape" and po:
                setp(n.inputs[0], map_order_through_reshape(n.inputs[0].shape, out.shape, po), ph)
        return pref

    def choose_order(self, n: Node, o: Tensor, pref) -> tuple:
        if n.op in NHWC_WRITERS and o.ndim == 4:
            return NHWC
        p = pref.get(id(o))
        if p is not None:
            return p
        if n.op in ("unary", "binary", "cast", "cat", "softmax", "box_decode"):
            for t in n.inputs:
                if not t.is_const and t.ndim == o.ndim and t.strides is not None and \
                        (n.op == "cat" or t.shape == o.shape):
                    return order_from_strides(t.shape, t.strides)
        return tuple(range(o.ndim))

    # ------------------------------------------------------------------ main
    def run(self) -> Graph:
        g = self.g
        pref = self.compute_prefs()
        for t in g.inputs:
            self._root(t, tuple(range(t.ndim)), kind="input")
        # pass 1: tentative dense layouts and view feasibility
        for n in list(g.nodes):
            for t in n.inputs:
                if t.is_const and t.storage is None:
                    self._root(t, tuple(range(t.ndim)), kind="const")
            if n.op in VIEW_OPS:
                x = n.inputs[0]
                s, off = view_layout(n, x.strides, x.offset)
                if s is not None:
                    self._alias(n.outputs[0], x.storage, off, s)
                    self.stats["views"] += 1
                    continue
                n.op = "copy"  # not expressible as a view: materialise
                n.attrs = {}
                self.stats["view_copies"] += 1
            for o in n.outputs:
                self._root(o, self.choose_order(n, o, pref), kind="arena")
        # pass 2: in-place concatenation (outermost cats first)
        for n in reversed(g.nodes):
            if n.op == "cat":
                self.place_cat(n)
        # pass 3: final view layouts
        self.refresh_views()
        # pass 4: kernel constraints & graph outputs
        self.enforce_constraints()
        self.fix_outputs()
        self.refresh_views()
        g.check()
        if self.log:
            self.log("layout: " + ", ".join(f"{k}={v}" for k, v in self.stats.items()))
        return g

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _root(t: Tensor, order, kind: str):
        t.order = tuple(order)
        t.strides = dense_strides(t.shape, t.order)
        t.offset = 0
        t.storage = t
        t.kind = kind
        t.place = None

    @staticmethod
    def _alias(t: Tensor, storage: Tensor, offset: int, strides):
        t.storage = storage
        t.offset = offset
        t.strides = tuple(strides)
        t.kind = None

    def refresh_views(self):
        for n in self.g.nodes:
            if n.op in VIEW_OPS:
                x = n.inputs[0]
                s, off = view_layout(n, x.strides, x.offset)
                if s is None:
                    raise AssertionError(f"view became infeasible after placement: {n}")
                self._alias(n.outputs[0], x.storage, off, s)

    def _view_users(self, users, t: Tensor):
        return [u for u in users.get(t, []) if u.op in VIEW_OPS]

    def _views_ok(self, users, t: Tensor, strides, offset) -> bool:
        for u in self._view_users(users, t):
            s, off = view_layout(u, strides, offset)
            if s is None or not self._views_ok(users, u.outputs[0], s, off):
                return False
        return True

    def _chain(self, x: Tensor):
        """Follow view producers back to the materialised root. Returns (root, [view nodes root->x])."""
        chain = []
        while x.producer is not None and x.producer.op in VIEW_OPS:
            chain.append(x.producer)
            x = x.producer.inputs[0]
        return x, chain[::-1]

    def place_cat(self, n: Node):
        g = self.g
        T = n.outputs[0]
        d = n.attrs["dim"]
        users = g.users()
        outputs = {id(t) for t in g.outputs}
        cands: dict[int, dict] = {}
        intervals = []  # (lo, hi, root_id or None)
        off = 0
        for x in n.inputs:
            lo, hi = off, off + x.shape[d]
            off = hi
            root, chain = self._chain(x)
            rid = None
            ok = (root.producer is not None and not root.is_const and root.producer.op in PLACEABLE
                  and root.storage is root and root.kind == "arena" and id(root) not in outputs
                  and root.dtype == T.dtype and root is not T)
            if ok and any(v.op not in ("permute", "reshape", "slice") for v in chain):
                ok = False
            nslices = sum(v.op == "slice" for v in chain)
            if ok and nslices and not (len(chain) == 1 and chain[0].attrs["dim"] == d and root.ndim == T.ndim
                                       and chain[0].attrs.get("step", 1) == 1):
                ok = False
            if ok:
                # desired layout of x inside T, mapped back to the root
                s = tuple(T.strides)
                o = T.offset + lo * T.strides[d]
                for v in reversed(chain):
                    s, o = inverse_view(v, s, o)
                    if s is None:
                        ok = False
                        break
            if ok and root.producer.op in NHWC_WRITERS and s[1] != 1:
                ok = False
            if ok:
                r_lo = lo - (chain[0].attrs["start"] if nslices else 0)
                r_hi = r_lo + (root.shape[d] if nslices else x.shape[d])
                c = cands.get(id(root))
                if c is None:
                    cands[id(root)] = {"root": root, "s": s, "o": o, "iv": (r_lo, r_hi), "ok": True}
                elif c["s"] != s or c["o"] != o:
                    c["ok"] = False
                rid = id(root)
            intervals.append((lo, hi, rid))
        for rid, c in cands.items():
            r_lo, r_hi = c["iv"]
            if r_lo < 0 or r_hi > T.shape[d]:
                c["ok"] = False
            for lo, hi, owner in intervals:
                if lo < r_hi and r_lo < hi and owner != rid:
                    c["ok"] = False
            if c["ok"] and not self._views_ok(users, c["root"], c["s"], c["o"]):
                c["ok"] = False
        placed = set()
        for rid, c in cands.items():
            if not c["ok"]:
                continue
            r = c["root"]
            self._alias(r, T.storage, c["o"], c["s"])
            r.kind = None
            r.place = T
            placed.add(rid)
            # propagate to views of r right away (nested placement needs them)
            self._refresh_from(users, r)
        n.attrs["placed"] = [self._chain(x)[0].place is T and id(self._chain(x)[0]) in placed for x in n.inputs]
        self.stats["cat_inputs_inplace"] += sum(n.attrs["placed"])
        self.stats["cat_inputs_copied"] += len(n.inputs) - sum(n.attrs["placed"])

    def _refresh_from(self, users, t: Tensor):
        for u in self._view_users(users, t):
            s, off = view_layout(u, t.strides, t.offset)
            self._alias(u.outputs[0], t.storage, off, s)
            self._refresh_from(users, u.outputs[0])

    def _insert_copy(self, n: Node, idx: int, order) -> Tensor:
        x = n.inputs[idx]
        y = Tensor(x.shape, x.dtype)
        cp = Node("copy", [x], [y])
        self._root(y, order, kind="arena")
        self.g.nodes.insert(self.g.nodes.index(n), cp)
        n.inputs[idx] = y
        return y

    def enforce_constraints(self):
        for n in list(self.g.nodes):
            if n.op in CHANNELS_LAST_OPS:
                x = n.inputs[0]
                need = x.shape[1] > 1 and x.strides[1] != 1
                if n.op == "conv" and need:
                    kh, kw = n.inputs[1].shape[2:]
                    groups = n.attrs["groups"]
                    if groups == 1 and kh * kw * x.shape[1] <= IM2COL_MAX_K:
                        need = False  # im2col path reads any strides
                if need:
                    self._insert_copy(n, 0, NHWC)
                    self.stats["relayout_copies"] += 1
                if n.op == "conv" and n.attrs["has_res"]:
                    r = n.inputs[3]
                    if r.shape[1] > 1 and r.strides[1] != 1:
                        self._insert_copy(n, 3, NHWC)
                        self.stats["relayout_copies"] += 1
                if n.op == "upsample_bilinear" and n.attrs.get("has_res"):
                    r = n.inputs[1]
                    if r.shape[1] > 1 and r.strides[1] != 1:
                        self._insert_copy(n, 1, NHWC)
                        self.stats["relayout_copies"] += 1

    def fix_outputs(self):
        g = self.g
        new_outputs = []
        seen = set()
        for t in g.outputs:
            contiguous = t.strides == dense_strides(t.shape)
            if t.storage is t and t.kind == "arena" and contiguous and id(t) not in seen and t.place is None:
                t.kind = "output"
                new_outputs.append(t)
            else:
                y = Tensor(t.shape, t.dtype)
                cp = Node("copy", [t], [y])
                self._root(y, tuple(range(t.ndim)), kind="output")
                g.nodes.append(cp)
                new_outputs.append(y)
                self.stats["output_copies"] += 1
            seen.add(id(new_outputs[-1]))
        g.outputs = new_outputs



def plan_layout(g: Graph, log=print) -> Graph:
    return LayoutPlanner(g, log).run()
