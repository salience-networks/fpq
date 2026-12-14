"""C code generation from a laid-out, memory-planned IR graph."""
from __future__ import annotations

import json
import math

import numpy as np

from .ir import CTYPE, DTYPE_SIZE, NP_DTYPE, VIEW_OPS, Graph, Node, Tensor

ACT_ID = {"none": "PT2N_ACT_NONE", "relu": "PT2N_ACT_RELU", "silu": "PT2N_ACT_SILU", "sigmoid": "PT2N_ACT_SIGMOID",
          "relu6": "PT2N_ACT_RELU6", "hardswish": "PT2N_ACT_HARDSWISH", "hardsigmoid": "PT2N_ACT_HARDSIGMOID"}

UNARY_C = {
    "silu": "pt2n_silu1({x})",
    "sigmoid": "pt2n_sigmoid1({x})",
    "relu": "pt2n_relu1({x})",
    "tanh": "tanhf({x})",
    "exp": "pt2n_expf1({x})",
    "neg": "(-({x}))",
    "hardswish": "pt2n_hardswish1({x})",
    "hardsigmoid": "pt2n_hardsigmoid1({x})",
    "relu6": "pt2n_relu61({x})",
    "gelu": "pt2n_gelu1({x})",
    "abs": "fabsf({x})",
    "sqrt": "sqrtf({x})",
    "log": "logf({x})",
}
BINARY_C_F = {
    "add": "({a} + {b})", "sub": "({a} - {b})", "mul": "({a} * {b})", "div": "({a} / {b})",
    "max": "fmaxf({a}, {b})", "min": "fminf({a}, {b})", "floordiv": "floorf({a} / {b})",
    "remainder": "pt2n_fmod_floor({a}, {b})", "pow": "powf({a}, {b})",
}
BINARY_C_I = {
    "add": "({a} + {b})", "sub": "({a} - {b})", "mul": "({a} * {b})", "div": "({a} / {b})",
    "max": "(({a}) > ({b}) ? ({a}) : ({b}))", "min": "(({a}) < ({b}) ? ({a}) : ({b}))",
    "floordiv": "pt2n_floordiv_i64({a}, {b})", "remainder": "pt2n_mod_i64({a}, {b})",
}

PAR_MIN_ELEMS = 1 << 14  # below this much work, generic ops run on the calling thread
PAR_MIN_CHUNK_WORK = 2048  # minimum work per parallel chunk of a generic loop nest


class WeightBlob:
    def __init__(self):
        self.parts: list[bytes] = []
        self.size = 0

    def add(self, arr: np.ndarray, align: int = 64) -> int:
        pad = (-self.size) % align
        if pad:
            self.parts.append(b"\0" * pad)
            self.size += pad
        off = self.size
        b = np.ascontiguousarray(arr).tobytes()
        self.parts.append(b)
        self.size += len(b)
        return off

    def tobytes(self) -> bytes:
        return b"".join(self.parts)


def _lit(v, dtype: str) -> str:
    if dtype == "f32":
        v = float(np.float32(v))
        if math.isinf(v):
            return "INFINITY" if v > 0 else "(-INFINITY)"
        if math.isnan(v):
            return "NAN"
        return f"({v!r}f)"
    return f"((int64_t){int(v)}LL)" if dtype == "i64" else str(int(v))


def plan_matmul(n: Node) -> dict:
    """Map a (batched, strided) matmul onto pt2n_gemm (unit column stride for C, transposing if needed)."""
    A, B = n.inputs
    C = n.outputs[0]
    bshape = C.shape[:-2]
    M, N = C.shape[-2:]
    K = A.shape[-1]
    a_s = broadcast_strides(A, C.shape[:-2] + A.shape[-2:])
    b_s = broadcast_strides(B, C.shape[:-2] + B.shape[-2:])
    c_s = list(C.strides)
    nb = len(bshape)
    sizes, (ab, bb, cb) = coalesce(list(bshape), [a_s[:nb], b_s[:nb], c_s[:nb]])
    p = dict(M=M, N=N, K=K, A=A, B=B, a_rs=a_s[-2], a_cs=a_s[-1], b_rs=b_s[-2], b_cs=b_s[-1],
             c_rs=c_s[-2], c_cs=c_s[-1], ab=ab[0], bb=bb[0], cb=cb[0])
    if p["c_cs"] != 1:
        if p["c_rs"] != 1:
            raise NotImplementedError("matmul output without unit stride")
        p.update(M=N, N=M, A=B, B=A, a_rs=p["b_cs"], a_cs=p["b_rs"], b_rs=p["a_cs"], b_cs=p["a_rs"],
                 ab=p["bb"], bb=p["ab"], c_rs=p["c_cs"], c_cs=1)
    if len(sizes) > 1:
        raise NotImplementedError("matmul with >1 non-mergeable batch dims")
    p["batch"] = sizes[0]
    npn = (p["N"] + 15) // 16
    p["scratch"] = p["batch"] * npn * K * 16 * 4 + (p["batch"] * p["M"] * K * 4 if p["a_cs"] != 1 else 0)
    return p


def wino_eligible(n: Node) -> bool:
    """3x3 / stride 1 / pad 1 dense convs with enough channels run as Winograd F(4x4, 3x3)."""
    if n.op != "conv":
        return False
    a = n.attrs
    w, x, y = n.inputs[1], n.inputs[0], n.outputs[0]
    oc, icg, kh, kw = w.shape
    if not (a["groups"] == 1 and (kh, kw) == (3, 3) and tuple(a["stride"]) == (1, 1)
            and tuple(a["dilation"]) == (1, 1) and tuple(a["padding"]) == (1, 1)
            and icg >= 8 and oc >= 8 and y.shape[2] >= 4 and y.shape[3] >= 4):
        return False
    # The transformed weights are 4x the original and each element is reused once per 4x4 output tile:
    # with few tiles (small feature maps, e.g. 14x14 / 7x7) the layer turns memory-bound and the direct
    # kernel (9x less weight traffic per output) wins.
    tiles = wino_tiles(y) * x.shape[0]
    u_bytes = 36 * icg * oc * 4
    return tiles >= 24 and u_bytes <= (16 << 20)


def wino_tiles(y: Tensor) -> int:
    return -(-y.shape[2] // 4) * -(-y.shape[3] // 4)


def annotate_scratch(g: Graph, winograd: bool = True) -> None:
    """Per-node temporary memory (packed GEMM operands, top-k work arrays, Winograd input transforms),
    planned with the arena."""
    for n in g.nodes:
        if n.op == "conv":
            n.attrs.pop("wino", None)
            if winograd and wino_eligible(n):
                n.attrs["wino"] = True
                x, y = n.inputs[0], n.outputs[0]
                n.attrs["scratch_bytes"] = x.shape[0] * 36 * wino_tiles(y) * x.shape[1] * 4
        elif n.op == "matmul":
            n.attrs["scratch_bytes"] = plan_matmul(n)["scratch"]
        elif n.op == "topk":
            x = n.inputs[0]
            L = x.shape[n.attrs["dim"]]
            n.attrs["scratch_bytes"] = min(x.numel // L, 32) * L * 16


def coalesce(sizes, strides_list):
    """Merge adjacent loop dims (outer->inner) when every operand stays linear; drop size-1 dims."""
    dims = [(s, [st[i] for st in strides_list]) for i, s in enumerate(sizes) if s != 1]
    if not dims:
        return [1], [[0] for _ in strides_list]
    out = [dims[0]]
    for s, st in dims[1:]:
        ps, pst = out[-1]
        if all(pst[k] == st[k] * s for k in range(len(st))):
            out[-1] = (ps * s, st)
        else:
            out.append((s, st))
    return [d[0] for d in out], [[d[1][k] for d in out] for k in range(len(strides_list))]


def broadcast_strides(t: Tensor, out_shape) -> list[int]:
    nd, td = len(out_shape), t.ndim
    s = [0] * nd
    for i in range(td):
        j = nd - td + i
        s[j] = 0 if (t.shape[i] == 1 and out_shape[j] != 1) else t.strides[i]
    return s


def refine(a_shape, a_strides, b_shape, b_strides):
    """Common refinement of two shapes with equal numel -> (shape, a_strides, b_strides) or None."""
    def split(shape, strides, target_breaks):
        # expand each dim into sub-dims so cumulative inner products hit all target breakpoints
        dims = []
        cum = 1
        for size, st in zip(reversed(shape), reversed(strides)):
            inner_cum = cum
            cur = 1
            for bk in target_breaks:
                if inner_cum * cur < bk < inner_cum * size and bk % (inner_cum * cur) == 0:
                    f = bk // (inner_cum * cur)
                    dims.append((f, st * cur))
                    cur *= f
            if size // cur > 1 or (size == 1 and False):
                dims.append((size // cur, st * cur))
            cum *= size
        return dims[::-1]

    def breaks(shape):
        out, c = [], 1
        for s in reversed(shape):
            c *= s
            out.append(c)
        return out

    bks = sorted(set(breaks(a_shape)) | set(breaks(b_shape)))
    for i in range(1, len(bks)):
        if bks[i] % bks[i - 1]:
            return None
    da = split(a_shape, a_strides, bks)
    db = split(b_shape, b_strides, bks)
    if [d[0] for d in da] != [d[0] for d in db]:
        return None
    return [d[0] for d in da], [d[1] for d in da], [d[1] for d in db]


class CodeGen:
    def __init__(self, g: Graph, arena_bytes: int, name: str = "model"):
        self.g = g
        self.arena_bytes = arena_bytes
        self.name = name
        self.blob = WeightBlob()
        self.fns: list[str] = []  # static helper functions
        self.body: list[str] = []  # statements of pt2n_run
        self.const_off: dict[int, int] = {}
        self.max_ic = 16
        self.flops = 0

    # ------------------------------------------------------------------ pointers
    def ptr(self, t: Tensor) -> str:
        s = t.storage
        ct = CTYPE[t.dtype]
        if s.kind == "arena":
            base = f"(({ct}*)(g_arena + {s.mem_offset}))"
        elif s.kind == "input":
            base = f"(({ct}*)in{self.g.inputs.index(s)})"
        elif s.kind == "output":
            base = f"(({ct}*)out{self.g.outputs.index(s)})"
        elif s.kind == "const":
            if id(s) not in self.const_off:
                self.const_off[id(s)] = self.blob.add(np.asarray(s.const, NP_DTYPE[s.dtype]))
            base = f"((const {ct}*)(g_weights + {self.const_off[id(s)]}))"
        else:
            raise AssertionError(f"tensor {t} has no storage kind")
        return f"({base} + {t.offset})" if t.offset else base

    def scalar_lit(self, t: Tensor) -> str | None:
        if t.is_const and t.numel == 1:
            return _lit(np.asarray(t.const).reshape(-1)[0], t.dtype)
        return None

    # ------------------------------------------------------------------ generic loop nests
    def emit_generic(self, name: str, sizes, operands, body_fn, inner_handled=False, work_per_point=1,
                     fixed_tasks: int | None = None, extra_ctx: str = "") -> None:
        """Emit a (parallel) loop nest.

        sizes: loop dims (outer->inner); operands: list of (ptr_expr, ctype, strides per loop dim).
        body_fn(pvars, inner_var) -> C statements; pvars are pointer variable names at the current point.
        The innermost dim is iterated by a plain loop (vectorisable); the outer dims are flattened and split
        across tasks. If there is only one dim it is blocked.
        """
        sizes, strides = coalesce(sizes, [op[2] for op in operands])
        if len(sizes) >= 2 and sizes[-1] < 16:
            # tiny innermost dim (e.g. C=3 in an NCHW->NHWC relayout): iterate a long dim innermost instead
            j = max(range(len(sizes) - 1), key=lambda i: sizes[i])
            if sizes[j] >= 64:
                perm = [i for i in range(len(sizes)) if i != j] + [j]
                sizes = [sizes[i] for i in perm]
                strides = [[st[i] for i in perm] for st in strides]
        total = int(np.prod(sizes))
        outer_sizes, inner = sizes[:-1], sizes[-1]
        outer = int(np.prod(outer_sizes)) if outer_sizes else 1
        # Split the innermost dim into blocks when the outer loops alone give too few parallel chunks.
        # Every body iterates j < n_in over independent points, so any split is valid.
        min_block = max(1, -(-PAR_MIN_CHUNK_WORK // max(1, work_per_point)))
        if outer >= 256 or inner <= min_block:
            block = inner
        else:
            want_blocks = -(-256 // outer)
            block = max(min_block, -(-inner // want_blocks))
            block = min(block, inner)
        nblk = -(-inner // block)
        chunks = outer * nblk
        if fixed_tasks is not None:
            ntasks_expr = str(min(fixed_tasks, chunks))
        elif total * work_per_point < PAR_MIN_ELEMS or chunks == 1:
            ntasks_expr = "1"
        else:
            min_chunks = max(1, PAR_MIN_ELEMS // max(1, block * work_per_point))
            ntasks_expr = f"pt2n_ntasks({chunks}, {min_chunks}, 4)"
        lines = [f"static void {name}(void* ctx, long task) {{"]
        lines.append("  const long ntasks = *(const long*)ctx;")
        lines.append(f"  const long chunk = ({chunks} + ntasks - 1) / ntasks;")
        lines.append(f"  const long lo = task * chunk, hi = lo + chunk < {chunks} ? lo + chunk : {chunks};")
        lines.append("  for (long o = lo; o < hi; o++) {")
        pv = [f"p{k}" for k in range(len(operands))]
        if nblk > 1:
            lines.append(f"    const long ib = o % {nblk}; long r = o / {nblk};")
        else:
            lines.append("    const long ib = 0; long r = o;")
        for d in range(len(outer_sizes) - 1, -1, -1):
            if d == 0:
                lines.append(f"    const long i{d} = r;")
            else:
                lines.append(f"    const long i{d} = r % {outer_sizes[d]}; r /= {outer_sizes[d]};")
        lines.append("    (void)r; (void)ib;")
        for k, (pexpr, ct, _) in enumerate(operands):
            terms = [f"i{d} * {strides[k][d]}L" for d in range(len(outer_sizes)) if strides[k][d]]
            if nblk > 1 and strides[k][-1]:
                terms.append(f"ib * {block * strides[k][-1]}L")
            lines.append(f"    {ct}* p{k} = {pexpr}{' + ' + ' + '.join(terms) if terms else ''};")
        if nblk > 1:
            lines.append(f"    const long n_in = ib + 1 < {nblk} ? {block} : {inner - (nblk - 1) * block};")
        else:
            lines.append(f"    const long n_in = {inner};")
        inner_strides = [st[-1] for st in strides]
        lines.append(body_fn(pv, inner_strides))
        lines.append("  }")
        lines.append("}")
        self.fns.append("\n".join(lines))
        self.body.append(f"  {{ long nt = {ntasks_expr}; pt2n_parallel({name}, &nt, nt); }}")

    def elementwise(self, name: str, out: Tensor, ins: list[Tensor], expr_fn, out_view=None):
        """out = expr(ins...) with broadcasting; out_view = (ptr, strides) override for in-place cat copies."""
        shape = out.shape
        o_ptr, o_strides = out_view if out_view else (self.ptr(out), list(out.strides))
        order = sorted(range(len(shape)), key=lambda d: (-abs(o_strides[d]) if shape[d] > 1 else 1 << 62, d))
        operands = [(o_ptr, CTYPE[out.dtype], [o_strides[d] for d in order])]
        terms = []
        for t in ins:
            lit = self.scalar_lit(t)
            if lit is not None:
                terms.append(("lit", lit))
                continue
            bs = broadcast_strides(t, shape)
            operands.append((self.ptr(t), "const " + CTYPE[t.dtype], [bs[d] for d in order]))
            terms.append(("op", len(operands) - 1))
        sizes = [shape[d] for d in order]

        def body(pv, st):
            args = []
            for kind, v in terms:
                args.append(v if kind == "lit" else f"{pv[v]}[j * {st[v]}L]")
            return (f"    for (long j = 0; j < n_in; j++) {pv[0]}[j * {st[0]}L] = {expr_fn(*args)};")

        self.emit_generic(f"{name}_ew", sizes, operands, body)

    # ------------------------------------------------------------------ ops
    def gen(self, profile: bool = False) -> str:
        self.profile = profile
        self.prof_nodes = []
        for n in self.g.nodes:
            if n.op in VIEW_OPS:
                continue
            fn = getattr(self, "op_" + n.op, None)
            if fn is None:
                raise NotImplementedError(f"codegen: {n.op}")
            self.body.append(f"  /* {n.op} {n.name}: {[o.shape for o in n.outputs]} */")
            f0 = self.flops
            if profile:
                self.body.append("  { long long _t0 = pt2n_now_ns();")
            fn(n)
            if profile:
                self.body.append(f"  g_prof_ns[{len(self.prof_nodes)}] += pt2n_now_ns() - _t0; }}")
                desc = n.op
                if n.op == "conv":
                    w = n.inputs[1]
                    desc += f" {w.shape[2]}x{w.shape[3]} s{n.attrs['stride'][0]} g{n.attrs['groups']} {n.attrs['act']}" \
                            + (" +res" if n.attrs["has_res"] else "") + (" wino" if n.attrs.get("wino") else "")
                self.prof_nodes.append({"name": n.name, "op": desc, "shape": list(n.outputs[0].shape),
                                        "in": list(n.inputs[0].shape), "flops": self.flops - f0})
        return self.render()

    def op_conv(self, n: Node):
        x, w, b = n.inputs[:3]
        r = n.inputs[3] if n.attrs["has_res"] else None
        y = n.outputs[0]
        a = n.attrs
        oc, icg, kh, kw = w.shape
        groups = a["groups"]
        ic = x.shape[1]
        self.flops += 2 * y.numel * icg * kh * kw
        wc = np.asarray(w.const, np.float32)
        bc = np.asarray(b.const, np.float32)
        if groups > 1 and groups == ic == oc and icg == 1:
            return self._dwconv(n, x, wc, bc, r, y)
        if a.get("wino"):
            return self._wino(n, x, wc, bc, r, y)
        ocg = oc // groups
        self.max_ic = max(self.max_ic, icg * kw)  # zero row for padded taps (merged-kw reads KW*IC)
        # all groups in one call: weights [G][npanels][KH*KW*ICg][16], bias [G][npanels*16]
        npn = (ocg + 15) // 16
        wp = np.zeros((groups, npn * 16, kh, kw, icg), np.float32)
        wp[:, :ocg] = wc.reshape(groups, ocg, icg, kh, kw).transpose(0, 1, 3, 4, 2)
        wp = wp.reshape(groups, npn, 16, kh * kw * icg).transpose(0, 1, 3, 2)
        bp = np.zeros((groups, npn * 16), np.float32)
        bp[:, :ocg] = bc.reshape(groups, ocg)
        woff = self.blob.add(np.ascontiguousarray(wp))
        boff = self.blob.add(bp)
        xs, ys = x.strides, y.strides
        f = [f".x = {self.ptr(x)}", f".xn = {xs[0]}", f".xc = {xs[1]}", f".xh = {xs[2]}", f".xw = {xs[3]}",
             f".N = {x.shape[0]}", f".IH = {x.shape[2]}", f".IW = {x.shape[3]}", f".IC = {icg}",
             f".y = {self.ptr(y)}", f".yn = {ys[0]}", f".yh = {ys[2]}", f".yw = {ys[3]}",
             f".OH = {y.shape[2]}", f".OW = {y.shape[3]}", f".OC = {ocg}",
             f".w = (const float*)(g_weights + {woff})", f".b = (const float*)(g_weights + {boff})",
             f".KH = {kh}", f".KW = {kw}", f".SH = {a['stride'][0]}", f".SW = {a['stride'][1]}",
             f".PH = {a['padding'][0]}", f".PW = {a['padding'][1]}", f".DH = {a['dilation'][0]}",
             f".DW = {a['dilation'][1]}", f".act = {ACT_ID[a['act']]}", f".res_pre = {int(a['res_pre'])}",
             f".G = {groups}", f".xg = {icg * xs[1]}", f".yg = {ocg * ys[1]}"]
        if r is not None:
            rs = r.strides
            f += [f".r = {self.ptr(r)}", f".rn = {rs[0]}", f".rh = {rs[2]}", f".rw = {rs[3]}",
                  f".rg = {ocg * rs[1]}"]
        self.body.append("  { pt2n_conv_t c = {" + ", ".join(f) + "}; pt2n_conv(&c); }")

    # Winograd F(4x4, 3x3) (Lavin & Gray): Y = A^T [(G g G^T) . (B^T d B)] A
    WINO_G = np.array([[1 / 4, 0, 0], [-1 / 6, -1 / 6, -1 / 6], [-1 / 6, 1 / 6, -1 / 6],
                       [1 / 24, 1 / 12, 1 / 6], [1 / 24, -1 / 12, 1 / 6], [0, 0, 1]], np.float64)

    def _wino(self, n, x, wc, bc, r, y):
        a = n.attrs
        oc, ic = wc.shape[:2]
        npn = (oc + 15) // 16
        G = self.WINO_G
        u = np.einsum("ak,oikl,bl->abio", G, wc.astype(np.float64), G).reshape(36, ic, oc)
        up = np.zeros((36, ic, npn * 16), np.float64)
        up[:, :, :oc] = u
        up = up.reshape(36, ic, npn, 16).transpose(2, 0, 1, 3).astype(np.float32)  # [npanels][36][IC][16]
        bp = np.zeros(npn * 16, np.float32)
        bp[:oc] = bc
        uoff = self.blob.add(np.ascontiguousarray(up))
        boff = self.blob.add(bp)
        xs, ys = x.strides, y.strides
        assert xs[1] == 1 and ys[1] == 1, (n, xs, ys)
        f = [f".x = {self.ptr(x)}", f".xn = {xs[0]}", f".xh = {xs[2]}", f".xw = {xs[3]}", f".N = {x.shape[0]}",
             f".IH = {x.shape[2]}", f".IW = {x.shape[3]}", f".IC = {ic}", f".y = {self.ptr(y)}", f".yn = {ys[0]}",
             f".yh = {ys[2]}", f".yw = {ys[3]}", f".OH = {y.shape[2]}", f".OW = {y.shape[3]}", f".OC = {oc}",
             f".U = (const float*)(g_weights + {uoff})", f".b = (const float*)(g_weights + {boff})",
             f".V = (float*)(g_arena + SCRATCH_{n.name})", f".PH = {a['padding'][0]}", f".PW = {a['padding'][1]}",
             f".act = {ACT_ID[a['act']]}", f".res_pre = {int(a['res_pre'])}"]
        if r is not None:
            rs = r.strides
            assert rs[1] == 1
            f += [f".r = {self.ptr(r)}", f".rn = {rs[0]}", f".rh = {rs[2]}", f".rw = {rs[3]}"]
        self.body.append("  { pt2n_wino_t c = {" + ", ".join(f) + "}; pt2n_wino(&c); }")

    def _dwconv(self, n, x, wc, bc, r, y):
        a = n.attrs
        c, _, kh, kw = wc.shape
        cp = (c + 15) // 16 * 16
        wp = np.zeros((kh * kw, cp), np.float32)
        wp[:, :c] = wc.reshape(c, kh * kw).T
        bp = np.zeros(cp, np.float32)
        bp[:c] = bc
        woff = self.blob.add(wp)
        boff = self.blob.add(bp)
        xs, ys = x.strides, y.strides
        assert xs[1] == 1 and ys[1] == 1, (n, xs, ys)
        f = [f".x = {self.ptr(x)}", f".xn = {xs[0]}", f".xh = {xs[2]}", f".xw = {xs[3]}", f".N = {x.shape[0]}",
             f".IH = {x.shape[2]}", f".IW = {x.shape[3]}", f".C = {c}", f".y = {self.ptr(y)}", f".yn = {ys[0]}",
             f".yh = {ys[2]}", f".yw = {ys[3]}", f".OH = {y.shape[2]}", f".OW = {y.shape[3]}",
             f".w = (const float*)(g_weights + {woff})", f".b = (const float*)(g_weights + {boff})", f".Cp = {cp}",
             f".KH = {kh}", f".KW = {kw}", f".SH = {a['stride'][0]}", f".SW = {a['stride'][1]}",
             f".PH = {a['padding'][0]}", f".PW = {a['padding'][1]}", f".DH = {a['dilation'][0]}",
             f".DW = {a['dilation'][1]}", f".act = {ACT_ID[a['act']]}", f".res_pre = {int(a['res_pre'])}"]
        if r is not None:
            rs = r.strides
            assert rs[1] == 1
            f += [f".r = {self.ptr(r)}", f".rn = {rs[0]}", f".rh = {rs[2]}", f".rw = {rs[3]}"]
        self.body.append("  { pt2n_dw_t d = {" + ", ".join(f) + "}; pt2n_dwconv(&d); }")

    def op_maxpool(self, n: Node):
        x, y = n.inputs[0], n.outputs[0]
        a = n.attrs
        xs, ys = x.strides, y.strides
        assert xs[1] == 1 and ys[1] == 1
        f = [f".x = {self.ptr(x)}", f".xn = {xs[0]}", f".xh = {xs[2]}", f".xw = {xs[3]}", f".N = {x.shape[0]}",
             f".IH = {x.shape[2]}", f".IW = {x.shape[3]}", f".C = {x.shape[1]}", f".y = {self.ptr(y)}",
             f".yn = {ys[0]}", f".yh = {ys[2]}", f".yw = {ys[3]}", f".OH = {y.shape[2]}", f".OW = {y.shape[3]}",
             f".KH = {a['kernel'][0]}", f".KW = {a['kernel'][1]}", f".SH = {a['stride'][0]}",
             f".SW = {a['stride'][1]}", f".PH = {a['padding'][0]}", f".PW = {a['padding'][1]}",
             f".DH = {a['dilation'][0]}", f".DW = {a['dilation'][1]}"]
        self.body.append("  { pt2n_pool2d_t p = {" + ", ".join(f) + "}; pt2n_maxpool(&p); }")

    def op_avgpool_global(self, n: Node):
        """Mean over H, W. Channels-last input: accumulate 64-channel blocks over pixels (vectorised);
        otherwise one (n, c) plane per iteration."""
        x, y = n.inputs[0], n.outputs[0]
        N, C, H, W = x.shape
        xs, ys = x.strides, y.strides
        inv = _lit(1.0 / (H * W), "f32")
        name = n.name
        if xs[1] == 1:
            CB = 64
            nb = -(-C // CB)
            units, work = N * nb, H * W * CB
            body = [f"    const long n = o / {nb}, c0 = (o % {nb}) * {CB}, nc = c0 + {CB} <= {C} ? {CB} : {C} - c0;",
                    f"    float acc[{CB}] = {{0}};",
                    f"    for (long h = 0; h < {H}; h++) for (long w = 0; w < {W}; w++) {{",
                    f"      const float* p = xb + n * {xs[0]}L + h * {xs[2]}L + w * {xs[3]}L + c0;",
                    "      for (long c = 0; c < nc; c++) acc[c] += p[c];",
                    "    }",
                    f"    for (long c = 0; c < nc; c++) yb[n * {ys[0]}L + (c0 + c) * {ys[1]}L] = acc[c] * {inv};"]
        else:
            units, work = N * C, H * W
            body = [f"    const long n = o / {C}, c = o % {C};",
                    f"    const float* p = xb + n * {xs[0]}L + c * {xs[1]}L;",
                    "    float s = 0.0f;",
                    f"    for (long h = 0; h < {H}; h++) for (long w = 0; w < {W}; w++) s += p[h * {xs[2]}L + w * {xs[3]}L];",
                    f"    yb[n * {ys[0]}L + c * {ys[1]}L] = s * {inv};"]
        fn = [f"static void {name}_gap(void* ctx, long task) {{",
              "  const long ntasks = *(const long*)ctx;",
              f"  const long chunk = ({units} + ntasks - 1) / ntasks;",
              f"  const long lo = task * chunk, hi = lo + chunk < {units} ? lo + chunk : {units};",
              f"  const float* xb = {self.ptr(x)}; float* yb = {self.ptr(y)};",
              "  for (long o = lo; o < hi; o++) {", *body, "  }", "}"]
        self.fns.append("\n".join(fn))
        nt = "1" if units * work < PAR_MIN_ELEMS else f"pt2n_ntasks({units}, {max(1, PAR_MIN_ELEMS // work)}, 4)"
        self.body.append(f"  {{ long nt = {nt}; pt2n_parallel({name}_gap, &nt, nt); }}")

    def op_upsample(self, n: Node):
        x, y = n.inputs[0], n.outputs[0]
        xs, ys = x.strides, y.strides
        assert xs[1] == 1 and ys[1] == 1
        f = [f".x = {self.ptr(x)}", f".xn = {xs[0]}", f".xh = {xs[2]}", f".xw = {xs[3]}", f".N = {x.shape[0]}",
             f".IH = {x.shape[2]}", f".IW = {x.shape[3]}", f".C = {x.shape[1]}", f".y = {self.ptr(y)}",
             f".yn = {ys[0]}", f".yh = {ys[2]}", f".yw = {ys[3]}", f".OH = {y.shape[2]}", f".OW = {y.shape[3]}"]
        self.body.append("  { pt2n_resize_t u = {" + ", ".join(f) + "}; pt2n_upsample_nearest(&u); }")

    def op_unary(self, n: Node):
        tmpl = UNARY_C[n.attrs["fn"]]
        self.elementwise(n.name, n.outputs[0], n.inputs, lambda x: tmpl.format(x=x))

    def op_binary(self, n: Node):
        tbl = BINARY_C_F if n.outputs[0].dtype == "f32" else BINARY_C_I
        tmpl = tbl[n.attrs["fn"]]
        self.elementwise(n.name, n.outputs[0], n.inputs, lambda a, b: tmpl.format(a=a, b=b))

    def op_cast(self, n: Node):
        ct = CTYPE[n.outputs[0].dtype]
        self.elementwise(n.name, n.outputs[0], n.inputs, lambda x: f"({ct})({x})")

    def _try_transpose_copy(self, name: str, x: Tensor, y: Tensor) -> bool:
        """2-D transposing copy (e.g. NCHW -> NHWC relayout): blocked so loads stream and stores stay in L1."""
        order = sorted(range(y.ndim), key=lambda d: (-abs(y.strides[d]) if y.shape[d] > 1 else 1 << 62, d))
        sizes, (ys, xs) = coalesce([y.shape[d] for d in order], [[y.strides[d] for d in order],
                                                                  [x.strides[d] for d in order]])
        if len(sizes) != 2 or ys[1] != 1 or xs[0] != 1 or xs[1] == 0:
            return False
        A, B = sizes  # y[a][b] (b contiguous) <- x[b][a] (a contiguous)
        blk = 64
        nblk = -(-A // blk)
        ct = CTYPE[y.dtype]
        fn = [f"static void {name}_tr(void* ctx, long task) {{",
              "  const long ntasks = *(const long*)ctx;",
              f"  const long chunk = ({nblk} + ntasks - 1) / ntasks;",
              f"  const long lo = task * chunk, hi = lo + chunk < {nblk} ? lo + chunk : {nblk};",
              f"  {ct}* yb = {self.ptr(y)}; const {ct}* xb = {self.ptr(x)};",
              "  for (long o = lo; o < hi; o++) {",
              f"    const long a0 = o * {blk}, na = a0 + {blk} <= {A} ? {blk} : {A} - a0;",
              f"    for (long b = 0; b < {B}; b++) {{",
              f"      const {ct}* s = xb + b * {xs[1]}L + a0; {ct}* d = yb + a0 * {ys[0]}L + b;",
              f"      for (long a = 0; a < na; a++) d[a * {ys[0]}L] = s[a];",
              "    }", "  }", "}"]
        self.fns.append("\n".join(fn))
        nt = "1" if A * B < PAR_MIN_ELEMS else f"pt2n_ntasks({nblk}, {max(1, PAR_MIN_ELEMS // (blk * B))}, 4)"
        self.body.append(f"  {{ long nt = {nt}; pt2n_parallel({name}_tr, &nt, nt); }}")
        return True

    def op_copy(self, n: Node):
        x, y = n.inputs[0], n.outputs[0]
        if x.shape == y.shape:
            if not self._try_transpose_copy(n.name, x, y):
                self.elementwise(n.name, y, [x], lambda v: v)
            return
        ref = refine(x.shape, x.strides, y.shape, y.strides)
        if ref is None:
            raise NotImplementedError(f"reshape-copy without common refinement: {x.shape} -> {y.shape}")
        shape, xs, ys = ref
        order = sorted(range(len(shape)), key=lambda d: (-abs(ys[d]), d))
        operands = [(self.ptr(y), CTYPE[y.dtype], [ys[d] for d in order]),
                    (self.ptr(x), "const " + CTYPE[x.dtype], [xs[d] for d in order])]
        self.emit_generic(f"{n.name}_cp", [shape[d] for d in order], operands,
                          lambda pv, st: f"    for (long j = 0; j < n_in; j++) {pv[0]}[j * {st[0]}L] = {pv[1]}[j * {st[1]}L];")

    def op_cat(self, n: Node):
        T = n.outputs[0]
        d = n.attrs["dim"]
        placed = n.attrs.get("placed", [False] * len(n.inputs))
        off = 0
        for i, (x, pl) in enumerate(zip(n.inputs, placed)):
            if not pl:
                view_ptr = self.ptr(T) + (f" + {off * T.strides[d]}" if off else "")
                self.elementwise(f"{n.name}_{i}", Tensor(x.shape, x.dtype), [x], lambda v: v,
                                 out_view=(view_ptr, list(T.strides)))
            off += x.shape[d]

    def op_matmul(self, n: Node):
        p = plan_matmul(n)
        C = n.outputs[0]
        self.flops += 2 * C.numel * p["K"]
        f = [f".M = {p['M']}", f".N = {p['N']}", f".K = {p['K']}", f".batch = {p['batch']}",
             f".alpha = {_lit(n.attrs.get('alpha', 1.0), 'f32')}",
             f".A = {self.ptr(p['A'])}", f".a_bs = {p['ab']}", f".a_rs = {p['a_rs']}", f".a_cs = {p['a_cs']}",
             f".B = {self.ptr(p['B'])}", f".b_bs = {p['bb']}", f".b_rs = {p['b_rs']}", f".b_cs = {p['b_cs']}",
             f".C = {self.ptr(C)}", f".c_bs = {p['cb']}", f".c_rs = {p['c_rs']}",
             f".scratch = (float*)(g_arena + SCRATCH_{n.name})"]
        self.body.append("  { pt2n_gemm_t m = {" + ", ".join(f) + "}; pt2n_gemm(&m); }")

    def _rows(self, x: Tensor, d: int, outs: list[tuple[Tensor, list]]):
        """Loop dims over x without dim d; outs: (tensor, strides aligned to x dims except d)."""
        dims = [i for i in range(x.ndim) if i != d]
        order = sorted(dims, key=lambda i: (-abs(x.strides[i]) if x.shape[i] > 1 else 1 << 62, i))
        sizes = [x.shape[i] for i in order]
        ops = [(self.ptr(x), "const " + CTYPE[x.dtype], [x.strides[i] for i in order])]
        for t, st in outs:
            m = {i: s for i, s in zip(dims, st)}
            ops.append((self.ptr(t), CTYPE[t.dtype], [m[i] for i in order]))
        return sizes, ops

    def _out_strides_wo(self, t: Tensor, x: Tensor, d: int, keepdim: bool) -> list:
        if keepdim:
            return [s for i, s in enumerate(t.strides) if i != d]
        return list(t.strides)

    def op_softmax(self, n: Node):
        x, y = n.inputs[0], n.outputs[0]
        d = n.attrs["dim"]
        sizes, ops = self._rows(x, d, [(y, [s for i, s in enumerate(y.strides) if i != d])])
        L, sx, sy = x.shape[d], x.strides[d], y.strides[d]
        self.emit_generic(
            f"{n.name}_sm", sizes, ops,
            lambda pv, st: (f"    for (long j = 0; j < n_in; j++) pt2n_softmax_row({pv[0]} + j * {st[0]}L, {sx}, "
                            f"{pv[1]} + j * {st[1]}L, {sy}, {L});"), work_per_point=L * 8)

    def op_reduce_max(self, n: Node):
        x = n.inputs[0]
        d, keep = n.attrs["dim"], n.attrs.get("keepdim", False)
        users = self.g.users()
        outs = [(o, self._out_strides_wo(o, x, d, keep)) for o in n.outputs]
        want_idx = len(n.outputs) > 1 and (n.outputs[1] in users or n.outputs[1] in self.g.outputs)
        if not want_idx:
            outs = outs[:1]
        sizes, ops = self._rows(x, d, outs)
        L, sx = x.shape[d], x.strides[d]

        def body(pv, st):
            if want_idx:
                return (f"    for (long j = 0; j < n_in; j++) {{ const float* xr = {pv[0]} + j * {st[0]}L; "
                        f"float m = xr[0]; int64_t mi = 0; for (long k = 1; k < {L}; k++) {{ float v = xr[k * {sx}L]; "
                        f"if (v > m) {{ m = v; mi = k; }} }} {pv[1]}[j * {st[1]}L] = m; {pv[2]}[j * {st[2]}L] = mi; }}")
            return (f"    for (long j = 0; j < n_in; j++) {{ const float* xr = {pv[0]} + j * {st[0]}L; "
                    f"float m = xr[0]; for (long k = 1; k < {L}; k++) m = fmaxf(m, xr[k * {sx}L]); "
                    f"{pv[1]}[j * {st[1]}L] = m; }}")

        self.emit_generic(f"{n.name}_rmax", sizes, ops, body, work_per_point=L)

    def op_topk(self, n: Node):
        x = n.inputs[0]
        v, i = n.outputs
        d, k, largest = n.attrs["dim"], n.attrs["k"], int(n.attrs.get("largest", True))
        L, sx = x.shape[d], x.strides[d]
        rows = x.numel // L
        ntask = min(rows, 32)
        sizes, ops = self._rows(x, d, [(v, [s for j, s in enumerate(v.strides) if j != d]),
                                       (i, [s for j, s in enumerate(i.strides) if j != d])])
        sv, si = v.strides[d], i.strides[d]
        body = (lambda pv, st: f"    for (long j = 0; j < n_in; j++) pt2n_topk_row({pv[0]} + j * {st[0]}L, {sx}, {L}, {k}, "
                f"{largest}, {pv[1]} + j * {st[1]}L, {sv}, {pv[2]} + j * {st[2]}L, {si}, "
                f"(pt2n_vi_t*)(g_arena + SCRATCH_{n.name}) + task * {L});")
        self.emit_generic(f"{n.name}_topk", sizes, ops, body, fixed_tasks=ntask)

    def op_gather(self, n: Node):
        x, idx = n.inputs
        y = n.outputs[0]
        d = n.attrs["dim"]
        order = sorted(range(y.ndim), key=lambda i: (-abs(y.strides[i]) if y.shape[i] > 1 else 1 << 62, i))
        xs = [0 if i == d else x.strides[i] for i in range(y.ndim)]
        ops = [(self.ptr(y), CTYPE[y.dtype], [y.strides[i] for i in order]),
               (self.ptr(idx), "const int64_t", [idx.strides[i] for i in order]),
               (self.ptr(x), "const " + CTYPE[x.dtype], [xs[i] for i in order])]
        sxd = x.strides[d]
        # keep every dim as a loop dim (no coalescing across the gather dim): pad with explicit sizes
        sizes = [y.shape[i] for i in order]
        self.emit_generic(
            f"{n.name}_gather", sizes, ops,
            lambda pv, st: f"    for (long j = 0; j < n_in; j++) {pv[0]}[j * {st[0]}L] = {pv[2]}[j * {st[2]}L + {pv[1]}[j * {st[1]}L] * {sxd}L];")

    # ------------------------------------------------------------------ output
    def render(self) -> str:
        g = self.g
        scratch_defs = []
        for n in g.nodes:
            if "scratch_offset" in n.attrs:
                scratch_defs.append(f"#define SCRATCH_{n.name} {n.attrs['scratch_offset']}L")
        sig = {
            "inputs": [{"name": t.name, "shape": list(t.shape), "dtype": t.dtype} for t in g.inputs],
            "outputs": [{"name": t.name, "shape": list(t.shape), "dtype": t.dtype} for t in g.outputs],
        }
        io_decl = [f"static const void* in{i};" for i in range(len(g.inputs))]
        io_decl += [f"static void* out{i};" for i in range(len(g.outputs))]
        ins = "\n".join(f"  in{i} = inputs[{i}];" for i in range(len(g.inputs)))
        outs = "\n".join(f"  out{i} = outputs[{i}];" for i in range(len(g.outputs)))
        src = []
        src.append(f"/* generated by pt2native: {self.name} */")
        src.append(f"#define PT2N_ZERO_LEN {max(4096, self.max_ic + 64)}")
        src.append('#include "pt2n_runtime.h"')
        src.append("")
        src.append("#if defined(PT2N_EXTERNAL_WEIGHTS)")
        src.append("static const unsigned char* g_weights;")
        src.append("#else")
        src.append("extern const unsigned char pt2n_weights_blob[];")
        src.append("#define g_weights pt2n_weights_blob")
        src.append("#endif")
        src.append(f"#define PT2N_ARENA_BYTES {max(64, self.arena_bytes)}L")
        src.append("static unsigned char g_arena[PT2N_ARENA_BYTES] __attribute__((aligned(64)));")
        src.extend(scratch_defs)
        src.extend(io_decl)
        if getattr(self, "profile", False):
            src.append(f"static long long g_prof_ns[{max(1, len(self.prof_nodes))}];")
            src.append(f"PT2N_API int pt2n_profile(double* ms, int reset) {{ for (int i = 0; i < {len(self.prof_nodes)}; i++)"
                       f" {{ if (ms) ms[i] = g_prof_ns[i] * 1e-6; if (reset) g_prof_ns[i] = 0; }} return {len(self.prof_nodes)}; }}")
            src.append(f"PT2N_API const char* pt2n_profile_nodes(void) {{ return {json.dumps(json.dumps(self.prof_nodes))}; }}")
        src.append("")
        src.extend(self.fns)
        src.append("")
        src.append("PT2N_API int pt2n_run(const void* const* inputs, void* const* outputs) {")
        src.append("  const unsigned int pt2n_csr = _mm_getcsr();")
        src.append("  _mm_setcsr(pt2n_csr | PT2N_MXCSR_FTZ_DAZ);")
        src.append(ins)
        src.append(outs)
        src.extend(self.body)
        src.append("  _mm_setcsr(pt2n_csr);")
        src.append("  return 0;")
        src.append("}")
        src.append("")
        src.append("PT2N_API int pt2n_init(int nthreads) { return pt2n_pool_init(nthreads, -1); }")
        src.append("PT2N_API int pt2n_init_spin(int nthreads, long long spin_us) { return pt2n_pool_init(nthreads, spin_us); }")
        src.append("PT2N_API void pt2n_shutdown(void) { pt2n_pool_shutdown(); }")
        src.append("PT2N_API int pt2n_num_threads(void) { return pt2n_pool.nthreads; }")
        src.append(f"PT2N_API const char* pt2n_signature(void) {{ return {json.dumps(json.dumps(sig))}; }}")
        src.append(f"PT2N_API long long pt2n_flops(void) {{ return {self.flops}LL; }}")
        return "\n".join(src) + "\n"

    def weights_asm(self, bin_path: str) -> str:
        p = bin_path.replace("\\", "/")
        return ("#if !defined(PT2N_EXTERNAL_WEIGHTS)\n"
                "#if defined(_WIN32)\n"
                f'__asm__(".section .rdata,\\"dr\\"\\n.p2align 6\\n.globl pt2n_weights_blob\\npt2n_weights_blob:\\n'
                f'.incbin \\"{p}\\"\\n.byte 0\\n.text\\n");\n'
                "#elif defined(__APPLE__)\n"
                f'__asm__(".const_data\\n.p2align 6\\n.globl _pt2n_weights_blob\\n_pt2n_weights_blob:\\n'
                f'.incbin \\"{p}\\"\\n.byte 0\\n.text\\n");\n'
                "#else\n"
                f'__asm__(".section .rodata\\n.p2align 6\\n.globl pt2n_weights_blob\\npt2n_weights_blob:\\n'
                f'.incbin \\"{p}\\"\\n.byte 0\\n.text\\n");\n'
                "#endif\n#endif\n")
