"""C code generation from a laid-out, memory-planned IR graph."""
from __future__ import annotations

import json
import math

import numpy as np

from .ir import CTYPE, DTYPE_SIZE, NP_DTYPE, VIEW_OPS, Graph, Node, Tensor, dense_strides
from .wino_prep import wino_tables

ACT_ID = {"none": "PT2N_ACT_NONE", "relu": "PT2N_ACT_RELU", "silu": "PT2N_ACT_SILU", "sigmoid": "PT2N_ACT_SIGMOID",
          "relu6": "PT2N_ACT_RELU6", "hardswish": "PT2N_ACT_HARDSWISH", "hardsigmoid": "PT2N_ACT_HARDSIGMOID",
          "gelu": "PT2N_ACT_GELU"}

UNARY_C = {
    "silu": "pt2n_silu1({x})",
    "sigmoid": "pt2n_sigmoid1({x})",
    "sigmoid_ps": "pt2n_sigmoid_ps1({x})",  # the conv-epilogue sigmoid (passes.commute_sigmoid_head)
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
    "cos": "cosf({x})",
    "sin": "sinf({x})",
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


def _fp_cert(n, rec: dict) -> None:
    """Per-layer constants of the deployed fp32 bound (Lean: proofs/Proofs/Fp32.lean), one JSON line per record,
    appended to $PT2N_FP_CERT when it is set."""
    import os
    path = os.environ.get("PT2N_FP_CERT")
    if path:
        with open(path, "a") as f:
            f.write(json.dumps({"node": str(getattr(n, "name", n)), **rec}) + "\n")


def _fp_cert_bias(bp, swp, wsum, segs, bs32, oc) -> list:
    """Exact (rational) error of the stored converted bias against the runtime grid, the hypothesis `hb` of
    Fp32.deployed_pointwise: eps_b = max_o |bs32[o] - (b[o] + sum_s L_s * sw[o] * colsum_s[o])|, where L_s is the
    fp32 floor constant the producer actually uses (qo_floor = float(L) as a C float), and max |bs32|."""
    import os
    from fractions import Fraction as Fr
    if not os.environ.get("PT2N_FP_CERT"):
        return [0.0, 0.0]
    eb, bmax = Fr(0), 0.0
    tiny = 2.0 ** -126  # FTZ/DAZ: a stored subnormal would be read as 0
    for o in range(oc):
        exact = Fr(float(bp[o]))
        for s0, s1, _, L in segs:
            exact += Fr(float(np.float32(L))) * Fr(float(swp[o])) * int(wsum[o, :, :, s0:s1].astype(np.int64).sum())
        eb = max(eb, abs(Fr(float(bs32[o])) - exact))
        bmax = max(bmax, abs(float(bs32[o])))
        assert bs32[o] == 0 or abs(float(bs32[o])) >= tiny, ("subnormal stored bias", o)
        assert abs(float(swp[o])) >= tiny, ("zero or subnormal weight scale", o)
    return [float(eb), bmax, float(np.abs(swp[:oc]).min()), float(np.abs(bs32[:oc][bs32[:oc] != 0]).min(initial=np.inf))]


def _fp_cert_entries(bp, swp, wsum, segs, bs32, oc) -> list:
    """The same channels as raw binary32 bit patterns, for the Lean certificate (proofs/Proofs/Fp32Cert.lean):
    [bits(bs), bits(b), bits(sw), [[bits(L_s), colsum_s], ...]] per output channel, from the arrays stored."""
    import os
    if not os.environ.get("PT2N_FP_CERT"):
        return []
    bits = lambda v: int(np.asarray(v, np.float32).view(np.uint32))
    return [[bits(bs32[o]), bits(bp[o]), bits(swp[o]),
             [[bits(np.float32(L)), int(wsum[o, :, :, s0:s1].astype(np.int64).sum())] for s0, s1, _, L in segs]]
            for o in range(oc)]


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
    # batch dims that do not merge (e.g. YOLO12's area attention, [areas, heads] views): the innermost is the GEMM's
    # own batch, the others become C loops around the call (p["outer"]: (size, A stride, B stride, C stride))
    p = dict(M=M, N=N, K=K, A=A, B=B, a_rs=a_s[-2], a_cs=a_s[-1], b_rs=b_s[-2], b_cs=b_s[-1],
             c_rs=c_s[-2], c_cs=c_s[-1], ab=ab[-1], bb=bb[-1], cb=cb[-1],
             outer=[(s, sa, sb, sc) for s, sa, sb, sc in zip(sizes[:-1], ab[:-1], bb[:-1], cb[:-1])])
    if p["c_cs"] != 1:
        if p["c_rs"] != 1:
            raise NotImplementedError("matmul output without unit stride")
        p.update(M=N, N=M, A=B, B=A, a_rs=p["b_cs"], a_cs=p["b_rs"], b_rs=p["a_cs"], b_cs=p["a_rs"],
                 ab=p["bb"], bb=p["ab"], c_rs=p["c_cs"], c_cs=1, outer=[(s, sb, sa, sc) for s, sa, sb, sc in p["outer"]])
    p["batch"] = sizes[-1]
    npn = (p["N"] + 15) // 16
    p["scratch"] = p["batch"] * npn * K * 16 * 4 + (p["batch"] * p["M"] * K * 4 if p["a_cs"] != 1 else 0)
    # room for the int8 attention GEMM too, in either orientation (layout in q8_dgemm, q8_kernels.h)
    Kp = (K + 3) // 4 * 4

    def q8s(m, nn):
        npn_ = (nn + 15) // 16
        return 128 + p["batch"] * (npn_ * Kp * 16 + npn_ * 16 * 8 + m * Kp + m * 8)

    p["scratch"] = max(p["scratch"], q8s(p["M"], p["N"]), q8s(p["N"], p["M"]))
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


def image_stem_source(g: Graph, n: Node) -> Tensor | None:
    """The NCHW network input that conv `n` reads through a pure relayout copy, if the int8 stem may quantize
    it on the fixed image grid (IC <= 4, the copy has no other user)."""
    x = n.inputs[0]
    a = n.attrs
    p = x.producer
    if (a["groups"] != 1 or x.shape[1] > 4 or tuple(a["dilation"]) != (1, 1) or p is None or p.op != "copy"):
        return None
    xi = p.inputs[0]
    if xi.shape != x.shape or not any(xi is t or xi.storage is t for t in g.inputs) or xi.strides[3] != 1:
        return None
    if [u for u in g.users().get(x, [])] != [n] or x in g.outputs:
        return None
    return xi


HEAD_TOPK_MAXTASKS = 64


def _a64(b: int) -> int:
    return (b + 63) & ~63


def head_topk_layout(rows: int, L: int, k: int) -> tuple:
    """byte offsets of the head_topk scratch: candidate values, candidate indices, per-task counts, positions,
    pt2n_topk_row scratch; and the total"""
    o_ci = _a64(4 * rows * L)
    o_cnt = o_ci + _a64(4 * rows * L)
    o_pos = o_cnt + _a64(8 * HEAD_TOPK_MAXTASKS)
    o_ts = o_pos + _a64(8 * k)
    return 0, o_ci, o_cnt, o_pos, o_ts, o_ts + _a64(16 * rows * L)


def head_topk_scratch(rows: int, L: int, k: int) -> int:
    return head_topk_layout(rows, L, k)[-1]


def annotate_scratch(g: Graph, winograd: bool = True, quant: dict | None = None) -> None:
    """Per-node temporary memory (packed GEMM operands, top-k work arrays, Winograd input transforms),
    planned with the arena."""
    quant = quant or {}
    for n in g.nodes:
        if n.op == "conv":
            n.attrs.pop("wino", None)
            n.attrs.pop("q8_image", None)
            if n.inputs[1].name in quant:
                xi = image_stem_source(g, n)
                if xi is not None:  # padded u8 NHWC4 image for the int8 stem; the relayout copy is skipped
                    a = n.attrs
                    n.attrs["q8_image"] = True
                    n.attrs["scratch_bytes"] = xi.shape[0] * (xi.shape[2] + 2 * a["padding"][0]) * \
                        (xi.shape[3] + 2 * a["padding"][1]) * 4
                    n.inputs[0].producer.attrs["skip"] = True
                continue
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
        elif n.op == "head_topk":
            n.attrs["scratch_bytes"] = head_topk_scratch(n.attrs["rows"], n.attrs["L"], n.attrs["k"])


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
    def __init__(self, g: Graph, arena_bytes: int, name: str = "model", quant: dict | None = None,
                 q8_attn: int = 0, q8_spec: int = 0, q8_rfw: bool = False, q8_wino_ref: bool = False,
                 q8_band: bool = False):
        self.g = g
        self.q8_attn = q8_attn
        self.q8_spec = q8_spec
        self.q8_rfw = q8_rfw  # receptive-field row windows for the shadows q8plan.plan_rfw marked (sh.rfw > 0)
        self.q8_band = q8_band  # letterbox band reuse (band.py, runtime/q8_band.h)
        self.band = None
        # Winograd layers (q8plan.plan_wino, attrs['q8wino']) need no direct packed weights, unless the build runs
        # the direct references next to them (-DQ8W_CHECK, runtime/q8_wino.h)
        self.q8_wino_ref = q8_wino_ref
        self.q8w_used: list[str] = []
        self.arena_bytes = arena_bytes
        self.name = name
        # weight-tensor name -> (Q int8 codes [OC, IC, KH, KW], sw [OC]) for convs run on the int8 VNNI path
        self.quant = quant or {}
        self.q8_used: list[str] = []
        self.blob = WeightBlob()
        self.fns: list[str] = []  # static helper functions
        self.body: list[str] = []  # statements of pt2n_run
        self.const_off: dict[int, int] = {}
        self.max_ic = 16
        self.flops = 0
        # sparse box branch (passes.sparse_box_head, runtime/q8_sparse.h): run-list offsets in g_sp_runs per
        # (mask node, scale, layer), the int32 count of g_sp_runs and the bytes of g_sp_work
        self.sp_off: dict[tuple, int] = {}
        self.sp_runs = 0
        self.sp_work = 0
        # dense-prediction tails (runtime/q8_dense.h): static axis-table declarations and their load-time init
        self.dense_used = False
        self.dense_decl: list[str] = []
        self.dense_init: list[str] = []
        # kernels of the model-family study (runtime/fam_kernels.h), included only when used
        self.fam_used = False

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
                     fixed_tasks: int | None = None, extra_ctx: str = "", max_swap_out_stride=None) -> None:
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
            # ... unless that scatters the writes of operand 0 (the output) over distant cache lines, e.g. the
            # 4 box coordinates of an [8400, 84] detection row: then the tiny dim stays innermost (one pass)
            if sizes[j] >= 64 and (max_swap_out_stride is None or abs(strides[0][j]) <= max_swap_out_stride):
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

        self.emit_generic(f"{name}_ew", sizes, operands, body, max_swap_out_stride=16)

    # ------------------------------------------------------------------ ops
    def gen(self, profile: bool = False, log=print) -> str:
        self.profile = profile
        self.prof_nodes = []
        self._plan_smq()
        if self.q8_band:
            from .band import plan_band
            self.band = plan_band(self.g, self, log=log)
        for n in self.g.nodes:
            if n.op in VIEW_OPS or n.attrs.get("skip"):
                continue
            fn = getattr(self, "op_" + n.op, None)
            if fn is None:
                raise NotImplementedError(f"codegen: {n.op}")
            self.body.append(f"  /* {n.op} {n.name}: {[o.shape for o in n.outputs]} */")
            self.body.append(f'#ifdef PT2N_REGION_TRACE\n  pt2n_tr_label = "{n.name} {n.op}";\n#endif')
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
                            + (" +res" if n.attrs["has_res"] else "") + (" wino" if n.attrs.get("wino") else "") \
                            + (" q8w" if n.attrs.get("q8wino") else "")
                self.prof_nodes.append({"name": n.name, "op": desc, "shape": list(n.outputs[0].shape),
                                        "in": list(n.inputs[0].shape), "flops": self.flops - f0})
            if self.band is not None and n.name in self.band.unit_of:  # band reuse: capture or copy its rows
                u = self.band.unit_of[n.name]
                self.body.append(f"  q8b_after({u});")
                if u == len(self.band.units) - 1:
                    self.body.append("  if (q8b_mode == 1) { _mm_setcsr(pt2n_csr); return 0; } "
                                     "/* reference capture: every unit recorded */")
        return self.render()

    def _band_fields(self, n: Node) -> list[str]:
        """band reuse (band.py): a unit computes the output rows [q8b_r0, q8b_r1) of the run's plan"""
        if self.band is None or n.name not in self.band.unit_of:
            return []
        u = self.band.unit_of[n.name]
        return [".band = 1", f".band_r0 = q8b_r0[{u}]", f".band_r1 = q8b_r1[{u}]"]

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
        assert not a.get("res_up") or w.name in self.quant, ("res_up needs the int8 conv path", n)
        if groups > 1 and groups == ic == oc and icg == 1:
            return self._dwconv(n, x, wc, bc, r, y)
        qs = self.quant.get(w.name)
        if (qs is not None and groups == 1 and x.strides[1] == 1 and y.strides[1] == 1
                and (r is None or r.strides[1] == 1) and tuple(a["dilation"]) == (1, 1)):
            return self._q8conv(n, x, qs, bc, r, y)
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

    def _q8conv(self, n, x, qs, bc, r, y):
        """int8 VNNI conv: s8 weight codes + per-OC scale, dynamic u8 activation grids (see q8_kernels.h)."""
        a = n.attrs
        Q, sw = qs
        Q = np.asarray(Q)
        oc, ic, kh, kw = Q.shape
        assert np.abs(Q).max() <= 127, n
        icp = (ic + 3) // 4 * 4
        npn = (oc + 15) // 16
        K = kh * kw * icp
        assert kh * (5 * a["stride"][1] + kw) * icp <= (1 << 16), ("patch too large", n)
        wq = np.zeros((npn * 16, kh, kw, icp), np.int8)
        wq[:oc, :, :, :ic] = Q.transpose(0, 2, 3, 1).astype(np.int8)
        colsum = wq.reshape(npn * 16, K).astype(np.int64).sum(1)
        wp = wq.reshape(npn, 16, K // 4, 4).transpose(0, 2, 1, 3)  # [npn][K4][16][4]
        swp = np.zeros(npn * 16, np.float32)
        swp[:oc] = np.asarray(sw, np.float32).reshape(-1)
        bp = np.zeros(npn * 16, np.float32)
        bp[:oc] = bc
        csp = (swp.astype(np.float64) * colsum).astype(np.float32)
        wino = bool(a.get("q8wino"))  # Winograd body (its tables replace the direct packed weights)
        woff = self.blob.add(np.ascontiguousarray(wp)) if not wino or self.q8_wino_ref else None
        swoff, boff, csoff = self.blob.add(swp), self.blob.add(bp), self.blob.add(csp)
        xs, ys = x.strides, y.strides
        wexpr = f".w = (const int8_t*)(g_weights + {woff})"
        f = [f".x = {self.ptr(x)}", f".xn = {xs[0]}", f".xh = {xs[2]}", f".xw = {xs[3]}", f".N = {x.shape[0]}",
             f".IH = {x.shape[2]}", f".IW = {x.shape[3]}", f".IC = {ic}", f".y = {self.ptr(y)}", f".yn = {ys[0]}",
             f".yh = {ys[2]}", f".yw = {ys[3]}", f".OH = {y.shape[2]}", f".OW = {y.shape[3]}", f".OC = {oc}",
             wexpr, f".sw = (const float*)(g_weights + {swoff})",
             f".b = (const float*)(g_weights + {boff})", f".cs = (const float*)(g_weights + {csoff})",
             f".KH = {kh}", f".KW = {kw}", f".SH = {a['stride'][0]}", f".SW = {a['stride'][1]}",
             f".PH = {a['padding'][0]}", f".PW = {a['padding'][1]}", f".act = {ACT_ID[a['act']]}",
             f".res_pre = {int(a['res_pre'])}"]
        if woff is None:
            f.remove(wexpr)
        # every accumulator is a sum of u8 codes (0..255) times these weights over a sub-range of K, so
        # |acc| <= 255 * max(sum of positive, -sum of negative weights) of its output channel; below 2^22 the kernel
        # converts accumulators by the exact magic-number add (q8_i2f22) instead of vcvtdq2ps
        wk = wq.reshape(npn * 16, K).astype(np.int64)
        accb = 255 * int(max(np.clip(wk, 0, None).sum(1).max(), np.clip(-wk, 0, None).sum(1).max()))
        if accb < (1 << 22):
            f += [".acc22 = 1"]
        if r is not None:
            rs = r.strides
            f += [f".r = {self.ptr(r)}", f".rn = {rs[0]}", f".rh = {rs[2]}", f".rw = {rs[3]}"]
            if a.get("res_up"):  # residual at half resolution, read at (oh >> 1, ow >> 1) (commute_upsample_conv)
                assert a["res_up"] == 2 and a["res_pre"] and r.shape[2] * 2 == y.shape[2] and r.shape[3] * 2 == y.shape[3]
                f += [".rup = 1"]
        if "q8i" in a:  # quantize-once consumer: read the producer's u8 codes, floors folded into the bias
            sh, k0, segs = a["q8i"]
            assert icp == ic and all(s0 % 4 == 0 and s1 % 4 == 0 for s0, s1, _, _ in segs), n
            assert len(segs) == 1 or (kh, kw) == (1, 1), n
            wsum = wq[:, :, :, :ic].astype(np.int64)  # [npn*16, kh, kw, ic]
            bq = bp.astype(np.float64)
            for s0, s1, _, L in segs:
                bq += L * swp.astype(np.float64) * wsum[:, :, :, s0:s1].sum((1, 2, 3))
            bqoff = self.blob.add(bq.astype(np.float32))
            _fp_cert(n, {"eps_b_bs_max": _fp_cert_bias(bp, swp, wsum, segs, bq.astype(np.float32), oc),
                         "nseg": len(segs), "kxk": int((kh, kw) != (1, 1)),
                         "lean": _fp_cert_entries(bp, swp, wsum, segs, bq.astype(np.float32), oc)})
            f = [e for e in f if not e.startswith(".b =")]
            if self.q8_rfw and sh.rfw:  # window reader (RFW): codes in place, steps per (input row, tile)
                assert (kh, kw) == (3, 3) and tuple(a["padding"])[:2] == (1, 1) and len(segs) == 1, n
                assert a["stride"][0] == a["stride"][1] == sh.rfw and not a.get("q8taps"), n
                f += [f".b = (const float*)(g_weights + {bqoff})",
                      f".qi = {self.ptr(sh.codes)} + {k0 - sh.slots[0][1]}", f".qi_pix = {sh.rfw_wc}",
                      f".qi_step = {self.ptr(sh.steps)}", ".qi_spix = 1"]
                # bias by mask of the kernel rows in the padding (skipped): the floor terms of the other rows only;
                # mask 0 is bq bit for bit (same float64 sum, one rounding)
                tab = np.zeros((8, npn * 16), np.float32)
                for m in range(8):
                    keep = [k for k in range(kh) if not (m >> k) & 1]
                    bm = bp.astype(np.float64)
                    for s0, s1, _, L in segs:
                        bm += L * swp.astype(np.float64) * wsum[:, keep][:, :, :, s0:s1].sum((1, 2, 3))
                    tab[m] = bm.astype(np.float32)
                assert np.array_equal(tab[0], bq.astype(np.float32)), n
                f += [".rfw_in = 1", f".rfw_bias = (const float*)(g_weights + {self.blob.add(tab)})"]
            else:
                f += [f".b = (const float*)(g_weights + {bqoff})", f".qi = {self.ptr(sh.codes)} + {k0}",
                      f".qi_pix = {sh.C}", f".qi_step = {self.ptr(sh.steps)}", f".qi_spix = {sh.nslots}"]
            f += [f".qi_floor = {segs[0][3]!r}f", f".qi_nseg = {len(segs)}",
                  ".seg_k0 = {" + ", ".join(str(s[0]) for s in segs) + "}",
                  ".seg_k1 = {" + ", ".join(str(s[1]) for s in segs) + "}",
                  ".seg_slot = {" + ", ".join(str(s[2]) for s in segs) + "}"]
            if a.get("q8taps"):  # per-tap exact: floor terms of each tap, removed where the tap is padding
                L = segs[0][3]
                cst = (L * swp.astype(np.float64)[None, :] *
                       wsum.reshape(npn * 16, kh * kw, ic).sum(2).T).astype(np.float32)  # [taps][npn*16]
                f += [".taps = 1", f".cst = (const float*)(g_weights + {self.blob.add(np.ascontiguousarray(cst))})"]
        if "q8o" in a:  # quantize-once producer: also write u8 codes + per-pixel step of its own output
            sh, slot, c0, L = a["q8o"]
            assert oc <= 1024, n
            _fp_cert(n, {"qo_floor": float(np.float32(L))})
            if self.q8_rfw and sh.rfw:  # window producer (RFW): one grid per (output row, reader tile)
                assert sh.nslots == 1 and sh.rfw_wc == oc, n
                f += [f".qo = {self.ptr(sh.codes)}", f".qo_pix = {sh.rfw_wc}", f".qo_step = {self.ptr(sh.steps)}",
                      ".qo_spix = 1", f".qo_floor = {L!r}f", f".y_store = {int(sh.needs_fp32)}",
                      f".rfw_out = {sh.rfw}", f".rfw_wtpr = {sh.rfw_wtpr}"]
            else:
                f += [f".qo = {self.ptr(sh.codes)} + {c0}", f".qo_pix = {sh.C}",
                      f".qo_step = {self.ptr(sh.steps)} + {slot}", f".qo_spix = {sh.nslots}",
                      f".qo_floor = {L!r}f", f".y_store = {int(sh.needs_fp32)}"]
        else:
            f += [".y_store = 1"]
        rfw = any(e.startswith((".rfw_in =", ".rfw_out =")) for e in f)
        if rfw:
            f += [f'.rfw_tag = "{n.name}"']
        if a.get("q8_image"):
            xi = image_stem_source(self.g, n)
            assert xi is not None, n
            s = xi.strides
            f = [e for e in f if not e.startswith((".x =", ".xn =", ".xh =", ".xw ="))]
            f += [f".x = {self.ptr(xi)}", f".xn = {s[0]}", f".xc = {s[1]}", f".xh = {s[2]}", f".xw = {s[3]}",
                  ".img = 1", f".ximg = (uint8_t*)(g_arena + SCRATCH_{n.name})"]
        self.q8_used.append(n.name)
        if "q8sparse" in a:  # sparse box branch: this run's tiles only (q8_sparse.h), from its own task
            assert not wino and self.q8_spec and max(ic, oc) <= self.q8_spec, n
            f += [f".runs = g_sp_runs + {self.sp_off[a['q8sparse']]}"]
        if wino:  # carry-sparse Winograd body (runtime/q8_wino.h): the same fields, plus its tables
            assert not rfw and not a.get("q8_image") and not a.get("q8taps") and "q8i" in a, n
            assert (kh, kw) == (3, 3) and len(a["q8i"][2]) == 1 and a["stride"][0] == a["stride"][1], n
            wt = f"(const uint8_t*)(g_weights + {self.blob.add(wino_tables(Q, a['stride'][0]))})"
            fw = [f".wt = {wt}", f'.tag = "{n.name}:{y.name}"']
            if self.q8_spec and max(ic, oc) <= self.q8_spec:  # its own task (Q8W_SPEC_TASK)
                fn = f"q8ws_{n.name}"
                self.fns.append(f"Q8W_SPEC_TASK({fn}, {wt}, " + ", ".join(f) + ")")
                fw.append(f".task = {fn}")
            self.q8w_used.append(y.name)
            self.body.append("  { q8w_conv_t w = {.c = {" + ", ".join(f + self._band_fields(n)) + "}, " + ", ".join(fw)
                             + "}; q8w_conv(&w); }")
            return
        if self.q8_spec and max(ic, oc) <= self.q8_spec:  # this layer's own task: every field a constant
            fn = f"q8s_{n.name}"
            if rfw:  # RFW layer: the task calls its own body (q8_kernels.h, Q8_RFW_TASK)
                kind = ("stem" if a.get("q8_image") else "kxk" if (kh, kw) != (1, 1)
                        else "pw" if "q8i" in a else "pwx")
                self.fns.append(f"Q8_RFW_TASK({fn}, q8_rfw_task_{kind}, " + ", ".join(f) + ")")
            else:
                self.fns.append(f"Q8_SPEC_TASK({fn}, " + ", ".join(f) + ")")
            f = f + [f".task = {fn}"]
        self.body.append("  { q8_conv_t c = {" + ", ".join(f + self._band_fields(n)) + "}; q8_conv(&c); }")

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
        fn = "q8_dwconv" if self.quant else "pt2n_dwconv"  # int8 build: register-blocked 3x3, GCE SiLU
        if (self.quant and self.q8_spec and (kh, kw) == (3, 3) and tuple(a["stride"]) == (1, 1) and
                tuple(a["dilation"]) == (1, 1) and x.shape[3] >= 10):  # the q8_dw3_body layers: their own task
            task = f"q8d_{n.name}"
            self.fns.append(f"Q8_DW_SPEC_TASK({task}, " + ", ".join(f) + ")")
            self.body.append("  { pt2n_dw_t d = {" + ", ".join(f) + "}; q8_dwconv_with(&d, " + task + "); }")
            return
        self.body.append("  { pt2n_dw_t d = {" + ", ".join(f) + "}; " + fn + "(&d); }")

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

    def op_layernorm(self, n: Node):
        """LayerNorm over the last dim (runtime/fam_kernels.h): rows of K contiguous floats in and out"""
        x, w, b = n.inputs
        y = n.outputs[0]
        K = x.shape[-1]
        assert x.strides[-1] == 1 and y.strides[-1] == 1, ("layernorm needs contiguous rows", n)
        lead = list(x.shape[:-1]) or [1]
        sizes, (xs, ys) = coalesce(lead, [list(x.strides[:-1]) or [0], list(y.strides[:-1]) or [0]])
        assert len(sizes) <= 3, ("layernorm: more than 3 leading dims after coalescing", n)
        self.fam_used = True
        rows = int(np.prod(sizes))
        f = [f".x = {self.ptr(x)}", f".y = {self.ptr(y)}", f".w = {self.ptr(w)}", f".b = {self.ptr(b)}",
             f".K = {K}", f".eps = {_lit(n.attrs['eps'], 'f32')}", f".rows = {rows}", f".nd = {len(sizes)}",
             ".sz = {" + ", ".join(map(str, sizes)) + "}", ".xs = {" + ", ".join(map(str, xs)) + "}",
             ".ys = {" + ", ".join(map(str, ys)) + "}"]
        self.flops += 8 * x.numel
        self.body.append("  { fam_ln_t p = {" + ", ".join(f) + "}; fam_layernorm(&p); }")

    def op_avgpool(self, n: Node):
        """F.avg_pool2d (runtime/fam_kernels.h): PyTorch's window, divisor and summation order"""
        x, y = n.inputs[0], n.outputs[0]
        a = n.attrs
        xs, ys = x.strides, y.strides
        assert xs[1] == 1 and ys[1] == 1, n
        self.fam_used = True
        f = [f".x = {self.ptr(x)}", f".xn = {xs[0]}", f".xh = {xs[2]}", f".xw = {xs[3]}", f".N = {x.shape[0]}",
             f".IH = {x.shape[2]}", f".IW = {x.shape[3]}", f".C = {x.shape[1]}", f".y = {self.ptr(y)}",
             f".yn = {ys[0]}", f".yh = {ys[2]}", f".yw = {ys[3]}", f".OH = {y.shape[2]}", f".OW = {y.shape[3]}",
             f".KH = {a['kernel'][0]}", f".KW = {a['kernel'][1]}", f".SH = {a['stride'][0]}",
             f".SW = {a['stride'][1]}", f".PH = {a['padding'][0]}", f".PW = {a['padding'][1]}",
             f".cip = {int(a['count_include_pad'])}", f".divov = {int(a['divisor_override'])}"]
        self.body.append("  { fam_avgpool_t p = {" + ", ".join(f) + "}; fam_avgpool(&p); }")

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

    # ------------------------------------------------------------------ dense-prediction tails (runtime/q8_dense.h)
    def _dense_axes(self, n: Node, IH: int, IW: int, OH: int, OW: int) -> list[str]:
        """static per-axis bilinear tables (pt2n_axis_init at load time) of node n: the th / tw fields"""
        a = n.attrs
        sf = a.get("sf") or (0.0, 0.0)
        al = int(bool(a["align_corners"]))
        nm = f"g_ax_{n.name}"
        self.dense_used = True
        self.dense_decl.append(f"static int32_t {nm}[PT2N_AXIS_WORDS({OH}) + PT2N_AXIS_WORDS({OW})];")
        self.dense_decl.append(f"static pt2n_axis_t {nm}_h, {nm}_w;")
        self.dense_init.append(f"  pt2n_axis_init(&{nm}_h, {nm}, {IH}, {OH}, {al}, {float(sf[0])!r});")
        self.dense_init.append(f"  pt2n_axis_init(&{nm}_w, {nm} + PT2N_AXIS_WORDS({OH}), {IW}, {OW}, {al}, {float(sf[1])!r});")
        return [f".th = {nm}_h", f".tw = {nm}_w"]

    def op_upsample_bilinear(self, n: Node):
        x, y = n.inputs[0], n.outputs[0]
        xs, ys = x.strides, y.strides
        assert xs[1] == 1 and ys[1] == 1, n
        f = [f".x = {self.ptr(x)}", f".xn = {xs[0]}", f".xh = {xs[2]}", f".xw = {xs[3]}", f".N = {x.shape[0]}",
             f".IH = {x.shape[2]}", f".IW = {x.shape[3]}", f".C = {x.shape[1]}", f".y = {self.ptr(y)}",
             f".yn = {ys[0]}", f".yh = {ys[2]}", f".yw = {ys[3]}", f".OH = {y.shape[2]}", f".OW = {y.shape[3]}",
             f".order = {'PT2N_BILIN_CL' if n.attrs['order'] == 'CL' else 'PT2N_BILIN_G'}",
             ".clv = 8"]  # torch's AVX2 Vectorized<float>::size() (the CL tail split; q8_dense.h)
        if n.attrs.get("has_res"):  # y = up(x) + r (passes.fuse_dense_heads: the depth decoder's out + feat)
            r = n.inputs[1]
            rs = r.strides
            assert rs[1] == 1 and y.storage is not x.storage, n
            f += [f".r = {self.ptr(r)}", f".rn = {rs[0]}", f".rh = {rs[2]}", f".rw = {rs[3]}"]
        f += self._dense_axes(n, x.shape[2], x.shape[3], y.shape[2], y.shape[3])
        self.body.append("  { pt2n_bilin_t u = {" + ", ".join(f) + "}; pt2n_bilinear(&u); }")

    def op_upargmax(self, n: Node):
        x, y = n.inputs[0], n.outputs[0]
        xs, ys = x.strides, y.strides
        assert xs[1] == 1 and ys[2] == 1 and y.dtype == "u8" and x.shape[1] <= 32, n
        OH, OW = y.shape[1], y.shape[2]
        f = [f".x = {self.ptr(x)}", f".xn = {xs[0]}", f".xh = {xs[2]}", f".xw = {xs[3]}", f".N = {x.shape[0]}",
             f".IH = {x.shape[2]}", f".IW = {x.shape[3]}", f".C = {x.shape[1]}", f".y = {self.ptr(y)}",
             f".yn = {ys[0]}", f".yh = {ys[1]}", f".OH = {OH}", f".OW = {OW}", ".dom = 1"]
        f += self._dense_axes(n, x.shape[2], x.shape[3], OH, OW)
        self.body.append("  { pt2n_upargmax_t u = {" + ", ".join(f) + "}; pt2n_upargmax(&u); }")

    def op_argmax_u8(self, n: Node):
        x, y = n.inputs[0], n.outputs[0]
        xs, ys = x.strides, y.strides
        assert xs[1] == 1 and ys[2] == 1 and y.dtype == "u8" and x.shape[1] <= 256, n
        f = [f".x = {self.ptr(x)}", f".xn = {xs[0]}", f".xh = {xs[2]}", f".xw = {xs[3]}", f".N = {x.shape[0]}",
             f".H = {x.shape[2]}", f".W = {x.shape[3]}", f".C = {x.shape[1]}", f".y = {self.ptr(y)}",
             f".yn = {ys[0]}", f".yh = {ys[1]}"]
        self.dense_used = True
        self.body.append("  { pt2n_argmax_t a = {" + ", ".join(f) + "}; pt2n_argmax_u8(&a); }")

    def op_depth_tail(self, n: Node):
        x, y = n.inputs[0], n.outputs[0]
        xs, ys = x.strides, y.strides
        a = n.attrs
        assert x.shape[1] == 1 and y.shape[1] == 1 and ys[3] == 1, n
        f = [f".x = {self.ptr(x)}", f".xn = {xs[0]}", f".xh = {xs[2]}", f".xw = {xs[3]}", f".N = {x.shape[0]}",
             f".IH = {x.shape[2]}", f".IW = {x.shape[3]}", f".y = {self.ptr(y)}", f".yn = {ys[0]}",
             f".yh = {ys[2]}", f".OH = {y.shape[2]}", f".OW = {y.shape[3]}",
             f".lo = {_lit(a['lo'], 'f32')}", f".hi = {_lit(a['hi'], 'f32')}", f".a = {_lit(a['a'], 'f32')}",
             f".b = {_lit(a['b'], 'f32')}"]
        f += self._dense_axes(n, x.shape[2], x.shape[3], y.shape[2], y.shape[3])
        self.body.append("  { pt2n_dtail_t u = {" + ", ".join(f) + "}; pt2n_depth_tail(&u); }")

    def op_unary(self, n: Node):
        if n.attrs["fn"] == "sigmoid_ps":
            # vector sigmoid identical to the conv epilogue's (pt2n_sigmoid_ps), for the head rewrite
            x, y = n.inputs[0], n.outputs[0]
            shape = y.shape
            order = sorted(range(len(shape)), key=lambda d: (-abs(y.strides[d]) if shape[d] > 1 else 1 << 62, d))
            bs = broadcast_strides(x, shape)
            ops = [(self.ptr(y), CTYPE[y.dtype], [y.strides[d] for d in order]),
                   (self.ptr(x), "const " + CTYPE[x.dtype], [bs[d] for d in order])]

            def body(pv, st):
                if st[0] == 1 and st[1] == 1:
                    return f"    pt2n_sigmoid_span({pv[1]}, {pv[0]}, n_in);"
                return (f"    for (long j = 0; j < n_in; j++) {pv[0]}[j * {st[0]}L] = "
                        f"pt2n_sigmoid_ps1({pv[1]}[j * {st[1]}L]);")

            self.emit_generic(f"{n.name}_sig", [shape[d] for d in order], ops, body, work_per_point=8)
            return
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
                          lambda pv, st: f"    for (long j = 0; j < n_in; j++) {pv[0]}[j * {st[0]}L] = {pv[1]}[j * {st[1]}L];",
                          max_swap_out_stride=16)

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

    def _q8mm(self, n: Node) -> dict | None:
        """Orientation of an activation x activation matmul on the int8 path (None: stays fp32). The larger
        operand takes the u8 row role (vectorized quantization, 255-level asymmetric grid: the softmax side of
        P V^T); the output tile is then stored transposed."""
        p = plan_matmul(n)
        if not (self.q8_attn and not p["A"].is_const and not p["B"].is_const and p["K"] >= self.q8_attn):
            return None
        if p["N"] > p["M"]:
            R, rb, rm, rk, W, wb, wk, wn = p["B"], p["bb"], p["b_cs"], p["b_rs"], p["A"], p["ab"], p["a_cs"], p["a_rs"]
            M, N, cm, cn = p["N"], p["M"], 1, p["c_rs"]
        else:
            R, rb, rm, rk, W, wb, wk, wn = p["A"], p["ab"], p["a_rs"], p["a_cs"], p["B"], p["bb"], p["b_rs"], p["b_cs"]
            M, N, cm, cn = p["M"], p["N"], p["c_rs"], 1
        return dict(p=p, R=R, rb=rb, rm=rm, rk=rk, W=W, wb=wb, wk=wk, wn=wn, M=M, N=N, cm=cm, cn=cn)

    def _plan_smq(self):
        """softmax -> (views) -> row operand of one int8 attention matmul: the softmax writes u8 codes and row grids
        into its own output buffer (q8_smq) and the matmul reads them (rq_ext); no fp32 P exists."""
        self.smq, self.smq_mm = {}, set()
        if not self.q8_attn:
            return
        users = self.g.users()
        outs = set(self.g.outputs)
        for sm in self.g.nodes:
            if sm.op != "softmax":
                continue
            x, y = sm.inputs[0], sm.outputs[0]
            d = sm.attrs["dim"] % x.ndim
            ts, cons, stack = [y], [], [y]
            while stack:
                t = stack.pop()
                for u in users.get(t, []):
                    if u.op in VIEW_OPS:
                        ts.extend(u.outputs)
                        stack.extend(u.outputs)
                    else:
                        cons.append(u)
            if any(t in outs for t in ts) or len(cons) != 1 or cons[0].op != "matmul":
                continue
            mm = cons[0]
            o = self._q8mm(mm)
            if o is None:
                continue
            L = y.shape[d]
            rows = y.numel // L
            R = o["R"]
            same = (R.storage or R) is (y.storage or y) and R.offset == y.offset
            if not (same and d == y.ndim - 1 and tuple(y.strides) == dense_strides(y.shape)
                    and tuple(x.strides) == dense_strides(x.shape) and o["rk"] == 1 and o["rm"] == L
                    and (o["p"]["batch"] == 1 or o["rb"] == o["M"] * L) and o["p"]["K"] == L
                    and o["p"]["batch"] * o["M"] == rows and L <= 4096):
                continue
            Kp = (L + 3) // 4 * 4
            self.smq[sm.name] = dict(rows=rows, n=L, Kp=Kp, alpha=mm.attrs.get("alpha", 1.0))
            self.smq_mm.add(mm.name)

    def op_matmul(self, n: Node):
        p = plan_matmul(n)
        C = n.outputs[0]
        self.flops += 2 * C.numel * p["K"]
        # non-mergeable outer batch dims: C loops around the call, operand pointers advanced by their strides
        loops, off = "", {"A": "", "B": "", "C": ""}
        for i, (s, sa, sb, sc) in enumerate(p["outer"]):
            loops += f"for (long ob{i} = 0; ob{i} < {s}; ob{i}++) "
            off["A"] += f" + ob{i} * {sa}L" if sa else ""
            off["B"] += f" + ob{i} * {sb}L" if sb else ""
            off["C"] += f" + ob{i} * {sc}L" if sc else ""
        o = self._q8mm(n)
        if o is not None:
            R, rb, rm, rk, W, wb, wk, wn = o["R"], o["rb"], o["rm"], o["rk"], o["W"], o["wb"], o["wk"], o["wn"]
            M, N, cm, cn = o["M"], o["N"], o["cm"], o["cn"]
            ro, wo = (off["A"], off["B"]) if R is p["A"] else (off["B"], off["A"])
            f = [f".M = {M}", f".N = {N}", f".K = {p['K']}", f".batch = {p['batch']}",
                 f".alpha = {_lit(n.attrs.get('alpha', 1.0), 'f32')}",
                 f".R = {self.ptr(R)}{ro}", f".r_bs = {rb}", f".r_ms = {rm}", f".r_ks = {rk}",
                 f".W = {self.ptr(W)}{wo}", f".w_bs = {wb}", f".w_ks = {wk}", f".w_ns = {wn}",
                 f".C = {self.ptr(C)}{off['C']}", f".c_bs = {p['cb']}", f".c_ms = {cm}", f".c_ns = {cn}",
                 f".scratch = (uint8_t*)(g_arena + SCRATCH_{n.name})"]
            if n.name in self.smq_mm:
                assert not p["outer"], n
                f.append(f".rq_ext = (const uint8_t*)({self.ptr(R)})")
            self.body.append(f"  {loops}{{ q8_dgemm_t m = {{" + ", ".join(f) + "}; q8_dgemm(&m); }")
            return
        f = [f".M = {p['M']}", f".N = {p['N']}", f".K = {p['K']}", f".batch = {p['batch']}",
             f".alpha = {_lit(n.attrs.get('alpha', 1.0), 'f32')}",
             f".A = {self.ptr(p['A'])}{off['A']}", f".a_bs = {p['ab']}", f".a_rs = {p['a_rs']}", f".a_cs = {p['a_cs']}",
             f".B = {self.ptr(p['B'])}{off['B']}", f".b_bs = {p['bb']}", f".b_rs = {p['b_rs']}", f".b_cs = {p['b_cs']}",
             f".C = {self.ptr(C)}{off['C']}", f".c_bs = {p['cb']}", f".c_rs = {p['c_rs']}",
             f".scratch = (float*)(g_arena + SCRATCH_{n.name})"]
        self.body.append(f"  {loops}{{ pt2n_gemm_t m = {{" + ", ".join(f) + "}; pt2n_gemm(&m); }")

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
        if n.name in self.smq:
            s = self.smq[n.name]
            self.body.append(f"  {{ q8_smq_t s = {{.x = {self.ptr(x)}, .out = (uint8_t*)({self.ptr(y)}), "
                             f".rows = {s['rows']}, .n = {s['n']}, .Kp = {s['Kp']}, "
                             f".alpha = {_lit(s['alpha'], 'f32')}}}; q8_smq(&s); }}")
            return
        sizes, ops = self._rows(x, d, [(y, [s for i, s in enumerate(y.strides) if i != d])])
        L, sx, sy = x.shape[d], x.strides[d], y.strides[d]
        self.emit_generic(
            f"{n.name}_sm", sizes, ops,
            lambda pv, st: (f"    for (long j = 0; j < n_in; j++) pt2n_softmax_row({pv[0]} + j * {st[0]}L, {sx}, "
                            f"{pv[1]} + j * {st[1]}L, {sy}, {L});"), work_per_point=L * 8)

    def op_reduce_max(self, n: Node):
        x = n.inputs[0]
        d, keep = n.attrs["dim"], n.attrs.get("keepdim", False)
        if n.attrs.get("sig"):
            # max of the sigmoid from the logits: s(max) with the exact inversion check (pt2n_sigmax_rows)
            assert x.dtype == "f32" and len(n.outputs) == 1
            sizes, ops = self._rows(x, d, [(n.outputs[0], self._out_strides_wo(n.outputs[0], x, d, keep))])
            L, sx = x.shape[d], x.strides[d]

            def sbody(pv, st):
                if sx == 1:
                    return f"    pt2n_sigmax_rows({pv[0]}, n_in, {st[0]}, {L}, {pv[1]}, {st[1]});"
                return (f"    for (long j = 0; j < n_in; j++) {{ float rb[{L}]; const float* xr = {pv[0]} + j * {st[0]}L; "
                        f"for (long k = 0; k < {L}; k++) rb[k] = xr[k * {sx}L]; "
                        f"pt2n_sigmax_rows(rb, 1, {L}, {L}, {pv[1]} + j * {st[1]}L, 1); }}")

            self.emit_generic(f"{n.name}_smax", sizes, ops, sbody, work_per_point=L)
            return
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
            scalar = (f"for (; j < n_in; j++) {{ const float* xr = {pv[0]} + j * {st[0]}L; "
                      f"float m = xr[0]; for (long k = 1; k < {L}; k++) m = fmaxf(m, xr[k * {sx}L]); "
                      f"{pv[1]}[j * {st[1]}L] = m; }}")
            if st[0] == 1 and st[1] == 1 and sx != 1 and x.dtype == "f32":
                # unit-stride rows: 8 rows per vector; max_ps(v, m) then NaN m -> v reproduces fmaxf(m, v) exactly
                return (f"    long j = 0; for (; j + 8 <= n_in; j += 8) {{ const float* xr = {pv[0]} + j; "
                        f"__m256 m = _mm256_loadu_ps(xr); for (long k = 1; k < {L}; k++) {{ "
                        f"const __m256 v = _mm256_loadu_ps(xr + k * {sx}L); m = _mm256_max_ps(v, m); "
                        f"m = _mm256_blendv_ps(m, v, _mm256_cmp_ps(m, m, _CMP_UNORD_Q)); }} "
                        f"_mm256_storeu_ps({pv[1]} + j, m); }} " + scalar)
            if sx == 1 and L >= 16 and x.dtype == "f32":
                # contiguous rows: 8 lane-wise NaN-ignoring max folds (= fmaxf), then fmaxf across the lanes; fmaxf
                # ignores NaN and max is order-independent otherwise, so the result equals the sequential fold
                return (f"    for (long j = 0; j < n_in; j++) {{ const float* xr = {pv[0]} + j * {st[0]}L; "
                        f"__m256 m = _mm256_loadu_ps(xr); long k = 8; for (; k + 8 <= {L}; k += 8) {{ "
                        f"const __m256 v = _mm256_loadu_ps(xr + k); m = _mm256_max_ps(v, m); "
                        f"m = _mm256_blendv_ps(m, v, _mm256_cmp_ps(m, m, _CMP_UNORD_Q)); }} "
                        f"_Alignas(32) float t8[8]; _mm256_store_ps(t8, m); float r = t8[0]; "
                        f"for (int l = 1; l < 8; l++) r = fmaxf(r, t8[l]); for (; k < {L}; k++) r = fmaxf(r, xr[k]); "
                        f"{pv[1]}[j * {st[1]}L] = r; }}")
            return "    long j = 0; " + scalar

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

    def op_box_decode(self, n: Node):
        """xyxy = ((A - B[0:2]), (A + B[2:4])) * S per anchor (passes.fuse_box_decode); same fp32 operations"""
        b, an, s = n.inputs
        m = n.outputs[0]
        N = m.shape[2]
        mc, bc, ac = m.strides[1], b.strides[1], an.strides[1]
        ops = [(self.ptr(m), "float", [m.strides[2]]), (self.ptr(b), "const float", [b.strides[2]]),
               (self.ptr(an), "const float", [an.strides[2]]), (self.ptr(s), "const float", [s.strides[-1]])]

        def body(pv, st):
            o, bb, aa, ss = pv
            return (f"    for (long j = 0; j < n_in; j++) {{ const float sc = {ss}[j * {st[3]}L], "
                    f"ax = {aa}[j * {st[2]}L], ay = {aa}[j * {st[2]}L + {ac}L]; const float* bj = {bb} + j * {st[1]}L; "
                    f"float* oj = {o} + j * {st[0]}L; const float x1 = ax - bj[0], y1 = ay - bj[{bc}L], "
                    f"x2 = ax + bj[{2 * bc}L], y2 = ay + bj[{3 * bc}L]; oj[0] = x1 * sc; oj[{mc}L] = y1 * sc; "
                    f"oj[{2 * mc}L] = x2 * sc; oj[{3 * mc}L] = y2 * sc; }}")

        self.emit_generic(f"{n.name}_box", [N], ops, body, work_per_point=4)

    def op_box_decode_gather(self, n: Node):
        """the selected anchors' boxes: out[j] = ((A - B[0:2]), (A + B[2:4])) * S at anchor ai[j]
        (passes.lazy_box_decode); the same fp32 operations as op_box_decode, so bit-identical"""
        b, an, s, ai = n.inputs
        o = n.outputs[0]
        J = o.shape[1]
        bc, bs = b.strides[1], b.strides[2]
        ac, as_ = an.strides[1], an.strides[2]
        ss, ais = s.strides[-1], ai.strides[1]
        oj, oc = o.strides[1], o.strides[2]
        # contract (passes.sparse_box_head): the visible rows j < g_sp_nv only; the others get the box 0
        jn = "(long)g_sp_nv" if n.attrs.get("contract") else f"{J}L"
        self.body.append(
            f"  {{ const float* B = (const float*){self.ptr(b)}; const float* A = (const float*){self.ptr(an)}; "
            f"const float* S = (const float*){self.ptr(s)}; const int64_t* ai = (const int64_t*){self.ptr(ai)}; "
            f"float* O = (float*){self.ptr(o)};\n"
            f"    for (long j = 0; j < {jn}; j++) {{ const long a = (long)ai[j * {ais}L]; const float sc = S[a * {ss}L], "
            f"ax = A[a * {as_}L], ay = A[a * {as_}L + {ac}L]; const float* bj = B + a * {bs}L; float* oo = O + j * {oj}L; "
            f"const float x1 = ax - bj[0], y1 = ay - bj[{bc}L], x2 = ax + bj[{2 * bc}L], y2 = ay + bj[{3 * bc}L]; "
            f"oo[0] = x1 * sc; oo[{oc}L] = y1 * sc; oo[{2 * oc}L] = x2 * sc; oo[{3 * oc}L] = y2 * sc; }}"
            + (f"\n    for (long j = {jn}; j < {J}L; j++) {{ float* oo = O + j * {oj}L; oo[0] = 0.0f; oo[{oc}L] = 0.0f; "
               f"oo[{2 * oc}L] = 0.0f; oo[{3 * oc}L] = 0.0f; }}" if n.attrs.get("contract") else "") + " }")

    def op_box_mask(self, n: Node):
        """the visible rows of the contract and the run list of every box conv (passes.sparse_box_head,
        runtime/q8_sparse.h q8sp_build)"""
        sc, ai = n.inputs
        K = sc.shape[1]
        ents = []
        for k, (H, W, a0, _, _, _) in enumerate(n.attrs["scales"]):
            tpr = -(-W // 6)
            nt, ntp = tpr * H, -(-(H * W) // 6)
            offs = []
            for j, m in enumerate((nt, nt, ntp)):
                self.sp_off[(n.name, k, j)] = self.sp_runs
                offs.append(self.sp_runs)
                self.sp_runs += 2 * m + 4
            self.sp_work = max(self.sp_work, ntp + 2 * nt)
            ents.append(f"{{{H}, {W}, {a0}, g_sp_runs + {offs[0]}, g_sp_runs + {offs[1]}, g_sp_runs + {offs[2]}}}")
        thr = np.float32(n.attrs["conf"])
        self.body.append(
            f"  {{ static const q8sp_scale_t sc[{len(ents)}] = {{{', '.join(ents)}}};\n"
            f"    g_sp_nv = q8sp_build((const float*){self.ptr(sc)}, {sc.strides[1]}L, (const int64_t*){self.ptr(ai)}, "
            f"{ai.strides[1]}L, {K}, {n.attrs['rows']}, {float(thr)!r}f, sc, {len(ents)}, g_sp_work); }}")

    def op_head_topk(self, n: Node):
        """gather rows + pt2n_sigmoid_ps + top-k, with the exact threshold tau = tv[k - 1] (passes.fuse_head_topk)"""
        x, ti, tv = n.inputs
        v, ix = n.outputs
        K1, K2, L = n.attrs["rows"], n.attrs["k"], n.attrs["L"]
        assert x.dtype == "f32" and x.strides[2] == 1 and ti.dtype == "i64" and tv.dtype == "f32"
        o_cv, o_ci, o_cnt, o_pos, o_ts, _ = head_topk_layout(K1, L, K2)
        base = f"(g_arena + SCRATCH_{n.name})"
        cv, ci = f"((float*)({base} + {o_cv}))", f"((uint32_t*)({base} + {o_ci}))"
        cnt = f"((int64_t*)({base} + {o_cnt}))"
        xs, ts_, tvs = x.strides[1], ti.strides[1], tv.strides[1]
        tau = f"((const float*){self.ptr(tv)})[{(K2 - 1) * tvs}L]"
        fn = [f"static void {n.name}_hk(void* ctx, long task) {{",
              "  const pt2n_hk_ctx* hk = (const pt2n_hk_ctx*)ctx;",
              "  const long ntasks = hk->nt;",
              f"  const long r0 = task * {K1}L / ntasks, r1 = (task + 1) * {K1}L / ntasks;",
              f"  {cnt}[task] = pt2n_head_gsig_filter((const float*){self.ptr(x)}, {xs}L, "
              f"((const int64_t*){self.ptr(ti)}) + r0 * {ts_}L, {ts_}L, r1 - r0, {L}L, {tau}, hk->zlo, "
              f"(uint32_t)(r0 * {L}L), {cv} + r0 * {L}L, {ci} + r0 * {L}L);",
              "}"]
        self.fns.append("\n".join(fn))
        self.body.append(
            f"  {{ pt2n_hk_ctx hk = {{pt2n_ntasks({K1}, 16, 4), pt2n_sigmoid_lowcut({tau})}}; "
            f"if (hk.nt > {HEAD_TOPK_MAXTASKS}) hk.nt = {HEAD_TOPK_MAXTASKS}; const long nt = hk.nt; "
            f"pt2n_parallel({n.name}_hk, &hk, nt); "
            f"pt2n_head_topk_finish({cv}, {ci}, {cnt}, nt, {K1}L, {L}L, {K2}L, (float*){self.ptr(v)}, {v.strides[1]}L, "
            f"(int64_t*){self.ptr(ix)}, {ix.strides[1]}L, (int64_t*)({base} + {o_pos}), (pt2n_vi_t*)({base} + {o_ts}), "
            f"(const float*){self.ptr(x)}, {xs}L, (const int64_t*){self.ptr(ti)}, {ts_}L); }}")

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
        if self.band is not None:  # letterbox band reuse: the q8_conv_t row-range fields (q8_kernels.h)
            src.append("#define Q8_BAND 1")
        if self.sp_runs:  # sparse box branch: the q8_conv_t run-list field (q8_kernels.h)
            src.append("#define Q8_SPARSE 1")
        src.append('#include "pt2n_runtime.h"')
        if self.sp_runs:
            src.append('#include "q8_sparse.h"')
        if self.q8w_used:  # Winograd 3x3 layers (q8plan.plan_wino)
            src.append('#include "q8_wino.h"')
        if self.band is not None:
            src.append('#include "q8_band.h"')
        if self.fam_used:  # ops of the model-family study (avgpool, ...)
            src.append('#include "fam_kernels.h"')
        if self.dense_used:  # Depth / SemanticSegment tails (passes.fuse_dense_heads)
            src.append('#include "q8_dense.h"')
        src.append("")
        src.append("#if defined(PT2N_EXTERNAL_WEIGHTS)")
        src.append("static const unsigned char* g_weights;")
        src.append("#elif defined(PT2N_TWIN_PATH) /* two weight sets of one layout; pt2n_select(k) picks one */")
        src.append("extern const unsigned char pt2n_weights_blob[], pt2n_weights_blob_t[];")
        src.append("static const unsigned char* g_wsel = pt2n_weights_blob;")
        src.append("static int g_wset;")
        src.append("#define g_weights g_wsel")
        src.append("#else")
        src.append("extern const unsigned char pt2n_weights_blob[];")
        src.append("#define g_weights pt2n_weights_blob")
        src.append("#endif")
        src.append(f"#define PT2N_ARENA_BYTES {max(64, self.arena_bytes)}L")
        src.append("static unsigned char g_arena[PT2N_ARENA_BYTES] __attribute__((aligned(64)));")
        if self.sp_runs:  # sparse box branch: run lists, mask work, visible rows (q8_sparse.h)
            src.append(f"static int32_t g_sp_runs[{self.sp_runs}];")
            src.append(f"static uint8_t g_sp_work[{self.sp_work}];")
            src.append("static int g_sp_nv;")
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
        if self.dense_used:  # bilinear axis tables: a pure function of the shapes, computed once
            src.extend(self.dense_decl)
            src.append("static volatile int g_dense_ready;")
            src.append("static void pt2n_dense_prepare(void) {")
            src.append("  if (g_dense_ready) return;")
            src.extend(self.dense_init)
            src.append("  g_dense_ready = 1;")
            src.append("}")
        if self.band is not None:
            src.append(self.band.c_source())
        src.append("PT2N_API int pt2n_run(const void* const* inputs, void* const* outputs) {")
        if self.dense_used:
            src.append("  pt2n_dense_prepare();")
        src.append("  const unsigned int pt2n_csr = _mm_getcsr();")
        src.append("  _mm_setcsr(pt2n_csr | PT2N_MXCSR_FTZ_DAZ);")
        if self.band is not None:  # bands of this input; the reference capture on the first banded input
            src.append("  q8b_begin(inputs, outputs);")
        src.append(ins)
        src.append(outs)
        if self.band is not None:
            src.append("#ifdef Q8_BAND_POISON /* checks: no row a layer reads may survive from an earlier run */")
            src.append("  memset(g_arena, 0xFF, (size_t)PT2N_ARENA_BYTES);")
            src.append("#endif")
        src.extend(self.body)
        src.append("  _mm_setcsr(pt2n_csr);")
        src.append("  return 0;")
        src.append("}")
        src.append("")
        if self.band is not None:  # band reuse: capture the reference rows at load time, not on the first input
            src.append("PT2N_API int pt2n_init(int nthreads) { const int n = pt2n_pool_init(nthreads, -1); "
                       "pt2n_band_prepare(); return n; }")
            src.append("PT2N_API int pt2n_init_spin(int nthreads, long long spin_us) { const int n = "
                       "pt2n_pool_init(nthreads, spin_us); pt2n_band_prepare(); return n; }")
        elif self.dense_used:
            src.append("PT2N_API int pt2n_init(int nthreads) { pt2n_dense_prepare(); return pt2n_pool_init(nthreads, -1); }")
            src.append("PT2N_API int pt2n_init_spin(int nthreads, long long spin_us) { pt2n_dense_prepare(); "
                       "return pt2n_pool_init(nthreads, spin_us); }")
        else:
            src.append("PT2N_API int pt2n_init(int nthreads) { return pt2n_pool_init(nthreads, -1); }")
            src.append("PT2N_API int pt2n_init_spin(int nthreads, long long spin_us) { return pt2n_pool_init(nthreads, spin_us); }")
        src.append("#if defined(PT2N_TWIN_PATH) && !defined(PT2N_EXTERNAL_WEIGHTS)")
        src.append("/* choose the weight set of the next runs (0: the model, 1: its twin); not during a run */")
        src.append("PT2N_API int pt2n_select(int k) {")
        src.append("  k = k ? 1 : 0;")
        src.append("  if (k == g_wset) return k;")
        if self.band is not None:
            src.append("  q8b_switch(k); /* the twin has its own reference rows */")
        src.append("  g_wsel = k ? pt2n_weights_blob_t : pt2n_weights_blob;")
        src.append("  g_wset = k;")
        src.append("  return k;")
        src.append("}")
        src.append("#endif")
        src.append("PT2N_API void pt2n_shutdown(void) { pt2n_pool_shutdown(); }")
        src.append("PT2N_API int pt2n_num_threads(void) { return pt2n_pool.nthreads; }")
        src.append(f"PT2N_API const char* pt2n_signature(void) {{ return {json.dumps(json.dumps(sig))}; }}")
        src.append(f"PT2N_API long long pt2n_flops(void) {{ return {self.flops}LL; }}")
        return "\n".join(src) + "\n"

    def weights_asm(self, bin_path: str) -> str:
        p = bin_path.replace("\\", "/")
        # round 15: -DPT2N_TWIN_PATH='"<twin>.weights.bin"' embeds a second weight set with the same layout (the
        # transposed twin, qnative/orient.py); pt2n_select(k) chooses the set before a run
        twin = ("#if defined(PT2N_TWIN_PATH)\n"
                "#if defined(_WIN32)\n"
                '__asm__(".section .rdata,\\"dr\\"\\n.p2align 6\\n.globl pt2n_weights_blob_t\\npt2n_weights_blob_t:\\n'
                '.incbin \\"" PT2N_TWIN_PATH "\\"\\n.byte 0\\n.text\\n");\n'
                "#elif defined(__APPLE__)\n"
                '__asm__(".const_data\\n.p2align 6\\n.globl _pt2n_weights_blob_t\\n_pt2n_weights_blob_t:\\n'
                '.incbin \\"" PT2N_TWIN_PATH "\\"\\n.byte 0\\n.text\\n");\n'
                "#else\n"
                '__asm__(".section .rodata\\n.p2align 6\\n.globl pt2n_weights_blob_t\\npt2n_weights_blob_t:\\n'
                '.incbin \\"" PT2N_TWIN_PATH "\\"\\n.byte 0\\n.text\\n");\n'
                "#endif\n#endif\n")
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
                "#endif\n" + twin + "#endif\n")
