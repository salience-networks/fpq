"""Letterbox band reuse (round 13b, opt-in BuildOptions.q8_band; runtime: runtime/q8_band.h).

A letterboxed input (ultralytics LetterBox fill 114; research/eval/native_map.py feeds the validator's
uint8.float().div_(255), so the pad value is float32(114) / 255, bits 0x3EE4E4E5) has whole rows of padding at the top
and the bottom of landscape images. For a layer before the global attention, an output row whose receptive field lies
in those bands equals the same row of the network run on the reference image, the image that is padding everywhere
(Lean: proofs/Proofs/Band.lean, band_reuse). The engine then computes only the other rows of such layers and copies
the reference rows that a later layer reads.

This module decides, from the lowered graph and the code generator's own choices (which convs run the int8 bodies,
which outputs are fp32 rows, quantize-once codes or receptive-field windows), the units and edges of the plan:

* unit: a layer that can skip rows: an int8 conv (q8_conv, or the Winograd body q8w_conv whose 2-row tiles couple row
  pairs) whose inputs are all the network input (the image stem) or outputs of units. Its outputs are segments of
  memory with whole rows: the fp32 rows of its channel slice (when stored), the codes of its quantize-once slot and the
  slot's per-pixel steps, or its receptive-field windows and their steps (one row of windows per output row).
* edge: a reader of a unit's rows: a unit (rows [r0, r1) computed -> input rows read, by kernel, stride, padding;
  a residual input reads its own row, or row >> 1 at half resolution), or an op that does not skip (every row).

Rows of a unit (Band.lean rows / rows_top / rows_bottom, the shared grids of dependsOn_shared):
  T = min over inputs of rows_top, B = min over inputs of rows_bottom; Winograd layers round both to row pairs; the
  layer computes [T, H - B) (its tiles of those rows, or the rows themselves); every other row is pure.
After a unit runs, the reference rows of every segment that a reader reads but the unit did not compute are copied.
The same arithmetic runs in C (runtime/q8_band.h) on the plan this module emits; evaluate() mirrors it in Python for
the reports and the checks (pt2n_band_debug).

Run time (pt2n_run -> q8b_begin): the bands of the input (q8b_detect, bit patterns; an input without bands costs two
row compares), on the first banded input the reference capture (the all-pad image, every row, up to the last unit;
each distinct row of a segment stored once), then the plan for the bands. Exported for the checks
(research/band_check.py): pt2n_band_debug (the plan for given bands), pt2n_band_info (the reference store, the last
input's bands) and, in builds with -DQ8_BAND_POISON (the arena is 0xFF at the start of every run),
pt2n_band_mutate (a plan one row too aggressive, to show the checks would see it).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .ir import VIEW_OPS, Graph, Node, Tensor

PAD_U8 = 114
PAD_F32 = np.float32(PAD_U8) / np.float32(255)
PAD_BITS = int(np.array(PAD_F32, np.float32).view(np.uint32))  # 0x3EE4E4E5
REPS = ("f", "q")  # fp32 rows; quantize-once codes + steps (per-pixel slot or receptive-field windows)


@dataclass
class Seg:
    base: str  # C expression of the segment's first byte
    rs: int  # row stride (bytes)
    ps: int  # pixel stride (bytes)
    off: int  # byte offset in the pixel
    ln: int  # bytes per pixel
    npix: int
    H: int
    what: str = ""

    @property
    def row_bytes(self) -> int:
        return self.npix * self.ln


@dataclass
class Unit:
    idx: int
    node: Node
    H: int  # output rows
    W: int
    g: int  # rows per shared grid group (2: Winograd 2-row tiles)
    root: Tensor
    c0: int
    c1: int
    reps: dict = field(default_factory=dict)  # 'f' / 'q' -> [Seg]


@dataclass
class Edge:
    cons: int  # reading unit, or -1: an op that does not skip (reads every row)
    src: int  # unit read, or -1: the network input (image stem)
    rep: str  # 'f' / 'q' ('img' for the network input)
    K: int
    s: int
    p: int
    sh: int  # source row (s r - p + k) >> sh
    Hs: int  # source rows


def _dense_nhwc(t: Tensor) -> bool:
    if t.ndim != 4:
        return False
    N, C, H, W = t.shape
    return tuple(t.strides) == (H * W * C, 1, W * C, C)


def _slice_of(t: Tensor):
    """(root, c0, c1) if t is a channel slice of a dense NHWC arena root, else None"""
    R = t.storage
    if R is None or R.kind != "arena" or not _dense_nhwc(R) or t.ndim != 4:
        return None
    if tuple(t.strides) != tuple(R.strides) or tuple(t.shape[2:]) != tuple(R.shape[2:]) or t.shape[0] != R.shape[0]:
        return None
    c0 = t.offset
    if not (0 <= c0 and c0 + t.shape[1] <= R.shape[1]):
        return None
    return R, c0, c0 + t.shape[1]


def q8_kind(n: Node, quant: dict) -> str | None:
    """'q8' / 'q8w' if the code generator runs conv n on the int8 bodies (CodeGen.op_conv -> _q8conv), else None"""
    if n.op != "conv":
        return None
    x, w = n.inputs[0], n.inputs[1]
    y = n.outputs[0]
    a = n.attrs
    oc, icg, kh, kw = w.shape
    groups = a["groups"]
    if groups > 1 and groups == x.shape[1] == oc and icg == 1:  # depthwise: fp32 kernel
        return None
    r = n.inputs[3] if a["has_res"] else None
    if (w.name in quant and groups == 1 and x.strides[1] == 1 and y.strides[1] == 1
            and (r is None or r.strides[1] == 1) and tuple(a["dilation"]) == (1, 1)):
        return "q8w" if a.get("q8wino") else "q8"
    return None


class BandPlan:
    def __init__(self, units, edges, img, log_lines):
        self.units: list[Unit] = units
        self.edges: list[Edge] = edges
        self.unit_of = {u.node.name: u.idx for u in units}
        self.img = img  # dict(C, H, W, cs, hs, name)
        self.log_lines = log_lines

    @property
    def segs(self) -> list[Seg]:
        return [s for u in self.units for r in REPS for s in u.reps.get(r, [])]

    def to_json(self) -> dict:
        """units, segments and edges (research/band_check.py rebuilds the plan from this: from_json)"""
        return dict(img=self.img, pad_bits=PAD_BITS,
                    units=[dict(name=u.node.name, H=u.H, W=u.W, g=u.g, c0=u.c0, c1=u.c1,
                                reps={r: [dict(rs=s.rs, ps=s.ps, off=s.off, ln=s.ln, npix=s.npix, H=s.H, what=s.what)
                                          for s in ss] for r, ss in u.reps.items()}) for u in self.units],
                    edges=[[e.cons, e.src, e.rep, e.K, e.s, e.p, e.sh, e.Hs] for e in self.edges])

    @classmethod
    def from_json(cls, d: dict) -> "BandPlan":
        class _N:  # stands for the node: its name
            def __init__(self, name):
                self.name = name
        units = []
        for i, u in enumerate(d["units"]):
            un = Unit(i, _N(u["name"]), u["H"], u["W"], u["g"], None, u["c0"], u["c1"])
            un.reps = {r: [Seg("", s["rs"], s["ps"], s["off"], s["ln"], s["npix"], s["H"], s["what"]) for s in ss]
                       for r, ss in u["reps"].items()}
            units.append(un)
        return cls(units, [Edge(*e) for e in d["edges"]], d["img"], [])

    # ------------------------------------------------------------------ the plan (mirror of the C code)
    @staticmethod
    def _top(Ts, Hs, K, s, p, sh, OH):
        if Ts >= Hs:
            return OH
        a = (Ts << sh) - K + p
        t = 0 if a < 0 else a // s + 1
        return min(t, OH)

    @staticmethod
    def _bot(Bs, Hs, K, s, p, sh, OH):
        if Bs >= Hs:
            return OH
        f = ((Hs - Bs) << sh) + p
        r = 0 if f <= 0 else (f + s - 1) // s
        return 0 if r >= OH else OH - r

    @staticmethod
    def _gtop(t, g, OH):
        return t if (g == 1 or t >= OH) else t // g * g

    @staticmethod
    def _gbot(b, g, OH):
        if g == 1 or b >= OH:
            return b
        r = (OH - b + g - 1) // g * g
        return 0 if r >= OH else OH - r

    def evaluate(self, T: int, B: int) -> dict:
        """per unit: pure extents, computed rows [r0, r1), and per representation the rows read [lo, hi)"""
        nu = len(self.units)
        uT, uB, r0, r1 = [0] * nu, [0] * nu, [0] * nu, [0] * nu
        for u in self.units:
            t = b = 1 << 30
            for e in self.edges:
                if e.cons != u.idx:
                    continue
                Ts, Bs = (T, B) if e.src < 0 else (uT[e.src], uB[e.src])
                t = min(t, self._top(Ts, e.Hs, e.K, e.s, e.p, e.sh, u.H))
                b = min(b, self._bot(Bs, e.Hs, e.K, e.s, e.p, e.sh, u.H))
            uT[u.idx], uB[u.idx] = self._gtop(t, u.g, u.H), self._gbot(b, u.g, u.H)
            r0[u.idx], r1[u.idx] = uT[u.idx], max(uT[u.idx], u.H - uB[u.idx])
        lo = {(u.idx, r): u.H for u in self.units for r in REPS}
        hi = {(u.idx, r): 0 for u in self.units for r in REPS}
        for e in self.edges:
            if e.src < 0:
                continue
            k = (e.src, e.rep)
            if e.cons < 0:
                lo[k], hi[k] = 0, self.units[e.src].H
                continue
            a0, a1 = r0[e.cons], r1[e.cons]
            if a1 <= a0:
                continue
            a = max(0, e.s * a0 - e.p) >> e.sh
            z = min(max(0, e.s * (a1 - 1) - e.p + e.K - 1) >> e.sh, e.Hs - 1)
            lo[k], hi[k] = min(lo[k], a), max(hi[k], z + 1)
        return dict(T=uT, B=uB, r0=r0, r1=r1, lo=lo, hi=hi)

    def fills(self, T: int, B: int, ev: dict | None = None) -> dict:
        """(unit, rep) -> list of row ranges copied from the reference, as q8b_after does"""
        ev = ev or self.evaluate(T, B)
        out = {}
        for u in self.units:
            for r in REPS:
                if r not in u.reps:
                    continue
                lo, hi = ev["lo"][(u.idx, r)], ev["hi"][(u.idx, r)]
                if lo >= hi:
                    continue
                t, b = ev["T"][u.idx], ev["B"][u.idx]
                rng = []
                if lo < min(hi, t):
                    rng.append((lo, min(hi, t)))
                a2 = max(lo, u.H - b, t)
                if a2 < hi:
                    rng.append((a2, hi))
                if rng:
                    out[(u.idx, r)] = rng
        return out

    def copy_bytes(self, T: int, B: int) -> int:
        tot = 0
        for (ui, r), rng in self.fills(T, B).items():
            rows = sum(b - a for a, b in rng)
            tot += rows * sum(s.row_bytes for s in self.units[ui].reps[r])
        return tot

    # ------------------------------------------------------------------ C
    def c_source(self) -> str:
        """the per-model part of the band reuse: segments, plan, q8b_after, q8b_begin (pt2n_run calls it first)"""
        units, edges = self.units, self.edges
        nu = len(units)
        segs = []
        rep_tab = []
        for u in units:
            row = []
            for r in REPS:
                ids = []
                for s in u.reps.get(r, []):
                    ids.append(len(segs))
                    segs.append(s)
                assert len(ids) <= 2
                row.append("{" + ", ".join(str(v) for v in [len(ids)] + ids + [0] * (2 - len(ids))) + "}")
            rep_tab.append("{" + ", ".join(row) + "}")
        L = ["/* letterbox band reuse (round 13b): runtime/q8_band.h, research/qnative/band.py */",
             f"#define Q8B_NU {nu}",
             f"#define Q8B_NSEG {len(segs)}",
             "#if defined(PT2N_TWIN_PATH) && !defined(PT2N_EXTERNAL_WEIGHTS) /* round 15: a second weight set */",
             "#define Q8B_NSETS 2",
             "#else",
             "#define Q8B_NSETS 1",
             "#endif",
             "static q8b_seg_t q8b_segs_set[Q8B_NSETS][Q8B_NSEG] = {{"]
        seg_lines = [f"  {{(uint8_t*)({s.base}), {s.rs}L, {s.ps}L, {s.off}L, {s.ln}L, {s.npix}, {s.H}, NULL, NULL, 0}},"
                     f" /* {s.what} */" for s in segs]
        L += seg_lines
        L.append("}")
        L.append("#if Q8B_NSETS == 2 /* the twin's reference rows: same places, own store */")
        L.append(", {")
        L += seg_lines
        L.append("}")
        L.append("#endif")
        L.append("};")
        L.append("static q8b_seg_t *q8b_segs = q8b_segs_set[0];")
        L.append("static const short q8b_rep[Q8B_NU][2][3] = {" + ", ".join(rep_tab) + "};")
        L.append("static const int q8b_H[Q8B_NU] = {" + ", ".join(str(u.H) for u in units) + "};")
        L.append("static int q8b_T[Q8B_NU], q8b_B[Q8B_NU], q8b_flo[Q8B_NU][2], q8b_fhi[Q8B_NU][2];")
        L.append("static int q8b_r0[Q8B_NU], q8b_r1[Q8B_NU] = {" + ", ".join(str(u.H) for u in units) + "};")
        L.append("static int q8b_mode, q8b_ready; /* mode 0: every row; 1: reference capture; 2: band reuse */")
        L.append("static int q8b_lastT, q8b_lastB; /* the bands of the last input (pt2n_band_info 4, 5) */")
        L.append("""#if Q8B_NSETS == 2
/* pt2n_select: the reference store follows the weight set (the plan depends on the input's bands only) */
static int q8b_ready_set[2], q8b_set;
static void q8b_switch(int k) {
  q8b_ready_set[q8b_set] = q8b_ready;
  q8b_set = k, q8b_segs = q8b_segs_set[k], q8b_ready = q8b_ready_set[k];
}
PT2N_API int pt2n_select(int k);
#endif""")
        L.append("""#ifdef Q8_BAND_POISON
/* checks (research/band_check.py --mutate): a plan one row (pair) too aggressive at one layer, or with all copies
   off, must change the outputs of the poisoned build; k = 1 / 2: compute one row less at the top / bottom, 4 / 5: copy
   one reference row less at the top / bottom, 3: no copies at all (u ignored) */
static int q8b_mut_u = -1, q8b_mut_k;
PT2N_API void pt2n_band_mutate(int u, int k) { q8b_mut_u = u, q8b_mut_k = k; }""")
        L.append("static const int q8b_G[Q8B_NU] = {" + ", ".join(str(u.g) for u in units) + "};")
        L.append("""static void q8b_mutate(void) {
  const int u = q8b_mut_u, k = q8b_mut_k;
  if (k == 3)
    for (int v = 0; v < Q8B_NU; v++) q8b_flo[v][0] = q8b_flo[v][1] = q8b_H[v], q8b_fhi[v][0] = q8b_fhi[v][1] = 0;
  if (u < 0 || u >= Q8B_NU) return;
  if (k == 1 && q8b_r0[u] < q8b_r1[u]) q8b_r0[u] += q8b_G[u];
  if (k == 2 && q8b_r0[u] < q8b_r1[u]) q8b_r1[u] -= q8b_G[u];
  if (k == 4) q8b_flo[u][0]++, q8b_flo[u][1]++;
  if (k == 5) q8b_fhi[u][0]--, q8b_fhi[u][1]--;
}
#endif""")
        L.append("static void q8b_plan_full(void) {")
        L.append("  for (int u = 0; u < Q8B_NU; u++) q8b_r0[u] = 0, q8b_r1[u] = q8b_H[u];")
        L.append("}")
        # the plan
        L.append("static void q8b_plan(int T, int B) {")
        L.append("  int t, b;")
        for u in units:
            ins = [e for e in edges if e.cons == u.idx]
            assert ins, u.node.name
            L.append(f"  /* {u.node.name}: {u.H} rows{' (row pairs)' if u.g == 2 else ''} */")
            L.append("  t = 1 << 30, b = 1 << 30;")
            for e in ins:
                Ts, Bs = ("T", "B") if e.src < 0 else (f"q8b_T[{e.src}]", f"q8b_B[{e.src}]")
                L.append(f"  t = PT2N_MIN(t, q8b_top({Ts}, {e.Hs}, {e.K}, {e.s}, {e.p}, {e.sh}, {u.H})); "
                         f"b = PT2N_MIN(b, q8b_bot({Bs}, {e.Hs}, {e.K}, {e.s}, {e.p}, {e.sh}, {u.H}));")
            L.append(f"  q8b_T[{u.idx}] = q8b_gtop(t, {u.g}, {u.H}); q8b_B[{u.idx}] = q8b_gbot(b, {u.g}, {u.H});")
            L.append(f"  q8b_r0[{u.idx}] = q8b_T[{u.idx}]; "
                     f"q8b_r1[{u.idx}] = PT2N_MAX(q8b_T[{u.idx}], {u.H} - q8b_B[{u.idx}]);")
        L.append("  for (int u = 0; u < Q8B_NU; u++) q8b_flo[u][0] = q8b_flo[u][1] = q8b_H[u], "
                 "q8b_fhi[u][0] = q8b_fhi[u][1] = 0;")
        for e in edges:
            if e.src < 0:
                continue
            ri = REPS.index(e.rep)
            if e.cons < 0:
                L.append(f"  q8b_flo[{e.src}][{ri}] = 0; q8b_fhi[{e.src}][{ri}] = {e.Hs};")
            else:
                L.append(f"  q8b_read(q8b_r0[{e.cons}], q8b_r1[{e.cons}], {e.K}, {e.s}, {e.p}, {e.sh}, {e.Hs}, "
                         f"&q8b_flo[{e.src}][{ri}], &q8b_fhi[{e.src}][{ri}]);")
        L.append("#ifdef Q8_BAND_POISON")
        L.append("  q8b_mutate();")
        L.append("#endif")
        L.append("}")
        L.append("""/* after unit u ran: record its rows (capture run), or copy the reference rows a later layer reads */
static void q8b_after(int u) {
  if (q8b_mode == 1) {
    for (int r = 0; r < 2; r++)
      for (int k = 0; k < q8b_rep[u][r][0]; k++) q8b_capture(&q8b_segs[q8b_rep[u][r][1 + k]]);
    return;
  }
  if (q8b_mode != 2) return;
  const int T = q8b_T[u], H = q8b_H[u], b0 = PT2N_MAX(H - q8b_B[u], T);
  for (int r = 0; r < 2; r++) {
    const int lo = q8b_flo[u][r], hi = q8b_fhi[u][r];
    if (lo >= hi) continue;
    for (int k = 0; k < q8b_rep[u][r][0]; k++) {
      const q8b_seg_t *s = &q8b_segs[q8b_rep[u][r][1 + k]];
      if (lo < PT2N_MIN(hi, T)) q8b_fill(s, lo, PT2N_MIN(hi, T));
      if (PT2N_MAX(lo, b0) < hi) q8b_fill(s, PT2N_MAX(lo, b0), hi);
    }
  }
}""")
        im = self.img
        L.append(f"""PT2N_API int pt2n_run(const void* const* inputs, void* const* outputs);
/* the reference run: the image of padding only, every row computed, each unit's rows captured (once) */
static void q8b_capture_ref(void) {{
  if (q8b_ready) return;
  const long n = {im['C'] * im['H'] * im['W']}L;
  float* pad = (float*)malloc(sizeof(float) * (size_t)n);
  if (!pad) abort();
  for (long i = 0; i < n; i++) pad[i] = {repr(float(PAD_F32))}f;
  const void* pin[1] = {{pad}};
  void* pout[1] = {{NULL}}; /* the capture run returns after the last unit, before any output is written */
  q8b_plan_full();
  q8b_mode = 1;
  pt2n_run(pin, pout);
  free(pad);
  q8b_mode = 0;
  q8b_ready = 1;
}}
/* load time (pt2n_init calls it): capture the reference now, so the first letterboxed input runs at full speed */
PT2N_API int pt2n_band_prepare(void) {{
#if Q8B_NSETS == 2
  const int k0 = q8b_set; /* the other weight set first */
  pt2n_select(1 - k0);
  q8b_capture_ref();
  pt2n_select(k0);
#endif
  q8b_capture_ref();
  return q8b_ready;
}}
/* detect the bands of the input; on the first banded input run the reference image once (every row, capture) */
static void q8b_begin(const void* const* inputs, void* const* outputs) {{
  (void)outputs;
  if (q8b_mode == 1) return; /* inside the capture run */
  int T = 0, B = 0;
  q8b_detect((const float*)inputs[0], {im['C']}, {im['H']}, {im['W']}, {im['cs']}L, {im['hs']}L, {PAD_BITS}u, &T, &B);
  q8b_lastT = T, q8b_lastB = B;
  if (!(T | B)) {{
    if (q8b_mode) q8b_plan_full(), q8b_mode = 0;
    return;
  }}
  q8b_capture_ref();
  q8b_plan(T, B);
  q8b_mode = 2;
}}
/* checks (research/band_check.py): the plan for bands T, B: per unit T, B, r0, r1, rows read [lo, hi) per rep */
PT2N_API int pt2n_band_debug(int T, int B, int* out) {{
  q8b_plan(T, B);
  for (int u = 0; u < Q8B_NU; u++) {{
    int* o = out + 8 * u;
    o[0] = q8b_T[u], o[1] = q8b_B[u], o[2] = q8b_r0[u], o[3] = q8b_r1[u];
    o[4] = q8b_flo[u][0], o[5] = q8b_fhi[u][0], o[6] = q8b_flo[u][1], o[7] = q8b_fhi[u][1];
  }}
  q8b_plan_full();
  q8b_mode = 0;
  return Q8B_NU;
}}
/* the reference store: what = 0 captured (0 / 1), 1 bytes of distinct rows, 2 distinct rows, 3 rows covered;
   4, 5: the pad rows found at the top and the bottom of the last input */
PT2N_API long long pt2n_band_info(int what) {{
  long long v = 0;
  for (int i = 0; i < Q8B_NSEG; i++) {{
    const q8b_seg_t* s = &q8b_segs[i];
    v += what == 1 ? (long long)s->nref * s->npix * s->len : what == 2 ? s->nref : what == 3 ? (s->idx ? s->H : 0) : 0;
  }}
  return what == 0 ? q8b_ready : what == 4 ? q8b_lastT : what == 5 ? q8b_lastB : v;
}}""")
        return "\n".join(L) + "\n"


def plan_band(g: Graph, cg, log=print) -> BandPlan:
    """the units and edges of the band reuse for the lowered graph g and its code generator cg (CodeGen)"""
    quant = cg.quant
    assert len(g.inputs) == 1, "band reuse: one network input"
    xin = g.inputs[0]
    N, C, H, W = xin.shape
    assert N == 1 and xin.dtype == "f32" and tuple(xin.strides) == (C * H * W, H * W, W, 1), xin
    img = dict(C=C, H=H, W=W, cs=H * W, hs=W, name=xin.name)
    units: list[Unit] = []
    edges: list[Edge] = []
    by_root: dict[int, list[Unit]] = {}

    def covering(t: Tensor):
        sl = _slice_of(t)
        if sl is None:
            return None
        R, c0, c1 = sl
        us = [u for u in by_root.get(id(R), []) if u.c0 < c1 and c0 < u.c1]
        if sum(min(c1, u.c1) - max(c0, u.c0) for u in us) != c1 - c0:
            return None
        return us

    def segs_of(n: Node, y: Tensor, R: Tensor, c0: int) -> dict:
        a = n.attrs
        oc = y.shape[1]
        Hh, Ww = y.shape[2], y.shape[3]
        reps = {}
        y_store = int(a["q8o"][0].needs_fp32) if "q8o" in a else 1
        if y_store:
            reps["f"] = [Seg(cg.ptr(R), R.strides[2] * 4, R.strides[3] * 4, c0 * 4, oc * 4, Ww, Hh,
                             f"{n.name} fp32 ch {c0}..{c0 + oc} of {R.shape[1]}")]
        if "q8o" in a:
            sh, slot, cq, _ = a["q8o"]
            assert (sh.H, sh.W) == (Hh, Ww) and cq == c0, n
            if cg.q8_rfw and sh.rfw:
                wpx = 5 * sh.rfw + 3
                rb = sh.rfw_wtpr * wpx * sh.rfw_wc
                reps["q"] = [Seg(cg.ptr(sh.codes), rb, rb, 0, rb, 1, Hh, f"{n.name} windows {sh.rfw_wtpr} x {wpx} x "
                                 f"{sh.rfw_wc}"),
                             Seg(cg.ptr(sh.steps), sh.rfw_wtpr * 4, sh.rfw_wtpr * 4, 0, sh.rfw_wtpr * 4, 1, Hh,
                                 f"{n.name} window steps")]
            else:
                reps["q"] = [Seg(cg.ptr(sh.codes), sh.W * sh.C, sh.C, cq, oc, Ww, Hh,
                                 f"{n.name} codes ch {cq}..{cq + oc} of {sh.C}"),
                             Seg(cg.ptr(sh.steps), sh.W * sh.nslots * 4, sh.nslots * 4, slot * 4, 4, Ww, Hh,
                                 f"{n.name} steps slot {slot} of {sh.nslots}")]
        return reps

    def full_reads(n: Node):
        for i, t in enumerate(n.inputs):
            if t.is_const or t.storage is None:
                continue
            us = by_root.get(id(t.storage), [])
            if not us:
                continue
            sl = _slice_of(t)
            rep = "q" if (i == 0 and n.op == "conv" and "q8i" in n.attrs) else "f"
            for u in us:
                if sl is not None and not (u.c0 < sl[2] and sl[1] < u.c1):
                    continue
                if rep not in u.reps:
                    raise AssertionError(f"band: {n.name} reads {rep} rows of {u.node.name}, which has none")
                edges.append(Edge(-1, u.idx, rep, 1, 1, 0, 0, u.H))

    for n in g.nodes:
        if n.op in VIEW_OPS or n.attrs.get("skip"):
            continue
        if n.op == "cat" and all(n.attrs.get("placed", [False] * len(n.inputs))):
            continue  # in place: the parts are the producers' slices
        kind = q8_kind(n, quant)
        ue: list[Edge] = []
        ok = kind is not None and n.inputs[0].shape[0] == 1
        if ok:
            a = n.attrs
            kh = n.inputs[1].shape[2]
            s, p = a["stride"][0], a["padding"][0]
            y = n.outputs[0]
            sl = _slice_of(y)
            ok = sl is not None and y.shape[0] == 1
        if ok:
            if a.get("q8_image"):
                ue.append(Edge(len(units), -1, "img", kh, s, p, 0, H))
            else:
                us = covering(n.inputs[0])
                rep = "q" if "q8i" in a else "f"
                ok = us is not None and all(rep in u.reps for u in us)
                if ok:
                    ue += [Edge(len(units), u.idx, rep, kh, s, p, 0, u.H) for u in us]
            if ok and a["has_res"]:
                us = covering(n.inputs[3])
                ok = us is not None and all("f" in u.reps for u in us)
                if ok:
                    shf = 1 if a.get("res_up") else 0
                    ue += [Edge(len(units), u.idx, "f", 1, 1, 0, shf, u.H) for u in us]
        if not ok:
            full_reads(n)
            continue
        R, c0, c1 = sl
        u = Unit(len(units), n, y.shape[2], y.shape[3], 2 if kind == "q8w" else 1, R, c0, c1)
        u.reps = segs_of(n, y, R, c0)
        units.append(u)
        by_root.setdefault(id(R), []).append(u)
        edges += ue
    for t in g.outputs:
        if t.storage is not None and by_root.get(id(t.storage)):
            for u in by_root[id(t.storage)]:
                edges.append(Edge(-1, u.idx, "f", 1, 1, 0, 0, u.H))
    plan = BandPlan(units, edges, img, [])
    if log:
        ev = plan.evaluate(80, 80)
        skip = [(u.node.name, u.H, ev["r1"][u.idx] - ev["r0"][u.idx]) for u in units]
        nfull = len({e.src for e in edges if e.cons < 0 and e.src >= 0})
        log(f"q8 band: {len(units)} layers can skip rows ({sum(1 for u in units if u.g == 2)} on row pairs), "
            f"{len(plan.segs)} segments, {nfull} read in full by ops without skipping; "
            f"80 + 80 rows of padding: {sum(h - c for _, h, c in skip)} of {sum(h for _, h, _ in skip)} rows skipped, "
            f"{plan.copy_bytes(80, 80) / 1024:.0f} KiB copied")
    return plan
