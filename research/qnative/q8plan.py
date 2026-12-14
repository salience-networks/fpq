"""Quantize-once planning for the int8 path: floor-pinned per-pixel grids written by the producer.

A q8 conv whose output only (or also) feeds other q8 convs writes, next to (or instead of) its fp32 output, a
u8 "shadow" of its storage root R: codes U[n, h, w, c] and one step D[n, h, w, slot] per pixel and producer slot,
on the grid
    x_hat = L + D * U,  U in {0..255},  L = static certified floor of the producer's output
(SiLU(z) >= SILU_FLOOR for all z; a post-activation residual add adds the residual's floor).
Consumers then read codes instead of re-quantizing fp32:
  * 1x1 convs: zero-copy rows, per-row scale D, the floor folded into a static bias
    (sum_c W_c (L + D U_c) + b = D sum_c W_c U_c + (b + L sum_c W_c));  several producer slots (a concatenation)
    are summed segment by segment (split-K, each segment exact in int32);
  * KxK convs: one tile step D_T = max of D over the receptive-field patch; codes re-gridded U' = mulhrs(U, M)
    with M = round(2^15 D / D_T) (vpmulhrsw; M = 2^15 - 1 is the identity on u8 codes), padding encoded by
    round(-L / D_T).
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field

from .ir import VIEW_OPS, Graph, Node, Tensor

SILU_FLOOR = -0.28  # certified: -0.28 <= z * sigmoid(z) for all real z (Lean: QOnce.silu_floor); true min -0.27846
MAX_SEGS = 4
MIN_PRODUCER_OC = int(os.environ.get("Q8_ONCE_MIN_OC", "0"))


@dataclass
class Shadow:
    root: Tensor
    N: int
    H: int
    W: int
    C: int
    slots: list = field(default_factory=list)  # [(producer node, c0, c1, floor)]
    codes: Tensor | None = None  # u8 [N*H*W*C (+64 slack)]; RFW: [N*H*rfw_wtpr*WPX*rfw_wc (+64)]
    steps: Tensor | None = None  # f32 [N*H*W*nslots]; RFW: [N*H*rfw_wtpr]
    needs_fp32: bool = True
    rfw: int = 0  # > 0: stored as receptive-field row windows for 3x3 pad-1 readers of this stride (plan_rfw)
    rfw_wtpr: int = 0  # windows per row (reader tiles per row)
    rfw_wc: int = 0  # channels per window pixel (the slot's width)

    @property
    def nslots(self) -> int:
        return len(self.slots)


def _dense_nhwc(t: Tensor) -> bool:
    if t.ndim != 4:
        return False
    N, C, H, W = t.shape
    return tuple(t.strides) == (H * W * C, 1, W * C, C)


def _is_q8conv(n: Node, quant: dict) -> bool:
    return (n.op == "conv" and n.inputs[1].name in quant and n.attrs["groups"] == 1
            and tuple(n.attrs["dilation"]) == (1, 1))


# Certified lower bounds of the fused activations (model-family study, 2026-12-13). The quantize-once producer
# needs L < 0 strictly (its step D = (max(y, 0) - L) / 255 must stay > 0 on an all-zero pixel), so activations
# whose minimum is 0 get L = -2^-20: the grid still contains 0 exactly when max(y, 0) = 0, and otherwise the floor
# term costs at most 2^-20 per zero input (folded into the consumer's bias like every floor). hardswish:
# x * relu6(x + 3) / 6 >= -0.375 exactly at x = -1.5; -0.3751 covers the fp32 rounding of the three operations.
# gelu: x Phi(x) >= -0.169971 (at x = -0.751792); -0.1701 covers pt2n_gelu_ps (erfc fractional error < 1.2e-7).
ZERO_FLOOR = -2.0 ** -20
ACT_FLOOR = {"silu": SILU_FLOOR, "relu": ZERO_FLOOR, "relu6": ZERO_FLOOR, "sigmoid": ZERO_FLOOR,
             "hardsigmoid": ZERO_FLOOR, "hardswish": -0.3751, "gelu": -0.1701}


def output_floor(n: Node, acts=("silu",)) -> float | None:
    """Certified lower bound of a conv's output, or None."""
    a = n.attrs
    L = ACT_FLOOR.get(a["act"]) if a["act"] in acts else None
    if L is None:
        return None
    if a["has_res"] and not a["res_pre"]:
        r = n.inputs[3]
        p = r.producer
        while p is not None and p.op in VIEW_OPS:
            p = p.inputs[0].producer
        rf = output_floor(p, acts) if (p is not None and p.op == "conv") else None
        return None if rf is None else L + rf
    return L


def plan_shadows(g: Graph, quant: dict, log=print, taps: bool = False, acts=("silu",)) -> list[Shadow]:
    """Decide which storage roots get a u8 shadow; annotate producers (attrs['q8o']) and consumers
    (attrs['q8i']). Must run after layout planning and before memory planning."""
    if not quant:
        return []
    users = g.users()
    shadows: dict[int, Shadow] = {}
    # producers
    for n in g.nodes:
        n.attrs.pop("q8o", None)
        n.attrs.pop("q8i", None)
        n.attrs.pop("q8taps", None)
    for n in g.nodes:
        if not _is_q8conv(n, quant):
            continue
        y = n.outputs[0]
        R = y.storage
        L = output_floor(n, acts)
        if R is None or R.kind != "arena" or L is None or not _dense_nhwc(R) or y.strides != R.strides:
            continue
        N, C, H, W = R.shape
        c0 = y.offset
        if not (0 <= c0 < C and y.shape[2:] == R.shape[2:] and y.shape[0] == N):
            continue
        if y.shape[1] < MIN_PRODUCER_OC:  # per-pixel grid work outweighs the consumer's saving on narrow outputs
            continue
        sh = shadows.setdefault(id(R), Shadow(R, N, H, W, C))
        sh.slots.append((n, c0, c0 + y.shape[1], L))
    # consumers
    used: set[int] = set()
    for n in g.nodes:
        if not _is_q8conv(n, quant) or n.attrs.get("q8_image"):
            continue
        x = n.inputs[0]
        sh = shadows.get(id(x.storage)) if x.storage is not None else None
        if sh is None or tuple(x.strides) != tuple(sh.root.strides) or tuple(x.shape[2:]) != (sh.H, sh.W) \
                or not (0 <= x.offset < sh.C):
            continue
        k0, k1 = x.offset, x.offset + x.shape[1]
        segs = []
        for si in sorted(range(sh.nslots), key=lambda i: sh.slots[i][1]):
            p, s0, s1, L = sh.slots[si]
            lo, hi = max(k0, s0), min(k1, s1)
            if lo < hi:
                segs.append((lo - k0, hi - k0, si, L))
        covered = sum(b - a for a, b, _, _ in segs)
        kh, kw = n.inputs[1].shape[2:]
        if covered != k1 - k0 or len(segs) > MAX_SEGS or any(a % 4 or b % 4 for a, b, _, _ in segs):
            continue
        # several segments (one step slot per producer): 1 x 1 kernels without padding only. Stride 1 runs the
        # pointwise body; a strided 1 x 1 (ResNet-50's downsample) the generic body's per-pixel segment path (its
        # re-grid fill handled one segment only and left the others' steps unset until 2026-12-13)
        if len(segs) != 1 and ((kh, kw) != (1, 1) or tuple(n.attrs.get("padding", (0, 0)))[:2] != (0, 0)):
            continue
        n.attrs["q8i"] = (sh, k0, segs)
        if taps and (kh, kw) != (1, 1) and kh * kw <= 25:
            n.attrs["q8taps"] = True
        used.add(id(sh.root))
    out = []
    for k, sh in shadows.items():
        if k not in used:
            continue
        # fp32 copy still needed if any reader is not a shadow consumer (other ops, residual inputs, fp32-path convs)
        needs = any(t is sh.root or t.storage is sh.root for t in g.outputs)
        readers = []
        for n in g.nodes:
            for i, t in enumerate(n.inputs):
                if t.storage is sh.root:
                    readers.append((n, i))
        for n, i in readers:
            if n.op in VIEW_OPS:
                continue
            if n.op == "cat":
                continue  # in-place concatenation: parts are already in place
            if not (i == 0 and "q8i" in n.attrs and n.attrs["q8i"][0] is sh):
                needs = True
        sh.needs_fp32 = needs
        sh.codes = Tensor((sh.N * sh.H * sh.W * sh.C + 64,), "u8", name=f"q8codes_{sh.root.name}")
        sh.steps = Tensor((sh.N * sh.H * sh.W * sh.nslots,), "f32", name=f"q8steps_{sh.root.name}")
        for t in (sh.codes, sh.steps):
            t.storage, t.offset, t.kind = t, 0, "arena"
            t.strides = (1,)
        for si, (p, s0, s1, L) in enumerate(sh.slots):
            p.attrs["q8o"] = (sh, si, s0, L)
        out.append(sh)
    if log:
        nin = sum(1 for n in g.nodes if "q8i" in n.attrs and n.attrs["q8i"][0] in out)
        log(f"q8 quantize-once: {len(out)} shadows, {sum(s.nslots for s in out)} producer slots, {nin} consumers, "
            f"{sum(1 for s in out if not s.needs_fp32)} without fp32 copy")
    # drop consumer annotations whose shadow was not kept
    for n in g.nodes:
        if "q8i" in n.attrs and n.attrs["q8i"][0] not in out:
            del n.attrs["q8i"]
    return out


# receptive-field row windows (round 13, opt-in BuildOptions.q8_rfw); these mirror q8_kernels.h
RFW_TW = 6  # Q8_TW: output pixels per reader tile
RFW_QCAP = 48  # Q8_QCAP: pixels per producer batch
RFW_RP = 64  # Q8_RFW_RP: pixels of the producer's fp32 ring (codes-only producers)
RFW_RING = 16384  # Q8_RFW_RING: floats of that ring (RFW_RP x 16 npanels)
RFW_PMR = 2048  # Q8_RFW_PMR: floats of the producer's pixel-maxima ring


def _rfw_body(p: Node, sh: Shadow) -> str | None:
    """The q8_kernels.h body that runs producer p with window output, or None (p keeps per-pixel codes). Mirrors
    q8_conv_derive: stemfast (image stem), pwfast (1x1 on codes), pwx2 (1x1 on fp32), two-phase K x K on codes."""
    a = p.attrs
    kh, kw = p.inputs[1].shape[2:]
    oc = p.outputs[0].shape[1]
    st, pd = tuple(a["stride"])[:2], tuple(a["padding"])[:2]
    if a["act"] != "silu" or tuple(a["dilation"]) != (1, 1):
        return None
    if a.get("q8_image"):
        ok = (kh, kw) == (3, 3) and st == (2, 2) and oc == 16 and not a["has_res"] and not sh.needs_fp32
        return "stem" if ok else None
    q8i = a.get("q8i")
    if (kh, kw) == (1, 1) and st == (1, 1) and pd == (0, 0):
        if q8i is None:
            return "pwx"
        return "pw" if oc % 16 == 0 and not a["has_res"] and len(q8i[2]) <= 4 else None
    if q8i is not None and len(q8i[2]) == 1 and not a.get("q8taps"):
        return "kxk"
    return None


def plan_rfw(g: Graph, shadows: list[Shadow], log=print) -> list[Shadow]:
    """Receptive-field row windows (round 13, opt-in): a shadow with one producer slot whose code readers are all
    3x3 pad-1 convs of one stride s (one input segment each) is stored as windows instead of per-pixel codes. For
    input row r of the readers and reader tile t (6 output pixels), window (r, t) holds the WPX = 5 s + 3 pixels of
    columns 6 s t - 1 .. 6 s t + 5 s + 1 (the halo duplicated; columns outside the image hold the value 0) on one
    floor-pinned grid, x = L + D_w U with D_w = (max(0, max over the window) - L) / 255. A reader computes kernel row
    kh of a tile on window (r s - 1 + kh, t) in place, one microkernel call per kernel row, and scales the three
    int32 partials by their window steps: no fill and no re-grid (q8_kernels.h "RFW"). Shared stride-1 + stride-2
    readers, 1x1 + 3x3 readers, concatenations and producers whose body has no window output keep per-pixel codes.
    Must run after plan_shadows and before memory planning."""
    users: dict[int, list[Node]] = {}
    for n in g.nodes:
        if "q8i" in n.attrs:
            users.setdefault(id(n.attrs["q8i"][0]), []).append(n)
    out = []
    nwino = 0
    for sh in shadows:
        readers = users.get(id(sh), [])
        if sh.nslots != 1 or sh.N != 1 or not readers:
            continue
        p, c0, c1, L = sh.slots[0]
        if p.attrs.get("q8wino") or any(n.attrs.get("q8wino") for n in readers):  # plan_wino: per-pixel codes
            nwino += 1
            continue
        strides = set()
        for n in readers:
            a = n.attrs
            ok = (tuple(n.inputs[1].shape[2:]) == (3, 3) and tuple(a["padding"])[:2] == (1, 1)
                  and a["stride"][0] == a["stride"][1] and len(a["q8i"][2]) == 1 and not a.get("q8taps")
                  and not a.get("q8_image"))
            strides.add(a["stride"][0] if ok else -1)
        if len(strides) != 1 or min(strides) not in (1, 2):
            continue
        s = strides.pop()
        body = _rfw_body(p, sh)
        if body is None:
            continue
        OW, oc = sh.W, c1 - c0
        R = 2 + (RFW_QCAP - 1) // OW
        if (not sh.needs_fp32 and RFW_RP * ((oc + 15) // 16 * 16) > RFW_RING) or R * (OW + 16) > RFW_PMR:
            continue
        owc = (sh.W - 1) // s + 1
        if any(n.outputs[0].shape[3] != owc or n.outputs[0].shape[2] != (sh.H - 1) // s + 1 for n in readers):
            continue
        wtpr, wpx = -(-owc // RFW_TW), 5 * s + 3
        sh.rfw, sh.rfw_wtpr, sh.rfw_wc = s, wtpr, oc
        sh.codes = Tensor((sh.N * sh.H * wtpr * wpx * oc + 64,), "u8", name=f"q8codes_{sh.root.name}")
        sh.steps = Tensor((sh.N * sh.H * wtpr,), "f32", name=f"q8steps_{sh.root.name}")
        for t in (sh.codes, sh.steps):
            t.storage, t.offset, t.kind = t, 0, "arena"
            t.strides = (1,)
        out.append(sh)
        if log:
            log(f"  rfw: {sh.root.name} {p.name} ({body}, {oc}ch {sh.H}x{sh.W}{', +fp32' if sh.needs_fp32 else ''}) "
                f"-> {', '.join(n.name for n in readers)} (s{s})")
    if log:
        log(f"q8 rfw: {len(out)} of {len(shadows)} shadows stored as receptive-field row windows"
            + (f" ({nwino} kept per-pixel for Winograd layers)" if nwino else ""))
    return out


def _wcs_select():
    """research/kernels/wcs_select.py: the measured-shape selection rule of the Winograd body"""
    import importlib.util
    path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "kernels", "wcs_select.py")
    spec = importlib.util.spec_from_file_location("wcs_select", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def plan_wino(g: Graph, log=print) -> list[Node]:
    """Carry-sparse Winograd 3x3 layers (opt-in BuildOptions.q8_wino; runtime/q8_wino.h): int8 3x3 pad-1 convs on
    one quantize-once input segment (stride 1 or 2, C % 32 == 0, OC % 16 == 0) whose measured shape passes the
    conservative rule of research/kernels/wcs_select.py (warm and cold speedup >= 1.05). Marks attrs['q8wino'];
    plan_rfw then keeps their input shadows and their own outputs as per-pixel codes. The body takes output rows in
    pairs on one tile grid (D_T = max step over both rows' receptive fields); everything else is q8_conv's
    arithmetic. Must run after plan_shadows and before plan_rfw."""
    sel = _wcs_select()
    # research only (round 16): QNATIVE_WINO_ALL=1 takes every layer the body supports, to measure unmeasured shapes
    # in the network; QNATIVE_WINO_ONLY=name1,name2 restricts the choice to those output names
    take_all = os.environ.get("QNATIVE_WINO_ALL") == "1"
    only = {s for s in os.environ.get("QNATIVE_WINO_ONLY", "").split(",") if s}
    out = []
    for n in g.nodes:
        n.attrs.pop("q8wino", None)
        a = n.attrs
        q8i = a.get("q8i")
        if n.op != "conv" or q8i is None or len(q8i[2]) != 1 or a.get("q8taps") or a.get("q8_image") or a.get("q8sparse") \
                or a.get("res_up"):
            continue
        oc, ic, kh, kw = n.inputs[1].shape
        st = tuple(a["stride"])[:2]
        if ((kh, kw) != (3, 3) or tuple(a["padding"])[:2] != (1, 1) or st[0] != st[1] or a["groups"] != 1
                or tuple(a["dilation"]) != (1, 1)):
            continue
        N, C, IH, IW = n.inputs[0].shape
        OH, OW = n.outputs[0].shape[2:]
        if C != ic or OH != (IH - 1) // st[0] + 1 or OW != (IW - 1) // st[0] + 1:
            continue
        if take_all or only:
            if not sel.wino_ok(C, oc, st[0]) or (only and n.outputs[0].name not in only):
                continue
        elif not sel.decide(st[0], C, oc, OH, OW, int(bool(a["has_res"])), nseg=1):
            continue
        a["q8wino"] = True
        out.append(n)
    if log:
        log(f"q8 winograd: {len(out)} 3x3 convs ({', '.join(n.outputs[0].name for n in out) or '-'})")
    return out
