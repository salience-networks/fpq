"""Static arena planning: liveness intervals per storage root + greedy-by-size offset assignment."""
from __future__ import annotations

from .ir import DTYPE_SIZE, VIEW_OPS, Graph, Tensor

ALIGN = 64


def _storage_bytes(root: Tensor, members: list[Tensor]) -> int:
    return root.numel * DTYPE_SIZE[root.dtype]


def plan_memory(g: Graph, log=print) -> int:
    first: dict[int, int] = {}
    last: dict[int, int] = {}
    roots: dict[int, Tensor] = {}
    scratch = []
    for i, n in enumerate(g.nodes):
        if n.op in VIEW_OPS:
            continue
        for t in n.inputs:
            s = t.storage
            if s is not None and s.kind == "arena":
                roots[id(s)] = s
                last[id(s)] = max(last.get(id(s), i), i)
                first.setdefault(id(s), i)
        for t in n.outputs:
            s = t.storage
            if s is not None and s.kind == "arena":
                roots[id(s)] = s
                first[id(s)] = min(first.get(id(s), i), i)
                last[id(s)] = max(last.get(id(s), i), i)
        for key in ("q8o", "q8i"):  # u8 quantize-once shadows (q8plan): live from first producer to last consumer
            if key in n.attrs:
                for s in (n.attrs[key][0].codes, n.attrs[key][0].steps):
                    roots[id(s)] = s
                    first[id(s)] = min(first.get(id(s), i), i)
                    last[id(s)] = max(last.get(id(s), i), i)
        sb = n.attrs.get("scratch_bytes", 0)
        if sb:
            scratch.append((n, sb, i))
    items = []
    for k, r in roots.items():
        size = (_storage_bytes(r, []) + ALIGN - 1) // ALIGN * ALIGN
        r.nbytes_storage = size
        items.append((size, first[k], last[k], r))
    for n, sb, i in scratch:
        items.append(((sb + ALIGN - 1) // ALIGN * ALIGN, i, i, n))
    items.sort(key=lambda it: (-it[0], it[1]))
    placed = []  # (offset, size, first, last)
    total = 0
    for size, f, l, obj in items:
        conflicts = sorted((o, s) for o, s, pf, pl in placed if not (pl < f or l < pf))
        off = 0
        for o, s in conflicts:
            if off + size <= o:
                break
            off = max(off, o + s)
        placed.append((off, size, f, l))
        total = max(total, off + size)
        if isinstance(obj, Tensor):
            obj.mem_offset = off
        else:
            obj.attrs["scratch_offset"] = off
    naive = sum(it[0] for it in items)
    if log:
        log(f"memory: arena {total / 2**20:.2f} MiB for {len(items)} buffers (no reuse: {naive / 2**20:.2f} MiB)")
    return total
