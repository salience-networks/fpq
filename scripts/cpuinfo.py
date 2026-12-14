"""Hybrid-CPU topology on Windows: which logical processors are performance (P) vs efficiency (E) cores."""
import ctypes
import sys


def core_classes() -> dict[int, int]:
    """Map logical processor index -> EfficiencyClass (higher = faster core). Empty if unavailable."""
    if sys.platform != "win32":
        return {}
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    n = ctypes.c_ulong(0)
    k32.GetSystemCpuSetInformation(None, 0, ctypes.byref(n), None, 0)
    buf = (ctypes.c_ubyte * n.value)()
    if not k32.GetSystemCpuSetInformation(buf, n, ctypes.byref(n), None, 0):
        return {}
    out, off, raw = {}, 0, bytes(buf)
    while off < n.value:
        size = int.from_bytes(raw[off:off + 4], "little")
        lp = raw[off + 14]
        eff = raw[off + 18]
        out[lp] = eff
        off += size
    return out


def p_cores() -> list[int]:
    """Performance-core logical CPUs; CPU 0 goes last since Windows routes most interrupts/DPCs to it."""
    cls = core_classes()
    if not cls:
        return []
    top = max(cls.values())
    return sorted((lp for lp, e in cls.items() if e == top), key=lambda lp: (lp == 0, lp))


if __name__ == "__main__":
    cls = core_classes()
    print("efficiency classes:", cls)
    pc = p_cores()
    print("P-cores:", pc)
    if pc:  # the timing scripts pin to these (docs/GUIDE.md, "Timing"); 1-thread runs use the second one listed
        print("FPQ_P_CORES=" + ",".join(map(str, pc)) + "  FPQ_SINGLE_CORE=" + str(pc[1] if len(pc) > 1 else pc[0]))
