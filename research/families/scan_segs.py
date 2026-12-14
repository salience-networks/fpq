"""List int8 layers that read a multi-segment code tensor through a non-pointwise path (KxK, stride != 1 or padding):
the generic q8 body filled their patch from segment 0's steps only and left the other segments' steps unset
(found 2026-12-13 in ResNet-50's stride-2 1x1 downsample convs). Scans the generated C of every build.

  python research/families/scan_segs.py artifacts/families artifacts/qnative
"""
import glob
import os
import re
import sys

FIELD = re.compile(r"\.(\w+) = ([^,]+)")


def scan(path):
    bad = []
    for ln in open(path, encoding="utf-8", errors="replace"):
        if not ln.startswith("Q8_SPEC_TASK(") and "q8_conv_t" not in ln:
            continue
        f = dict(FIELD.findall(ln))
        try:
            nseg = int(f.get("qi_nseg", "0").strip("{} "))
        except ValueError:
            continue
        if nseg <= 1:
            continue
        kh, kw = f.get("KH"), f.get("KW")
        sh, sw, ph, pw = f.get("SH"), f.get("SW"), f.get("PH"), f.get("PW")
        if not (kh == kw == "1" and sh == sw == "1" and ph == pw == "0"):
            name = ln[ln.index("(") + 1:ln.index(",")]
            bad.append(f"{name} IC={f.get('IC')} OC={f.get('OC')} K{kh}x{kw} S{sh} P{ph} nseg={nseg}")
    return bad


def main():
    total = 0
    for root in sys.argv[1:]:
        for c in sorted(glob.glob(os.path.join(root, "*", "*.c"))):
            bad = scan(c)
            if bad:
                total += 1
                print(f"{os.path.relpath(c)}: {len(bad)} layer(s): {'; '.join(bad[:4])}")
    print(f"builds affected: {total}")


if __name__ == "__main__":
    main()
