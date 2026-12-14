"""Copy q8b_top, q8b_bot, q8b_gtop and q8b_gbot verbatim from q8_band.h into fns.h (for the Lean cross-check)."""
import re
import sys

src = open(sys.argv[1], encoding="utf-8").read()
out = ["#include <stdio.h>", "#define PT2N_INLINE static inline"]
for name in ("q8b_top", "q8b_bot", "q8b_gtop", "q8b_gbot"):
    m = re.search(r"^PT2N_INLINE int " + name + r"\([^\n]*}[ \t]*$", src, re.M)  # one-line function
    if not m:
        m = re.search(r"^PT2N_INLINE int " + name + r"\(.*?^}", src, re.S | re.M)
    if not m:
        sys.exit("not found: " + name)
    body = m.group(0)
    if body.count("{") != body.count("}"):
        sys.exit("unbalanced: " + name)
    out.append(body)
open(sys.argv[2], "w", encoding="utf-8").write("\n".join(out) + "\n")
print("\n".join(out))
