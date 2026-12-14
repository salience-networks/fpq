"""FLOP breakdown of a compiled model by conv kind (reads the node table embedded in a profile build)."""
import json
import re
import sys
from collections import defaultdict

for path in sys.argv[1:]:
    src = open(path, encoding="utf-8").read()
    m = re.search(r'pt2n_profile_nodes\(void\) \{ return (".*?"); \}', src)
    nodes = json.loads(json.loads(m.group(1)))
    agg = defaultdict(float)
    total = 0.0
    for n in nodes:
        op = n["op"]
        f = n["flops"]
        total += f
        if op.startswith("conv"):
            parts = op.split()
            key = " ".join(parts[:4])
            if parts[3] != "g1":
                key = f"conv {parts[1]} {parts[2]} depthwise"
            elif parts[1] == "3x3" and parts[2] == "s1" and n["in"][1] >= 16 and n["shape"][1] >= 16:
                key += " (winograd-eligible)"
        else:
            key = op
        agg[key] += f
    print(f"{path}: total {total / 1e9:.2f} GFLOP")
    for k, v in sorted(agg.items(), key=lambda t: -t[1]):
        if v:
            print(f"   {k:40s} {v / 1e9:7.2f} GFLOP  {100 * v / total:5.1f}%")
