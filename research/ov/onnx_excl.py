"""Which nodes the float-head rule of ort_int8.py / ov_int8.py excludes, by op type."""
import collections
import sys

import onnx

m = onnx.load(sys.argv[1])
head = "/model.23/"
ex = [n for n in m.graph.node if n.op_type == "Sigmoid" or (n.name.startswith(head) and "/" not in n.name[len(head):])
      or not n.name.startswith("/model.")]
print(len(m.graph.node), "nodes;", len(ex), "excluded:", collections.Counter(n.op_type for n in ex).most_common())
print("examples:", [n.name for n in ex if n.op_type in ("Conv", "MatMul", "Mul", "Add")][:12])
