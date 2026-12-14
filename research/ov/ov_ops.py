"""List the op types and names of an ONNX model as OpenVINO sees it (for the NNCF ignored scope).

usage: ov_ops.py model.onnx [substring]   (no substring: the ops after the last Convolution, i.e. the decode)
"""
import collections
import sys

import openvino as ov

m = ov.convert_model(sys.argv[1])
ops = [o for o in m.get_ordered_ops() if o.get_type_name() != "Constant"]
print(len(ops), "non-constant ops;", collections.Counter(o.get_type_name() for o in ops).most_common(30))
pat = sys.argv[2] if len(sys.argv) > 2 else None
if pat:
    sel = [o for o in ops if pat in o.get_friendly_name()]
else:
    last = max(i for i, o in enumerate(ops) if o.get_type_name() in ("Convolution", "GroupConvolution"))
    sel = ops[last - 3:]
for o in sel:
    print(o.get_type_name(), o.get_friendly_name())
print("outputs:", [(o.get_any_name(), o.get_partial_shape()) for o in m.outputs])
