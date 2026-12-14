"""Import YOLO26 into pt2native IR, optimise it, and check the IR reference interpreter against eager PyTorch."""
import sys
import time

import torch

sys.path.insert(0, ".")
from pt2native import frontend, passes, refeval, zoo  # noqa: E402

path = sys.argv[1] if len(sys.argv) > 1 else "models/yolo26n.pt"
model = zoo.load_ultralytics(path)
x = torch.rand(1, 3, 640, 640)
with torch.no_grad():
    ref = model(x)
print("eager output", tuple(ref.shape))
t0 = time.time()
ep = frontend.export_module(model, (x,))
g = frontend.import_exported(ep)
print(f"imported in {time.time() - t0:.1f}s: {len(g.nodes)} nodes: {g.summary()}")
(out0,) = refeval.run_graph(g, [x])
print("IR (unoptimised) max abs diff:", (out0 - ref).abs().max().item())
passes.optimize(g)
(out1,) = refeval.run_graph(g, [x])
print("IR (optimised)   max abs diff:", (out1 - ref).abs().max().item())
if "--dump" in sys.argv:
    print(g.dump())

if "--diff" in sys.argv:
    # Compare every tensor that survives optimisation (matched by name) against the unoptimised IR.
    g0 = frontend.import_exported(ep)
    _, env0 = refeval.run_graph(g0, [x], keep=True)
    by_name0 = {t.name: env0[id(t)] for t in g0.tensors() if id(t) in env0}
    _, env1 = refeval.run_graph(g, [x], keep=True)
    for n in g.nodes:
        for o in n.outputs:
            if o.name in by_name0 and id(o) in env1:
                a, b = by_name0[o.name], env1[id(o)]
                if a.shape == b.shape:
                    d = (a.double() - b.double()).abs().max().item()
                    if d > 1e-4:
                        print(f"{n.op:10s} {o.name:20s} {tuple(o.shape)} maxdiff={d:.4g}")
