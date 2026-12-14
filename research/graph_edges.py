"""Dataflow census of the lowered YOLO26 graph for a quantize-once int8 design: for every dense conv, what kind of
tensor it reads (conv output / concat of conv outputs / other op) and who reads each conv output."""
import collections
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from qnative import frontend, zoo  # noqa: E402
from qnative.compiler import lower  # noqa: E402
from qnative.ir import VIEW_OPS  # noqa: E402


def main():
    model = zoo.load_ultralytics(os.path.join(ROOT, "models", "yolo26n.pt"), imgsz=640)
    g = frontend.import_exported(frontend.export_module(model, (torch.zeros(1, 3, 640, 640),)))
    g, _ = lower(g, log=None)
    users = g.users()

    def root_producer(t):
        """Walk back through views to the op that writes the storage."""
        p = t.producer
        while p is not None and p.op in VIEW_OPS:
            p = p.inputs[0].producer
        return p

    def is_dense(n):
        return n.op == "conv" and n.attrs["groups"] == 1

    kinds = collections.Counter()
    for n in g.nodes:
        if not is_dense(n):
            continue
        x = n.inputs[0]
        p = root_producer(x)
        k = (n.inputs[1].shape[2], p.op if p else "input")
        if p is not None and p.op == "cat":
            k = (k[0], "cat[" + ",".join(sorted({(root_producer(i).op if root_producer(i) else "input") +
                                                 ("" if not root_producer(i) or root_producer(i).op != "conv" else
                                                  ("dw" if root_producer(i).attrs["groups"] > 1 else ""))
                                                 for i in p.inputs})) + "]")
        if p is not None and p.op == "conv" and p.attrs["groups"] > 1:
            k = (k[0], "dwconv")
        kinds[k] += 1
    print("dense conv inputs by (kernel, producer):")
    for k, v in sorted(kinds.items(), key=lambda kv: -kv[1]):
        print(f"  {v:3d}  {k}")
    # consumers of dense conv outputs
    cons = collections.Counter()
    for n in g.nodes:
        if not is_dense(n):
            continue
        y = n.outputs[0]
        us = []
        stack = [y]
        while stack:  # follow views and in-place cats
            t = stack.pop()
            for u in users.get(t, []):
                if u.op in VIEW_OPS:
                    stack.extend(u.outputs)
                elif u.op == "cat":
                    us.append("cat->" + ",".join(sorted({w.op + (str(w.inputs[1].shape[2]) if w.op == "conv" else "")
                                                         for o in u.outputs for w in users.get(o, [])})))
                else:
                    us.append(u.op + (str(u.inputs[1].shape[2]) + ("dw" if u.attrs["groups"] > 1 else "")
                                      if u.op == "conv" else ""))
        if y in g.outputs:
            us.append("OUTPUT")
        cons[tuple(sorted(us))] += 1
    print("dense conv outputs by consumer set:")
    for k, v in sorted(cons.items(), key=lambda kv: -kv[1]):
        print(f"  {v:3d}  {k}")


if __name__ == "__main__":
    main()
