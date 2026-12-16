"""Control for the YOLO-family study (2026-12-14): ONNX Runtime static int8 with FPQ's GPTQ weights.

The static baseline (ort_int8_fam.py) differs from FPQ in two ways at once: its weights are round-to-nearest per-channel
int8, and its activations use static per-tensor scales. This control keeps the static activation recipe and gives the
convolutions FPQ's own GPTQ weights, so that FPQ against this control isolates the activation representation:

  1. the fp32 export artifacts/tasks/onnx/<stem>.onnx gets, for every convolution FPQ runs on int8, the weights
     dequantized from FPQ's GPTQ codes (artifacts/families/<stem>_q8/codes.npz: code x per-output-channel scale);
  2. the convolutions FPQ keeps in fp32 (depthwise convolutions, the DFL decode) are kept in float here too, on top of
     ort_int8_fam.py's float set (every Sigmoid, the ops directly in the head, the DFL submodule, unscoped ops);
  3. the same quantize_static call as ort_int8_fam.py (QDQ, u8 activations, per-channel s8 weights, MinMax on the 128
     letterboxed coco128 images).

The int8 weights are FPQ's codes: the substituted weights are quantized with FPQ's own per-channel scales and zero
point 0 (TensorQuantOverrides); the script checks how many weight values the int8 model reproduces (scale x code).

usage: python research/ov/ort_int8_gptq.py yolov8n [...]   -> artifacts/ort_fam/<stem>_gptq_int8.onnx
"""
import os
import sys
import time

import numpy as np
import onnx
from onnx import numpy_helper
from onnxruntime.quantization import CalibrationMethod, QuantFormat, QuantType, quantize_static
from onnxruntime.quantization.shape_inference import quant_pre_process

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ort_int8 import Reader  # noqa: E402
from ort_int8_fam import head_prefix, kept_float  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


def codes(stem):
    z = np.load(os.path.join(ROOT, "artifacts", "families", f"{stem}_q8", "codes.npz"))
    return {k[:-3]: (z[k].astype(np.float32), z[k[:-3] + "__s"].astype(np.float32)) for k in z.files if k.endswith("__Q")}


def substitute(src: str, dst: str, q: dict) -> tuple[int, list[str], dict, dict]:
    m = onnx.load(src)
    inits = {i.name: i for i in m.graph.initializer}
    used, float_convs = 0, []
    deq, overrides = {}, {}
    for n in m.graph.node:
        if n.op_type != "Conv":
            continue
        w = n.input[1]
        key = w.replace(".", "_")
        if key not in q:
            float_convs.append(n.name)  # FPQ keeps this conv in fp32: keep it float here too
            continue
        Q, s = q[key]
        cur = numpy_helper.to_array(inits[w])
        new = (Q * s.reshape((-1,) + (1,) * (Q.ndim - 1))).astype(np.float32)
        assert new.shape == cur.shape, (w, new.shape, cur.shape)
        inits[w].CopyFrom(numpy_helper.from_array(new, w))
        deq[w] = new
        # FPQ's own per-output-channel scales, symmetric (zero point 0), so the int8 weights are FPQ's codes
        overrides[w] = [{"axis": 0, "scale": np.float32(v), "zero_point": np.int8(0)} for v in s.reshape(-1)]
        used += 1
    assert used == len(q), f"{len(q) - used} GPTQ layers not found in the ONNX graph"
    onnx.save(m, dst)
    return used, float_convs, deq, overrides


def check_requant(path: str, deq: dict) -> tuple[int, int, float]:
    """weights of the QDQ model equal to FPQ's (scale x code): count, total, max abs difference / scale"""
    m = onnx.load(path)
    inits = {i.name: numpy_helper.to_array(i) for i in m.graph.initializer}
    prod = {o: n for n in m.graph.node for o in n.output}
    same = tot = 0
    worst = 0.0
    for n in m.graph.node:
        if n.op_type != "Conv":
            continue
        dq = prod.get(n.input[1])
        if dq is None or dq.op_type != "DequantizeLinear":
            continue
        qw, sc = inits.get(dq.input[0]), inits.get(dq.input[1])
        name = dq.input[0].replace("_quantized", "")
        if qw is None or sc is None or name not in deq:
            continue
        v = qw.astype(np.float32) * sc.reshape((-1,) + (1,) * (qw.ndim - 1))
        ref = deq[name]
        d = np.abs(v - ref) / sc.reshape((-1,) + (1,) * (qw.ndim - 1))
        same += int((d < 1e-3).sum())
        tot += d.size
        worst = max(worst, float(d.max()))
    return same, tot, worst


def main():
    for stem in sys.argv[1:]:
        t0 = time.time()
        src = os.path.join(ROOT, "artifacts", "tasks", "onnx", stem + ".onnx")
        out = os.path.join(ROOT, "artifacts", "ort_fam", stem + "_gptq_int8.onnx")
        os.makedirs(os.path.dirname(out), exist_ok=True)
        gw = out.replace("_gptq_int8.onnx", "_gptqw.onnx")
        used, float_convs, deq, overrides = substitute(src, gw, codes(stem))
        pre = out.replace(".onnx", "_pre.onnx")
        quant_pre_process(gw, pre, skip_symbolic_shape=True)
        m = onnx.load(pre)
        exclude = sorted(set(kept_float(m)) | set(float_convs))
        quantize_static(pre, out, Reader(m.graph.input[0].name), quant_format=QuantFormat.QDQ,
                        activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8, per_channel=True,
                        calibrate_method=CalibrationMethod.MinMax, nodes_to_exclude=exclude,
                        extra_options={"TensorQuantOverrides": overrides})
        os.remove(pre)
        os.remove(gw)
        same, tot, worst = check_requant(out, deq)
        print(f"{stem}: {out} ({os.path.getsize(out) / 1e6:.1f} MB), head {head_prefix([n.name for n in m.graph.node])}, "
              f"{used} convs with GPTQ weights, {len(float_convs)} convs kept float (FPQ's fp32 convs), "
              f"{len(exclude)} nodes kept float in all; FPQ's weight values reproduced: {same}/{tot} "
              f"({100 * same / max(tot, 1):.3f}%), max |diff| {worst:.3f} steps; {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
