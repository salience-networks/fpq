"""OpenVINO worker for research/eval/task_val.py --engine ov (YOLO-family study, 2026-12-14). Runs in toolchain/ov's
Python, which has OpenVINO but no ONNX Runtime: compile the IR, print READY with its output names, then for every
stdin line 'x.npy y.npz' run one inference and write the outputs as o0, o1, ... (graph output order) to y.npz and
print 'ok'. 'quit' or EOF ends it.

  toolchain/ov/Scripts/python.exe research/eval/ov_val_worker.py artifacts/ov_fam/yolov8n_int8/model.xml 6
"""
import json
import sys

import numpy as np
import openvino as ov


def out_name(o, i):
    try:
        return o.get_any_name()
    except RuntimeError:  # an output without a tensor name
        return f"output{i}"


def main():
    xml, threads = sys.argv[1], int(sys.argv[2])
    core = ov.Core()
    cfg = {"INFERENCE_NUM_THREADS": threads, "PERFORMANCE_HINT": "LATENCY", "NUM_STREAMS": 1,
           "INFERENCE_PRECISION_HINT": "f32"}
    cm = core.compile_model(xml, "CPU", cfg)
    req = cm.create_infer_request()
    names = [out_name(o, i) for i, o in enumerate(cm.outputs)]
    print("READY " + json.dumps({"outputs": names, "openvino": ov.get_version(), "config": cfg,
                                 "model": xml.replace("\\", "/")}), flush=True)
    for line in sys.stdin:
        parts = line.split()
        if not parts or parts[0] == "quit":
            break
        req.infer({0: np.load(parts[0])})
        np.savez(parts[1], **{f"o{i}": req.get_output_tensor(i).data.copy() for i in range(len(names))})
        print("ok", flush=True)


if __name__ == "__main__":
    main()
