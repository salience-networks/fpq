"""COCO val2017 mAP of the END2END detection output (top-k, no NMS) of a compiled native engine, or of the PyTorch
fp32 reference with the same output, with ultralytics' own validator (square 640x640 letterbox: rect=False).

  python research/eval/native_map.py --engine torch --tag e2e_fp32_torch
  python research/eval/native_map.py --engine native --lib artifacts/qnative/yolo26n_q8gptq/yolo26n_q8gptq.dll \
      --tag e2e_native_q8gptq --threads 6
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "research"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=os.path.join(ROOT, "models", "yolo26n.pt"))
    ap.add_argument("--engine", choices=["torch", "native", "openvino", "ort"], required=True)
    ap.add_argument("--lib", default=None)
    ap.add_argument("--lib-t", default=None,
                    help="transposed twin of --lib (qbuild --transpose): portrait inputs (padding columns) run on it "
                         "transposed, and its boxes are swapped back (round 15, qnative/orient.py)")
    ap.add_argument("--ref-lib", default=None,
                    help="native: a reference build (and --ref-lib-t its twin) run on every input too; the rows the "
                         "validator can read (conf >= --ref-conf among the first --ref-rows of the reference) must be "
                         "bit-identical, and every row's conf and class (round 18, the contract-exact sparse head)")
    ap.add_argument("--ref-lib-t", default=None)
    ap.add_argument("--ref-rows", type=int, default=300)
    ap.add_argument("--ref-conf", type=float, default=0.001)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--subset", type=int, default=0)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--out", default=os.path.join(ROOT, "research", "results", "map.jsonl"))
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    from ultralytics import YOLO
    from ultralytics.models.yolo.detect import DetectionValidator

    if a.engine == "openvino":  # an OpenVINO IR of the same end2end graph (research/ov/ov_int8.py; run in toolchain/ov)
        import openvino as ov
        cm = ov.Core().compile_model(os.path.abspath(a.lib), "CPU",
                                     {"INFERENCE_NUM_THREADS": a.threads, "PERFORMANCE_HINT": "LATENCY"})
        req = cm.create_infer_request()

        def run_one(xb):
            return torch.from_numpy(req.infer({0: np.ascontiguousarray(xb.float().numpy())})[0].copy())
    elif a.engine == "ort":  # an ONNX model of the same end2end graph under ONNX Runtime (research/ov/ort_int8.py)
        import onnxruntime as ort
        so = ort.SessionOptions()
        so.intra_op_num_threads = a.threads
        sess = ort.InferenceSession(os.path.abspath(a.lib), so, providers=["CPUExecutionProvider"])
        iname = sess.get_inputs()[0].name

        def run_one(xb):
            return torch.from_numpy(sess.run(None, {iname: np.ascontiguousarray(xb.float().numpy())})[0].copy())
    elif a.engine == "native":
        from qnative import NativeModel
        nm = NativeModel(os.path.abspath(a.lib), threads=a.threads)
        nmt = None
        if a.lib_t:
            from qnative.orient import is_portrait, twin_output
            nmt = NativeModel(os.path.abspath(a.lib_t), threads=a.threads)
        count = {"twin": 0, "all": 0, "ref_bad": 0, "ref_rows": 0}
        rm = rmt = None
        if a.ref_lib:
            from qnative.orient import is_portrait, twin_output
            rm = NativeModel(os.path.abspath(a.ref_lib), threads=a.threads)
            rmt = NativeModel(os.path.abspath(a.ref_lib_t), threads=a.threads) if a.ref_lib_t else None
            assert (rmt is None) == (nmt is None), "--ref-lib-t with --lib-t"

        def run_lib(m, mt, x):
            if mt is not None and is_portrait(x):
                return twin_output(mt.run(np.ascontiguousarray(x.transpose(0, 1, 3, 2)))[0].copy()), 1
            return m.run(x)[0].copy(), 0

        def run_one(xb):
            x = np.ascontiguousarray(xb.float().numpy())
            count["all"] += 1
            y, tw = run_lib(nm, nmt, x)
            count["twin"] += tw
            if rm is not None:  # the visible rows against the reference, bit for bit
                r, _ = run_lib(rm, rmt, x)
                c = r[0, : a.ref_rows, 4]
                below = np.nonzero(~(c >= np.float32(a.ref_conf)))[0]
                nv = int(below[0]) if len(below) else len(c)
                ru, yu = r.view(np.uint32), y.view(np.uint32)
                count["ref_rows"] += nv
                if not np.array_equal(ru[:, :nv], yu[:, :nv]) or not np.array_equal(ru[..., 4:], yu[..., 4:]):
                    count["ref_bad"] += 1
            return torch.from_numpy(y)
    else:
        from qnative import zoo
        zm = zoo.load_ultralytics(a.weights, imgsz=640)

        def run_one(xb):
            with torch.no_grad():
                return zm(xb.float())

    yolo = YOLO(a.weights)

    def forward(x, *args, **kwargs):  # [B, 3, 640, 640] in [0, 1] -> end2end detections [B, 1000, 6]
        return torch.cat([run_one(x[i:i + 1]) for i in range(x.shape[0])], 0)

    yolo.model.forward = forward
    data = os.path.join(ROOT, "research", "eval", "coco_val.yaml")
    if a.subset:
        data = os.path.join(ROOT, "research", "eval", f"coco_val_first{a.subset}.yaml")
        assert os.path.exists(data), f"run coco_map.py --subset {a.subset} once to create {data}"
    t0 = time.time()
    args = dict(model=a.weights, data=data, imgsz=640, batch=a.batch, save_json=False, device="cpu", rect=False,
                workers=0, plots=False, verbose=False, half=False, mode="val",
                project=os.path.join(ROOT, "research", "results", "runs"), name=a.tag, exist_ok=True)
    validator = DetectionValidator(args=args)
    validator(model=yolo.model)
    m = validator.metrics
    row = {"weights": os.path.basename(a.weights), "variant": a.tag, "engine": a.engine, "lib": a.lib,
           "images": a.subset or 5000, "rect": 0, "map50_95": float(m.box.map), "map50": float(m.box.map50),
           "seconds": round(time.time() - t0, 1)}
    if a.engine == "native" and a.lib_t:
        row["lib_t"], row["twin_images"] = a.lib_t, count["twin"]
    if a.engine == "native" and a.ref_lib:
        row["ref_lib"], row["ref_images"], row["ref_visible_rows"] = a.ref_lib, count["all"], count["ref_rows"]
        row["ref_mismatched_images"] = count["ref_bad"]
    print(json.dumps(row))
    with open(a.out, "a") as f:
        f.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
