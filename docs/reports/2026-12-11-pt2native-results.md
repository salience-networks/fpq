# pt2native vs ONNX Runtime — results (2026-12-11)

**Machine**
- CPU: Intel Core Ultra 7 270K Plus, 8 P-cores + 16 E-cores, AVX2/FMA, no AVX-512
- OS: Windows 11
- Background load during the runs was ~25% (desktop apps), so medians are reported with minimums.

**Software**: torch 2.15.0 (CPU), onnxruntime 1.32.0 (CPU EP, default `ORT_ENABLE_ALL`), clang 22 (zig cc),
fp32.

**Method**
- Each engine runs in its own process, for at least max(iters, 2 s) per configuration.
- `--pin` restricts both engines to the same P-cores (CPU 0 last, since it takes OS interrupts).
- 16 and 24 thread runs are unpinned.

## YOLO26, 640×640, end2end (NMS-free head + top-k), batch 1

The ORT baseline is `models/yolo26*_e2e.onnx`: the exact module pt2native compiles, exported with
`torch.onnx.export` (opset 18) and run through onnxslim. Both engines therefore do the same work and
produce the same `[1, 1000, 6]` output.

Median latency in ms (speedup = ORT / native):

| model | threads | ORT | pt2native | speedup |
|---|---|---|---|---|
| yolo26n | 1 (P) | 48.2 | 38.3 | **1.26×** |
| yolo26n | 4 (P) | 15.1 | 11.1 | **1.36×** |
| yolo26n | 8 (P) | 11.6 | 7.4 | **1.58×** |
| yolo26n | 16 | 9.4 | 5.4 | **1.72×** |
| yolo26n | 24 | 13.3 (min 8.8) | 8.3 (min 4.5) | **1.59×** |
| yolo26s | 1 (P) | 159.6 | 137.5 | **1.16×** |
| yolo26s | 4 (P) | 43.7 | 35.0 | **1.25×** |
| yolo26s | 8 (P) | 35.9 | 23.8 | **1.51×** |
| yolo26s | 16 | 22.2 | 15.5 | **1.43×** |
| yolo26s | 24 | 34.0 (min 20.0) | 19.9 (min 12.7) | **1.70×** |
| yolo26m | 1 | 488.1 | 420.5 | **1.16×** |
| yolo26m | 4 (P) | 140.7 | 110.4 | **1.27×** |
| yolo26m | 8 (P) | 92.8 | 74.1 | **1.25×** |
| yolo26m | 16 | 56.1 | 43.4 | **1.29×** |
| yolo26m | 24 | 63.5 (min 52.8) | 60.2 (min 42.1) | 1.06× |

At 24 threads both engines are noisy. That setting oversubscribes the hybrid CPU when anything else is
running, and 16 threads is the best setting for both.

Against the stock Ultralytics ONNX export (`models/yolo26n.onnx`, raw `[1,84,8400]` output, no top-k, so
less work for ORT), yolo26n is 46.8 → 38.0 ms (**1.23×**) at 1 thread and 8.4 → 5.4 ms (**1.55×**) at
16 threads.

## Accuracy (fp32, against PyTorch eager)

These are end2end detections with conf > 0.25 on the Ultralytics sample images. They were matched without
regard to order, and the error is the max absolute error over box coordinates (pixels), scores and class ids.

| model | image | torch dets | ORT dets / max err | pt2native dets / max err |
|---|---|---|---|---|
| yolo26n | bus.jpg | 6 | 6 / 2.4e-4 | 6 / 2.1e-4 |
| yolo26n | zidane.jpg | 2 | 2 / 1.7e-4 | 2 / 1.4e-4 |
| yolo26s | bus.jpg | 6 | 6 / 2.4e-4 | 6 / 2.4e-4 |
| yolo26s | zidane.jpg | 3 | 3 / 2.4e-4 | 3 / 4.3e-4 |
| yolo26m | bus.jpg | 5 | 5 / 1.5e-4 | 5 / 2.1e-4 |
| yolo26m | zidane.jpg | 3 | 3 / 1.2e-4 | 3 / 1.2e-4 |

The decoded pre-top-k tensor `[1,8400,84]` has a max abs error of 3.4e-3 to 5.4e-3 against values up to
~820 px, a relative error below 1e-5.

## Generality: torchvision classifiers

The models are randomly initialized with randomized BatchNorm statistics so activations stay O(1), at
224×224. Relative error is measured against the max |output|. Every model matches PyTorch top-1, with
relative error between 5e-7 and 1.1e-6.

| model | 1 thread: ORT / native / speedup | 8 threads (P): ORT / native / speedup |
|---|---|---|
| resnet18 | 23.5 / 18.9 / **1.25×** | 3.82 / 3.38 / **1.13×** |
| resnet50 | 54.1 / 51.5 / **1.05×** | 11.50 / 9.43 / **1.22×** |
| mobilenet_v2 | 4.78 / 5.20 / 0.92× | 0.99 / 1.00 / 0.99× |
| mobilenet_v3_large | 4.18 / 4.45 / 0.94× | 1.14 / 1.10 / **1.04×** |
| efficientnet_b0 | 9.10 / 8.68 / **1.05×** | 2.62 / 1.86 / **1.40×** |
| regnet_y_400mf | 6.53 / 7.71 / 0.85× | 1.77 / 1.57 / **1.13×** |

All single-thread figures include the 1-row FC microkernel. Single-thread RegNet still trails: its group-width-8
convs fill only half of each 16-wide panel (an NR=8 microkernel would fix that).

## Where the speed comes from (yolo26n, single thread, 48 → 38 ms)

- **No framework overhead.** Each layer is a direct call into specialized code with compile-time shapes and
  strides; intermediates live in one static arena.
- **Fusion.**
  - BN, activations (SiLU through a lean ~18-uop polynomial sigmoid) and residual adds run in the conv
    epilogue.
  - The head's sigmoid is sunk into the class-branch convs.
  - Every concat is built in place, so YOLO26n needs only one input relayout copy and one output copy.
- **Microkernel.** The 6×16 AVX2 FMA GEMM microkernel reaches ~162 GF/s on one P-core (~99% of FMA peak).
  Convs run as indirect GEMM: no im2col buffers, and adjacent kernel taps merge into one contiguous run.
- **Winograd F(4×4,3×3)** for 3×3 stride-1 convs on feature maps with ≥ 24 output tiles: 2–3× effective
  throughput on those layers, ~20% of YOLO's FLOPs. A memory-traffic rule keeps small 7×7/14×14 maps on the
  direct kernel.
- **Low-latency threading.**
  - Spin-then-park pool with dynamic task claiming; work per task is chosen by a memory-traffic model.
  - Groups are a parallel dimension.
  - Elementwise and copy loops split the innermost dimension when the outer ones are too short.
- **Post-processing.** Top-k uses a radix select (O(n), deterministic tie-breaking) instead of a sort.

## Reproduce

```powershell
$py = "toolchain/py/Scripts/python.exe"
& $py scripts/compile_yolo.py models/yolo26n.pt            # also s, m
& $py scripts/export_onnx_e2e.py
& $py scripts/bench.py --onnx models/yolo26n_e2e.onnx --native artifacts/yolo/yolo26n/yolo26n.dll --threads 1,4,8 --pin
& $py scripts/bench.py --onnx models/yolo26n_e2e.onnx --native artifacts/yolo/yolo26n/yolo26n.dll --threads 16,24
& $py scripts/accuracy_vs_ort.py
& $py scripts/compile_torchvision.py --onnx --pin --threads 1   # and --threads 8
& $py tests/test_ops.py
```

Raw benchmark JSON is in `artifacts/reports/`.
