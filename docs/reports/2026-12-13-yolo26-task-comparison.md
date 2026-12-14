# YOLO26: every model kind compared (7 tasks x 5 scales)

Status: complete (2026-12-13). All 35 models were exported, timed under four engines, compiled to FPQ int8 and
validated in fp32 and int8.

Sources: the official tables at https://docs.ultralytics.com/models/yolo26 plus the semantic and depth task pages
(fetched 2026-12-13); checkpoints are the official v8.4.0 release files in `models/` (35 files, ultralytics 8.4.234).

## Summary

| Kind | Official accuracy, n to x | FPQ int8 latency here, 8 threads, n to x | FPQ int8 vs ONNX Runtime fp32, 1 / 8 threads | Accuracy change, fp32 to int8 (all scales) |
|---|---|---|---|---|
| Detection | 40.1 to 56.9 mAP50-95 | 2.02 to 50.2 ms | 3.74x / 4.10x | −0.13 to −0.05 |
| Instance segmentation | 33.9 to 47.0 mask mAP50-95 | 4.19 to 79.0 ms | 3.64x / 3.83x | −0.08 to −0.02 |
| Semantic segmentation | 78.3 to 83.6 mIoU | 9.65 to 220.1 ms | 4.05x / 5.00x | −0.13 to +0.07 (4 images); 99.3-99.6% of pixels agree on 200 street scenes |
| Depth estimation | 0.882 to 0.933 delta1 (TTA) | 11.5 to 73.3 ms | 3.85x / 4.24x | −0.0001 to +0.0002 delta1 |
| Classification | 71.4 to 79.9 top-1 | 0.22 to 5.84 ms | 3.17x / 3.48x | −0.17 to +0.06 |
| Pose | 57.2 to 71.6 pose mAP50-95 | 2.67 to 52.2 ms | 3.68x / 3.97x | −0.25 to +0.03 |
| Oriented boxes | 52.4 to 56.7 mAP50-95 (test) | 5.60 to 132.0 ms | 3.70x / 4.13x | −0.08 to +0.08 |

Speed-ups are geometric means over the five scales. The machine is an Intel Core Ultra 7 270K Plus.

- **What sets the kinds apart is input size and head.**
  - From s up, semantic segmentation (1024x2048) costs the most per image and oriented boxes (1024 px) come
    second. At n, depth costs the most, because its head does not shrink.
  - Classification (224 px, no neck) costs the least: about 0.1x detection's latency.
  - Depth's decoder is 256 channels wide at every scale, so depth-n already spends 85% of its multiply-adds in the
    head, and depth-x is only 6.4x depth-n in FLOPs (27-36x for the other kinds).
- **Accuracy saturates early for oriented boxes, semantic segmentation and depth.** From n to x they gain +4.3 mAP,
  +5.3 mIoU and +0.051 delta1, against +13 to +17 points for detection, segmentation and pose (official numbers).
- **Choosing a scale** (Part 5):
  - n to s is the biggest single gain for detection, segmentation and classification; for pose it ties with
    s to m (+5.8 each).
  - m to l is the cheapest step for every kind (1.16x to 1.36x the time).
  - l to x roughly doubles the time for +0.5 to +2.5 points (depth: +0.003 delta1).
- **Our FPQ int8 engine is the fastest of the four engines on all 35 models.** Against ONNX Runtime fp32 it is
  2.5x to 6.2x faster; against OpenVINO fp32, 2.6x to 4.9x; against PyTorch eager, 3.9x to 30.8x. The gain is
  largest for semantic segmentation, where the 8x upsample and the argmax are fused.
- **int8 costs at most 0.25 points on any main metric (mean −0.05)**, on the same validator, data and settings
  as fp32. Pose is the most sensitive kind; depth and classification are essentially unchanged.
- **Caveats** (see Limitations): Cityscapes and ImageNet val need registration and were replaced. The oriented-box
  and depth protocols differ from the docs. COCO validation is square (`rect=False`).

## Part 1: the official numbers, side by side

### What each kind does

| Kind | Head | Output | Benchmark (docs) | Input | Metric |
|---|---|---|---|---|---|
| Detection | `Detect`, NMS-free end2end | 300 boxes x (xyxy, conf, class) | COCO val2017, 80 classes | 640 | mAP50-95 (E2E) |
| Instance segmentation | `Segment26` + `Proto26` | 300 boxes + 32 mask coefficients, 32 prototype masks at 160x160 | COCO val2017 | 640 | box and mask mAP50-95 |
| Semantic segmentation | `SemanticSegment` | one class per pixel (logits at stride 8; the ONNX export bakes in 8x bilinear + argmax) | Cityscapes val, 19 classes | 1024x2048 | mIoU |
| Depth estimation | `Depth` | metric depth per pixel, exp of a clamped log-depth, upsampled 4x | NYU Depth V2, Eigen test (654) | 768 | delta1, AbsRel, RMSE |
| Classification | `Classify` | 1000 class probabilities | ImageNet val | 224 | top-1 / top-5 |
| Pose | `Pose26` | 300 persons x (box, conf, 17 keypoints x 3) | COCO val2017 keypoints | 640 | mAP pose 50-95 |
| Oriented boxes | `OBB26` | 300 rotated boxes x (xywh, angle, conf, class) | DOTAv1 test, 15 classes | 1024 | mAP50-95 (E2E) |

The four end-to-end heads (detection, segmentation, pose, oriented boxes) rank their candidates and keep the
top k. Validation scores at most 300 per image, as listed; the ONNX export (`nms=False`) keeps k = 1000 rows, and
every engine in this report returns those 1000 rows.

All seven share the same backbone design. The depth config (`yolo26-depth.yaml`) reuses the detection backbone
and full neck. The semantic config (`yolo26-sem.yaml`) keeps the backbone and only the top-down half of the neck,
and predicts from the stride-8 map (its P4 auxiliary head is used only in training). The classifier has no neck.

### Official accuracy and size, per kind and scale

| Kind | Metric | n | s | m | l | x | n to x |
|---|---|---|---|---|---|---|---|
| Detection | mAP50-95 E2E | 40.1 | 47.8 | 52.5 | 54.4 | 56.9 | +16.8 |
| Segmentation | mask mAP50-95 E2E | 33.9 | 40.0 | 44.1 | 45.5 | 47.0 | +13.1 |
| Segmentation | box mAP50-95 E2E | 39.6 | 47.3 | 52.5 | 54.4 | 56.5 | +16.9 |
| Semantic | mIoU (%) | 78.3 | 80.8 | 82.0 | 82.9 | 83.6 | +5.3 |
| Depth | delta1 (TTA) | 0.882 | 0.896 | 0.921 | 0.930 | 0.933 | +0.051 |
| Depth | AbsRel (lower is better) | 0.109 | 0.104 | 0.089 | 0.083 | 0.080 | -0.029 |
| Classification | top-1 (%) | 71.4 | 76.0 | 78.1 | 79.0 | 79.9 | +8.5 |
| Pose | mAP pose 50-95 E2E | 57.2 | 63.0 | 68.8 | 70.4 | 71.6 | +14.4 |
| Oriented boxes | mAP50-95 E2E (test) | 52.4 | 54.8 | 55.3 | 56.2 | 56.7 | +4.3 |

| Kind | Params (M) n / s / m / l / x | FLOPs (B) n / s / m / l / x | FLOPs n to x |
|---|---|---|---|
| Detection | 2.4 / 9.5 / 20.4 / 24.8 / 55.7 | 5.5 / 20.9 / 68.4 / 86.8 / 194.4 | 35x |
| Segmentation | 2.7 / 10.4 / 23.6 / 28.0 / 62.8 | 9.3 / 34.5 / 121.7 / 140.1 / 314.0 | 34x |
| Semantic | 1.6 / 6.5 / 14.3 / 17.8 / 40.1 | 23.8 / 91.0 / 305.5 / 388.2 / 866.9 | 36x |
| Depth | 6.3 / 13.2 / 23.3 / 27.7 / 57.0 | 46.9 / 68.0 / 130.4 / 157.0 / 301.7 | 6.4x |
| Classification | 2.8 / 6.7 / 11.6 / 14.1 / 29.6 | 0.4 / 1.5 / 4.8 / 6.0 / 13.5 | 34x |
| Pose | 2.9 / 10.4 / 21.5 / 25.9 / 57.6 | 7.6 / 24.1 / 73.3 / 91.7 / 202.3 | 27x |
| Oriented boxes | 2.4 / 9.8 / 21.2 / 25.6 / 57.6 | 14.8 / 56.7 / 184.9 / 232.4 / 520.1 | 35x |

### Official latency

| Kind | CPU ONNX (ms) n / s / m / l / x | T4 TensorRT10 fp16 (ms) n / s / m / l / x |
|---|---|---|
| Detection | 38.9 / 87.2 / 220.0 / 286.2 / 525.8 | 1.7 / 2.5 / 4.7 / 6.2 / 11.8 |
| Segmentation | 53.3 / 118.4 / 328.2 / 387.0 / 787.0 | 2.1 / 3.3 / 6.7 / 8.0 / 16.4 |
| Semantic | not published (RTX 3090 PyTorch: 4.4 / 8.4 / 19.9 / 26.5 / 48.9) | not published |
| Depth | 272.0 / 393.7 / 621.5 / 821.9 / 1240.9 | 2.7 / 3.8 / 6.0 / 7.7 / 13.6 |
| Classification | 5.0 / 7.9 / 17.2 / 23.2 / 41.4 | 1.1 / 1.3 / 2.0 / 2.8 / 3.8 |
| Pose | 40.3 / 85.3 / 218.0 / 275.4 / 565.4 | 1.8 / 2.7 / 5.0 / 6.5 / 12.2 |
| Oriented boxes | 97.7 / 218.0 / 579.2 / 735.6 / 1485.7 | 2.8 / 4.9 / 10.2 / 13.0 / 30.5 |

The CPU column is ONNX Runtime fp32. Only the depth page names its hardware (a 32-core Xeon, Skylake); the other
pages do not, so CPU figures should not be compared across kinds too precisely.

### What the official numbers say

- **Cost relative to detection, at the same scale.** At n, FLOPs are 0.07x (classification), 1.4x (pose),
  1.7x (segmentation), 2.7x (oriented boxes), 4.3x (semantic) and 8.5x (depth) those of detection. At x the
  ratios are similar except for depth (1.55x).
- **Depth is the outlier.** Its FLOPs grow only 6.4x from n to x, against 27-36x for every other kind. The
  reason is its decoder, which has the same 256-channel width at every scale and runs up to stride 4 (192x192 at
  a 768 input). Measured on the checkpoints (conv and linear multiply-adds at 768x768):

  | | n | s | m | l | x |
  |---|---|---|---|---|---|
  | head width (`c_mid`) | 256 | 256 | 256 | 256 | 256 |
  | total multiply-adds (G) | 23.3 | 33.7 | 65.0 | 78.1 | 150.3 |
  | in the depth head (G) | 19.9 | 20.2 | 20.6 | 20.6 | 21.1 |
  | head share | 85% | 60% | 32% | 26% | 14% |

  So the small depth models are mostly head: depth-n costs 46.9 GFLOPs and 272 ms on the docs' CPU, seven times
  detection-n, and shrinking the backbone barely helps it.
- **Where scale pays.** Going from n to x buys +16.8 mAP for detection, +14.4 for pose and +13.1 for masks, but
  only +4.3 mAP for oriented boxes, +5.3 mIoU for semantic segmentation and +0.051 delta1 for depth. For those
  three, the small models are already close to the large ones.
- **Oriented boxes are the most expensive per image** at every scale (1024 input): 2.7x the FLOPs of detection.
  Semantic segmentation at full Cityscapes resolution is close behind in FLOPs (4.5x detection at x).
- **Classification is in a different cost class**: 0.4-13.5 GFLOPs at 224, 5-41 ms on the docs' CPU.

## Part 2: speed on this machine, all 35 models

**Setup.** Intel Core Ultra 7 270K Plus (8 P-cores, 16 E-cores), Windows 11, batch 1, the static input sizes of
Part 1 (semantic at 1024x2048). Four engines run the same model:

- **PyTorch** 2.15 eager, fp32, the export-mode forward (the graph the ONNX exporter traces).
- **ONNX Runtime** 1.32, fp32, all graph optimizations, on the official Ultralytics export (`nms=False`, the NMS-free
  head, 1000 output rows; 35 of 35 exports pass a parity check against PyTorch, worst relative difference 1.1e-4).
- **OpenVINO** 2026.5.1, fp32. It cannot compile the 15 segmentation, pose and OBB exports as shipped (an OpenVINO
  bug with a constant Slice); the benchmark feeds it an equivalent copy with the Slice rewritten as a Gather, which
  gives bit-identical ONNX Runtime outputs.
- **FPQ int8**: our engine, compiled ahead of time from the same checkpoint by `research/qbuild.py` (`--attn 1 --rfw`
  for n and s, plus `--wino` for m, l and x). Its outputs have exactly the ONNX export's names, shapes and types.

One thread runs pinned to P-core 10; eight threads run unpinned. Each (model, threads) pair runs 8 rounds with the
engine order rotated each round; the tables give the median of all timed runs. The machine was quiet: the median
outside load was 0.6-0.7 cores. Parameter and FLOP counts of all 35 checkpoints match the official table.

**FPQ int8 speed-up per kind** (geometric mean over the five scales):

| Kind | vs ONNX Runtime, 1 thread | vs ONNX Runtime, 8 threads | vs OpenVINO, 1 thread | vs OpenVINO, 8 threads |
|---|---|---|---|---|
| Detection | 3.74x | 4.10x | 3.85x | 3.81x |
| Segmentation | 3.64x | 3.83x | 3.74x | 3.51x |
| Semantic | 4.05x | 5.00x | 4.23x | 4.32x |
| Depth | 3.85x | 4.24x | 4.00x | 4.03x |
| Classification | 3.17x | 3.48x | 3.44x | 3.15x |
| Pose | 3.68x | 3.97x | 3.80x | 3.74x |
| Oriented boxes | 3.70x | 4.13x | 3.70x | 3.74x |
| **All 35 models** | **3.68x** | **4.09x** | **3.82x** | **3.74x** |

**What the timings say**

- **The int8 engine wins on every one of the 35 models**, by 2.5x to 6.2x against ONNX Runtime. The gain is similar
  across kinds because every kind spends most of its time in the same backbone convolutions.
- **Semantic segmentation gains the most** (5.0x against ONNX Runtime at 8 threads; against PyTorch up to 13.9x at
  1 thread and 30.8x at 8). The fp32 runtimes upsample 19 class maps 8x to 1024x2048 and then take the argmax; our
  engine fuses the two and never builds the 19 x 1024 x 2048 tensor. Given the same logits, the fused kernel's class
  map is bit-identical to PyTorch's upsample + argmax.
- **Classification gains the least** (3.2x at 1 thread, 3.5x at 8; 2.5x for x at 8 threads). At 224 px the feature
  maps are tiny (7x7 at the end), so fixed per-layer costs weigh more and eight threads have less work to share.
- **Fastest at 8 threads, n scale**: classification 0.22 ms, detection 2.02 ms, pose 2.67 ms, segmentation 4.19 ms,
  oriented boxes 5.60 ms (1024 px), semantic 9.65 ms (1024x2048), depth 11.5 ms (768 px).
- **Depth stays expensive at small scales**, as Part 1 predicts: depth-n takes 85.9 ms at 1 thread with FPQ, twice
  detection-s (42.6 ms), and depth-x is only 6.1x slower than depth-n (523.9 ms).
- **The official CPU column is not this machine.** ONNX Runtime here runs detection-n in 47.0 ms on one thread and
  10.0 ms on eight, against 38.9 ms in the docs, whose CPU and thread count are not stated (except for depth: a
  32-core Xeon). Compare engines within this report, not against the docs' CPU column.

**Latency per model, 1 thread (ms; speed-up of FPQ int8 in the last three columns)**

| Model | PyTorch | ONNX Runtime | OpenVINO | FPQ int8 | vs ORT | vs OpenVINO | vs PyTorch |
|---|---|---|---|---|---|---|---|
| yolo26n | 64.5 | 47.0 | 46.5 | 13.7 | 3.44x | 3.40x | 4.72x |
| yolo26s | 205.9 | 154.3 | 157.4 | 42.6 | 3.62x | 3.70x | 4.83x |
| yolo26m | 590.6 | 477.6 | 497.8 | 119.3 | 4.00x | 4.17x | 4.95x |
| yolo26l | 743.7 | 603.4 | 627.3 | 154.3 | 3.91x | 4.06x | 4.82x |
| yolo26x | 1556.1 | 1315.3 | 1389.0 | 349.7 | 3.76x | 3.97x | 4.45x |
| yolo26n-seg | 105.5 | 74.3 | 74.6 | 22.8 | 3.26x | 3.27x | 4.63x |
| yolo26s-seg | 317.9 | 246.1 | 249.0 | 69.1 | 3.56x | 3.60x | 4.60x |
| yolo26m-seg | 996.2 | 823.7 | 851.5 | 213.6 | 3.86x | 3.99x | 4.66x |
| yolo26l-seg | 1137.2 | 949.0 | 980.0 | 248.2 | 3.82x | 3.95x | 4.58x |
| yolo26x-seg | 2415.0 | 2086.9 | 2199.8 | 557.2 | 3.75x | 3.95x | 4.33x |
| yolo26n-sem | 893.5 | 273.8 | 315.3 | 64.3 | 4.26x | 4.91x | 13.90x |
| yolo26s-sem | 1546.3 | 756.3 | 807.3 | 192.6 | 3.93x | 4.19x | 8.03x |
| yolo26m-sem | 3371.3 | 2316.8 | 2321.8 | 559.7 | 4.14x | 4.15x | 6.02x |
| yolo26l-sem | 4151.9 | 2906.8 | 2945.0 | 735.1 | 3.95x | 4.01x | 5.65x |
| yolo26x-sem | 7784.8 | 6294.9 | 6279.6 | 1575.6 | 4.00x | 3.99x | 4.94x |
| yolo26n-depth | 389.0 | 319.5 | 333.7 | 85.9 | 3.72x | 3.89x | 4.53x |
| yolo26s-depth | 590.5 | 470.1 | 485.3 | 123.9 | 3.79x | 3.92x | 4.76x |
| yolo26m-depth | 1098.1 | 897.5 | 929.5 | 229.5 | 3.91x | 4.05x | 4.79x |
| yolo26l-depth | 1305.5 | 1079.4 | 1118.5 | 277.2 | 3.89x | 4.03x | 4.71x |
| yolo26x-depth | 2386.8 | 2067.2 | 2152.1 | 523.9 | 3.95x | 4.11x | 4.56x |
| yolo26n-cls | 4.75 | 3.14 | 3.38 | 1.13 | 2.78x | 3.00x | 4.22x |
| yolo26s-cls | 14.1 | 10.8 | 11.7 | 3.34 | 3.23x | 3.51x | 4.22x |
| yolo26m-cls | 39.1 | 33.2 | 36.2 | 10.0 | 3.31x | 3.61x | 3.89x |
| yolo26l-cls | 49.8 | 41.8 | 45.5 | 12.7 | 3.28x | 3.57x | 3.92x |
| yolo26x-cls | 114.5 | 91.3 | 99.2 | 27.9 | 3.27x | 3.55x | 4.10x |
| yolo26n-pose | 78.1 | 60.9 | 61.0 | 18.2 | 3.34x | 3.35x | 4.28x |
| yolo26s-pose | 228.4 | 176.6 | 180.6 | 49.5 | 3.57x | 3.65x | 4.61x |
| yolo26m-pose | 625.2 | 509.1 | 531.2 | 130.1 | 3.91x | 4.08x | 4.80x |
| yolo26l-pose | 771.0 | 636.9 | 662.8 | 164.4 | 3.87x | 4.03x | 4.69x |
| yolo26x-pose | 1608.9 | 1370.1 | 1442.1 | 365.5 | 3.75x | 3.95x | 4.40x |
| yolo26n-obb | 200.0 | 129.5 | 123.6 | 38.2 | 3.39x | 3.24x | 5.24x |
| yolo26s-obb | 585.3 | 432.1 | 430.7 | 120.4 | 3.59x | 3.58x | 4.86x |
| yolo26m-obb | 1682.9 | 1339.7 | 1350.8 | 346.9 | 3.86x | 3.89x | 4.85x |
| yolo26l-obb | 2101.8 | 1681.9 | 1689.4 | 437.2 | 3.85x | 3.86x | 4.81x |
| yolo26x-obb | 4316.1 | 3656.0 | 3745.7 | 947.5 | 3.86x | 3.95x | 4.56x |

**Latency per model, 8 threads (ms)**

| Model | PyTorch | ONNX Runtime | OpenVINO | FPQ int8 | vs ORT | vs OpenVINO | vs PyTorch |
|---|---|---|---|---|---|---|---|
| yolo26n | 18.5 | 10.0 | 7.67 | 2.02 | 4.97x | 3.80x | 9.19x |
| yolo26s | 38.7 | 25.5 | 23.5 | 6.45 | 3.95x | 3.64x | 6.00x |
| yolo26m | 95.8 | 70.7 | 70.0 | 17.8 | 3.97x | 3.94x | 5.39x |
| yolo26l | 121.6 | 89.0 | 88.6 | 23.1 | 3.86x | 3.84x | 5.27x |
| yolo26x | 256.9 | 193.0 | 192.7 | 50.2 | 3.85x | 3.84x | 5.12x |
| yolo26n-seg | 25.1 | 15.4 | 12.6 | 4.19 | 3.68x | 3.01x | 5.98x |
| yolo26s-seg | 55.9 | 40.8 | 36.5 | 10.9 | 3.75x | 3.35x | 5.14x |
| yolo26m-seg | 156.3 | 124.2 | 118.0 | 31.3 | 3.97x | 3.77x | 4.99x |
| yolo26l-seg | 180.9 | 142.4 | 135.8 | 36.4 | 3.92x | 3.73x | 4.97x |
| yolo26x-seg | 382.1 | 302.7 | 297.4 | 79.0 | 3.83x | 3.77x | 4.84x |
| yolo26n-sem | 297.5 | 59.8 | 46.9 | 9.65 | 6.20x | 4.87x | 30.84x |
| yolo26s-sem | 410.1 | 138.6 | 119.2 | 28.0 | 4.94x | 4.25x | 14.62x |
| yolo26m-sem | 750.9 | 380.1 | 340.0 | 76.5 | 4.97x | 4.44x | 9.81x |
| yolo26l-sem | 891.6 | 472.6 | 419.9 | 102.8 | 4.60x | 4.08x | 8.67x |
| yolo26x-sem | 1575.2 | 985.3 | 885.3 | 220.1 | 4.48x | 4.02x | 7.16x |
| yolo26n-depth | 64.3 | 49.9 | 46.0 | 11.5 | 4.33x | 3.99x | 5.58x |
| yolo26s-depth | 93.6 | 71.7 | 67.3 | 16.9 | 4.26x | 3.99x | 5.55x |
| yolo26m-depth | 176.8 | 135.0 | 128.5 | 31.3 | 4.31x | 4.10x | 5.65x |
| yolo26l-depth | 205.6 | 161.4 | 155.3 | 38.2 | 4.23x | 4.07x | 5.38x |
| yolo26x-depth | 399.4 | 298.3 | 294.1 | 73.3 | 4.07x | 4.01x | 5.45x |
| yolo26n-cls | 2.37 | 0.96 | 0.70 | 0.22 | 4.48x | 3.27x | 11.00x |
| yolo26s-cls | 4.75 | 2.21 | 1.89 | 0.60 | 3.67x | 3.14x | 7.91x |
| yolo26m-cls | 9.40 | 5.55 | 5.53 | 1.56 | 3.55x | 3.54x | 6.01x |
| yolo26l-cls | 12.8 | 7.30 | 7.08 | 2.12 | 3.44x | 3.34x | 6.04x |
| yolo26x-cls | 23.1 | 14.8 | 15.0 | 5.84 | 2.54x | 2.57x | 3.96x |
| yolo26n-pose | 21.2 | 11.9 | 9.79 | 2.67 | 4.48x | 3.67x | 7.97x |
| yolo26s-pose | 43.3 | 28.5 | 26.7 | 7.41 | 3.85x | 3.60x | 5.84x |
| yolo26m-pose | 100.7 | 75.6 | 74.6 | 19.3 | 3.91x | 3.86x | 5.21x |
| yolo26l-pose | 127.7 | 94.2 | 92.9 | 24.6 | 3.83x | 3.78x | 5.20x |
| yolo26x-pose | 265.4 | 200.4 | 198.9 | 52.2 | 3.84x | 3.81x | 5.09x |
| yolo26n-obb | 38.8 | 23.6 | 18.9 | 5.60 | 4.22x | 3.37x | 6.93x |
| yolo26s-obb | 102.4 | 68.3 | 61.6 | 17.2 | 3.96x | 3.57x | 5.94x |
| yolo26m-obb | 294.1 | 202.8 | 191.5 | 47.5 | 4.27x | 4.03x | 6.19x |
| yolo26l-obb | 361.4 | 253.4 | 238.0 | 61.6 | 4.11x | 3.86x | 5.87x |
| yolo26x-obb | 749.3 | 542.4 | 518.0 | 132.0 | 4.11x | 3.92x | 5.68x |

Raw records: `research/results/tasks_bench.jsonl` (labels `tasks_sweep_n` ... `tasks_sweep_x`); summary script
`research/tasks/summarize_bench.py`; sweep driver `research/tasks/run_bench_all.py`.

## Part 3: our FPQ int8 engine on each kind

All 35 checkpoints compile. The compiler work for the non-detection heads:

- **Segmentation**: the prototype branch's `ConvTranspose2d(k=2, s=2)` becomes two int8 1x1 convolutions that write
  their rows in place.
- **Oriented boxes**: `cos` and `sin` for the box decode.
- **Semantic and depth**: new kernels for bilinear upsampling (bit-identical to PyTorch in both `align_corners`
  modes), the fused 8x upsample + argmax, and the fused depth tail (clamp, exp, 4x upsample). The depth tail's `exp`
  is correctly rounded on every input, while PyTorch's is 1 ulp off on about 4% of inputs, so its 768x768 map
  matches PyTorch on 94-97% of pixels and stays within 3 ulp elsewhere.
- **Classification**: int8 convolutions with more than 512 outputs are split.
- **Segmentation, pose and oriented boxes** reuse the detection head's exact rewrites.

The default detection builds are unchanged (bit-identical to the earlier engine).

**Fidelity of int8 to fp32**, on 20 real images per model. Here fp32 means our fp32 engine, which matches the
PyTorch export on every row within 7.3e-4 (1.6e-3 for oriented boxes), on 10 images per model.

| Kind | Agreement, n / s / m / l / x |
|---|---|
| Detection | objects matched 100 / 99.0 / 100 / 100 / 100%; mean box IoU 0.990-0.993 |
| Segmentation | objects matched 100 / 100 / 99.2 / 97.7 / 99.2%; mean mask IoU 0.990 / 0.991 / 0.990 / 0.992 / 0.990 |
| Semantic | pixels with the same class 99.62 / 99.19 / 99.59 / 99.45 / 99.73% |
| Depth | mean relative error 0.45 / 0.33 / 0.26 / 0.30 / 0.25%; at least 99.996% of pixels within 5% |
| Classification | top-1 agreement 95 / 100 / 100 / 95 / 95%; the fp32 top-1 is in the int8 top-5 on every image |
| Pose | persons matched 100 / 100 / 100 / 100 / 97.3%; mean keypoint error 0.49 / 0.48 / 0.42 / 0.39 / 0.34 px |
| Oriented boxes | objects matched 99.4 / 99.8 / 99.8 / 99.6 / 99.8%; mean IoU 0.994-0.997; angle error 0.0012-0.0015 rad |

**Semantic segmentation on 200 street scenes.** Cityscapes is gated, so the semantic models were also compared on
200 unlabelled street scenes cut from COCO at Cityscapes' 1:2 aspect and resized to the model's 1024x2048 input as
Ultralytics does. Both engines get identical input tensors. The fp32 class map comes from ONNX Runtime on the official export; "mIoU vs
fp32" scores the int8 map with the fp32 map as ground truth, over the 19 classes (all 19 occur in the set).

| Scale | Same class (all pixels) | mIoU vs fp32 | Worst class IoU | Worst image | Images with at least 99% agreement |
|---|---|---|---|---|---|
| n | 99.34% | 0.978 | 0.956 (wall) | 94.8% | 83.0% |
| s | 99.41% | 0.983 | 0.956 (train) | 89.9% | 86.5% |
| m | 99.54% | 0.987 | 0.974 (traffic sign) | 97.4% | 90.0% |
| l | 99.52% | 0.987 | 0.983 (rider) | 96.9% | 90.5% |
| x | 99.59% | 0.989 | 0.976 (train) | 95.8% | 91.5% |

Disagreement falls as the model grows. The worst image (s, 89.9%) is a near-tie between two vehicle classes: fp32
calls 65% of the frame "train", a large vehicle that is rare in Cityscapes, and int8 calls part of it "car" (9.4% of
the image). The next two worst images at s flip vegetation to building (2.9% of the image) and road to vegetation
(2.0%). Script: `research/tasks/street_fidelity.py`; records: `research/results/tasks_street_fidelity.jsonl`.

The worst mismatches the compiler agent inspected were not lost objects: where fp32 splits one object's score
between two neighbouring anchors, int8 gives it to one of them, or the reverse. For yolo26n-cls, checked on 100
images, top-1 agrees on 94, and each of the 6 disagreements has an fp32 top-2 margin below 0.03. These 20-image
checks only show that the outputs track fp32; accuracy on the validation sets is in Part 4.

Builds: `artifacts/qnative/<stem>_q8t/` (int8) and `<stem>_f32t/` (fp32); per-build records with all fidelity
metrics in `research/results/tasks_builds.jsonl`; details in `docs/reports/2026-12-13-tasks-compiler.md`.

## Part 4: accuracy on this machine

**Setup.**
- **Engines and harness:** both engines run through the same Ultralytics 8.4.234 validator, with the same data
  loader, preprocessing, decoding and metric code. For the int8 runs, the harness (`research/eval/task_val.py`)
  replaces only the ONNX Runtime session's `run()` with a call into the compiled library, which takes and returns
  exactly the export's tensors. fp32 is ONNX Runtime on the official export.
- **Settings, all 70 runs:** batch 1, the static input sizes of Part 1, `rect=False`, conf 0.001, IoU 0.7,
  max_det 300, no test-time augmentation.
- **Checks:** every fp32/int8 pair ran on the same images with the same settings, and every int8 run called the
  library on every image.
- **Data:** given above each table below (and in the Limitations).

**What the accuracy runs say**

- **int8 costs at most 0.25 points on any kind's main metric.** On 28 of the 35 models the change is within
  ±0.10 points (depth: within ±0.0002 delta1). The mean change over the 30 models scored in points (all but depth)
  is −0.05. The seven larger changes:

  | Model | Metric | Change |
  |---|---|---|
  | pose n | pose mAP50-95 | −0.25 |
  | classification n | top-1 | −0.17 |
  | pose m | pose mAP50-95 | −0.16 |
  | detection x | mAP50-95 | −0.13 |
  | semantic n | mIoU (4 images) | −0.13 |
  | pose s | pose mAP50-95 | −0.12 |
  | detection n | mAP50-95 | −0.10 (−0.1007) |
- **Pose is the most sensitive kind.** Its n, s and m models lose 0.12-0.25 on pose mAP50-95, while their pose
  mAP50 stays within ±0.07. So the loss is in keypoint precision at the strict thresholds, not in finding people.
- **Masks lose about half as much as boxes.** On the segmentation models, mask mAP changes by −0.02 to −0.08 and box
  mAP by −0.06 to −0.14, at every scale.
- **Depth and classification are essentially unchanged.**
  - Depth: delta1 within ±0.0002, AbsRel within ±0.00005, RMSE within ±0.0004 m.
  - Classification: top-1 within ±0.06, except n (−0.17).
- **Oriented boxes:** −0.08 to +0.08 mAP50-95.
- **The fp32 baseline reproduces the docs where the protocol matches.** It is within 0.5 points on all 15 COCO
  models:
  - detection: −0.3 to +0.2;
  - segmentation masks: 0.2-0.4 below, as expected from square validation;
  - pose: 0.1-0.5 below.
- **Elsewhere the fp32 numbers differ from the docs as expected.**
  - Classification on ImageNetV2 is 11.0-13.2 points below the docs' ImageNet numbers.
  - Single-scale depth delta1 is 0.07-0.10 below the docs' TTA numbers. At all five scales it equals the depth
    page's own single-scale figures (0.783 / 0.793 / 0.840 / 0.853 / 0.860) to three decimals.
  - Semantic mIoU on 4 frames (73.5-79.7) only checks the pipeline. The 200-scene check in Part 3 carries the
    int8 evidence for semantic segmentation.
- **Oriented boxes x does not beat l on this subset** (55.5 against 56.3 in fp32). The docs' test-split numbers put x
  0.5 above l. With only 2,000 crops, this ordering is not conclusive.

Results: `research/results/task_val_sweep_*.jsonl` (one file per driver); summary script
`research/tasks/summarize_val.py`; sweep driver `research/tasks/run_val_all.py`.

<!-- VAL_TABLES_BEGIN -->
### Overview: change from fp32 to int8 on each kind's main metric

| Kind | Metric (data) | n | s | m | l | x |
|---|---|---|---|---|---|---|
| Detection | mAP50-95 (COCO val2017) | -0.10 | -0.08 | -0.05 | -0.05 | -0.13 |
| Instance segmentation | mask mAP50-95 (COCO val2017) | -0.08 | -0.04 | -0.04 | -0.02 | -0.04 |
| Semantic segmentation | mIoU (cityscapes8) | -0.13 | -0.10 | +0.05 | -0.02 | +0.07 |
| Depth estimation | delta1 (NYU Depth V2 Eigen test) | -0.0001 | +0.0002 | +0.0002 | +0.0001 | +0.0001 |
| Classification | top-1 (ImageNetV2 matched-frequency) | -0.17 | +0.06 | 0.00 | +0.06 | 0.00 |
| Pose | pose mAP50-95 (COCO val2017 keypoints) | -0.25 | -0.12 | -0.16 | +0.03 | -0.03 |
| Oriented boxes | mAP50-95 (DOTAv1 val) | -0.01 | -0.01 | -0.07 | +0.08 | -0.08 |

### Detection

Data: COCO val2017, 5000 images, 640x640 (rect=False).

| Scale | mAP50-95 fp32 | mAP50-95 int8 | delta | docs | mAP50 fp32 | mAP50 int8 | delta |
|---|---|---|---|---|---|---|---|
| n | 40.3 | 40.2 | -0.10 | 40.1 | 55.8 | 55.8 | -0.02 |
| s | 47.7 | 47.6 | -0.08 | 47.8 | 64.3 | 64.3 | -0.06 |
| m | 52.5 | 52.5 | -0.05 | 52.5 | 69.7 | 69.6 | -0.05 |
| l | 54.1 | 54.0 | -0.05 | 54.4 | 71.1 | 71.1 | -0.02 |
| x | 56.9 | 56.7 | -0.13 | 56.9 | 74.1 | 74.0 | -0.06 |

### Instance segmentation

Data: COCO val2017, 5000 images, 640x640 (rect=False).

| Scale | mask mAP50-95 fp32 | mask mAP50-95 int8 | delta | docs | box mAP50-95 fp32 | box mAP50-95 int8 | delta | docs |
|---|---|---|---|---|---|---|---|---|
| n | 33.7 | 33.7 | -0.08 | 33.9 | 39.7 | 39.5 | -0.14 | 39.6 |
| s | 39.8 | 39.8 | -0.04 | 40.0 | 47.4 | 47.3 | -0.08 | 47.3 |
| m | 43.7 | 43.7 | -0.04 | 44.1 | 52.3 | 52.2 | -0.11 | 52.5 |
| l | 45.2 | 45.2 | -0.02 | 45.5 | 54.3 | 54.3 | -0.06 | 54.4 |
| x | 46.7 | 46.7 | -0.04 | 47.0 | 56.3 | 56.2 | -0.10 | 56.5 |

### Semantic segmentation

Data: cityscapes8: 4 Cityscapes train-split frames, 1024x2048 (pipeline check only; the docs use Cityscapes val, which is gated).

| Scale | mIoU fp32 | mIoU int8 | delta | pixel acc fp32 | pixel acc int8 | delta |
|---|---|---|---|---|---|---|
| n | 73.5 | 73.4 | -0.13 | 97.5 | 97.5 | 0.00 |
| s | 77.7 | 77.6 | -0.10 | 97.7 | 97.7 | 0.00 |
| m | 78.5 | 78.6 | +0.05 | 97.8 | 97.8 | 0.00 |
| l | 78.9 | 78.8 | -0.02 | 97.9 | 97.9 | 0.00 |
| x | 79.7 | 79.7 | +0.07 | 98.0 | 98.0 | 0.00 |

### Depth estimation

Data: NYU Depth V2 Eigen test, 654 images, 768x768, single-scale, per-image median alignment (the docs table uses multi-scale + flip TTA).

| Scale | delta1 fp32 | delta1 int8 | delta | AbsRel fp32 | AbsRel int8 | delta | RMSE fp32 | RMSE int8 | delta |
|---|---|---|---|---|---|---|---|---|---|
| n | 0.783 | 0.783 | -0.0001 | 0.156 | 0.156 | 0.0000 | 0.570 | 0.570 | -0.0001 |
| s | 0.793 | 0.793 | +0.0002 | 0.150 | 0.150 | 0.0000 | 0.557 | 0.557 | +0.0004 |
| m | 0.840 | 0.841 | +0.0002 | 0.128 | 0.128 | 0.0000 | 0.531 | 0.531 | +0.0002 |
| l | 0.853 | 0.853 | +0.0001 | 0.120 | 0.120 | 0.0000 | 0.517 | 0.517 | +0.0004 |
| x | 0.860 | 0.860 | +0.0001 | 0.116 | 0.116 | 0.0000 | 0.506 | 0.506 | +0.0003 |

### Classification

Data: ImageNetV2 matched-frequency, 10000 images, 224 (stand-in for the gated ImageNet val; expect 11-14 points lower).

| Scale | top-1 fp32 | top-1 int8 | delta | top-5 fp32 | top-5 int8 | delta |
|---|---|---|---|---|---|---|
| n | 58.2 | 58.0 | -0.17 | 80.5 | 80.4 | -0.15 |
| s | 63.3 | 63.3 | +0.06 | 84.6 | 84.5 | -0.06 |
| m | 66.1 | 66.1 | 0.00 | 86.5 | 86.5 | +0.05 |
| l | 67.5 | 67.6 | +0.06 | 87.4 | 87.4 | +0.04 |
| x | 68.9 | 68.9 | 0.00 | 88.2 | 88.2 | 0.00 |

### Pose

Data: COCO val2017 keypoints, 2346 images with people, 640x640 (rect=False).

| Scale | pose mAP50-95 fp32 | pose mAP50-95 int8 | delta | docs | pose mAP50 fp32 | pose mAP50 int8 | delta |
|---|---|---|---|---|---|---|---|
| n | 56.9 | 56.6 | -0.25 | 57.2 | 82.5 | 82.4 | -0.07 |
| s | 62.8 | 62.7 | -0.12 | 63.0 | 85.9 | 85.9 | 0.00 |
| m | 68.6 | 68.5 | -0.16 | 68.8 | 89.3 | 89.3 | +0.01 |
| l | 69.9 | 70.0 | +0.03 | 70.4 | 90.2 | 90.2 | +0.03 |
| x | 71.5 | 71.4 | -0.03 | 71.6 | 90.9 | 90.9 | +0.02 |

### Oriented boxes

Data: DOTAv1 val, first 2000 of 5297 crops, 1024x1024 (the docs use the test split).

| Scale | mAP50-95 fp32 | mAP50-95 int8 | delta | mAP50 fp32 | mAP50 int8 | delta |
|---|---|---|---|---|---|---|
| n | 50.9 | 50.9 | -0.01 | 77.5 | 77.5 | -0.05 |
| s | 54.2 | 54.2 | -0.01 | 79.8 | 79.8 | +0.01 |
| m | 55.3 | 55.3 | -0.07 | 79.8 | 79.8 | +0.03 |
| l | 56.3 | 56.3 | +0.08 | 81.3 | 81.5 | +0.14 |
| x | 55.5 | 55.4 | -0.08 | 80.4 | 80.4 | -0.03 |
<!-- VAL_TABLES_END -->

## Part 5: choosing a scale within each kind

Official accuracy (Part 1) at the FPQ int8 latency measured here (Part 2), 8 threads:

| Kind | Metric | n | s | m | l | x |
|---|---|---|---|---|---|---|
| Detection | mAP50-95 | 40.1 @ 2.02 ms | 47.8 @ 6.45 ms | 52.5 @ 17.8 ms | 54.4 @ 23.1 ms | 56.9 @ 50.2 ms |
| Instance segmentation | mask mAP50-95 | 33.9 @ 4.19 ms | 40.0 @ 10.9 ms | 44.1 @ 31.3 ms | 45.5 @ 36.4 ms | 47.0 @ 79.0 ms |
| Semantic segmentation | mIoU | 78.3 @ 9.65 ms | 80.8 @ 28.0 ms | 82.0 @ 76.5 ms | 82.9 @ 102.8 ms | 83.6 @ 220.1 ms |
| Depth estimation | delta1 (TTA) | 0.882 @ 11.5 ms | 0.896 @ 16.9 ms | 0.921 @ 31.3 ms | 0.930 @ 38.2 ms | 0.933 @ 73.3 ms |
| Classification | top-1 | 71.4 @ 0.22 ms | 76.0 @ 0.60 ms | 78.1 @ 1.56 ms | 79.0 @ 2.12 ms | 79.9 @ 5.84 ms |
| Pose | pose mAP50-95 | 57.2 @ 2.67 ms | 63.0 @ 7.41 ms | 68.8 @ 19.3 ms | 70.4 @ 24.6 ms | 71.6 @ 52.2 ms |
| Oriented boxes | mAP50-95 (test) | 52.4 @ 5.60 ms | 54.8 @ 17.2 ms | 55.3 @ 47.5 ms | 56.2 @ 61.6 ms | 56.7 @ 132.0 ms |

What each step up in scale buys and costs:

| Kind | n to s | s to m | m to l | l to x |
|---|---|---|---|---|
| Detection | +7.7 for 3.20x time | +4.7 for 2.76x time | +1.9 for 1.30x time | +2.5 for 2.18x time |
| Instance segmentation | +6.1 for 2.60x time | +4.1 for 2.87x time | +1.4 for 1.16x time | +1.5 for 2.17x time |
| Semantic segmentation | +2.5 for 2.91x time | +1.2 for 2.73x time | +0.9 for 1.34x time | +0.7 for 2.14x time |
| Depth estimation | +0.014 for 1.46x time | +0.025 for 1.86x time | +0.009 for 1.22x time | +0.003 for 1.92x time |
| Classification | +4.6 for 2.79x time | +2.1 for 2.60x time | +0.9 for 1.36x time | +0.9 for 2.75x time |
| Pose | +5.8 for 2.78x time | +5.8 for 2.61x time | +1.6 for 1.27x time | +1.2 for 2.12x time |
| Oriented boxes | +2.4 for 3.08x time | +0.5 for 2.76x time | +0.9 for 1.30x time | +0.5 for 2.14x time |

- **m to l is the cheapest step for every kind** (1.16x to 1.36x the time), so where m is affordable, l usually is
  too. For segmentation it buys +1.4 mask mAP for 16% more time.
- **l to x roughly doubles the time** (2.1x to 2.75x) for +0.5 to +2.5 points (depth: +0.003 delta1); only
  detection gains more than 1.5 points from it.
- **n to s is the biggest single gain** for detection (+7.7), segmentation (+6.1), pose (+5.8) and classification
  (+4.6). Pose gains as much again from s to m (+5.8).
- **Oriented boxes, semantic segmentation and depth saturate early.** Oriented-box m costs 2.76x as much as s
  for +0.5 mAP. Depth s costs only 1.46x as much as n, because the shared 256-channel head dominates both.
- **At 1 thread** (same script, `--threads 1`) the time ratios are within 7% of these for detection, semantic
  segmentation, depth, pose and oriented boxes. They differ by up to 20% for segmentation (n to s: 3.03x) and
  classification (s to m: 3.00x; l to x: 2.20x), whose models scale differently from 1 to 8 threads.
- The depth figures are the docs' TTA numbers and the oriented-box figures are on the test split (see Part 1).

Script: `research/tasks/scale_tradeoff.py`.

## Limitations

- **Two benchmarks need registration.** Cityscapes (semantic) and the official ImageNet validation set
  (classification) were not downloaded.
  - Semantic accuracy is checked only on cityscapes8 (4 frames from the Cityscapes train split, likely seen in
    training). The int8 engine is also compared with fp32 on 200 unlabelled street scenes cut from COCO.
  - Classification uses ImageNetV2 matched-frequency (10,000 images, same 1000 classes). Models score 11-14 points
    lower on it than on ImageNet val, so only the fp32-to-int8 difference is meaningful.
- **Oriented boxes are not the docs protocol.** The docs report the DOTAv1 test split with multi-scale inference,
  merged back to full images and scored by the DOTA server. Here it is the val split, cut into 1024x1024 crops
  (5,297), single-scale, scored per crop by Ultralytics, and only the first 2,000 crops per run.
- **Depth is not the docs protocol.** The docs table uses multi-scale + flip test-time augmentation with
  log-least-squares alignment, which stock Ultralytics validation cannot run for depth. Here it is single-scale with
  per-image median alignment; this reproduces the depth page's single-scale delta1 at all five scales (0.783 to
  0.860, to three decimals).
- **COCO tasks run square.** The engines take a static 640x640 input, so validation uses `rect=False`; the docs use
  rectangular batches, which score 0.1-0.3 points higher.
- **Weight calibration is not in-domain.** GPTQ rounds every model's int8 weights using statistics from the same
  32 COCO images, preprocessed for its task. (The activation grids are computed per pixel at run time and need no
  calibration.) Semantic (street scenes), depth (indoor rooms) and oriented boxes (aerial images) might lose a
  little less with images from their own domain.
- **Speed is one machine, batch 1, one static input size.** PyTorch is eager (not `torch.compile`). OpenVINO runs a
  rewritten copy of 15 models (Slice to Gather, bit-identical outputs). The int8 builds here are the multi-task
  configuration; the detection-only extras of the FPQ report (letterbox band reuse, sparse head, transposed twin)
  are off, so detection-n runs 13.7 ms here against 11.8 ms there.
