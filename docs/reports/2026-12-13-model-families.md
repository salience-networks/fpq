# Older YOLO detectors and CNN classifiers on the FPQ int8 engine

Status: done (2026-12-13). Twelve older Ultralytics detectors and six torchvision CNNs were compiled to our fp32
and FPQ int8 libraries, validated on full COCO val2017 and ImageNetV2, and timed against PyTorch, ONNX Runtime and
OpenVINO on a quiet machine.

Scope: the request was older YOLO models and CNNs such as ResNet and EfficientNet, with no transformer models for
now. ViT, Gemma and Whisper were dropped; Gemma 3 270M was gated anyway (this account has not accepted its
license). The YOLO models were all kept: YOLO12's backbone uses area attention, and YOLOv10 and YOLO11 each have
one attention block.

## Summary

Accuracy is COCO val2017 mAP50-95 for the detectors and ImageNetV2 top-1 for the CNNs, with ONNX Runtime as the
fp32 reference. Latency is our int8 library, batch 1, at 1 and 8 threads; speed-ups are against the fp32 engines on
the same machine (Part 4).

| Model | Accuracy, fp32 | Accuracy, int8 | Change (points) | int8 ms, 1 / 8 threads | Speed-up vs ONNX Runtime, 1 / 8 | vs OpenVINO, 1 / 8 | vs PyTorch, 1 / 8 |
|---|---|---|---|---|---|---|---|
| YOLOv5n (u) | 34.28 | 34.24 | −0.03 | 18.1 / 2.50 | 3.1× / 4.2× | 3.2× / 3.6× | 4.0× / 6.5× |
| YOLOv8n | 37.34 | 37.27 | −0.07 | 18.9 / 2.62 | 3.5× / 4.7× | 3.5× / 3.9× | 4.3× / 6.4× |
| YOLOv9t | 38.01 | 38.01 | −0.01 | 21.0 / 3.02 | 3.2× / 4.7× | 3.1× / 3.5× | 4.2× / 8.7× |
| YOLOv10n | 38.40 | 38.36 | −0.04 | 16.3 / 2.38 | 3.4× / 5.1× | 3.4× / 3.6× | 4.4× / 7.4× |
| YOLO11n | 39.31 | 39.31 | −0.00 | 15.9 / 2.32 | 3.4× / 4.7× | 3.3× / 3.8× | 4.4× / 7.8× |
| YOLO12n | 40.73 | 40.74 | +0.01 | 24.0 / 3.88 | 2.6× / 3.5× | 2.7× / 2.8× | 3.3× / 5.8× |
| YOLOv5s (u) | 42.90 | 42.92 | +0.02 | 48.1 / 6.83 | 3.4× / 3.6× | 3.5× / 3.6× | 4.2× / 4.9× |
| YOLOv8s | 44.99 | 44.96 | −0.03 | 54.1 / 7.81 | 3.6× / 3.8× | 3.7× / 3.7× | 4.4× / 4.9× |
| YOLOv9s | 46.40 | 46.38 | −0.02 | 56.7 / 7.89 | 3.4× / 4.1× | 3.4× / 3.7× | 4.3× / 6.3× |
| YOLOv10s | 46.04 | 46.01 | −0.03 | 44.9 / 6.48 | 3.6× / 4.0× | 3.6× / 3.6× | 4.5× / 5.6× |
| YOLO11s | 46.64 | 46.63 | −0.01 | 43.9 / 6.54 | 3.6× / 3.9× | 3.7× / 3.7× | 4.7× / 5.6× |
| YOLO12s | 47.70 | 47.69 | −0.00 | 62.0 / 9.35 | 2.9× / 3.2× | 2.9× / 2.9× | 3.7× / 4.6× |
| ResNet-18 | 57.28 | 57.27 | −0.01 | 8.55 / 1.28 | 2.7× / 2.8× | 2.7× / 2.7× | 3.9× / 4.9× |
| ResNet-50 | 69.89 | 69.80 | −0.09 | 18.1 / 4.10 | 2.9× / 2.0× | 3.0× / 2.0× | 3.9× / 3.7× |
| MobileNetV2 | 59.67 | 59.55 | −0.12 | 2.63 / 0.55 | 1.8× / 1.7× | 1.8× / 1.6× | 2.9× / 7.7× |
| MobileNetV3-Large | 62.10 | 61.90 | −0.20 | 2.37 / 0.65 | 1.7× / 1.7× | 1.6× / 1.5× | 2.8× / 6.6× |
| EfficientNet-B0 | 66.05 | 65.93 | −0.12 | 4.75 / 1.19 | 1.9× / 2.0× | 1.8× / 1.5× | 2.7× / 4.9× |
| ConvNeXt-Tiny | 71.44 | 71.45 | +0.01 | 29.5 / 6.58 | 2.4× / 2.2× | 2.5× / 1.8× | 2.5× / 2.1× |

- **int8 keeps fp32 accuracy on all 18 models.**
  - Detectors: −0.07 to +0.02 COCO mAP50-95 points on all 12 (mean −0.02), measured with Ultralytics' validator on
    the same 5,000 images, settings and letterbox as fp32.
  - CNNs: −0.20 to +0.01 ImageNetV2 top-1 points on all six (mean −0.09), with the same top-1 class as fp32 on
    96.6% to 99.3% of the 10,000 images. The three depthwise-block networks lose most (−0.12 to −0.20).
  - The floor-pinned grids carried over to ReLU-family outputs (floor −2^-20), hardswish (−0.3751) and, opt-in,
    GELU (−0.1701) with no change to the method.
- **Our fp32 builds reproduce ONNX Runtime's accuracy exactly** on the six CNNs (same top-1 and top-5 to two
  decimals on 10,000 images).
- **int8 is the fastest of the five engines on all 18 models, at 1 and at 8 threads.** Geometric means, 1 / 8
  threads:
  - YOLO n: 3.2× / 4.4× faster than ONNX Runtime, 3.2× / 3.5× than OpenVINO, 4.1× / 7.0× than PyTorch eager.
  - YOLO s: 3.4× / 3.8×, 3.5× / 3.5× and 4.3× / 5.3×.
  - CNNs: 2.2× / 2.0×, 2.2× / 1.8× and 3.1× / 4.6×.
- **The depthwise networks gain least.** MobileNetV2, MobileNetV3-Large and EfficientNet-B0 run 1.5× to 2.0×
  faster than ONNX Runtime and OpenVINO. Profiled at 1 thread, MobileNetV2's depthwise convs, which stay in fp32,
  take 24% of its int8 time for 7% of its multiply-adds, and its 3-channel stem conv another 10%; its int8 1x1
  convs run about as fast as the detectors' (164 against 177 to 188 GMAC/s).
- **Among the detectors YOLO12 gains least** (2.6× to 3.5× over ONNX Runtime). A third of YOLO12n's int8 time (7.9
  of 24.4 ms at 1 thread) goes to its area attention, which holds 14% of its multiply-adds: int8 matmuls at 127
  GMAC/s against 230 for its 3x3 convs, softmaxes (2.7 ms) and fp32 7x7 depthwise convs (1.4 ms). YOLO11n's single
  attention block costs about 0.2 ms of its 16.1 ms.
- **Our fp32 libraries are already faster than ONNX Runtime on the detectors** (1.2× to 1.8× at 1 thread, 1.3× to
  2.1× at 8) and about level on the CNNs (0.92× to 1.37×). int8 then adds 2.1× to 2.5× on the detectors and 1.7×
  to 2.1× on the CNNs (geometric means).
- **Row-crossing K x K tiles, an opt-in variant built here, make ResNet-18 and ResNet-50 8% faster at 1 thread**
  (2% to 4% at 8 threads), with top-1 unchanged (+0.06 points each, within noise).
- **A latent engine bug surfaced and is fixed.** ResNet-50 int8 first scored −0.83 top-1 points. Its library did not
  reproduce its own outputs on 6 threads: a stride-2 1x1 conv reading a 1024-channel code tensor that two
  512-channel producers wrote (each with its own per-pixel step) read one segment's steps and left the other's
  unset (stack contents). Fixed in the runtime and the planner; ResNet-50 int8 now scores 69.80 top-1 against
  fp32's 69.89. A scan of every generated library (this study, YOLO26's 35 task models and the FPQ rounds) found
  no other affected build, and all 18 reported int8 libraries now reproduce their own outputs bit for bit on 6
  threads (Part 5).

## Part 1: models and setup

| Family | Model | Params (M) | GMACs | Input | Official accuracy | Convs on int8 / fp32 |
|---|---|---|---|---|---|---|
| older YOLO, n | YOLOv5n (u) | 2.65 | 3.86 | 640x640 | 34.3 mAP50-95 | 75 / 1 |
| | YOLOv8n | 3.15 | 4.37 | 640x640 | 37.3 | 63 / 1 |
| | YOLOv9t | 2.09 | 4.11 | 640x640 | 38.3 | 185 / 1 |
| | YOLOv10n | 2.30 | 3.38 | 640x640 | 38.5 | 69 / 14, plus 1 attention block |
| | YOLO11n | 2.62 | 3.27 | 640x640 | 39.5 | 80 / 8, plus 1 attention block |
| | YOLO12n | 2.59 | 3.74 | 640x640 | 40.6 | 105 / 15, plus 8 attention blocks |
| older YOLO, s | YOLOv5s (u) | 9.14 | 12.00 | 640x640 | 43.0 | 75 / 1 |
| | YOLOv8s | 11.16 | 14.30 | 640x640 | 44.9 | 63 / 1 |
| | YOLOv9s | 7.20 | 13.45 | 640x640 | 46.8 | 185 / 1 |
| | YOLOv10s | 7.25 | 10.85 | 640x640 | 46.3 | 69 / 17, plus 1 attention block |
| | YOLO11s | 9.44 | 10.79 | 640x640 | 47.0 | 80 / 8, plus 1 attention block |
| | YOLO12s | 9.26 | 11.67 | 640x640 | 48.0 | 105 / 15, plus 8 attention blocks |
| torchvision CNN | ResNet-18 | 11.69 | 1.81 | 224x224 | 69.76 / 89.08 top-1 / top-5 | 20 / 1 |
| | ResNet-50 | 25.56 | 4.09 | 224x224 | 80.86 / 95.43 | 53 / 1 |
| | MobileNetV2 | 3.50 | 0.30 | 224x224 | 72.15 / 90.82 | 35 / 18 |
| | MobileNetV3-Large | 5.48 | 0.22 | 224x224 | 75.27 / 92.57 | 48 / 16 |
| | EfficientNet-B0 | 5.29 | 0.39 | 224x224 | 77.69 / 93.53 | 65 / 17 |
| | ConvNeXt-Tiny | 28.59 | 4.46 | 224x224 | 82.52 / 96.15 | 40 / 19 |

Parameters and GMACs (billions of multiply-accumulates) are computed here: for YOLO from the fused checkpoint
(BatchNorm folded) with Ultralytics' `get_flops` at 640, halved, which reproduces the FLOPs in Ultralytics' tables
for YOLOv8n (8.7) and YOLO11n (6.5); for the CNNs from torchvision's weight metadata at 224. Official accuracy is
COCO val2017 mAP50-95 from the Ultralytics model pages (read 2026-12-13) and ImageNet-1K top-1 / top-5 from
torchvision's weight metadata. The last column counts convs, including the CNN classifiers' `Linear` layers: those
on int8, and those kept in fp32 (depthwise convs, Ultralytics' fixed DFL box-decoding conv, each CNN's final
classifier). The attention blocks' matmuls also run on int8.

- **Checkpoints.** Ultralytics' official `.pt` files (the `u` releases of YOLOv5 use the anchor-free v8 head);
  torchvision's default weights (ResNet-50, MobileNetV2 and MobileNetV3-L use the improved `IMAGENET1K_V2` recipe).
- **Detection accuracy.** COCO val2017 (5,000 images), Ultralytics' validator, static 640x640 letterbox
  (`rect=False`), the same pipeline for the ONNX Runtime fp32 reference and our int8 libraries.
- **Classification accuracy.** ImageNetV2 MatchedFrequency (10,000 images, the 1000 ImageNet classes), because the
  official ImageNet validation set needs registration. Each model's own torchvision transform (resize, centre crop,
  normalize). Models score 11.0 to 13.2 top-1 points lower here than their official ImageNet-1K numbers, so only
  the differences between engines are meaningful.
- **int8 conversion.** GPTQ per-output-channel int8 weights from 32 coco128 training images (disjoint from both test
  sets), preprocessed per family. Activations use the FPQ per-pixel floor-pinned grids, computed at run time.
- **Engines.** PyTorch eager, ONNX Runtime 1.32 (fp32, CPU EP), OpenVINO (fp32) and our fp32 and int8 libraries;
  batch 1, 1 thread pinned to a P-core and 8 threads on the P-cores, on an Intel Core Ultra 7 270K Plus.

## Part 2: what the compiler needed

Most layers were already supported from YOLO26. New in this study:

- **YOLOv9:** `avg_pool2d` (ADown blocks, kernel 2, stride 1) as an fp32 op.
- **YOLO12:** batched matmuls with several batch dimensions (area attention). As in YOLO26, every attention matmul
  (also in YOLOv10's PSA and YOLO11's C2PSA block) runs on int8, with a per-row floor-pinned grid on one operand and
  a per-column symmetric grid on the other, both computed at run time.
- **torchvision preprocessing in the graph:** the models take pixels in [0, 1]; `Normalize` (subtract, divide)
  is compiled into the graph. BatchNorm is folded into the preceding conv.
- **ConvNeXt:** LayerNorm over channels (both the channels-last blocks and `LayerNorm2d`) and exact (erf) GELU as
  new ops; its MLP `Linear` layers become int8 1x1 convs, and its layer scale is folded into the second `Linear`.
- **Activation floors beyond SiLU.** A producer writes u8 codes once (quantize-once) only if its activation has a
  certified lower bound. Added: ReLU, ReLU6, sigmoid and hardsigmoid (floor −2^-20, so the grid range is never 0),
  hardswish (−0.3751) and, opt-in, GELU (−0.1701). The default for the CNNs is every floor but GELU.
- **What stays fp32:** depthwise convs (MobileNet, EfficientNet, ConvNeXt's 7x7), the squeeze-excitation gating
  multiplies, the final classifier `Linear`, and Ultralytics' fixed DFL box-decoding conv.
- **Opt-in variants, not in the reported builds** (Part 5): the two-phase conv bodies opened to every floor
  activation (`-DQ8_2PHASE_ALL_ACTS`), row-crossing K x K tiles (`-DQ8_FLAT_KXK`), per-tap K x K consumers
  (`--taps`), and the GELU floor (`--floor-acts ...,gelu`).

## Part 3: accuracy

### Detection: COCO val2017 mAP50-95

| Model | Official | fp32, ONNX Runtime | int8, ours | int8 − fp32 (points) | fp32 mAP50 | int8 mAP50 |
|---|---|---|---|---|---|---|
| YOLOv5n (u) | 34.3 | 34.28 | 34.24 | −0.03 | 49.59 | 49.52 |
| YOLOv8n | 37.3 | 37.34 | 37.27 | −0.07 | 52.53 | 52.48 |
| YOLOv9t | 38.3 | 38.01 | 38.01 | −0.01 | 52.76 | 52.80 |
| YOLOv10n | 38.5 | 38.40 | 38.36 | −0.04 | 53.51 | 53.48 |
| YOLO11n | 39.5 | 39.31 | 39.31 | −0.00 | 55.12 | 55.14 |
| YOLO12n | 40.6 | 40.73 | 40.74 | +0.01 | 56.64 | 56.60 |
| YOLOv5s (u) | 43.0 | 42.90 | 42.92 | +0.02 | 59.61 | 59.62 |
| YOLOv8s | 44.9 | 44.99 | 44.96 | −0.03 | 61.68 | 61.67 |
| YOLOv9s | 46.8 | 46.40 | 46.38 | −0.02 | 62.56 | 62.51 |
| YOLOv10s | 46.3 | 46.04 | 46.01 | −0.03 | 62.85 | 62.80 |
| YOLO11s | 47.0 | 46.64 | 46.63 | −0.01 | 63.49 | 63.52 |
| YOLO12s | 48.0 | 47.70 | 47.69 | −0.00 | 64.46 | 64.50 |

- **int8 changes mAP50-95 by −0.07 to +0.02 points (mean −0.02).** The largest loss is YOLOv8n's −0.07; the
  differences are computed before rounding, so −0.00 means less than 0.005 points.
- **The fp32 reference is within 0.4 points of the official numbers** (−0.40 to +0.13). The official numbers use
  rectangular batches; this pipeline runs a static square 640x640 input, which scores slightly lower on most models.
- **YOLOv10's end-to-end head** (one-to-one assignment, top-300 selection, no NMS) and **YOLO12's area attention**
  needed no special handling for accuracy. YOLO12's attention matmuls run on int8 with dynamic grids, and both
  YOLO12 models stay within 0.01 points of fp32.

### Classification: ImageNetV2 top-1 / top-5

| Model | Official (ImageNet-1K val) | fp32, ONNX Runtime | fp32, ours | int8, ours | int8 − fp32, top-1 (points) | int8 top-1 = fp32 top-1 |
|---|---|---|---|---|---|---|
| ResNet-18 | 69.76 / 89.08 | 57.28 / 79.89 | 57.28 / 79.89 | 57.27 / 79.91 | −0.01 | 98.91% of images |
| ResNet-50 | 80.86 / 95.43 | 69.89 / 88.86 | 69.89 / 88.86 | 69.80 / 88.78 | −0.09 | 98.47% |
| MobileNetV2 | 72.15 / 90.82 | 59.67 / 81.96 | 59.67 / 81.96 | 59.55 / 81.83 | −0.12 | 97.12% |
| MobileNetV3-Large | 75.27 / 92.57 | 62.10 / 84.23 | 62.10 / 84.23 | 61.90 / 84.06 | −0.20 | 96.64% |
| EfficientNet-B0 | 77.69 / 93.53 | 66.05 / 86.08 | 66.05 / 86.08 | 65.93 / 86.12 | −0.12 | 98.66% |
| ConvNeXt-Tiny | 82.52 / 96.15 | 71.44 / 89.89 | 71.44 / 89.89 | 71.45 / 89.90 | +0.01 | 99.27% |
| ConvNeXt-Tiny, GELU floor (opt-in) | | | | 71.57 / 89.90 | +0.13 | 99.32% |

- **int8 changes top-1 by −0.20 to +0.01 points.** MobileNetV3-Large loses most (−0.20), then MobileNetV2 and
  EfficientNet-B0 (−0.12 each), the three networks built from depthwise blocks; none of these differences is
  statistically clear (below). The last column is a paired check: int8 picks the same top-1 class as our fp32
  library on 96.6% to 99.3% of the 10,000 images.
- **Our fp32 library picks the same top-1 class as ONNX Runtime on 100% of the images for all six models**, and the
  top-1 / top-5 accuracies agree to two decimals.
- **ResNet-50 lost 0.83 points before the fix in Part 5.** Its weights were never the problem: with only the
  weights quantized (GPTQ codes in the PyTorch model), top-1 on a 2,000-image subset moves from 69.05 to 69.00
  (plain rounding instead of GPTQ: 68.80).
- **None of the default changes is statistically clear.** Both libraries see the same images, so the yardstick is
  the paired standard error, from the images only one of them gets right (24 vs 23 for ResNet-18, 94 vs 74 for
  MobileNetV3-Large): 0.05 to 0.13 points. Every default change is within 1.5 of these. The GELU-floor variant's
  +0.13 is 2.6 standard errors (8 vs 21 images), but it is one of ten comparisons here, so chance is a plausible
  explanation.

## Part 4: speed on this machine

Every engine ran the same image (COCO val2017 000000000139.jpg, preprocessed as each model expects), batch 1.
bench.py interleaves the engines: 8 rounds per model and thread count, each running every engine for about 1.5 s
in rotating order, and the tables give the median latency per image. 1 thread is pinned to one P-core, 8 threads to
the eight P-cores.

- **Quiet machine.** Each step started only after the machine had stayed under 2 busy cores for a minute. During
  the timed blocks, load from other programs had a median of 0.5 cores at 1 thread and 0.7 cores at 8 threads, at
  most 2.3. Medians use the quiet rounds (every block under 2.5 cores of foreign load) for the 26 of 36 model /
  thread-count pairs where at least half the rounds were quiet, and all rounds for the other 10. Where both exist,
  the two medians differ by at most 1.2%.
- **Outputs were checked on the timing image** against ONNX Runtime: PyTorch, OpenVINO and our fp32 agree within
  0.031 on the raw outputs. int8 differs as quantization allows, most on YOLOv10s (242), where the end-to-end
  head's rows can come out in a different order (see Limitations).

### 1 thread

| Model | PyTorch | ONNX Runtime | OpenVINO | ours fp32 | ours int8 | int8 vs ONNX Runtime | int8 vs OpenVINO | int8 vs PyTorch | int8 vs ours fp32 |
|---|---|---|---|---|---|---|---|---|---|
| YOLOv5n (u) | 72.2 | 57.1 | 58.5 | 35.9 | 18.1 | 3.15× | 3.23× | 3.98× | 1.98× |
| YOLOv8n | 80.6 | 66.2 | 66.1 | 40.3 | 18.9 | 3.50× | 3.49× | 4.26× | 2.13× |
| YOLOv9t | 88.6 | 66.2 | 65.2 | 37.4 | 21.0 | 3.15× | 3.11× | 4.22× | 1.78× |
| YOLOv10n | 71.3 | 55.9 | 55.0 | 36.3 | 16.3 | 3.42× | 3.37× | 4.36× | 2.23× |
| YOLO11n | 69.3 | 53.8 | 53.2 | 39.1 | 15.9 | 3.38× | 3.35× | 4.36× | 2.46× |
| YOLO12n | 78.8 | 63.6 | 64.2 | 50.7 | 24.0 | 2.65× | 2.67× | 3.28× | 2.11× |
| YOLOv5s (u) | 201.6 | 163.3 | 169.7 | 109.8 | 48.1 | 3.40× | 3.53× | 4.19× | 2.28× |
| YOLOv8s | 238.4 | 197.5 | 201.2 | 122.6 | 54.1 | 3.65× | 3.72× | 4.40× | 2.26× |
| YOLOv9s | 243.1 | 192.1 | 195.6 | 111.5 | 56.7 | 3.39× | 3.45× | 4.29× | 1.96× |
| YOLOv10s | 202.8 | 159.7 | 160.6 | 111.9 | 44.9 | 3.56× | 3.58× | 4.52× | 2.50× |
| YOLO11s | 204.7 | 159.1 | 162.1 | 126.8 | 43.9 | 3.62× | 3.69× | 4.66× | 2.88× |
| YOLO12s | 230.1 | 178.7 | 182.6 | 151.5 | 62.0 | 2.88× | 2.94× | 3.71× | 2.44× |
| ResNet-18 | 33.1 | 23.2 | 23.4 | 18.5 | 8.55 | 2.71× | 2.74× | 3.87× | 2.16× |
| ResNet-50 | 71.3 | 52.9 | 53.9 | 50.9 | 18.1 | 2.92× | 2.98× | 3.95× | 2.82× |
| MobileNetV2 | 7.76 | 4.70 | 4.64 | 5.09 | 2.63 | 1.78× | 1.76× | 2.95× | 1.93× |
| MobileNetV3-Large | 6.53 | 4.05 | 3.87 | 4.27 | 2.37 | 1.71× | 1.64× | 2.76× | 1.80× |
| EfficientNet-B0 | 12.8 | 8.90 | 8.76 | 8.67 | 4.75 | 1.87× | 1.84× | 2.70× | 1.82× |
| ConvNeXt-Tiny | 74.5 | 71.4 | 72.7 | 72.0 | 29.5 | 2.42× | 2.46× | 2.53× | 2.44× |

### 8 threads

| Model | PyTorch | ONNX Runtime | OpenVINO | ours fp32 | ours int8 | int8 vs ONNX Runtime | int8 vs OpenVINO | int8 vs PyTorch | int8 vs ours fp32 |
|---|---|---|---|---|---|---|---|---|---|
| YOLOv5n (u) | 16.3 | 10.4 | 9.04 | 5.76 | 2.50 | 4.17× | 3.61× | 6.52× | 2.30× |
| YOLOv8n | 16.8 | 12.3 | 10.3 | 6.40 | 2.62 | 4.70× | 3.93× | 6.41× | 2.44× |
| YOLOv9t | 26.3 | 14.1 | 10.7 | 7.09 | 3.02 | 4.68× | 3.55× | 8.72× | 2.35× |
| YOLOv10n | 17.7 | 12.1 | 8.62 | 5.81 | 2.38 | 5.08× | 3.63× | 7.43× | 2.44× |
| YOLO11n | 18.0 | 11.0 | 8.82 | 6.17 | 2.32 | 4.73× | 3.81× | 7.78× | 2.66× |
| YOLO12n | 22.4 | 13.6 | 10.7 | 8.02 | 3.88 | 3.51× | 2.77× | 5.78× | 2.07× |
| YOLOv5s (u) | 33.7 | 24.6 | 24.9 | 16.5 | 6.83 | 3.60× | 3.64× | 4.94× | 2.42× |
| YOLOv8s | 38.6 | 29.8 | 29.1 | 18.9 | 7.81 | 3.82× | 3.72× | 4.94× | 2.42× |
| YOLOv9s | 49.3 | 32.1 | 29.0 | 18.7 | 7.89 | 4.07× | 3.68× | 6.25× | 2.37× |
| YOLOv10s | 36.4 | 26.1 | 23.5 | 16.6 | 6.48 | 4.03× | 3.62× | 5.61× | 2.57× |
| YOLO11s | 36.6 | 25.8 | 24.1 | 18.8 | 6.54 | 3.95× | 3.68× | 5.59× | 2.87× |
| YOLO12s | 43.1 | 29.6 | 27.5 | 22.2 | 9.35 | 3.17× | 2.94× | 4.60× | 2.38× |
| ResNet-18 | 6.27 | 3.62 | 3.45 | 2.98 | 1.28 | 2.82× | 2.69× | 4.88× | 2.32× |
| ResNet-50 | 15.4 | 8.29 | 8.20 | 7.96 | 4.10 | 2.02× | 2.00× | 3.75× | 1.94× |
| MobileNetV2 | 4.29 | 0.93 | 0.89 | 0.91 | 0.55 | 1.67× | 1.60× | 7.75× | 1.64× |
| MobileNetV3-Large | 4.32 | 1.10 | 0.97 | 0.89 | 0.65 | 1.70× | 1.49× | 6.65× | 1.37× |
| EfficientNet-B0 | 5.80 | 2.35 | 1.75 | 1.71 | 1.19 | 1.98× | 1.47× | 4.88× | 1.44× |
| ConvNeXt-Tiny | 13.9 | 14.6 | 11.7 | 10.9 | 6.58 | 2.22× | 1.78× | 2.10× | 1.66× |

### Geometric means of the int8 speed-up

| Family | Threads | vs ONNX Runtime | vs OpenVINO | vs PyTorch | vs ours fp32 |
|---|---|---|---|---|---|
| older YOLO, n | 1 | 3.20× | 3.19× | 4.06× | 2.10× |
| older YOLO, n | 8 | 4.45× | 3.53× | 7.04× | 2.37× |
| older YOLO, s | 1 | 3.40× | 3.47× | 4.28× | 2.37× |
| older YOLO, s | 8 | 3.76× | 3.53× | 5.29× | 2.50× |
| torchvision CNN | 1 | 2.19× | 2.18× | 3.07× | 2.14× |
| torchvision CNN | 8 | 2.04× | 1.80× | 4.62× | 1.70× |

- **int8 is fastest everywhere.** Its smallest margins are 1.37× over our own fp32 (MobileNetV3-Large, 8 threads),
  1.47× over OpenVINO (EfficientNet-B0, 8 threads) and 1.67× over ONNX Runtime (MobileNetV2, 8 threads).
- **The detectors gain most.** Over ONNX Runtime: 2.65× to 3.65× at 1 thread and 3.17× to 5.08× at 8 threads.
  Nearly all their convs run on int8 (63 of 64 in YOLOv8). On the n models the margin grows with threads (3.2× to
  4.4×): our int8 library speeds up 6.2× to 7.2× from 1 to 8 threads there, ONNX Runtime 4.6× to 5.5×.
- **On the CNNs the margin shrinks with threads.** ResNet-50 is the clearest case: 2.92× over ONNX Runtime at 1
  thread, 2.02× at 8. Our int8 library speeds up 4.4× from 1 to 8 threads on it, against 6.4× for ONNX Runtime. A
  plausible cause, not profiled here: its last stage runs on 7x7 maps, which leave little work to split.
- **PyTorch eager carries a large fixed cost per operator,** so on the two MobileNets at 8 threads it is 3.9× to
  4.6× slower than ONNX Runtime (MobileNetV2: 4.29 against 0.93 ms). There the speed-ups over PyTorch mostly measure
  that overhead; the comparisons with ONNX Runtime and OpenVINO are the meaningful ones.

## Part 5: engineering findings

### ResNet-50: a library that did not reproduce its own outputs

- **Symptom.** The first ResNet-50 int8 build scored 69.06 top-1, 0.83 points under fp32, while every other model
  lost at most 0.20. The weights were not the cause: with only the weights quantized (GPTQ codes inside the
  PyTorch model), top-1 on a 2,000-image subset moved from 69.05 to 69.00. Two scoring runs of the same library on
  that subset gave 67.60 and 67.95.
- **Self-check.** The same library, loaded twice and run on the same 10 inputs, gave identical outputs on 1
  thread but 0 of 10 identical outputs on 6 threads (logits up to 0.098 apart). The fp32 build was identical on 6
  threads too.
- **Cause.** Layer 4's downsample conv (1x1, stride 2, 1024 to 2048 channels, split into four 512-channel parts)
  reads layer 3's output, which two 512-channel producer parts write as two code segments, each with its own
  per-pixel step. The planner allowed such multi-segment inputs for every 1x1 conv, but the runtime runs a
  strided 1x1 conv through its generic K x K path. There the re-grid step read only segment 0's steps and never
  set segment 1's, so segment 1's partial sums were scaled by whatever the stack held: a wrong result that varied
  with thread timing.
- **Fix.** The generic path now reads each segment's own per-pixel step for a multi-segment 1x1 input, and the
  planner gives several segments only to 1x1 convs without padding. Afterwards: 10 of 10 identical outputs at 6
  and at 8 threads, and 69.80 / 88.78 on full ImageNetV2 (−0.09 top-1 points).
- **Scope.** A scan of the generated code of every build here, the 35 YOLO26 task models and the FPQ rounds found
  the pattern only in ResNet-50 builds: it needs a split producer (more than 512 channels) feeding a strided 1x1
  conv. All 18 reported int8 libraries and the GELU variant now reproduce their own outputs bit for bit on 10
  inputs at 6 threads (ResNet-50 also at 8). `research/families/selfcheck_all.py` runs this check over the
  int8 libraries and belongs after any runtime change. The build check against PyTorch had passed on its
  criterion (same top-1 class on the test image), although the faulty build's largest logit difference, 0.92, was
  6 to 9 times the other CNNs' (0.10 to 0.17); after the fix it is 0.11.

### Opt-in variants

| Variant | What it changes | Model | Top-1 vs default int8 | Outputs vs default | Speed vs default, 1 / 8 threads |
|---|---|---|---|---|---|
| Row-crossing K x K tiles (`-DQ8_FLAT_KXK -DQ8_2PHASE_ALL_KXK`) | a K x K tile's 6 pixels may continue into the next output row, so row ends waste no slots | ResNet-18 | 57.33 vs 57.27 | slightly different (other pixels share a tile's grid) | 8.4% / 4.2% faster |
| | | ResNet-50 | 69.86 vs 69.80 | slightly different | 8.3% / 2.3% faster |
| Wide two-phase gate (`-DQ8_2PHASE_ALL_ACTS`) | the two-phase K x K and 1 x 1 bodies also take ReLU, ReLU6, hardswish, GELU and no activation, not only SiLU | ResNet-18, MobileNetV3-L, EfficientNet-B0, YOLOv8n; ResNet-50 (K x K body only) | same | bit-identical (also ConvNeXt-T with the GELU floor) | no change (paired ratios 0.996 to 1.010) |
| GELU floor (`--floor-acts ...,gelu`) | ConvNeXt's GELU layers write 8-bit codes once, with the floor at GELU's minimum (−0.1701), instead of fp32 values that the next layer quantizes | ConvNeXt-T | 71.57 vs 71.45 | different | 0.9% / 0.9% faster |
| Per-tap K x K consumers (`--taps`) | each tap is its own split-K segment scaled by its pixel's own step, with no re-grid of the tile's window | ResNet-50 | 69.76 vs 69.80 | different | not timed |

All timings are interleaved A/B runs of the variant against the default library (paired ratio of the per-round
medians); accuracy is full ImageNetV2. The per-tap build scored 0.55% before the ResNet-50 fix and 69.76 after it.
Row-crossing tiles are the one variant worth adopting: on both ResNets they cut the tile waste measured below at
no accuracy cost. They are untested on the other models.

### Where the int8 K x K kernel wastes work

The K x K microkernel computes 6 output pixels of one row at a time, so rows whose width is not a multiple of 6
leave multiply-accumulate slots empty. Share of each model's dense-conv work wasted that way:

| Models | Wasted share | Worst layers |
|---|---|---|
| 12 YOLO models | 2.7% to 5.8% | 3x3 convs on 20x20 maps (+20%) |
| ResNet-18 | 26.2% | 3x3, 512 to 512 channels, on 7x7 maps (+71%) |
| ResNet-50 | 15.1% | the same layers |
| MobileNetV2, MobileNetV3-Large, EfficientNet-B0 | 0.1% or less | their dense convs are 1x1, whose tiles run across rows |
| ConvNeXt-Tiny | 33.5% of its stem and downsampling convs, a small share of its work | 2x2, 384 to 768 channels, on 7x7 (+71%) |

The row-crossing tiles in the table above target exactly this waste.

## Limitations

- **ImageNet validation needs registration**, so the CNNs are scored on ImageNetV2 MatchedFrequency (10,000 images,
  the same 1000 classes). Models score 11.0 to 13.2 points lower there than their official ImageNet-1K top-1, so
  only differences between engines are meaningful.
- **Detection runs square.** The libraries take a static 640x640 input, so COCO validation uses a square letterbox
  (`rect=False`) for every engine; the official numbers use rectangular batches. The fp32 reference is ONNX
  Runtime.
- **Calibration is COCO for every model.** GPTQ rounds the weights of the ImageNet classifiers with the same 32
  COCO images as the detectors (preprocessed per model). The activation grids need no calibration.
- **Some "older YOLO" models contain attention.** YOLOv10 (PSA) and YOLO11 (C2PSA) each have one attention block
  on the 20x20 map; YOLO12 has 8 area-attention blocks in its backbone (16 attention matmuls). They were kept as
  YOLO detectors; all three run their attention matmuls on int8.
- **YOLOv10 has no NMS.** Its head outputs the top 300 detections directly, and near-tied rows can come out in a
  different order than in ONNX Runtime. Element-wise output checks therefore show large differences (242 to 680
  in the checks here) although the detections match (33 of 33 rows on the check image) and mAP agrees.
- **Depthwise convs run in fp32.** Our engine has no int8 depthwise kernel, which limits the int8 speed-up of
  MobileNetV2/V3, EfficientNet-B0 and ConvNeXt-Tiny.
- **Speed is one machine, batch 1, one input size**, with PyTorch in eager mode (not `torch.compile`).
- **Load from other programs biases the comparison toward int8.** A first run started while a llama-server in WSL
  (not part of this study) used 13 to 17 cores. On YOLOv5nu at 1 thread it inflated PyTorch by 25%, ONNX Runtime
  by 10%, OpenVINO by 12% and our fp32 by 13%, but our int8 by only 2.5%, so int8's speed-ups would have read 7%
  to 22% too high. That run was discarded (kept in `bench_contended.jsonl`); `sweep_all.py` now waits for the
  machine to stay under 2 busy cores for a minute before each step, and bench.py records the load of every block.
- **Transformers were dropped at the request.** ViT, Gemma and Whisper were not run; Gemma 3 270M was also gated
  (its license is not accepted on this account).

## Files

- **Tables from the result files:** `research/families/results/summary.md`
  (`python research/families/summarize.py`; `fill_report.py` copies its tables into this report), plus
  `agreement.md` (paired ImageNetV2 checks), `tile_waste.md`, `model_info.json` and `conv_counts.json` in the same
  folder.
- **Raw results:** `research/families/results/` — `builds.jsonl` (build checks), `task_val.jsonl` (COCO),
  `imagenet.jsonl` and per-image `imagenet_*.npz` (ImageNetV2), `bench.jsonl` (latency, quiet runs),
  `bench_contended.jsonl` (the discarded run under load), `prof_<model>_q8.json` (per-layer profiles of YOLO12n,
  YOLO11n and MobileNetV2, 1 thread).
- **Builds:** `artifacts/families/<model>_f32/` and `<model>_q8/` (library, generated C, IR, weight codes); the
  opt-in variants are `<model>_q8_<variant>/`.
- **Scripts:** `research/families/` — `export_onnx.py`, `build.py` and `run_builds.py`, `run_map.py`,
  `eval_imagenet.py` and `run_imagenet.py`, `run_bench.py`, `sweep_all.py` and `ab_gate.py`, `summarize.py`,
  `agreement.py`, `compare_libs.py`, `selfcheck_all.py`, `scan_segs.py`, `tile_waste.py`, `weights_only.py`,
  `prof_layers.py`, `model_info.py`, `conv_counts.py`, `fill_report.py`.
- **Engine changes** (each file's pre-study copy is beside it as `*.bak_fam`): `research/qnative/` `frontend.py`,
  `codegen.py`, `compiler.py`, `passes.py`, `q8plan.py`, `layout.py`, `ir.py`, `refeval.py`,
  `runtime/pt2n_runtime.h`; new `runtime/fam_kernels.h`; `runtime/q8_kernels.h` (pre-study copy
  `q8_kernels.h.bak_act0`); `research/tasks/bench.py`.
