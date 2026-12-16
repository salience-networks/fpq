# The YOLO family: FPQ int8 on 21 detectors from seven generations (2026-12-14)

**Question.** FPQ was developed on YOLO26. Does it hold across the Ultralytics YOLO family, YOLOv5u to YOLO26?
This study measures 21 detectors, seven generations at their n, s and m scales (YOLOv9: t, s and m), against ONNX
Runtime and OpenVINO in fp32 and static int8, on one machine and with one validator. The paper was rewritten
around it as a study of the family (`forge/research-261213-0209/paper/arxiv/main.tex`, Section 7).

## Answer

- **Accuracy.** FPQ int8 stays within 0.10 COCO mAP50-95 points of fp32 on all 21 detectors
  (-0.10 to +0.02, mean -0.03). The static int8 flows lose 0.40 to
  2.94 points (ONNX Runtime) and 0.14 to 1.37 (OpenVINO with NNCF). Both lose most on
  YOLO26: ONNX Runtime 2.23 to 2.94 points against at most
  1.77 on the other generations, OpenVINO 0.95 to 1.37, a range that of
  the other 18 models only YOLOv10m enters (1.23).
- **Most of the loss comes from the activation quantization, not the weights.** ONNX Runtime's static flow run
  with FPQ's own GPTQ weights still loses 0.48 to 2.69 points; it recovers
  7% of ONNX Runtime's loss on average and at most 26%
  (YOLO12s). ONNX Runtime also quantizes the outputs of additions, concatenations, pooling and
  resizing, where FPQ quantizes each tensor once.
- **Speed.** FPQ int8 is 3.44x and 4.01x faster than ONNX Runtime fp32 at 1 and 8 threads
  (geometric means over the 21 models; ranges 2.66-4.00x and
  3.16-5.10x), and 1.30x and 1.48x faster than OpenVINO int8.
  Against the fastest other engine on each model it is 1.06-1.58x faster at one
  thread and 1.15-2.04x at eight. Its lead over fp32 is smallest on YOLO12
  (YOLO12n at one thread, YOLO12s at eight, against ONNX Runtime); over the static int8
  flows the order reverses: at one thread it is largest on YOLO12n (1.79x over ONNX
  Runtime int8, 1.58x over OpenVINO int8) and smallest on YOLOv8m (1.06x and
  1.12x).
- **Where the speed comes from.** Our compiler in fp32 is 1.43x (1 thread) and 1.59x
  (8 threads) faster than ONNX Runtime fp32; int8 adds 2.40x and 2.53x
  on top.
- **Band reuse** reproduces the default builds bit for bit on 21 of 21 models; it reaches
  9-57% of a network's multiply-adds and skips 1.9-7.1% on
  100 letterboxed COCO images, which makes every detector faster: by 2.3-7.4% at one thread
  and 1.2-5.3% at eight.
- **NMS**, which five generations need after the network, takes 0.38-0.48 ms with the
  predictor's settings and 5.1-14.0 ms with the validator's.
- **Proofs.** Every detector has a Lean bias certificate; the Lean development now has 229 theorem and
  lemma declarations (42 in 21 certificate modules), standard axioms only.

## Models

| Model | Params (M) | GMACs | dense conv | depthwise | attention | head | DFL | band units | band-eligible | band-skipped (100 imgs) |
|---|---|---|---|---|---|---|---|---|---|---|
| yolov5nu | 2.65 | 3.86 | 100.0% | 0.00% (0) | 0.00% (0 blocks) | NMS | yes | 32 | 34.4% | 4.74% |
| yolov8n | 3.15 | 4.37 | 100.0% | 0.00% (0) | 0.00% (0 blocks) | NMS | yes | 26 | 35.5% | 3.85% |
| yolov9t | 2.09 | 4.11 | 100.0% | 0.00% (0) | 0.00% (0 blocks) | NMS | yes | 6 | 8.8% | 1.88% |
| yolov10n | 2.30 | 3.38 | 98.4% | 0.65% (13) | 0.91% (1 blocks) | end-to-end top-k | yes | 14 | 25.2% | 4.52% |
| yolo11n | 2.62 | 3.27 | 98.7% | 0.40% (7) | 0.94% (1 blocks) | NMS | yes | 32 | 42.9% | 5.78% |
| yolo12n | 2.59 | 3.74 | 85.7% | 1.14% (14) | 13.16% (8 blocks) | NMS | yes | 14 | 26.9% | 4.87% |
| yolo26n | 2.41 | 2.74 | 97.3% | 0.49% (8) | 2.24% (2 blocks) | end-to-end top-k | no | 32 | 51.4% | 6.93% |
| yolov5su | 9.14 | 12.00 | 100.0% | 0.00% (0) | 0.00% (0 blocks) | NMS | yes | 32 | 41.4% | 5.46% |
| yolov8s | 11.16 | 14.30 | 100.0% | 0.00% (0) | 0.00% (0 blocks) | NMS | yes | 26 | 43.0% | 4.59% |
| yolov9s | 7.20 | 13.45 | 100.0% | 0.00% (0) | 0.00% (0 blocks) | NMS | yes | 6 | 10.1% | 2.16% |
| yolov10s | 7.25 | 10.85 | 98.9% | 0.49% (16) | 0.57% (1 blocks) | end-to-end top-k | yes | 14 | 30.7% | 5.47% |
| yolo11s | 9.44 | 10.79 | 99.2% | 0.22% (7) | 0.57% (1 blocks) | NMS | yes | 32 | 51.4% | 6.85% |
| yolo12s | 9.26 | 11.67 | 90.9% | 0.71% (14) | 8.42% (8 blocks) | NMS | yes | 14 | 33.8% | 6.09% |
| yolo26s | 9.50 | 10.47 | 98.6% | 0.23% (8) | 1.17% (2 blocks) | end-to-end top-k | no | 32 | 53.0% | 7.07% |
| yolov5mu | 25.09 | 32.10 | 100.0% | 0.00% (0) | 0.00% (0 blocks) | NMS | yes | 48 | 46.9% | 4.71% |
| yolov8m | 25.89 | 39.47 | 100.0% | 0.00% (0) | 0.00% (0 blocks) | NMS | yes | 41 | 48.9% | 3.83% |
| yolov9m | 20.07 | 38.41 | 100.0% | 0.00% (0) | 0.00% (0 blocks) | NMS | yes | 16 | 12.9% | 2.40% |
| yolov10m | 15.36 | 29.62 | 99.5% | 0.28% (28) | 0.23% (1 blocks) | end-to-end top-k | yes | 20 | 37.1% | 5.10% |
| yolo11m | 20.09 | 34.05 | 99.7% | 0.13% (7) | 0.18% (1 blocks) | NMS | yes | 42 | 57.5% | 6.59% |
| yolo12m | 20.17 | 35.36 | 95.0% | 0.41% (14) | 4.63% (8 blocks) | NMS | yes | 25 | 45.3% | 6.24% |
| yolo26m | 20.41 | 34.21 | 99.5% | 0.13% (8) | 0.36% (2 blocks) | end-to-end top-k | no | 42 | 57.2% | 6.55% |

Every activation is a SiLU. Dense convolutions hold 85.7-100% of the multiply-adds; YOLO12's eight area-attention
blocks hold 13% of YOLO12n's. YOLOv10 and YOLO26 select their detections inside the network (end-to-end top-k);
the other five generations output all 8,400 candidates for NMS. All but YOLO26 decode boxes with DFL.

## Setup

- **Machine.** Intel Core Ultra 7 270K Plus (8 P-cores, 16 E-cores, AVX-VNNI, no AVX-512), Windows 11. A
  llama-server inside WSL, not ours, bursts to 11-17 cores; every timing step waited for the outside load to stay
  below 2 cores for a minute, and the records keep the load measured during each run (median
  0.5 cores at 1 thread, 0.6 at 8).
- **Graphs.** Each checkpoint exported once by Ultralytics to ONNX (`export_onnx.py`; 640x640, batch 1, nms=False).
  FPQ compiles the same PyTorch module through torch.export.
- **Engines.** ONNX Runtime 1.32 and OpenVINO 2026.5.1, fp32 and static int8; PyTorch 2.15 eager (fp32); our
  compiler in fp32; FPQ int8. FPQ builds: GPTQ codes from 32 COCO128 images, int8 attention, row windows; the m
  builds also enable carry-sparse Winograd, which takes only layer shapes measured faster on YOLO26 (12 in YOLO11m, 10 in YOLO12m and 13 in YOLO26m;
  none in YOLOv5mu, YOLOv8m, YOLOv9m and YOLOv10m).
- **Static int8 recipes.** ONNX Runtime: QDQ, u8 activations, per-channel s8 weights, MinMax
  (`research/ov/ort_int8_fam.py`). OpenVINO: NNCF MIXED preset (`research/ov/ov_int8_fam.py`). Both calibrate on the
  128 letterboxed COCO128 images and keep every Sigmoid, the Detect head's own ops and its DFL in float, following
  Ultralytics' OpenVINO int8 export.
- **Control.** `research/ov/ort_int8_gptq.py`: ONNX Runtime's recipe with each convolution's weights fixed to FPQ's
  int8 codes and per-channel scales (all weights reproduced exactly); only the activation scales differ from FPQ.
- **Accuracy.** COCO val2017, 5,000 images, Ultralytics' validator (square 640, conf 0.001, IoU 0.7, max_det 300);
  every engine runs inside the same validator. ONNX Runtime fp32 is the reference.
- **Timing.** `yfam_sweep.py` -> `run_bench.py` -> `research/tasks/bench.py`: one process per model and thread count
  runs the seven engines interleaved, 8 rounds of about 1.5 s per engine, rotated order; medians. One thread pinned
  to a P-core; eight threads on the eight P-cores. Input: one letterboxed COCO image.

## Accuracy

| Model | documented | fp32 (ORT) | FPQ int8 - fp32 | ORT int8 - fp32 | OV int8 - fp32 | ORT int8 + GPTQ weights - fp32 |
|---|---|---|---|---|---|---|
| yolov5nu | 34.3 | 34.28 | -0.03 | -0.77 | -0.17 | -0.62 |
| yolov8n | 37.3 | 37.34 | -0.07 | -1.22 | -0.23 | -1.04 |
| yolov9t | 38.3 | 38.01 | -0.01 | -0.82 | -0.36 | -0.85 |
| yolov10n | 38.5 | 38.40 | -0.04 | -1.77 | -0.49 | -1.65 |
| yolo11n | 39.5 | 39.31 | -0.00 | -1.15 | -0.16 | -1.19 |
| yolo12n | 40.6 | 40.73 | +0.01 | -1.62 | -0.28 | -1.73 |
| yolo26n | 40.1 | 40.28 | -0.10 | -2.94 | -0.95 | -2.69 |
| yolov5su | 43.0 | 42.90 | +0.02 | -0.93 | -0.14 | -0.78 |
| yolov8s | 44.9 | 44.99 | -0.03 | -0.74 | -0.14 | -0.76 |
| yolov9s | 46.8 | 46.40 | -0.02 | -0.75 | -0.50 | -0.61 |
| yolov10s | 46.3 | 46.04 | -0.03 | -0.66 | -0.66 | -0.68 |
| yolo11s | 47.0 | 46.64 | -0.01 | -0.92 | -0.20 | -0.87 |
| yolo12s | 48.0 | 47.70 | -0.00 | -0.93 | -0.33 | -0.69 |
| yolo26s | 47.8 | 47.73 | -0.08 | -2.69 | -1.37 | -2.47 |
| yolov5mu | 49.0 | 48.91 | -0.05 | -0.58 | -0.25 | -0.53 |
| yolov8m | 50.2 | 50.25 | -0.04 | -0.40 | -0.24 | -0.51 |
| yolov9m | 51.4 | 51.33 | -0.01 | -0.64 | -0.40 | -0.78 |
| yolov10m | 51.1 | 50.86 | -0.03 | -0.79 | -1.23 | -0.64 |
| yolo11m | 51.5 | 51.32 | -0.01 | -0.84 | -0.43 | -0.76 |
| yolo12m | 52.5 | 52.31 | +0.02 | -0.53 | -0.27 | -0.48 |
| yolo26m | 52.5 | 52.51 | -0.04 | -2.23 | -1.29 | -1.87 |

Mean change per generation (points): YOLOv5u: FPQ -0.02, ORT -0.76, OV -0.18, ORT+GPTQ -0.64; YOLOv8: FPQ -0.05, ORT -0.79, OV -0.21, ORT+GPTQ -0.77; YOLOv9: FPQ -0.01, ORT -0.74, OV -0.42, ORT+GPTQ -0.75; YOLOv10: FPQ -0.03, ORT -1.07, OV -0.79, ORT+GPTQ -0.99; YOLO11: FPQ -0.01, ORT -0.97, OV -0.26, ORT+GPTQ -0.94; YOLO12: FPQ +0.01, ORT -1.02, OV -0.29, ORT+GPTQ -0.97; YOLO26: FPQ -0.07, ORT -2.62, OV -1.20, ORT+GPTQ -2.34

- q8: 21 models, change -0.10 to +0.02, mean -0.026
- ortq: 21 models, change -2.94 to -0.40, mean -1.139
- ovq: 21 models, change -1.37 to -0.14, mean -0.481
- ortg: 21 models, change -2.69 to -0.48, mean -1.057

- FPQ: 18 of the 21 changes are at most 0.05 points; the largest loss is YOLO26n's.
- OpenVINO loses more than FPQ on 21 of 21 models, ONNX Runtime on 21,
  the control on 7.
- Our fp32 scores lie -0.40 to +0.18 points from the documented values (square inputs here).

## Latency

| Model | PyTorch eager | ORT fp32 | OV fp32 | ours fp32 | ORT int8 | OV int8 | FPQ int8 | FPQ vs ORT int8 | FPQ vs OV int8 | FPQ vs ORT fp32 |
|---|---|---|---|---|---|---|---|---|---|---|
| yolov5nu | 72.55 | 57.11 | 58.46 | 35.82 | 27.50 | 22.85 | 17.91 | 1.54x | 1.28x | 3.19x |
| yolov8n | 80.48 | 65.67 | 65.89 | 38.13 | 26.98 | 24.57 | 18.80 | 1.44x | 1.31x | 3.49x |
| yolov9t | 88.70 | 66.49 | 65.15 | 37.32 | 35.07 | 28.24 | 20.99 | 1.67x | 1.35x | 3.17x |
| yolov10n | 71.50 | 55.84 | 55.08 | 36.47 | 27.44 | 24.17 | 16.33 | 1.68x | 1.48x | 3.42x |
| yolo11n | 69.38 | 53.64 | 53.12 | 39.03 | 26.17 | 23.07 | 15.88 | 1.65x | 1.45x | 3.38x |
| yolo12n | 78.54 | 63.60 | 64.04 | 50.46 | 42.88 | 37.74 | 23.92 | 1.79x | 1.58x | 2.66x |
| yolo26n | 64.52 | 46.50 | 45.98 | 36.91 | 23.97 | 21.36 | 13.56 | 1.77x | 1.57x | 3.43x |
| yolov5su | 202.2 | 163.1 | 169.6 | 110.1 | 57.99 | 56.65 | 48.05 | 1.21x | 1.18x | 3.39x |
| yolov8s | 241.3 | 197.5 | 201.4 | 123.1 | 63.71 | 63.97 | 54.61 | 1.17x | 1.17x | 3.62x |
| yolov9s | 243.6 | 192.0 | 195.7 | 111.5 | 77.19 | 69.33 | 56.66 | 1.36x | 1.22x | 3.39x |
| yolov10s | 204.0 | 160.2 | 160.8 | 112.1 | 58.97 | 57.98 | 45.16 | 1.31x | 1.28x | 3.55x |
| yolo11s | 205.7 | 158.6 | 160.9 | 126.8 | 56.51 | 56.71 | 43.85 | 1.29x | 1.29x | 3.62x |
| yolo12s | 228.6 | 178.8 | 182.1 | 151.6 | 89.57 | 87.11 | 61.65 | 1.45x | 1.41x | 2.90x |
| yolo26s | 206.6 | 154.3 | 157.3 | 127.9 | 56.03 | 56.91 | 42.39 | 1.32x | 1.34x | 3.64x |
| yolov5mu | 516.0 | 425.4 | 451.7 | 284.3 | 130.4 | 137.8 | 121.7 | 1.07x | 1.13x | 3.50x |
| yolov8m | 631.2 | 530.9 | 552.9 | 297.9 | 152.6 | 162.2 | 144.4 | 1.06x | 1.12x | 3.68x |
| yolov9m | 671.7 | 536.0 | 551.1 | 319.7 | 184.1 | 173.3 | 148.5 | 1.24x | 1.17x | 3.61x |
| yolov10m | 502.3 | 413.9 | 427.4 | 263.8 | 129.9 | 137.2 | 112.9 | 1.15x | 1.21x | 3.66x |
| yolo11m | 590.6 | 475.5 | 494.7 | 406.0 | 146.1 | 153.5 | 120.1 | 1.22x | 1.28x | 3.96x |
| yolo12m | 632.8 | 507.9 | 533.3 | 442.9 | 202.0 | 207.7 | 155.1 | 1.30x | 1.34x | 3.27x |
| yolo26m | 591.4 | 476.6 | 498.1 | 399.1 | 146.6 | 155.1 | 119.1 | 1.23x | 1.30x | 4.00x |
| geomean n |  |  |  |  |  |  |  | 1.64x | 1.43x | 3.24x |
| geomean s |  |  |  |  |  |  |  | 1.30x | 1.27x | 3.43x |
| geomean m |  |  |  |  |  |  |  | 1.18x | 1.22x | 3.66x |

Foreign CPU load during the timed blocks, 1 thread(s): median 0.54 cores, max 1.60.

| Model | PyTorch eager | ORT fp32 | OV fp32 | ours fp32 | ORT int8 | OV int8 | FPQ int8 | FPQ vs ORT int8 | FPQ vs OV int8 | FPQ vs ORT fp32 |
|---|---|---|---|---|---|---|---|---|---|---|
| yolov5nu | 16.36 | 10.46 | 8.97 | 5.79 | 7.90 | 4.20 | 2.50 | 3.16x | 1.68x | 4.19x |
| yolov8n | 16.95 | 12.30 | 10.20 | 6.41 | 7.90 | 4.52 | 2.62 | 3.02x | 1.72x | 4.70x |
| yolov9t | 26.32 | 14.08 | 10.68 | 7.08 | 11.44 | 5.86 | 3.02 | 3.79x | 1.94x | 4.66x |
| yolov10n | 17.74 | 12.12 | 8.60 | 5.81 | 9.57 | 4.48 | 2.38 | 4.02x | 1.88x | 5.10x |
| yolo11n | 17.72 | 10.97 | 8.74 | 6.15 | 8.47 | 4.51 | 2.30 | 3.68x | 1.96x | 4.76x |
| yolo12n | 22.40 | 13.59 | 10.82 | 8.04 | 14.67 | 7.20 | 3.87 | 3.79x | 1.86x | 3.51x |
| yolo26n | 18.70 | 10.04 | 7.65 | 5.85 | 8.36 | 4.13 | 2.03 | 4.12x | 2.04x | 4.96x |
| yolov5su | 34.10 | 24.44 | 24.53 | 16.46 | 12.99 | 8.71 | 6.79 | 1.91x | 1.28x | 3.60x |
| yolov8s | 38.27 | 29.85 | 28.97 | 18.87 | 14.32 | 9.82 | 7.79 | 1.84x | 1.26x | 3.83x |
| yolov9s | 49.31 | 32.00 | 28.65 | 18.66 | 18.81 | 11.95 | 7.88 | 2.39x | 1.52x | 4.06x |
| yolov10s | 36.59 | 26.11 | 23.57 | 16.88 | 15.07 | 9.00 | 6.42 | 2.35x | 1.40x | 4.07x |
| yolo11s | 36.75 | 25.74 | 23.89 | 18.75 | 14.30 | 9.14 | 6.61 | 2.16x | 1.38x | 3.89x |
| yolo12s | 42.82 | 29.59 | 27.38 | 22.34 | 24.32 | 14.10 | 9.36 | 2.60x | 1.51x | 3.16x |
| yolo26s | 38.96 | 25.48 | 23.40 | 19.14 | 14.56 | 9.08 | 6.37 | 2.29x | 1.43x | 4.00x |
| yolov5mu | 78.22 | 61.72 | 62.77 | 41.34 | 24.82 | 20.13 | 17.53 | 1.42x | 1.15x | 3.52x |
| yolov8m | 93.75 | 77.93 | 76.53 | 45.05 | 28.90 | 23.58 | 20.59 | 1.40x | 1.15x | 3.78x |
| yolov9m | 118.9 | 81.79 | 77.10 | 48.22 | 37.93 | 26.11 | 20.85 | 1.82x | 1.25x | 3.92x |
| yolov10m | 80.90 | 64.10 | 59.40 | 38.88 | 27.49 | 20.23 | 15.81 | 1.74x | 1.28x | 4.05x |
| yolo11m | 93.38 | 71.04 | 69.68 | 55.26 | 29.18 | 22.57 | 17.91 | 1.63x | 1.26x | 3.97x |
| yolo12m | 104.1 | 77.09 | 75.12 | 63.18 | 44.19 | 31.54 | 23.49 | 1.88x | 1.34x | 3.28x |
| yolo26m | 95.26 | 70.57 | 69.75 | 55.23 | 29.17 | 22.45 | 17.85 | 1.63x | 1.26x | 3.95x |
| geomean n |  |  |  |  |  |  |  | 3.63x | 1.87x | 4.52x |
| geomean s |  |  |  |  |  |  |  | 2.20x | 1.39x | 3.79x |
| geomean m |  |  |  |  |  |  |  | 1.64x | 1.24x | 3.77x |

Foreign CPU load during the timed blocks, 8 thread(s): median 0.63 cores, max 1.51.

- FPQ int8 takes 13.6-23.9 ms (n), 42.4-61.7 ms (s) and
  112.9-155.1 ms (m) at one thread; 2.03-3.87,
  6.37-9.36 and 15.8-23.5 ms at eight.
- The static int8 flows gain 1.48-3.48x (ONNX Runtime) and
  1.70-3.41x (OpenVINO) over their own fp32 at one thread.
- The smallest FPQ margin over ONNX Runtime fp32 is on YOLO12n at one thread and
  YOLO12s at eight.

## Where the time goes

At the measured int8 peak of one P-core (about 333 G multiply-accumulates per second), the dense multiply-adds of
the seven n models after the graph rewrites (2.6-4.3 G) take at least
7.8-12.9 ms; FPQ takes 1.46-2.52 times that. In the one-thread profiles
of the n models, int8 convolutions take 88-95% of the time on six of the
seven and 62% on YOLO12n, whose attention takes 27% (at most
3.4% in the others). The fp32 depthwise convolutions take at most 7%
(YOLO12n). Every groups=1 convolution except the DFL's fixed 1x1 runs an int8 kernel (direct or
Winograd) in all 21 builds; depthwise convolutions run in fp32.

## Letterbox band reuse

| Model | exact (band_check) | eligible | skipped | 1 thread A -> B | 8 threads A -> B |
|---|---|---|---|---|---|
| yolov5nu | ALL OK | 34.4% | 4.74% | 17.93 -> 16.90 (-5.7%) | 2.56 -> 2.46 (-4.0%) |
| yolov8n | ALL OK | 35.5% | 3.85% | 18.77 -> 17.91 (-4.6%) | 2.68 -> 2.59 (-3.3%) |
| yolov9t | ALL OK | 8.8% | 1.88% | 20.95 -> 20.46 (-2.3%) | 3.08 -> 3.04 (-1.3%) |
| yolov10n | ALL OK | 25.2% | 4.52% | 16.32 -> 15.50 (-5.0%) | 2.45 -> 2.38 (-2.7%) |
| yolo11n | ALL OK | 42.9% | 5.78% | 15.89 -> 14.97 (-5.8%) | 2.38 -> 2.27 (-4.6%) |
| yolo12n | ALL OK | 26.9% | 4.87% | 23.85 -> 23.05 (-3.3%) | 3.90 -> 3.81 (-2.4%) |
| yolo26n | ALL OK | 51.4% | 6.93% | 13.48 -> 12.49 (-7.4%) | 2.09 -> 1.99 (-4.8%) |
| yolov5su | ALL OK | 41.4% | 5.46% | 47.93 -> 45.15 (-5.8%) | 6.83 -> 6.55 (-4.1%) |
| yolov8s | ALL OK | 43.0% | 4.59% | 54.00 -> 51.38 (-4.9%) | 7.84 -> 7.54 (-3.9%) |
| yolov9s | ALL OK | 10.1% | 2.16% | 56.43 -> 54.86 (-2.8%) | 7.96 -> 7.73 (-3.0%) |
| yolov10s | ALL OK | 30.7% | 5.47% | 44.91 -> 42.53 (-5.3%) | 6.45 -> 6.17 (-4.4%) |
| yolo11s | ALL OK | 51.4% | 6.85% | 43.72 -> 40.69 (-6.9%) | 6.56 -> 6.22 (-5.1%) |
| yolo12s | ALL OK | 33.8% | 6.09% | 61.38 -> 58.18 (-5.2%) | 9.32 -> 8.98 (-3.7%) |
| yolo26s | ALL OK | 53.0% | 7.07% | 42.30 -> 39.16 (-7.4%) | 6.38 -> 6.08 (-4.8%) |
| yolov5mu | ALL OK | 46.9% | 4.71% | 120.82 -> 114.91 (-4.9%) | 17.46 -> 16.80 (-3.8%) |
| yolov8m | ALL OK | 48.9% | 3.83% | 144.11 -> 137.36 (-4.7%) | 20.44 -> 19.83 (-3.0%) |
| yolov9m | ALL OK | 12.9% | 2.40% | 147.95 -> 144.13 (-2.6%) | 20.72 -> 20.47 (-1.2%) |
| yolov10m | ALL OK | 37.1% | 5.10% | 112.69 -> 106.71 (-5.3%) | 15.76 -> 15.23 (-3.4%) |
| yolo11m | ALL OK | 57.5% | 6.59% | 119.76 -> 112.00 (-6.5%) | 17.92 -> 16.97 (-5.3%) |
| yolo12m | ALL OK | 45.3% | 6.24% | 155.22 -> 147.25 (-5.1%) | 23.37 -> 22.40 (-4.2%) |
| yolo26m | ALL OK | 57.2% | 6.55% | 118.98 -> 111.22 (-6.5%) | 17.70 -> 16.79 (-5.1%) |

The reuse plan runs from the stem to the first operator that is not a convolution of the plan: SPPF's max pool in
YOLOv5u, YOLOv8, YOLO11 and YOLO26, the first average pool in YOLOv9, the first depthwise downsampling (SCDown) in
YOLOv10 and the first attention block in YOLO12. Of the 100 images, 75 have pad rows (193 of 640 on
average among them); the others are portrait or square, and their padding lies in columns.

## NMS

Ultralytics' `non_max_suppression` on one pinned P-core, on the FPQ library's raw outputs for 100 letterboxed
images, each image's time the minimum of five runs: 0.38-0.48 ms per image with the predictor's settings (conf 0.25,
35-61 candidates), up to 2.6% of FPQ's one-thread time
(YOLO11n); 5.1-14.0 ms with the validator's (conf 0.001, multi-label,
339-559 candidates), 3-78% of FPQ's time,
most on the n models (45-78%). YOLOv10 and YOLO26 need none. Other processes
kept a median of 1.9-2.6 busy cores during these runs,
more than during the latency runs; such load can only lengthen the NMS times.

## Certificates

One Lean module per detector (`proofs/Proofs/Cert/`): YOLO26's from its final builds, the others' from their
family builds (`yfam_cert.py`). Across the 21 modules: 51-180 consumers and
4,656-18,704 output channels per model; the largest bias error is
1.42\times10^{-6} (YOLOv9s), and |b_s| <= 43. `lake build` checks all of them; the
development has 229 declarations (187 hand-written, 42 in certificates) in
38 modules.

## Which accelerations apply

From the compiler's log of each family build (`yfam_passes.py`):
- **Row windows** and the **upsample commute** apply to every generation (the commute needs a single reader of the
  concatenation, so it does not fire in YOLOv5u's C3 blocks).
- **int8 attention** applies to the four generations with attention: one block each in YOLOv10 and YOLO11, two in
  YOLO26, eight in YOLO12.
- **Carry-sparse Winograd** (m builds): 12 in YOLO11m, 10 in YOLO12m and 13 in YOLO26m; none in YOLOv5mu, YOLOv8m, YOLOv9m and YOLOv10m, whose shapes were never measured.
- **The transposed twin and the sparse box head** apply only to YOLO26: YOLO12's area attention is not square, and
  the sparse head needs an in-graph top-k without DFL.

## Code

- New: `research/families/yfam_*.py` (pipeline, census, passes, band, cert, sweep, nms, summary, tex),
  `research/ov/ort_int8_fam.py`, `ov_int8_fam.py`, `ort_int8_gptq.py`, `research/eval/ov_val_worker.py`.
- Changed: `research/families/build.py` (`--band`), `run_map.py` (engines `ortq`, `ortg`, `ovq`; console encoding),
  `research/eval/task_val.py` (`--engine ortq|ov --q-model`), `research/tasks/bench.py` (engines `ortq`, `ovq`),
  `research/families/download_weights.py` (the m checkpoints), `proofs/Proofs.lean` (18 certificate modules).

## Problems met

- **A scoring run died on the console encoding.** `fam_yolo11n_ovq` failed with a UnicodeEncodeError when a child's
  output held characters the Windows console code page lacks; `run_map.py` now replaces them, and the run was
  repeated.
- **Winograd's shape table covers only YOLO26's shapes.** The selection rule takes a layer only if its exact shape
  was measured faster on YOLO26m or YOLO26s, so the m builds of YOLOv5mu, YOLOv8m, YOLOv9m and YOLOv10m run every layer directly. Measuring
  their shapes is open.
- **Shared machine.** The llama-server inside WSL is not ours; timing waited for quiet periods, and every record
  keeps the outside load measured during its runs.

## Reproduce

`docs/GUIDE.md`, section 11 in the release, lists the commands; `research/families/yfam_summary.py` rebuilds the
tables above and `research/families/yfam_tex.py` the paper's tables and numbers.
