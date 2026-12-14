## Builds

| Build | int8 layers | compile s | max abs diff vs PyTorch (bus.jpg / COCO image) | max abs ref |
|---|---|---|---|---|
| convnext_tiny_f32 | 0 | 5.0 | 3.93e-06 | 7.62 |
| convnext_tiny_q8 | 99 | 107.8 | 0.0802 | 7.62 |
| convnext_tiny_q8_gelu | 99 | 127.7 | 0.0696 | 7.62 |
| efficientnet_b0_f32 | 0 | 2.8 | 7.15e-06 | 8.47 |
| efficientnet_b0_q8 | 104 | 120.9 | 0.132 | 8.47 |
| mobilenet_v2_f32 | 0 | 2.4 | 7.75e-06 | 7.26 |
| mobilenet_v2_q8 | 50 | 73.4 | 0.102 | 7.26 |
| mobilenet_v3_large_f32 | 0 | 2.9 | 6.32e-06 | 8.63 |
| mobilenet_v3_large_q8 | 69 | 89.7 | 0.166 | 8.63 |
| resnet18_f32 | 0 | 3.2 | 1.59e-05 | 13.4 |
| resnet18_q8 | 20 | 42.0 | 0.125 | 13.4 |
| resnet50_f32 | 0 | 4.7 | 7.15e-06 | 6.03 |
| resnet50_q8 | 83 | 160.2 | 0.109 | 6.03 |
| yolo11n_f32 | 0 | 3.5 | 0.00146 | 637 |
| yolo11n_q8 | 84 | 63.7 | 44.4 | 637 |
| yolo11s_f32 | 0 | 6.0 | 0.0023 | 637 |
| yolo11s_q8 | 84 | 86.0 | 37.8 | 637 |
| yolo12n_f32 | 0 | 3.8 | 0.00185 | 637 |
| yolo12n_q8 | 109 | 104.7 | 33.5 | 637 |
| yolo12s_f32 | 0 | 5.4 | 0.00174 | 641 |
| yolo12s_q8 | 117 | 128.1 | 47.2 | 641 |
| yolov10n_f32 | 0 | 4.0 | 0.000488 | 641 |
| yolov10n_q8 | 73 | 62.1 | 634 | 641 |
| yolov10s_f32 | 0 | 5.2 | 114 | 650 |
| yolov10s_q8 | 73 | 90.5 | 635 | 650 |
| yolov5nu_f32 | 0 | 3.6 | 0.00507 | 637 |
| yolov5nu_q8 | 75 | 50.7 | 70.6 | 637 |
| yolov5su_f32 | 0 | 5.1 | 0.00259 | 637 |
| yolov5su_q8 | 75 | 72.1 | 47.7 | 637 |
| yolov8n_f32 | 0 | 3.1 | 0.00223 | 637 |
| yolov8n_q8 | 67 | 42.9 | 63.7 | 637 |
| yolov8s_f32 | 0 | 6.2 | 0.00183 | 640 |
| yolov8s_q8 | 67 | 78.4 | 18 | 640 |
| yolov9s_f32 | 0 | 5.0 | 0.00494 | 640 |
| yolov9s_q8 | 189 | 102.0 | 98.4 | 640 |
| yolov9t_f32 | 0 | 2.9 | 0.0022 | 637 |
| yolov9t_q8 | 189 | 81.3 | 29.7 | 637 |

## COCO val2017 (5000 images, square 640 letterbox, Ultralytics validator)

| Model | official mAP50-95 | fp32 ORT mAP50-95 | int8 mAP50-95 | int8 - fp32 (points) | fp32 mAP50 | int8 mAP50 |
|---|---|---|---|---|---|---|
| yolov5nu | 34.3 | 0.3428 | 0.3424 | -0.03 | 0.4959 | 0.4952 |
| yolov8n | 37.3 | 0.3734 | 0.3727 | -0.07 | 0.5253 | 0.5248 |
| yolov9t | 38.3 | 0.3801 | 0.3801 | -0.01 | 0.5276 | 0.5280 |
| yolov10n | 38.5 | 0.3840 | 0.3836 | -0.04 | 0.5351 | 0.5348 |
| yolo11n | 39.5 | 0.3931 | 0.3931 | -0.00 | 0.5512 | 0.5514 |
| yolo12n | 40.6 | 0.4073 | 0.4074 | +0.01 | 0.5664 | 0.5660 |
| yolov5su | 43.0 | 0.4290 | 0.4292 | +0.02 | 0.5961 | 0.5962 |
| yolov8s | 44.9 | 0.4499 | 0.4496 | -0.03 | 0.6168 | 0.6167 |
| yolov9s | 46.8 | 0.4640 | 0.4638 | -0.02 | 0.6256 | 0.6251 |
| yolov10s | 46.3 | 0.4604 | 0.4601 | -0.03 | 0.6285 | 0.6280 |
| yolo11s | 47.0 | 0.4664 | 0.4663 | -0.01 | 0.6349 | 0.6352 |
| yolo12s | 48.0 | 0.4770 | 0.4769 | -0.00 | 0.6446 | 0.6450 |

## ImageNetV2 MatchedFrequency (10,000 images; official numbers are ImageNet-1K val)

| Model | weights | official top-1 / top-5 | fp32 ORT top-1 / top-5 | ours fp32 top-1 | int8 top-1 / top-5 | int8 - fp32 top-1 (points) |
|---|---|---|---|---|---|---|
| resnet18 | IMAGENET1K_V1 | 69.76 / 89.08 | 57.28 / 79.89 | 57.28 | 57.27 / 79.91 | -0.01 |
| resnet18 (q8_flat) | IMAGENET1K_V1 | 69.76 / 89.08 | 57.28 / 79.89 | 57.28 | 57.33 / 79.89 | +0.05 |
| resnet50 | IMAGENET1K_V2 | 80.86 / 95.43 | 69.89 / 88.86 | 69.89 | 69.80 / 88.78 | -0.09 |
| resnet50 (q8_flat) | IMAGENET1K_V2 | 80.86 / 95.43 | 69.89 / 88.86 | 69.89 | 69.86 / 88.76 | -0.03 |
| resnet50 (q8_taps) | IMAGENET1K_V2 | 80.86 / 95.43 | 69.89 / 88.86 | 69.89 | 69.76 / 88.80 | -0.13 |
| mobilenet_v2 | IMAGENET1K_V2 | 72.15 / 90.82 | 59.67 / 81.96 | 59.67 | 59.55 / 81.83 | -0.12 |
| mobilenet_v3_large | IMAGENET1K_V2 | 75.27 / 92.57 | 62.10 / 84.23 | 62.10 | 61.90 / 84.06 | -0.20 |
| efficientnet_b0 | IMAGENET1K_V1 | 77.69 / 93.53 | 66.05 / 86.08 | 66.05 | 65.93 / 86.12 | -0.12 |
| convnext_tiny | IMAGENET1K_V1 | 82.52 / 96.15 | 71.44 / 89.89 | 71.44 | 71.45 / 89.90 | +0.01 |
| convnext_tiny (q8_gelu) | IMAGENET1K_V1 | 82.52 / 96.15 | 71.44 / 89.89 | 71.44 | 71.57 / 89.90 | +0.13 |

## Latency (median ms, batch 1)

Medians over the quiet rounds for 26 of 36 model / thread-count pairs (at least half of their 8 rounds quiet), over all rounds for the rest: convnext_tiny 8T, resnet18 1T, yolo11n 8T, yolo11s 8T, yolo12s 8T, yolov10s 8T, yolov5nu 1T, yolov8n 8T, yolov8s 8T, yolov9s 8T.
Runs: 20261213T203027, 20261213T204040, 20261213T205507. 1 thread pinned to P-core 10; 8 threads pinned to the P-cores.
Foreign CPU load, 1 thread(s): median 0.5 cores, max 2.2.
Foreign CPU load, 8 thread(s): median 0.7 cores, max 2.3.

### 1 thread

| Model | PyTorch | ONNX Runtime | OpenVINO | ours fp32 | ours int8 | int8 vs ORT | int8 vs OpenVINO | int8 vs PyTorch | int8 vs ours fp32 |
|---|---|---|---|---|---|---|---|---|---|
| yolov5nu | 72.2 | 57.1 | 58.5 | 35.9 | 18.1 | 3.15x | 3.23x | 3.98x | 1.98x |
| yolov8n | 80.6 | 66.2 | 66.1 | 40.3 | 18.9 | 3.50x | 3.49x | 4.26x | 2.13x |
| yolov9t | 88.6 | 66.2 | 65.2 | 37.4 | 21.0 | 3.15x | 3.11x | 4.22x | 1.78x |
| yolov10n | 71.3 | 55.9 | 55.0 | 36.3 | 16.3 | 3.42x | 3.37x | 4.36x | 2.23x |
| yolo11n | 69.3 | 53.8 | 53.2 | 39.1 | 15.9 | 3.38x | 3.35x | 4.36x | 2.46x |
| yolo12n | 78.8 | 63.6 | 64.2 | 50.7 | 24.0 | 2.65x | 2.67x | 3.28x | 2.11x |
| yolov5su | 201.6 | 163.3 | 169.7 | 109.8 | 48.1 | 3.40x | 3.53x | 4.19x | 2.28x |
| yolov8s | 238.4 | 197.5 | 201.2 | 122.6 | 54.1 | 3.65x | 3.72x | 4.40x | 2.26x |
| yolov9s | 243.1 | 192.1 | 195.6 | 111.5 | 56.7 | 3.39x | 3.45x | 4.29x | 1.96x |
| yolov10s | 202.8 | 159.7 | 160.6 | 111.9 | 44.9 | 3.56x | 3.58x | 4.52x | 2.50x |
| yolo11s | 204.7 | 159.1 | 162.1 | 126.8 | 43.9 | 3.62x | 3.69x | 4.66x | 2.88x |
| yolo12s | 230.1 | 178.7 | 182.6 | 151.5 | 62.0 | 2.88x | 2.94x | 3.71x | 2.44x |
| resnet18 | 33.1 | 23.2 | 23.4 | 18.5 | 8.55 | 2.71x | 2.74x | 3.87x | 2.16x |
| resnet50 | 71.3 | 52.9 | 53.9 | 50.9 | 18.1 | 2.92x | 2.98x | 3.95x | 2.82x |
| mobilenet_v2 | 7.76 | 4.70 | 4.64 | 5.09 | 2.63 | 1.78x | 1.76x | 2.95x | 1.93x |
| mobilenet_v3_large | 6.53 | 4.05 | 3.87 | 4.27 | 2.37 | 1.71x | 1.64x | 2.76x | 1.80x |
| efficientnet_b0 | 12.8 | 8.90 | 8.76 | 8.67 | 4.75 | 1.87x | 1.84x | 2.70x | 1.82x |
| convnext_tiny | 74.5 | 71.4 | 72.7 | 72.0 | 29.5 | 2.42x | 2.46x | 2.53x | 2.44x |

### 8 threads

| Model | PyTorch | ONNX Runtime | OpenVINO | ours fp32 | ours int8 | int8 vs ORT | int8 vs OpenVINO | int8 vs PyTorch | int8 vs ours fp32 |
|---|---|---|---|---|---|---|---|---|---|
| yolov5nu | 16.3 | 10.4 | 9.04 | 5.76 | 2.50 | 4.17x | 3.61x | 6.52x | 2.30x |
| yolov8n | 16.8 | 12.3 | 10.3 | 6.40 | 2.62 | 4.70x | 3.93x | 6.41x | 2.44x |
| yolov9t | 26.3 | 14.1 | 10.7 | 7.09 | 3.02 | 4.68x | 3.55x | 8.72x | 2.35x |
| yolov10n | 17.7 | 12.1 | 8.62 | 5.81 | 2.38 | 5.08x | 3.63x | 7.43x | 2.44x |
| yolo11n | 18.0 | 11.0 | 8.82 | 6.17 | 2.32 | 4.73x | 3.81x | 7.78x | 2.66x |
| yolo12n | 22.4 | 13.6 | 10.7 | 8.02 | 3.88 | 3.51x | 2.77x | 5.78x | 2.07x |
| yolov5su | 33.7 | 24.6 | 24.9 | 16.5 | 6.83 | 3.60x | 3.64x | 4.94x | 2.42x |
| yolov8s | 38.6 | 29.8 | 29.1 | 18.9 | 7.81 | 3.82x | 3.72x | 4.94x | 2.42x |
| yolov9s | 49.3 | 32.1 | 29.0 | 18.7 | 7.89 | 4.07x | 3.68x | 6.25x | 2.37x |
| yolov10s | 36.4 | 26.1 | 23.5 | 16.6 | 6.48 | 4.03x | 3.62x | 5.61x | 2.57x |
| yolo11s | 36.6 | 25.8 | 24.1 | 18.8 | 6.54 | 3.95x | 3.68x | 5.59x | 2.87x |
| yolo12s | 43.1 | 29.6 | 27.5 | 22.2 | 9.35 | 3.17x | 2.94x | 4.60x | 2.38x |
| resnet18 | 6.27 | 3.62 | 3.45 | 2.98 | 1.28 | 2.82x | 2.69x | 4.88x | 2.32x |
| resnet50 | 15.4 | 8.29 | 8.20 | 7.96 | 4.10 | 2.02x | 2.00x | 3.75x | 1.94x |
| mobilenet_v2 | 4.29 | 0.93 | 0.89 | 0.91 | 0.55 | 1.67x | 1.60x | 7.75x | 1.64x |
| mobilenet_v3_large | 4.32 | 1.10 | 0.97 | 0.89 | 0.65 | 1.70x | 1.49x | 6.65x | 1.37x |
| efficientnet_b0 | 5.80 | 2.35 | 1.75 | 1.71 | 1.19 | 1.98x | 1.47x | 4.88x | 1.44x |
| convnext_tiny | 13.9 | 14.6 | 11.7 | 10.9 | 6.58 | 2.22x | 1.78x | 2.10x | 1.66x |

### int8 speed-up, geometric mean per family

| Family | threads | vs ORT | vs OpenVINO | vs PyTorch | vs ours fp32 |
|---|---|---|---|---|---|
| older YOLO, n | 1 | 3.20x | 3.19x | 4.06x | 2.10x |
| older YOLO, n | 8 | 4.45x | 3.53x | 7.04x | 2.37x |
| older YOLO, s | 1 | 3.40x | 3.47x | 4.28x | 2.37x |
| older YOLO, s | 8 | 3.76x | 3.53x | 5.29x | 2.50x |
| torchvision CNN | 1 | 2.19x | 2.18x | 3.07x | 2.14x |
| torchvision CNN | 8 | 2.04x | 1.80x | 4.62x | 1.70x |

### Quiet rounds (foreign load under 2.5 cores in every block) per model

- 1 thread(s): 65% of rounds quiet on average.
- 8 thread(s): 49% of rounds quiet on average.

### Output check vs ONNX Runtime (max abs difference on the timing input)

| Engine | worst model | max abs |
|---|---|---|
| PyTorch | yolo11n (8 thr) | 0.0308 |
| ONNX Runtime | yolov9t (8 thr) | 0 |
| OpenVINO | yolo11n (8 thr) | 0.0087 |
| ours fp32 | yolo11n (8 thr) | 0.00818 |
| ours int8 | yolov10s (8 thr) | 242 |

## Opt-in variants vs default int8 (interleaved A/B, median ms)

Paired ratio: median over rounds of (variant / default) round medians; quiet rounds when at least half were quiet.

| Model | variant | threads | default | variant | paired ratio variant / default | quiet rounds |
|---|---|---|---|---|---|---|
| efficientnet_b0 | wide two-phase gate | 1 | 4.75 | 4.73 | 0.996 | 7/8 |
| efficientnet_b0 | wide two-phase gate | 8 | 1.18 | 1.18 | 1.000 | 8/8 |
| mobilenet_v3_large | wide two-phase gate | 1 | 2.38 | 2.37 | 0.998 | 7/8 |
| mobilenet_v3_large | wide two-phase gate | 8 | 0.65 | 0.66 | 1.010 | 6/8 |
| resnet18 | wide two-phase gate | 1 | 8.78 | 8.78 | 0.999 | 7/8 |
| resnet18 | wide two-phase gate | 8 | 1.29 | 1.29 | 1.006 | 7/8 |
| resnet50 | wide two-phase gate (K x K body) | 1 | 18.2 | 18.3 | 1.004 | 6/8 |
| resnet50 | wide two-phase gate (K x K body) | 8 | 4.09 | 4.09 | 1.004 | 8/8 |
| yolov8n | wide two-phase gate | 1 | 18.8 | 18.8 | 1.000 | 8/8 |
| yolov8n | wide two-phase gate | 8 | 2.62 | 2.61 | 0.996 | 7/8 |
| convnext_tiny | GELU floor | 1 | 29.6 | 29.3 | 0.991 | 8/8 |
| convnext_tiny | GELU floor | 8 | 6.59 | 6.53 | 0.991 | 6/8 |
| resnet18 | row-crossing K x K tiles | 1 | 8.56 | 7.82 | 0.916 | 6/8 |
| resnet18 | row-crossing K x K tiles | 8 | 1.29 | 1.23 | 0.958 | 5/8 |
| resnet50 | row-crossing K x K tiles | 1 | 18.1 | 16.6 | 0.917 | 5/8 |
| resnet50 | row-crossing K x K tiles | 8 | 4.07 | 4.03 | 0.977 | 6/8 |

## Summary (accuracy: COCO mAP50-95 or ImageNetV2 top-1, fp32 = ONNX Runtime; speed: ours int8)

| Model | fp32 | int8 | change (points) | int8 ms, 1 / 8 threads | vs ONNX Runtime, 1 / 8 | vs OpenVINO, 1 / 8 | vs PyTorch, 1 / 8 |
|---|---|---|---|---|---|---|---|
| yolov5nu | 34.28 | 34.24 | -0.03 | 18.1 / 2.50 | 3.1x / 4.2x | 3.2x / 3.6x | 4.0x / 6.5x |
| yolov8n | 37.34 | 37.27 | -0.07 | 18.9 / 2.62 | 3.5x / 4.7x | 3.5x / 3.9x | 4.3x / 6.4x |
| yolov9t | 38.01 | 38.01 | -0.01 | 21.0 / 3.02 | 3.2x / 4.7x | 3.1x / 3.5x | 4.2x / 8.7x |
| yolov10n | 38.40 | 38.36 | -0.04 | 16.3 / 2.38 | 3.4x / 5.1x | 3.4x / 3.6x | 4.4x / 7.4x |
| yolo11n | 39.31 | 39.31 | -0.00 | 15.9 / 2.32 | 3.4x / 4.7x | 3.3x / 3.8x | 4.4x / 7.8x |
| yolo12n | 40.73 | 40.74 | +0.01 | 24.0 / 3.88 | 2.6x / 3.5x | 2.7x / 2.8x | 3.3x / 5.8x |
| yolov5su | 42.90 | 42.92 | +0.02 | 48.1 / 6.83 | 3.4x / 3.6x | 3.5x / 3.6x | 4.2x / 4.9x |
| yolov8s | 44.99 | 44.96 | -0.03 | 54.1 / 7.81 | 3.6x / 3.8x | 3.7x / 3.7x | 4.4x / 4.9x |
| yolov9s | 46.40 | 46.38 | -0.02 | 56.7 / 7.89 | 3.4x / 4.1x | 3.4x / 3.7x | 4.3x / 6.3x |
| yolov10s | 46.04 | 46.01 | -0.03 | 44.9 / 6.48 | 3.6x / 4.0x | 3.6x / 3.6x | 4.5x / 5.6x |
| yolo11s | 46.64 | 46.63 | -0.01 | 43.9 / 6.54 | 3.6x / 3.9x | 3.7x / 3.7x | 4.7x / 5.6x |
| yolo12s | 47.70 | 47.69 | -0.00 | 62.0 / 9.35 | 2.9x / 3.2x | 2.9x / 2.9x | 3.7x / 4.6x |
| resnet18 | 57.28 | 57.27 | -0.01 | 8.55 / 1.28 | 2.7x / 2.8x | 2.7x / 2.7x | 3.9x / 4.9x |
| resnet50 | 69.89 | 69.80 | -0.09 | 18.1 / 4.10 | 2.9x / 2.0x | 3.0x / 2.0x | 3.9x / 3.7x |
| mobilenet_v2 | 59.67 | 59.55 | -0.12 | 2.63 / 0.55 | 1.8x / 1.7x | 1.8x / 1.6x | 2.9x / 7.7x |
| mobilenet_v3_large | 62.10 | 61.90 | -0.20 | 2.37 / 0.65 | 1.7x / 1.7x | 1.6x / 1.5x | 2.8x / 6.6x |
| efficientnet_b0 | 66.05 | 65.93 | -0.12 | 4.75 / 1.19 | 1.9x / 2.0x | 1.8x / 1.5x | 2.7x / 4.9x |
| convnext_tiny | 71.44 | 71.45 | +0.01 | 29.5 / 6.58 | 2.4x / 2.2x | 2.5x / 1.8x | 2.5x / 2.1x |

