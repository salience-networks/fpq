Accuracy sweep: ONNX Runtime fp32 (the official export) vs FPQ int8 (our engine), same Ultralytics validator, same preprocessing and settings for both engines. Delta = int8 - fp32.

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

