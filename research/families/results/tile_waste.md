| Model | dense conv GMAC | K x K share | wasted slots (% of dense MACs) | worst layers |
|---|---|---|---|---|
WARNING This model has no one-to-one head; using one-to-many outputs.
YOLOv5n summary (fused): 84 layers, 2,649,200 parameters, 0 gradients, 7.7 GFLOPs
| yolov5nu | 3.86 | 81% | 5.5% | 3x3 128->256 @20x20: +20%; 3x3 80->80 @80x80: +5% |
WARNING This model has no one-to-one head; using one-to-many outputs.
YOLOv8n summary (fused): 72 layers, 3,151,904 parameters, 0 gradients, 8.7 GFLOPs
| yolov8n | 4.37 | 81% | 5.8% | 3x3 128->256 @20x20: +20%; 3x3 80->80 @80x80: +5% |
WARNING This model has no one-to-one head; using one-to-many outputs.
YOLOv9t summary (fused): 197 layers, 2,094,000 parameters, 0 gradients, 8.2 GFLOPs
| yolov9t | 4.11 | 83% | 5.1% | 3x3 80->80 @80x80: +5%; 3x3 64->80 @80x80: +5% |
YOLOv10n summary (fused): 101 layers, 2,299,264 parameters, 0 gradients, 6.8 GFLOPs
| yolov10n | 3.33 | 64% | 3.7% | 3x3 128->128 @20x20: +20%; 3x3 128->128 @20x20: +20% |
WARNING This model has no one-to-one head; using one-to-many outputs.
YOLO11n summary (fused): 100 layers, 2,616,248 parameters, 0 gradients, 6.5 GFLOPs
| yolo11n | 3.23 | 64% | 4.7% | 3x3 128->256 @20x20: +20%; 3x3 64->64 @80x80: +5% |
WARNING This model has no one-to-one head; using one-to-many outputs.
YOLOv12n summary (fused): 159 layers, 2,590,824 parameters, 0 gradients, 7.5 GFLOPs
| yolo12n | 3.20 | 61% | 4.2% | 3x3 128->256 @20x20: +20%; 3x3 64->64 @80x80: +5% |
WARNING This model has no one-to-one head; using one-to-many outputs.
YOLOv5s summary (fused): 84 layers, 9,142,496 parameters, 0 gradients, 24.0 GFLOPs
| yolov5su | 12.00 | 78% | 5.6% | 3x3 256->512 @20x20: +20%; 3x3 256->256 @20x20: +20% |
WARNING This model has no one-to-one head; using one-to-many outputs.
YOLOv8s summary (fused): 72 layers, 11,156,544 parameters, 0 gradients, 28.6 GFLOPs
| yolov8s | 14.30 | 78% | 5.8% | 3x3 256->512 @20x20: +20%; 3x3 256->256 @20x20: +20% |
WARNING This model has no one-to-one head; using one-to-many outputs.
YOLOv9s summary (fused): 197 layers, 7,198,048 parameters, 0 gradients, 26.9 GFLOPs
| yolov9s | 13.45 | 81% | 5.0% | 3x3 128->128 @80x80: +5%; 3x3 128->128 @80x80: +5% |
YOLOv10s summary (fused): 105 layers, 7,248,960 parameters, 0 gradients, 21.7 GFLOPs
| yolov10s | 10.74 | 58% | 2.7% | 3x3 64->128 @80x80: +5%; 3x3 128->64 @80x80: +5% |
WARNING This model has no one-to-one head; using one-to-many outputs.
YOLO11s summary (fused): 100 layers, 9,443,760 parameters, 0 gradients, 21.6 GFLOPs
| yolo11s | 10.71 | 60% | 4.6% | 3x3 256->512 @20x20: +20%; 3x3 128->128 @80x80: +5% |
WARNING This model has no one-to-one head; using one-to-many outputs.
YOLOv12s summary (fused): 159 layers, 9,261,840 parameters, 0 gradients, 23.3 GFLOPs
| yolo12s | 10.61 | 56% | 4.0% | 3x3 256->512 @20x20: +20%; 3x3 128->128 @80x80: +5% |
| resnet18 | 1.81 | 99% | 26.2% | 3x3 512->512 @7x7: +71%; 3x3 512->512 @7x7: +71% |
| resnet50 | 4.09 | 48% | 15.1% | 3x3 512->512 @7x7: +71%; 3x3 512->512 @7x7: +71% |
| mobilenet_v2 | 0.28 | 4% | 0.1% | 3x3 3->32 @112x112: +2% |
| mobilenet_v3_large | 0.20 | 3% | 0.0% | 3x3 3->16 @112x112: +2% |
| efficientnet_b0 | 0.35 | 3% | 0.1% | 3x3 3->32 @112x112: +2% |
| convnext_tiny | 0.19 | 100% | 33.5% | 2x2 384->768 @7x7: +71%; 2x2 192->384 @14x14: +29% |
