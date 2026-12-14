| Model | build | top-1 same as our fp32 | top-5 set same | our fp32 vs ORT: top-1 same | top-1 change (points) | paired SE (points) | only fp32 right / only int8 right |
|---|---|---|---|---|---|---|---|
| resnet18 | resnet18_q8 | 98.91% | 93.32% | 100.00% | -0.01 | 0.07 | 24 / 23 |
| resnet18 | resnet18_q8_flat | 98.85% | 93.37% | 100.00% | +0.05 | 0.07 | 23 / 28 |
| resnet50 | resnet50_q8 | 98.47% | 85.53% | 100.00% | -0.09 | 0.08 | 38 / 29 |
| resnet50 | resnet50_q8_flat | 98.40% | 85.44% | 100.00% | -0.03 | 0.09 | 38 / 35 |
| resnet50 | resnet50_q8_taps | 98.48% | 86.16% | 100.00% | -0.13 | 0.08 | 39 / 26 |
| mobilenet_v2 | mobilenet_v2_q8 | 97.12% | 83.46% | 100.00% | -0.12 | 0.11 | 69 / 57 |
| mobilenet_v3_large | mobilenet_v3_large_q8 | 96.64% | 76.42% | 100.00% | -0.20 | 0.13 | 94 / 74 |
| efficientnet_b0 | efficientnet_b0_q8 | 98.66% | 89.14% | 100.00% | -0.12 | 0.08 | 39 / 27 |
| convnext_tiny | convnext_tiny_q8 | 99.27% | 92.73% | 100.00% | +0.01 | 0.05 | 13 / 14 |
| convnext_tiny | convnext_tiny_q8_gelu | 99.32% | 92.85% | 100.00% | +0.13 | 0.05 | 8 / 21 |
