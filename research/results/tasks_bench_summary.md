Latency sweep: 280 records from runs 20261213T082842, 20261213T083902, 20261213T085109, 20261213T090627, 20261213T092850. Median of all timed runs (ms), batch 1, static input. 1 thread is pinned to P-core 10; 8 threads unpinned.

Foreign CPU load during the 1-thread runs (median per record, cores): median 0.6, max 1.4.
Foreign CPU load during the 8-thread runs (median per record, cores): median 0.7, max 2.1.

### 1 thread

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

### 8 threads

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

### FPQ int8 speed-up per kind (geometric mean over the five scales)

| Kind | vs ORT, 1 thread | vs ORT, 8 threads | vs OpenVINO, 1 thread | vs OpenVINO, 8 threads |
|---|---|---|---|---|
| Detection | 3.74x | 4.10x | 3.85x | 3.81x |
| Segmentation | 3.64x | 3.83x | 3.74x | 3.51x |
| Semantic | 4.05x | 5.00x | 4.23x | 4.32x |
| Depth | 3.85x | 4.24x | 4.00x | 4.03x |
| Classification | 3.17x | 3.48x | 3.44x | 3.15x |
| Pose | 3.68x | 3.97x | 3.80x | 3.74x |
| Oriented boxes | 3.70x | 4.13x | 3.70x | 3.74x |
| All 35 models | 3.68x | 4.09x | 3.82x | 3.74x |

Output check vs ONNX Runtime, engine torch (first 10 rows of each output, benchmark image): 70/70 records within 1e-2 max-abs; largest 0.0003662 (yolo26n, 8 threads).
Output check vs ONNX Runtime, engine ov (first 10 rows of each output, benchmark image): 70/70 records within 1e-2 max-abs; largest 0.0003662 (yolo26n-obb, 8 threads).
Output check vs ONNX Runtime, engine native (first 10 rows of each output, benchmark image): 14/70 records within 1e-2 max-abs; largest 884.6 (yolo26x-obb, 8 threads).
The int8 engine reorders near-tied rows, so a positional row check overstates its differences; its accuracy is measured on the validation sets instead.
