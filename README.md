# FPQ: Lean-checked int8 inference for YOLO26 on CPUs

This repository holds the code, proofs and measurement records of the paper *FPQ: Lean-Checked Int8 Inference
for YOLO26 on CPUs: floor-pinned quantize-once grids, accelerations with proofs, and multiplication lower bounds
for convolution on 8-bit multipliers* (Jession Diwangan, Dibytes Digital Corporation, preprint, December 2026;
`paper/main.pdf`).

FPQ is an ahead-of-time int8 compiler and runtime for x86 CPUs with AVX-VNNI. It turns a PyTorch checkpoint into
one standalone C library. Each activation tensor is quantized once, by the layer that produces it, on per-pixel
grids pinned at the activation's proven lower bound. The weights are GPTQ int8 codes, and every integer dot
product is exact. A Lean 4 development (193 theorems, standard axioms only) bounds each int8 layer's arithmetic
error and proves the accelerations exact.

## Results

YOLO26n on an Intel Core Ultra 7 270K Plus, COCO val2017 mAP50-95 over all 5,000 images (fp32: 0.4028).
Latency is in ms at 1, 8 and 16 threads. The two comparisons are measured on different inputs, so their times are
not directly comparable.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/latency-engines-dark.svg">
  <img src="docs/img/latency-engines-light.svg" width="100%" alt="Bar charts of YOLO26n latency at 1, 8 and 16 threads. FPQ int8 has the shortest bar in every panel: 11.80, 1.92 and 1.65 ms against 57.2, 16.5 and 15.6 ms for torch.compile fp32 and 24.8, 5.97 and 7.00 ms for PyTorch PT2E int8; and 16.02, 2.76 and 2.32 ms against 21.68, 4.05 and 5.53 ms for OpenVINO int8 and 24.29, 8.41 and 8.25 ms for ONNX Runtime int8 in the shared harness.">
</picture>

Against PyTorch (paper Table 4): PyTorch on one letterboxed image under WSL2, fastest of 30 runs; FPQ is the mean
over 100 letterboxed COCO images:

| Engine | 1 thread | 8 threads | 16 threads | mAP50-95 |
|---|---|---|---|---|
| torch.compile fp32, freezing on | 57.2 | 16.5 | 15.6 | 0.4028 |
| PyTorch PT2E int8 + AOTInductor | 24.8 | 5.97 | 7.00 | 0.3902 |
| **FPQ int8, final build** | **11.80** | **1.92** | **1.65** | **0.4018** |

Against the CPU int8 toolchains (paper Table 3): one session, the same square input, medians:

| Engine | 1 thread | 8 threads | 16 threads | mAP50-95 |
|---|---|---|---|---|
| ONNX Runtime 1.32 fp32 | 46.95 | 9.90 | 9.16 | |
| ONNX Runtime 1.32 static int8 | 24.29 | 8.41 | 8.25 | 0.3734 |
| OpenVINO 2026.5.1 + NNCF 3.5 int8 | 21.68 | 4.05 | 5.53 | 0.3933 |
| **FPQ int8, that session's build** | **16.02** | **2.76** | **2.32** | **0.4021** |

FPQ loses 0.07 to 0.10 mAP points against fp32 on YOLO26n, s and m; the static int8 flows lose 0.95 to 2.94
(paper Table 2):

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/accuracy-loss-dark.svg">
  <img src="docs/img/accuracy-loss-light.svg" width="100%" alt="Bar chart of mAP50-95 points lost against fp32. YOLO26n: FPQ int8 0.10, OpenVINO plus NNCF int8 0.95, PyTorch PT2E int8 1.26, ONNX Runtime static int8 2.94. YOLO26s: FPQ 0.08, OpenVINO 1.37. YOLO26m: FPQ 0.07, OpenVINO 1.29.">
</picture>

Most of the speed comes from ahead-of-time compilation and exact int8 arithmetic; each later step gains less than
a fifth (paper Table 6):

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/speed-progress-dark.svg">
  <img src="docs/img/speed-progress-light.svg" width="100%" alt="Line chart on a log scale of YOLO26n latency after each development step, at 1 and 8 threads: from 78.2 and 33.3 ms with torch.compile fp32 without freezing to 11.80 and 1.92 ms with the final build. The largest drops are the fp32 ahead-of-time compiler and int8 arithmetic.">
</picture>

The paper also covers 53 models: all 35 YOLO26 checkpoints (detection, instance and semantic segmentation, depth,
classification, pose, oriented boxes), 12 older YOLO detectors and 6 ImageNet classifiers. On them FPQ is 2.0 to
4.1 times faster than ONNX Runtime fp32 (geometric means per group and thread count) and changes each model's
main metric by at most 0.25 points (paper Tables 10 to 12):

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/tasks-speed-acc-dark.svg">
  <img src="docs/img/tasks-speed-acc-light.svg" width="100%" alt="Dot plots for the 35 YOLO26 models, one row per task with one dot per scale from n to x. FPQ int8 is 2.5 to 6.2 times faster than ONNX Runtime fp32 (geometric means 3.68 at 1 thread and 4.09 at 8 threads), and the change in each task's main metric lies between minus 0.25 and plus 0.08 points.">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/families-speed-acc-dark.svg">
  <img src="docs/img/families-speed-acc-light.svg" width="100%" alt="Dot plots for 12 older YOLO detectors and 6 ImageNet classifiers. FPQ int8 is 2.65 to 5.08 times faster than ONNX Runtime fp32 on the detectors and 1.67 to 2.92 times on the classifiers; the accuracy change lies between minus 0.20 and plus 0.02 points.">
</picture>

The figures are drawn by `paper/make_figures.py` from the records in `research/results/`. It recomputes every
plotted value and stops if one differs from the paper's tables.

## Requirements

- **CPU:** x86-64 with AVX-VNNI: Intel 12th generation (Alder Lake) or newer, Sapphire Rapids or newer, or AMD
  Zen 5. CPUs with only AVX-512 VNNI are not supported.
- **OS:** tested on Windows 11. A Linux path exists but is untested. The PyTorch baselines run under WSL2 or
  Linux.
- **Software:** Python 3.12 with the pinned packages in `requirements/`. The C compiler comes from the `ziglang`
  package, so no separate toolchain is needed.

## Quick start (Windows, PowerShell)

```powershell
uv venv toolchain\py --python 3.12.14
toolchain\py\Scripts\activate
uv pip install -r requirements\main.txt --index-strategy unsafe-best-match
python scripts/fetch_checkpoints.py yolo26n               # official checkpoint, checked against docs/checkpoints.sha256
# COCO val2017 and the 32 calibration images: docs/GUIDE.md, "Data"
python research/qbuild.py --wq gptq --suffix _c12         # GPTQ int8 and the engine: artifacts/qnative/yolo26n_q8gptq_c12/
python research/eval/native_map.py --engine native --tag first --threads 6 `
    --lib artifacts/qnative/yolo26n_q8gptq_c12/yolo26n_q8gptq_c12.dll
```

`docs/GUIDE.md` covers the paper's final build flags, running a model from Python or C, exactness checks, timing
and the baselines.

## Documentation

| File | Content |
|---|---|
| [`docs/GUIDE.md`](docs/GUIDE.md) | setup, data, building, running, checking, timing, baselines, the other tasks, troubleshooting |
| [`docs/REPRODUCE.md`](docs/REPRODUCE.md) | each table and section of the paper: the commands, the record files and the values to expect |
| [`docs/DATA.md`](docs/DATA.md) | every record file in `research/results/`, and the predictions download |
| [`docs/reports/`](docs/reports/) | the round-by-round research reports the paper is written from |
| [`proofs/README.md`](proofs/README.md) | the Lean 4 development: building it, auditing its axioms, its modules |
| [`research/extra/README.md`](research/extra/README.md) | one-off analysis scripts behind specific paper numbers |

## Repository map

| Path | Content |
|---|---|
| `research/qbuild.py` | the converter: checkpoint to int8 library |
| `research/qnative/` | the FPQ int8 compiler: planning, code generation, the C runtime and kernels (`runtime/`) |
| `pt2native/` | the fp32 ahead-of-time compiler FPQ builds on (graph capture, passes, memory plan, C code generation) |
| `research/quant/` | GPTQ and calibration |
| `research/eval/` | accuracy harnesses (`native_map.py`, `task_val.py`) and the PyTorch baselines (`tc_int8.py`, `tc_bench.py`) |
| `research/ov/` | the OpenVINO and ONNX Runtime baselines |
| `research/tasks/`, `research/families/` | the seven YOLO26 tasks; the older detectors and the classifiers |
| `research/kernels/` | kernel benchmarks and the exhaustive fp32 checks |
| `research/results/` | the measurement records (`docs/DATA.md`) |
| `proofs/` | the Lean 4 development |
| `paper/` | the paper's source and PDF, its bibliography and source ledger, and `make_figures.py`, which draws its figures (`paper/figures/`, and `docs/img/` for this page) |
| `scripts/` | checkpoint download, ONNX export, CPU information, rescoring, smaller tools |

## Data

The measurement records are in `research/results/` and `research/families/results/`. The per-image COCO
predictions of the 33 YOLO26 accuracy runs are a download in the
[v1.0.0 release](https://github.com/salience-networks/fpq/releases/tag/v1.0.0)
(`fpq-coco-predictions-v1.0.0.zip`, 394 MB). `python scripts/score_predictions.py <zip>` rescores them and
compares the scores with the records.

Not included: model checkpoints, compiled engines, datasets and the large intermediate files. The checkpoints
come from Ultralytics and torchvision, and `scripts/fetch_checkpoints.py` downloads and checks them. The
datasets come from their publishers; `docs/GUIDE.md` lists where to get them and `docs/datasets.sha256` holds
their hashes.

## Citation

`CITATION.cff` holds the citation data, which GitHub shows as "Cite this repository".

## License

The code is licensed under Apache-2.0 (`LICENSE`); see `NOTICE`. The license does not extend to third-party
checkpoints or to engines built from them: the Ultralytics YOLO checkpoints are licensed under AGPL-3.0, and the
torchvision weights carry their own terms. The three per-model certificate modules (`proofs/Proofs/Cert/`) and
their records (`research/results/fp_cert_*`) contain per-channel values computed from the YOLO26 checkpoints and
stay under the checkpoints' license (`NOTICE`).

## Use of generative AI tools

Generative AI tools were used extensively in this work: to write the converter, the runtime and the Lean proofs,
to run the measurements, and to draft the text. The author directed the work and takes full responsibility for
its content. The research reports in `docs/reports/` were written during the work and mention the tools'
agents in places.
