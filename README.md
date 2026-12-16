# FPQ: Lean-checked int8 inference for the YOLO family on CPUs

This repository holds the code, proofs and measurement records of the paper *FPQ: Lean-Checked Int8 Inference
for the YOLO Family on CPUs: a study of 21 detectors from seven generations, YOLOv5u to YOLO26, with floor-pinned
quantize-once grids and proofs of the integer arithmetic* (Jession Diwangan, Dibytes Digital Corporation,
preprint, December 2026; `paper/main.pdf`).

FPQ is an ahead-of-time int8 compiler and runtime for x86 CPUs with AVX-VNNI. It turns a PyTorch checkpoint into
one standalone C library. Each activation tensor is quantized once, by the layer that produces it, on per-pixel
grids pinned at the activation's proven lower bound. The weights are GPTQ int8 codes, and every integer dot
product is exact. A Lean 4 development (229 theorems, standard axioms only) bounds each int8 layer's
arithmetic error, proves what each acceleration preserves (letterbox band reuse leaves every output unchanged, the
sparse box head every output the COCO evaluator reads) and decides a bias certificate for each of the 21 detectors.

## Results: the YOLO family

21 detectors, YOLOv5u, YOLOv8, YOLOv9, YOLOv10, YOLO11, YOLO12 and YOLO26 at n, s and m (YOLOv9: t, s and m), on
an Intel Core Ultra 7 270K Plus (paper Section 7). Accuracy is COCO val2017 mAP50-95 over all
5,000 images, with every engine inside Ultralytics' validator.

FPQ int8 stays within 0.10 points of fp32 on every detector. The static int8 flows of ONNX Runtime and
OpenVINO lose 0.14 to 2.94 points. Given FPQ's own weights, ONNX Runtime's flow still loses
0.48 to 2.69 (it recovers 7% of its loss on average), so the loss lies mostly in the
static activation scales, not the weights (paper Table
4):

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/family-accuracy-dark.svg">
  <img src="docs/img/family-accuracy-light.svg" width="100%" alt="Dot plot of the mAP50-95 change against fp32 for the 21 detectors, grouped by generation. FPQ int8 changes by -0.10 to +0.02 points; OpenVINO int8 loses 0.14 to 1.37, ONNX Runtime int8 0.40 to 2.94, and ONNX Runtime int8 with FPQ's weights 0.48 to 2.69.">
</picture>

FPQ int8 is the fastest of the seven engines on every detector: 3.44 and 4.01 times faster
than ONNX Runtime fp32 at 1 and 8 threads, and 1.30 and 1.48 times faster than OpenVINO int8
(geometric means over the 21 models; paper Table 5):

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/family-speed-dark.svg">
  <img src="docs/img/family-speed-light.svg" width="100%" alt="Dot plots on a log scale of FPQ int8's speed-up over OpenVINO and ONNX Runtime, int8 and fp32, for the 21 detectors at 1 and 8 threads. FPQ is 2.66 to 4.00 times faster than ONNX Runtime fp32 at one thread and 3.16 to 5.10 times at eight, and 1.12 to 1.58 and 1.15 to 2.04 times faster than OpenVINO int8.">
</picture>

The n models (median ms at 1 / 8 threads, one letterboxed COCO image, batch 1, NMS not included; mAP50-95
change against fp32 in points):

| Model | FPQ int8 | ONNX Runtime fp32 | OpenVINO int8 | ONNX Runtime int8 | FPQ | OpenVINO int8 | ONNX Runtime int8 |
|---|---|---|---|---|---|---|---|
| | ms | ms | ms | ms | mAP change | mAP change | mAP change |
| YOLOv5nu | **17.9 / 2.50** | 57.1 / 10.5 | 22.9 / 4.20 | 27.5 / 7.90 | **-0.03** | -0.17 | -0.77 |
| YOLOv8n | **18.8 / 2.62** | 65.7 / 12.3 | 24.6 / 4.52 | 27.0 / 7.90 | **-0.07** | -0.23 | -1.22 |
| YOLOv9t | **21.0 / 3.02** | 66.5 / 14.1 | 28.2 / 5.86 | 35.1 / 11.4 | **-0.01** | -0.36 | -0.82 |
| YOLOv10n | **16.3 / 2.38** | 55.8 / 12.1 | 24.2 / 4.48 | 27.4 / 9.57 | **-0.04** | -0.49 | -1.77 |
| YOLO11n | **15.9 / 2.30** | 53.6 / 11.0 | 23.1 / 4.51 | 26.2 / 8.47 | **-0.00** | -0.16 | -1.15 |
| YOLO12n | **23.9 / 3.87** | 63.6 / 13.6 | 37.7 / 7.20 | 42.9 / 14.7 | **+0.01** | -0.28 | -1.62 |
| YOLO26n | **13.6 / 2.03** | 46.5 / 10.0 | 21.4 / 4.13 | 24.0 / 8.36 | **-0.10** | -0.95 | -2.94 |

The tables for all 21 models are in the paper and in `research/families/results/yfam_summary.md`.

## Results: YOLO26 in depth

YOLO26n against PyTorch (paper Table 8): PyTorch on one letterboxed image under WSL2, fastest of 30
runs; FPQ is the mean over 100 letterboxed COCO images:

| Engine | 1 thread | 8 threads | 16 threads | mAP50-95 |
|---|---|---|---|---|
| torch.compile fp32, freezing on | 57.2 | 16.5 | 15.6 | 0.4028 |
| PyTorch PT2E int8 + AOTInductor | 24.8 | 5.97 | 7.00 | 0.3902 |
| **FPQ int8, final build** | **11.80** | **1.92** | **1.65** | **0.4018** |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/latency-engines-dark.svg">
  <img src="docs/img/latency-engines-light.svg" width="100%" alt="Bar charts of YOLO26n latency at 1, 8 and 16 threads: FPQ int8 11.80, 1.92 and 1.65 ms; PyTorch PT2E int8 with AOTInductor 24.8, 5.97 and 7.00 ms; torch.compile fp32 with freezing 57.2, 16.5 and 15.6 ms.">
</picture>

Most of the speed comes from ahead-of-time compilation and exact int8 arithmetic; each later step cuts the time by
less than a fifth (paper Table 9):

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/speed-progress-dark.svg">
  <img src="docs/img/speed-progress-light.svg" width="100%" alt="Line chart on a log scale of YOLO26n latency after each development step, at 1 and 8 threads: from 78.2 and 33.3 ms with torch.compile fp32 without freezing to 11.80 and 1.92 ms with the final build. The largest drops are the fp32 ahead-of-time compiler and int8 arithmetic.">
</picture>

The paper also covers all 35 YOLO26 checkpoints (detection, instance and semantic segmentation, depth,
classification, pose, oriented boxes) and, in an appendix, six ImageNet classifiers. On the 35 YOLO26 models FPQ
is 2.5 to 6.2 times faster than ONNX Runtime fp32 and changes each model's main metric by at most 0.25 points
(paper Tables 13 and 14):

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/tasks-speed-acc-dark.svg">
  <img src="docs/img/tasks-speed-acc-light.svg" width="100%" alt="Dot plots for the 35 YOLO26 models, one row per task with one dot per scale from n to x. FPQ int8 is 2.5 to 6.2 times faster than ONNX Runtime fp32 (geometric means 3.68 at 1 thread and 4.09 at 8 threads), and the change in each task's main metric lies between minus 0.25 and plus 0.08 points.">
</picture>

The figures are drawn by `paper/make_figures.py` from the records in `research/results/` and
`research/families/results/`. It recomputes every plotted value and stops if one differs from the paper's tables.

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
| `research/tasks/`, `research/families/` | the seven YOLO26 tasks; the YOLO-family study and the classifiers |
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
torchvision weights carry their own terms. The 21 per-model certificate modules (`proofs/Proofs/Cert/`) and
their records (`research/results/fp_cert_*`, `research/families/results/certs/`) contain per-channel values
computed from the YOLO checkpoints and stay under the checkpoints' licenses (`NOTICE`).

## Use of generative AI tools

Generative AI tools were used extensively in this work: to write the converter, the runtime and the Lean proofs,
to run the measurements, and to draft the text. The author directed the work and takes full responsibility for
its content. The research reports in `docs/reports/` were written during the work and mention the tools'
agents in places.
