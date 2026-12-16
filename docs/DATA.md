# Data

What measurement data comes with the code, where each number in the paper is recorded, and how to check the
accuracy numbers yourself without building anything.

## In the repository

All files are the raw records the paper's numbers come from, written while the work ran (December 11-14, 2026).

### `research/results/`: YOLO26 detection (Sections 3-6 and 8 of the paper)

| File | What it records |
|---|---|
| `map.jsonl` | every COCO val2017 accuracy run of YOLO26n/s/m: checkpoint, run tag (`variant`), engine, library, images, `map50_95`, `map50`, seconds; later runs add the twin (`lib_t`) and the reference check of the sparse head (`ref_lib`, `ref_mismatched_images`) |
| `abl_map.jsonl` | the accuracy ablation (PyTorch emulation of each quantization step) |
| `predictions_manifest.csv` | the 33 runs whose per-image predictions are in the release download (below) |
| `ort_bench.jsonl`, `ov_bench.jsonl` | ONNX Runtime and OpenVINO latency, fp32 and int8 (round 5, square input) |
| `torch_compile_wsl.jsonl` | round 1 under WSL: PyTorch eager, `torch.compile` (default, freezing, channels-last) and ONNX Runtime, one random input (`research/eval/tc_sweep.sh`) |
| `torch_round16_wsl.jsonl` | round 16 under WSL, one letterboxed COCO image, fastest and median of 30 runs (`research/eval/run_tc.sh`); in order: `torch.compile` fp32 with freezing; PT2E int8 through AOTInductor (`TC_AOTI=1 TC_NO_BINARY=1`); PT2E int8 through `torch.compile` with its COCO mAP (`TC_NO_BINARY=1 ... --map`) |
| `fpq_bench_pinned.json`, `fpq_bench_16t.json`, `fpq_taps_bench_*.json`, `fpq_round3_bench.json`, `fpq_round*_bench.jsonl`, `fpq_sm_bench.jsonl` | FPQ latency by round (`qbench.py`, `qbench_ab.py`) |
| `fpq_round13b_band_{n,s,m,sw}.txt`, `fpq_round13b_band_n_1t_cycles.txt` | band reuse, twin and sparse-head timings on 100 letterboxed images (`band_bench.py` console output) |
| `fpq_round6_scaling*.txt` | per-layer thread scaling of the round-6 scheduler (`qscaling.py`) |
| `fp_cert_yolo26{n,s,m}_bits.jsonl`, `fp_cert_yolo26n.jsonl` | the converted bias and scale bit patterns from which the Lean certificate modules are generated |
| `gce_check*.txt`, `gce2_check.txt`, `silu_relerr_check.txt` | outputs of the exhaustive checks over all 2^32 fp32 inputs |
| `proxy.jsonl` | logit and box deviation of the emulated quantization steps on 48 images (round 1) |
| `yolo26n_layers.json` | YOLO26n's layers with shapes and multiply-accumulate counts |
| `tasks_*.jsonl`, `task_val*.jsonl`, `*_summary.md` | the seven task variants at five scales (Section 8): builds, latency sweep, accuracy sweep, fp32 references, street-scene fidelity, checkpoint manifest |

### `research/families/results/`: the YOLO family (Section 7) and the ImageNet classifiers (Appendix D)

The YOLO-family study (December 14, 21 detectors):

| File | What it records |
|---|---|
| `task_val.jsonl` | COCO val2017 accuracy of every engine, tags `fam_<stem>_<engine>`: `ort` (ONNX Runtime fp32, the reference), `q8` (FPQ int8), `ortq` (ONNX Runtime static int8), `ovq` (OpenVINO + NNCF int8), `ortg` (the control: ONNX Runtime static int8 with FPQ's weights) |
| `bench.jsonl` | latency of the seven engines at 1 and 8 threads, labels `yfam_sweep_<group>`, with the outside load measured during each run |
| `builds.jsonl` | build checks of the FPQ libraries and their band variants |
| `yfam_census.json` | multiply-adds by class, heads, attention blocks, band reach and skipped work per model |
| `yfam_passes.json` | the compiler log lines that name a rewrite or plan, per model |
| `yfam_band_check.txt`, `yfam_band_bench.txt` | band variants against the default builds, bit for bit, and their timing |
| `prof_<stem>_q8_yfam.json` | per-node profiles of the n models at 1 thread |
| `yfam_nms.json` | the cost of NMS after the network, for the five generations that need it |
| `certs/` | per-model certificate data (`<stem>_q8.cert.jsonl`) and their bounds (`summary.json`) |
| `yfam_logs/` | console output of every quantize and score job |
| `yfam_summary.md`, `yfam_tables.tex`, `yfam_numbers.json` | the tables and numbers built from the records (`yfam_summary.py`, `yfam_tex.py`) |

The earlier study (December 13; 12 older detectors at n and s, and the classifiers): `imagenet.jsonl` and
per-image `imagenet_*.npz` (ImageNetV2), `bench_contended.jsonl` (the run under outside load, discarded),
`prof_*_q8.json` (per-layer profiles), and the tables built from them: `summary.md`, `agreement.md`,
`tile_waste.md`, `model_info.json`, `conv_counts.json`. `logs/` holds the console output of its runs; its COCO
and latency records are the `fam_*` entries of `task_val.jsonl` and `bench.jsonl` without the `yfam` label.

### `docs/reports/` and `paper/ledger/`

The reports are the working notes of each study, written as the work went (see `docs/reports/README.md`).
`paper/ledger/first-party-results.md` maps every first-party number in the paper to its report section and record
file. `sources.tsv`, `claims.tsv`, `queries.tsv` and `evidence/` are the literature ledger behind the related-work
citations: each cited source with its locator and access date, and a reading note with the quoted passages.

### Paths inside the records

The records were written with absolute paths on the test machine. For the release, paths inside the repository were
made relative to the repository root, and other locations were replaced: `<home>` is the user folder of the test
machine, `<scratch>` a temporary folder that is not included, and `~` the home folder inside WSL. Nothing else in the
records was changed, except that one file's leading UTF-8 byte-order mark was removed.

## Release download: COCO predictions

`fpq-coco-predictions-v1.0.0.zip` (394 MB) is attached to the
[v1.0.0 release](https://github.com/salience-networks/fpq/releases/tag/v1.0.0). It holds the per-image COCO
val2017 detections of the 33 runs behind the paper's YOLO26 accuracy numbers, as `predictions/<tag>.json`
(95-99 MB each, the COCO results format the Ultralytics validator writes: `image_id`, `file_name`, `category_id`,
`bbox` as [x, y, w, h] in original-image pixels, `score`), plus `MANIFEST.csv`: for each run the model, a
description, the paper item it backs, the recorded `map50_95` and `map50`, and the SHA-256 and size of the file.

| Group | Runs |
|---|---|
| YOLO26n | fp32 in PyTorch and in our compiler; the int8 builds by round (dynamic grids, FPQ, per-tap, round 3-4, round 12, row windows, band reuse, twin, sparse head); OpenVINO + NNCF int8; ONNX Runtime int8 |
| Ablation (YOLO26n) | GPTQ weights only, activation grids only, round-to-nearest weights, both together; by region (backbone, neck, head); three more calibration slices |
| YOLO26s, YOLO26m | fp32 in PyTorch, OpenVINO + NNCF int8, FPQ round 5, FPQ final; for s also the clamp-free SiLU comparison |

### Rescore them

With COCO's annotations in place (`datasets/coco/annotations/instances_val2017.json`, see `docs/GUIDE.md`,
"Data") and the main environment:

```powershell
python scripts/score_predictions.py fpq-coco-predictions-v1.0.0.zip                 # all 33 runs
python scripts/score_predictions.py fpq-coco-predictions-v1.0.0.zip r18sparse e2e_fp32_torch
```

The script scores with the same COCO evaluation the Ultralytics validator runs (faster-coco-eval, bbox, all 5,000
images) and prints each run's mAP50-95 and mAP50 next to the recorded value. On the test machine all 33 runs
reproduce their recorded mAP50-95 to within 1.1e-16.

### Not included

- **Compiled libraries and converted weights.** Both are derived from the Ultralytics checkpoints (AGPL-3.0) and
  are rebuilt from them by the scripts (`docs/GUIDE.md`, "Build a model").
- **Model checkpoints and datasets.** `scripts/fetch_checkpoints.py` downloads the official YOLO26 files and checks
  them against `docs/checkpoints.sha256`, the SHA-256 of every checkpoint the paper used; `docs/GUIDE.md`, "Data",
  lists the dataset sources.
- **Predictions of the task and family studies.** Only their metrics are recorded (`research/results/task_val*.jsonl`,
  `research/families/results/`).
- **The baselines' int8 models** (`artifacts/ort_fam/`, `artifacts/ov_fam/`), derived from the checkpoints like the
  compiled libraries; `research/families/yfam_pipeline.py` rebuilds them.
- **Regenerable intermediates**, such as the 200 letterboxed inputs of the timing runs (`research/band_inputs.py`).
