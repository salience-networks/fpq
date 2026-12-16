# FPQ guide

How to set up the code, get the models and data, build int8 engines, check them, and measure their accuracy and
speed. `docs/REPRODUCE.md` lists, for each table and figure of the paper, the commands and the record files;
`docs/DATA.md` describes the records and the downloadable predictions.

- [1. Requirements](#1-requirements)
- [2. Setup](#2-setup)
- [3. Data](#3-data)
- [4. Build a model](#4-build-a-model)
- [5. Run a built model](#5-run-a-built-model)
- [6. Check exactness](#6-check-exactness)
- [7. Measure accuracy](#7-measure-accuracy)
- [8. Measure speed](#8-measure-speed)
- [9. Baselines](#9-baselines)
- [10. Other YOLO26 tasks](#10-other-yolo26-tasks)
- [11. Older detectors and ImageNet classifiers](#11-older-detectors-and-imagenet-classifiers)
- [12. Proofs and certificates](#12-proofs-and-certificates)
- [13. Troubleshooting](#13-troubleshooting)

All commands run from the repository root in PowerShell, with the main Python environment activated (section 2),
so `python` is that environment's interpreter.

## 1. Requirements

- **CPU: x86-64 with AVX-VNNI** (256-bit VEX-encoded VNNI). The int8 kernels use it unconditionally. Intel client CPUs
  from the 12th generation (Alder Lake) on, Xeon from Sapphire Rapids on, and AMD from Zen 5 on have it; CPUs with
  only AVX-512 VNNI do not. To check, compile and run the CPU-ID probe and look for `AVX-VNNI ... YES`:
  `python -m ziglang cc -O2 research/extra/cpu/cpuid.c -o cpuid.exe; .\cpuid.exe` (after section 2).
- **Tested on one machine only:** Intel Core Ultra 7 270K Plus (8 performance and 16 efficiency cores), Windows 11 Pro
  x64. The compiler and runtime also contain a Linux code path (POSIX threads, `.so` libraries) that was not
  tested for this release.
- **Software:** Python 3.12 ([uv](https://docs.astral.sh/uv/) is the easiest way to get the exact versions), Git.
  The C compiler is Zig's clang, installed as the `ziglang` Python package: no Visual Studio is needed.
  Optional: [elan](https://github.com/leanprover/elan) for the proofs, WSL2 with
  [micromamba](https://mamba.readthedocs.io/) for the PyTorch `torch.compile` baselines.
- **Disk:** about 1 GB for COCO val2017, up to 2 GB for all checkpoints, a few hundred MB per set of builds, and
  several GB for Mathlib's build cache if you build the proofs.

## 2. Setup

```powershell
git clone https://github.com/salience-networks/fpq
cd fpq

# Main environment, at toolchain\py (the task and family drivers start it from there)
uv venv toolchain\py --python 3.12.14
toolchain\py\Scripts\activate
uv pip install -r requirements\main.txt --index-strategy unsafe-best-match

# Keep Ultralytics from going online or installing packages during runs
$env:YOLO_OFFLINE = "1"; $env:YOLO_AUTOINSTALL = "false"
```

`requirements/main.txt` pins every package of the environment that produced the paper's results (PyTorch 2.15.0
CPU, Ultralytics 8.4.234, ONNX Runtime 1.32.0, faster-coco-eval 1.8.1, ziglang 0.17.1 and their dependencies).
`--index-strategy unsafe-best-match` lets uv take each pinned version from whichever index has it (PyPI or the
PyTorch CPU index). With plain pip: `python -m venv toolchain\py`, activate it, then
`pip install -r requirements\main.txt`.

Optional environments:

| For | Setup |
|---|---|
| OpenVINO and NNCF baselines | `uv venv toolchain\ov --python 3.12.14`, then `uv pip install --python toolchain\ov\Scripts\python.exe -r requirements\openvino.txt --index-strategy unsafe-best-match`. Scripts that need it say so; the task benchmark starts it from `toolchain\ov` by itself. |
| PyTorch `torch.compile` and PT2E baselines | WSL2 (Ubuntu 24.04): `research/eval/wsl_setup.sh` builds the environment of `requirements/wsl-torch.txt` (section 9). |
| Proofs | elan; `lean-toolchain` selects Lean v4.37.0-rc2 (section 12). |

## 3. Data

Everything goes under `models/` and `datasets/` in the repository root; both are ignored by Git.

### Checkpoints

```powershell
python scripts/fetch_checkpoints.py yolo26n yolo26s yolo26m     # detection n/s/m (5-43 MB each)
python scripts/fetch_checkpoints.py                             # or all 35 YOLO26 checkpoints (7 tasks x 5 scales)
```

The YOLO26 files come from the Ultralytics assets release v8.4.0, the release the paper used. Each file is checked
against `docs/checkpoints.sha256`, the SHA-256 of the checkpoints behind the paper; a file that does not match is
deleted. The older YOLO detectors and the torchvision classifiers of section 11 come from their official sources:

```powershell
python research/families/download_weights.py      # YOLOv5u-YOLO12 n/s, torchvision DEFAULT weights
python scripts/fetch_checkpoints.py --verify-only  # check everything in models/ against docs/checkpoints.sha256
```

### COCO val2017 (detection accuracy, timing inputs)

```powershell
mkdir datasets; cd datasets
curl.exe -L -O https://github.com/ultralytics/assets/releases/download/v0.0.0/coco2017labels.zip   # 49 MB
tar -xf coco2017labels.zip                       # coco\labels, coco\annotations\instances_val2017.json, coco\*.txt
curl.exe -L -O http://images.cocodataset.org/zips/val2017.zip                                      # 816 MB
mkdir coco\images; tar -xf val2017.zip -C coco\images                                     # coco\images\val2017
curl.exe -L -O https://github.com/ultralytics/assets/releases/download/v0.0.0/coco128.zip          # calibration
tar -xf coco128.zip                              # coco128\images\train2017
cd ..
```

`docs/datasets.sha256` has the SHA-256 of both COCO zips, of the files the evaluation reads, and of the 32
calibration images. GPTQ calibrates on the first 32 images of `coco128/images/train2017` by name, so those 32 files
decide the int8 weight codes. `train2017.zip` is not needed: the labels archive lists train images that are never
read.

The 200-image subset used for quick checks (`research/eval/coco_val_first200.yaml`) needs its list file, the first
200 lines of `val2017.txt`:

```powershell
Get-Content datasets\coco\val2017.txt -TotalCount 200 | Set-Content -Encoding ascii datasets\coco\val2017_first200.txt
```

### Data for the other tasks and classifiers

Each preparation script in `research/eval/data/` documents its source at the top and writes the YAML the
validator reads:

| Script | Data | Notes |
|---|---|---|
| `prepare_coco_seg.py`, `prepare_coco_pose.py` | COCO val2017 masks and keypoints | from the COCO images above and the official annotation archive |
| `prepare_dota_val.py` | DOTA v1 val, cut into 1024x1024 crops | the paper scores the first 2,000 of 5,297 crops |
| `prepare_nyu_depth.py` | NYU Depth V2, Eigen test split (654 images) | |
| `prepare_imagenetv2.py` | ImageNetV2 matched-frequency (10,000 images) | |
| `prepare_semantic.py` | cityscapes8 (4 Cityscapes frames from Ultralytics) and 200 street scenes cut from COCO | Cityscapes itself needs registration and was not used |

## 4. Build a model

`research/qbuild.py` converts a checkpoint and compiles it into one standalone library: it traces the network,
quantizes the weights with GPTQ (or reuses saved codes), plans the int8 graph, generates C, and compiles it with
`-O3 -march=native` for the CPU you build on.

```powershell
# fp32 engine (same compiler, no quantization)
python research/qbuild.py models/yolo26n.pt --fp32

# int8: GPTQ on the 32 calibration images, then build (the paper's codes come from exactly this command)
python research/qbuild.py models/yolo26n.pt --wq gptq --suffix _c12
```

The output goes to `artifacts/qnative/<name>/`, where the name is `<stem>_q8gptq<suffix>` (or `<stem>_fp32<suffix>`):

| File | Content |
|---|---|
| `<name>.dll` | the engine (Windows; `.so` on Linux) |
| `<name>.c`, `<name>.ir.txt` | the generated C and the planned graph, for reading |
| `<name>.weights.bin` | the weight blob compiled into the library |
| `<name>.json` | input and output names, shapes and dtypes; FLOPs; arena and weight sizes |
| `codes.npz` | the int8 weight codes and per-channel scales, reusable with `--codes` |
| `<name>.band.json` | the band-reuse plan (builds with `--band`) |

After a build, `qbuild.py` compares the engine with a PyTorch emulation of the same integer arithmetic and with
fp32 on a few images and prints the differences.

### The paper's final builds

GPTQ runs once per model; every later build reuses its codes, so it skips GPTQ and only changes the engine:

```powershell
$codes = "artifacts/qnative/yolo26n_q8gptq_c12/codes.npz"
python research/qbuild.py --codes $codes --suffix _r18s  --attn 1 --rfw --band "--sparse=300,0.001"
python research/qbuild.py --codes $codes --suffix _r18st --attn 1 --rfw --band "--sparse=300,0.001" --transpose
python research/qbuild.py --codes $codes --suffix _r18sc --attn 1 --rfw --band "--sparse=300,0.001" `
    --twin artifacts/qnative/yolo26n_q8gptq_r18st
```

`_r18s` is the YOLO26n engine of the paper's accuracy numbers, `_r18st` its transposed twin for portrait images,
and `_r18sc` one library holding both weight sets (the timing build). For YOLO26s and YOLO26m, pass the checkpoint
first, make the codes with `--wq gptq --suffix _r5`, and add `--wino` to the three final builds, for example
`python research/qbuild.py models/yolo26m.pt --codes artifacts/qnative/yolo26m_q8gptq_r5/codes.npz --suffix _r18s --attn 1 --wino --rfw --band "--sparse=300,0.001"`.

### Options

| Option | Effect |
|---|---|
| `--wq gptq` / `--wq rtn` | weight quantization: GPTQ (default) or round-to-nearest |
| `--codes FILE` | reuse the int8 codes of an earlier build (skips GPTQ) |
| `--fp32` | build the unquantized engine instead |
| `--attn 1` | int8 attention matmuls (the default `0` keeps them fp32) |
| `--rfw` | receptive-field row windows for tensors read only by 3x3 convolutions |
| `--band` | letterbox band reuse: rows whose receptive field is padding are copied from a reference run made at load time |
| `--sparse=ROWS,CONF` | sparse box head: boxes only for the rows a validator reads (`300,0.001`); other rows keep score and class but get box 0, so this changes the output contract |
| `--wino` | carry-sparse Winograd for the measured 3x3 shapes (YOLO26s and larger) |
| `--transpose` | build the transposed twin (needs `--codes`) |
| `--twin DIR` | embed the twin built in DIR as a second weight set, chosen with `pt2n_select` |
| `--taps` | per-tap K x K consumers instead of the re-grid |
| `--no-upcommute`, `--no-head` | turn off the upsample rewrite or the exact head rewrites |
| `--max-det N` | rows of the end-to-end head's top-k (default 1000, the ONNX export's) |
| `--imgsz H[,W]` | static input size (default: the task's export size) |
| `--cflags="..."` | extra C flags, for example `-DQ8_SILU_GCE2` (clamp-free SiLU) |
| `--suffix S`, `--name N`, `--out DIR` | artifact naming and location |

Set `PT2N_CC` to use another C compiler command (default: `python -m ziglang cc`).

## 5. Run a built model

Input: float32 `[1, 3, 640, 640]`, RGB in [0, 1], letterboxed the way Ultralytics does it (resize the long side to
640, pad with gray 114/255). Output for detection: float32 `[1, 1000, 6]`, one row per detection sorted by score:
x1, y1, x2, y2 in input pixels, score, class.

```python
import sys
sys.path.insert(0, "research")
import numpy as np
from qnative import NativeModel
from qnative.orient import is_portrait, twin_output

m = NativeModel("artifacts/qnative/yolo26n_q8gptq_r18sc/yolo26n_q8gptq_r18sc.dll", threads=8)
x = np.full((1, 3, 640, 640), np.float32(114) / np.float32(255))  # put your letterboxed image here


def detect(x):
    if m.has_twin and is_portrait(x):   # padding in columns: run the twin on the transposed image
        m.select(1)
        return twin_output(m.run(np.ascontiguousarray(x.transpose(0, 1, 3, 2)))[0])
    if m.has_twin:
        m.select(0)
    return m.run(x)[0]


det = detect(x)[0]                         # [1000, 6]
keep = det[det[:, 4] > 0.25]               # rows above a score threshold
```

To letterbox your own image, use Ultralytics' `LetterBox`, then convert BGR to RGB and divide by 255 in float32:

```python
import cv2
from ultralytics.data.augment import LetterBox

im = LetterBox((640, 640))(image=cv2.imread("image.jpg"))           # 640 x 640, BGR, gray 114 padding
x = np.ascontiguousarray(im[:, :, ::-1].transpose(2, 0, 1)[None], dtype=np.float32) / np.float32(255)
```

Band reuse applies when the padding is exactly 114/255 in float32, as here. The validator resizes images itself
before it letterboxes them, so its tensors can differ slightly from this. `research/band_inputs.py` records the
validator's exact tensors for the first N val2017 images; the paper's timing and exactness runs use those.

From C, the library exports `int pt2n_init(int nthreads)`, `int pt2n_run(const void* const* inputs, void* const* outputs)`,
`int pt2n_select(int k)` (twin builds), `const char* pt2n_signature(void)` (JSON with the input and output names,
shapes and dtypes), `int pt2n_num_threads(void)`, `long long pt2n_flops(void)` and `void pt2n_shutdown(void)`.

## 6. Check exactness

The accelerations that claim exactness are checked against the same build without them, output for output and bit
for bit, at 1, 8 and 16 threads:

```powershell
python research/bitexact.py A.dll B.dll --threads 8 --images 40              # any two builds: random + COCO inputs
python research/band_inputs.py --subset 200 --out research/results/band_inputs200.npz   # letterboxed COCO inputs
python research/band_check.py REF.dll BAND.dll --inputs research/results/band_inputs200.npz --n 60 --threads 1 8 16
python research/sparse_check.py DENSE.dll SPARSE.dll --inputs research/results/band_inputs200.npz --n 200 --threads 1 8 16
```

`band_inputs.py` saves the validator's own preprocessing of the first 200 val2017 images, so the checks and the
timing runs see exactly the tensors the accuracy runs see.

The exhaustive checks of the fp32 activation code run over all 2^32 inputs. Compile each with the same flags as the
engine and run it:

```powershell
python -m ziglang cc -O3 -march=native -std=gnu11 -fno-math-errno -I research/qnative/runtime research/kernels/gce_check.c -o gce_check.exe
.\gce_check.exe        # deployed SiLU: floor, finiteness, absolute error   (.\gce_check.exe ftz: under FTZ/DAZ)
```

Likewise `silu_floor_check.c`, `silu_relerr_check.c` (the round-2 SiLU), `exp2_cert.c` (the softmax's exp),
`sig_mono.c`, `sig_inv.c`, `lowcut_check.c` (sigmoid and logit cut-offs), `x2_check.c`, `nseg_check.c` and
`topk_test.c`. The test machine's outputs are in `research/results/*check*.txt` and in the report.

## 7. Measure accuracy

`research/eval/native_map.py` runs the Ultralytics validator on COCO val2017 (square 640 letterbox, `rect=False`)
with the network's forward pass replaced by the engine:

```powershell
python research/eval/native_map.py --engine torch --tag my_fp32 --threads 6                     # fp32 reference
python research/eval/native_map.py --engine native --tag my_r18 --threads 6 `
    --lib artifacts/qnative/yolo26n_q8gptq_r18s/yolo26n_q8gptq_r18s.dll `
    --lib-t artifacts/qnative/yolo26n_q8gptq_r18st/yolo26n_q8gptq_r18st.dll                      # paper: 0.40176
python research/eval/native_map.py --engine native --tag quick --subset 200 --lib X.dll          # 200 images
```

Each run appends one line to `research/results/map.jsonl` and writes the per-image predictions to
`research/results/runs/<tag>/predictions.json`; `--weights models/yolo26s.pt` evaluates another model.
`--ref-lib DENSE.dll --ref-lib-t DENSE_TWIN.dll` additionally checks that every row the validator reads equals the
dense build's bit for bit (the sparse head's check on all 5,000 images). `scripts/score_predictions.py` rescores any
predictions file with the official COCO metric (`docs/DATA.md`).

## 8. Measure speed

Timing needs a quiet machine. Close other programs, use a fixed power plan, and run each comparison more than once.

**Core pinning.** The timing scripts pin 1-thread runs to one performance core and 8-thread runs to the 8 performance
cores. The defaults are the test machine's logical CPUs (`1,10,11,12,13,22,23,0`, single core `10`). On another
machine, find yours with `python scripts/cpuinfo.py` (Windows) and set them before timing:

```powershell
$env:FPQ_P_CORES = "0,2,4,6,8,10,12,14"   # your performance cores, preferred order, CPU 0 last
$env:FPQ_SINGLE_CORE = "2"                # the core for 1-thread runs
```

| Script | What it measures |
|---|---|
| `research/qbench.py LIB... --threads 1,8,16 --pin` | one process per (library, threads); median of at least 2 s of runs after warm-up; square input (the round-5 tables) |
| `research/qbench_ab.py THREADS ROUNDS K A.dll B.dll ...` | several builds in one process, interleaved, each round started only when other load is below 1.5 cores; paired ratios to A |
| `research/band_bench.py THREADS PASSES A.dll B.dll --inputs research/results/band_inputs200.npz --n 100` | the paper's harness for rounds 13-18: the 100 letterboxed images, interleaved, quiet-gated; per image the minimum over passes, then the mean |

`band_bench.py ... --select` times one-library twin builds (`_r18sc`), switching weight sets per image with
`pt2n_select`. The quiet gate exists because the test machine shared its cores with an unrelated server; on a quiet
machine it does not wait. Absolute times depend on the CPU; the paper's are from the test machine only.

## 9. Baselines

```powershell
python scripts/export_onnx_e2e.py models/yolo26n.pt        # the same end-to-end graph as ONNX: models\yolo26n_e2e.onnx
python research/ov/ort_int8.py models/yolo26n_e2e.onnx artifacts/ort/yolo26n_int8.onnx   # ONNX Runtime static int8
python research/ov/ort_bench.py models/yolo26n_e2e.onnx artifacts/ort/yolo26n_int8.onnx --threads 1,8,16 --pin
toolchain\ov\Scripts\python.exe research/ov/ov_int8.py models/yolo26n_e2e.onnx artifacts/ov/yolo26n   # OpenVINO fp32 + NNCF int8
toolchain\ov\Scripts\python.exe research/ov/ov_bench.py artifacts/ov/yolo26n_int8/model.xml --threads 1,8,16 --pin
python research/eval/native_map.py --engine ort --lib artifacts/ort/yolo26n_int8.onnx --tag my_ort_int8 --threads 6
toolchain\ov\Scripts\python.exe research/eval/native_map.py --engine openvino --lib artifacts/ov/yolo26n_int8/model.xml --tag my_ov_int8 --threads 6
```

**PyTorch under WSL.** Inductor compiles C++ and runs on Linux, so `torch.compile` and the PT2E int8 baseline were
measured under WSL2. Inside WSL, in the repository folder (for example `/mnt/c/.../fpq`):

```bash
research/eval/wsl_setup.sh                                          # once: ~/tcenv (micromamba) and ~/tcq_extra (torchao)
research/eval/tc_sweep.sh                                           # round 1: eager, torch.compile, + freezing, channels-last
# round 16 (the paper's Table 4; 64 COCO val images calibrate PT2E):
research/eval/run_tc.sh -- --mode fp32 --threads 1,8,16 --runs 30                               # torch.compile, freezing
research/eval/run_tc.sh TC_AOTI=1 TC_NO_BINARY=1 -- --mode int8 --threads 1,8,16 --runs 30      # PT2E + AOTInductor
research/eval/run_tc.sh TC_NO_BINARY=1 -- --mode int8 --threads 1,8,16 --runs 30 --map         # PT2E + torch.compile, mAP
```

`TC_NO_BINARY=1` turns off the conv + add annotations, whose in-place fusion fails on YOLO's residual adds in torch
2.15 (every conv is still int8); the report's round 16 lists this and the other workarounds `tc_int8.py` applies.

`tc_sweep.sh` times one random input per configuration (10 warm-up runs, then at least 60 runs and 3 s) and appends
to `research/results/torch_compile_wsl_rerun.jsonl`. It adds the ONNX Runtime row when the stock export
`models/yolo26n.onnx` exists (`python scripts/export_onnx.py`, in Windows, makes it).

`run_tc.sh` times one letterboxed COCO image (15 warm-up runs, then `--runs`: default 50, the paper used 30) and
prints its rows. For the accuracy run it builds `~/coco_wsl`, a link to the repository's images and a copy of the
labels.

Both scripts use `~/tcenv` (and `run_tc.sh` also `~/tcq_extra`) unless `TCENV` and `TORCHAO_DIR` say otherwise.

## 10. Other YOLO26 tasks

Segmentation, semantic segmentation, depth, classification, pose and oriented boxes at five scales each
(the paper's Section 8; reports `docs/reports/2026-12-13-*`):

```powershell
python research/tasks/export_all.py                          # official ONNX exports, the contract the engines implement
python research/tasks_builds.py yolo26n-pose yolo26s-seg     # fp32 and int8 builds + checks, per stem
python research/eval/task_val.py --task pose --engine native --weights models/yolo26n-pose.pt `
    --lib artifacts/qnative/yolo26n-pose_q8t/yolo26n-pose_q8t.dll --data research/eval/data/coco-pose-val.yaml --threads 6
python research/tasks/run_val_all.py --scales n,s,m,l,x --tasks detect,segment,pose,obb,classify,semantic,depth
python research/tasks/run_bench_all.py --scales n,s,m,l,x --threads 1,8
python research/tasks/summarize_val.py; python research/tasks/summarize_bench.py
```

`task_val.py` swaps only the ONNX Runtime session's `run()` for the library, so the data loading, preprocessing,
decoding and metrics are Ultralytics' own for both engines.

## 11. The YOLO family and the ImageNet classifiers

The paper's Section 7 compares 21 detectors, YOLOv5u, YOLOv8, YOLOv9, YOLOv10, YOLO11, YOLO12 and YOLO26 at n, s
and m (YOLOv9: t, s and m), with ONNX Runtime and OpenVINO in fp32 and static int8 (report
`docs/reports/2026-12-14-yolo-family-study.md`). Appendix D covers six torchvision classifiers (report
`docs/reports/2026-12-13-model-families.md`).

### The 21 detectors

```powershell
python research/families/download_weights.py                     # older checkpoints (YOLO26: scripts/fetch_checkpoints.py yolo26n yolo26s yolo26m)
python scripts/fetch_checkpoints.py --verify-only                # every checkpoint against docs/checkpoints.sha256
python research/families/export_onnx.py --stems yolov8n,yolov8s,yolov8m  # fp32 ONNX for the baselines and the validator
python research/families/run_builds.py --stems yolov8n,yolov8s   # FPQ int8: GPTQ codes, int8 attention, row windows
python research/families/run_builds.py --stems yolov8m --extra=--wino      # m builds add carry-sparse Winograd
python research/families/yfam_pipeline.py --slots 3 --threads 4  # static int8 baselines, then COCO val2017 per engine
python research/families/yfam_pipeline.py --only ortg            # the control: ONNX Runtime int8 with FPQ's weights
python research/families/yfam_census.py                          # MACs by class, heads, band reach (yfam_census.json)
python research/families/yfam_passes.py                          # which rewrites and plans fire (yfam_passes.json)
python research/families/yfam_band.py                            # band builds, checked bit for bit against the defaults
python research/families/yfam_cert.py                            # Lean certificates of the 18 older detectors
python research/families/yfam_sweep.py                           # latency, band timing, profiles, NMS (quiet machine)
python research/families/yfam_summary.py                         # tables -> research/families/results/yfam_summary.md
python research/families/yfam_tex.py                             # the paper's table bodies and numbers
```

- **All 21 stems.** Each command takes `--stems` with a comma list; without it, the yfam scripts run all 21
  (`yfam_cert.py`: the 18 older detectors, since YOLO26 has its certificates from its final builds).
- **Re-runnable.** `yfam_pipeline.py` skips every job whose result is already in
  `research/families/results/task_val.jsonl` (tags `fam_<stem>_<engine>`), so it can be restarted after an
  interruption.
- **The static int8 flows** (`research/ov/ort_int8_fam.py`, `research/ov/ov_int8_fam.py`) calibrate on the 128
  images of coco128. Like Ultralytics' own OpenVINO int8 export, they keep every Sigmoid, the Detect head's own ops
  and its DFL in float. The control (`research/ov/ort_int8_gptq.py`) runs ONNX Runtime's flow with FPQ's GPTQ
  weights.
- **YOLO26** is built here with the same flags as the other generations. Its final builds (the paper's
  Section 8; section 4 here, "The paper's final builds") add band reuse, the sparse box head and the transposed
  twin.
- **Timing** needs a quiet machine. `yfam_sweep.py` waits until the machine has stayed under `--quiet-cores` busy
  cores for `--quiet-hold` seconds (at most `--wait-max` before each latency group and `--step-wait` before each
  later run, then it goes on and says so), and every record keeps the foreign load measured during its runs.
  `--skip 1,2,3` leaves out the latency groups (n, s, m), `4` the band timing, `5` the profiles and `6` NMS;
  `--prof-stems` limits the profiles to the stems given. The paper's NMS run waited only for under 4 busy cores held for
  20 s (as `--skip 1,2,3,4,5 --quiet-cores 4 --quiet-hold 20` would), because outside load stayed near 2 busy cores; `yfam_nms.py` keeps the minimum of five
  runs per image and records the outside load per model in `yfam_nms.json`.

### The ImageNet classifiers

```powershell
python research/families/download_weights.py                               # torchvision DEFAULT weights
python research/families/export_onnx.py --stems resnet18                   # ONNX reference
python research/families/run_builds.py --stems resnet18                    # int8 build (add --fp32 for fp32)
python research/families/run_imagenet.py --stems resnet18 --engines ort,q8 # ImageNetV2
python research/families/selfcheck_all.py                                  # same bits on repeated multi-thread runs
python research/families/sweep_all.py                                      # latency, waits for a quiet machine
python research/families/summarize.py                                      # tables -> research/families/results/summary.md
```

The earlier study of 12 older detectors at n and s (report `2026-12-13-model-families.md`) used `run_map.py
--engines ort,q8` and `sweep_all.py`; its records stay in `research/families/results/`.

## 12. Proofs and certificates

```powershell
cd proofs
lake exe cache get              # Mathlib's prebuilt files
lake build                      # all modules
lake env lean AxiomAudit.lean   # expect: theorems using other axioms: 0
python count_theorems.py        # expect: total 229
cd ..
```

YOLO26's three certificate modules, `proofs/Proofs/Cert/Yolo26{n,s,m}.lean`, are generated from the bias and scale
bit patterns that a build dumps when `PT2N_FP_CERT` names a file (the build appends to it, so start from a new file). To
regenerate the YOLO26n module and compare it with the committed one:

```powershell
$env:PT2N_FP_CERT = "artifacts/fp_cert_yolo26n_bits.jsonl"
python research/qbuild.py --codes artifacts/qnative/yolo26n_q8gptq_c12/codes.npz --suffix _cert
Remove-Item Env:PT2N_FP_CERT
python research/fp_cert_summary.py artifacts/fp_cert_yolo26n_bits.jsonl
python research/fp_cert_lean.py artifacts/fp_cert_yolo26n_bits.jsonl proofs/Proofs/Cert/Yolo26n.lean Yolo26n
git diff proofs/Proofs/Cert/Yolo26n.lean
```

Expected: every entry is unchanged. Two layer labels in comments differ (`n886` and `n888` against the committed
`n892` and `n894`), because the compiler has numbered graph nodes differently since the certificate was made.

For s and m, `fp_cert_lean.py` takes extra arguments: `Yolo26s 10 10000000 28` and `Yolo26m 7 10000000 21`
(`docs/reports/2026-12-11-fpq-int8-results.md`, "Reproduce").

The 18 modules of the other generations come from their family builds: `python research/families/yfam_cert.py
--stems yolov8n` lowers the build as `research/families/build.py` does, dumps the bit patterns, re-checks every
channel in exact integer arithmetic and writes `proofs/Proofs/Cert/Yolov8n.lean` (section 11).
`proofs/README.md` lists what each module proves and what lies outside the proofs.

## 13. Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `C compilation failed ... always_inline function '_mm256_dpbusd_avx_epi32' requires target feature 'avxvnni'` | the CPU has no AVX-VNNI (section 1) |
| `FileNotFoundError` for `datasets/...` or `models/...` | run from the repository root; the scripts resolve these folders against the current directory |
| Ultralytics tries to download fonts or install packages | set `YOLO_OFFLINE=1` and `YOLO_AUTOINSTALL=false` (section 2) |
| Timings vary from run to run by more than a few percent | other load on the machine; the A/B scripts print the outside load per round, use their quiet rounds |
| `qbuild.py` results differ slightly from the paper's codes | check the calibration images against `docs/datasets.sha256` and the package versions against `requirements/main.txt` |
| A task or family driver cannot find Python | it starts `toolchain\py\Scripts\python.exe` (and `toolchain\ov\...` for OpenVINO); create the environments there |
