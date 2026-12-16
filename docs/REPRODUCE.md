# Reproducing the paper

This file maps each table and section of the paper (`paper/main.pdf`) to the commands that produced its numbers,
the files in this repository that record them, and the values to expect. `docs/GUIDE.md` covers setup, data and
every tool in detail. `paper/ledger/first-party-results.md` lists every number in the paper with its source.

All measurements come from one machine (Intel Core Ultra 7 270K Plus, Windows 11, torch baselines under WSL2),
taken from 11 to 14 December 2026. Two reports hold the record: `docs/reports/2026-12-14-yolo-family-study.md` for
the 21 detectors of Section 7, and `docs/reports/2026-12-11-fpq-int8-results.md` ("the report") for
YOLO26 and the development rounds; its "Reproduce" section lists the commands of every round.

You can check the work at three levels:

1. **Check the records**, on any machine. This covers the proofs, the figures and the YOLO26 accuracy numbers
   recomputed from the published predictions.
2. **Rebuild and re-measure accuracy and exactness**, on a CPU with AVX-VNNI.
3. **Re-measure speed**, which only compares with the paper on its CPU model and a quiet machine.

## 1. Check the records

### The proofs (Section 5, Tables 3 and 16, Appendix B)

```powershell
cd proofs
lake exe cache get
lake build                      # all modules, including the 21 generated certificates
lake env lean AxiomAudit.lean   # the axioms every theorem depends on
python count_theorems.py        # theorem and lemma declarations per module
```

Expected: the build succeeds and the audit prints `theorems using other axioms: 0`, with only `propext`,
`Classical.choice` and `Quot.sound` used. `count_theorems.py` ends with `total 229`, matching Table
3. The GitHub workflow `.github/workflows/proofs.yml` runs these steps, plus a check that no file
contains `sorry`, on every change to `proofs/`.

### YOLO26 accuracy from the published predictions (Section 8)

The release `v1.0.0` carries `fpq-coco-predictions-v1.0.0.zip`: the per-image COCO predictions of the 33 YOLO26
runs behind the accuracy numbers. `research/results/predictions_manifest.csv` lists them, with the paper item each
one backs.

```powershell
python scripts/score_predictions.py fpq-coco-predictions-v1.0.0.zip
```

Expected: each run's mAP50-95 and mAP50 equal the recorded values, which `research/results/map.jsonl` and
`abl_map.jsonl` also hold. On the test machine the largest difference over all 33 runs was 1.1e-16. You need only
`datasets/coco/annotations/instances_val2017.json` (`docs/GUIDE.md`, "Data") and `faster-coco-eval`. The family
study records each run's metrics (`research/families/results/task_val.jsonl`) but not its per-image predictions.

### The figures (Figures 2 to 6)

```powershell
python paper/make_figures.py --check-only   # recompute the plotted values and compare them with the tables
python paper/make_figures.py                # also redraw paper/figures/*.pdf and docs/img/*.svg
```

Expected: `365 values recomputed from the records; all match the paper's tables.` The script reads the
same records as the tables and computes them the way the summary scripts do; it reads Table 9
from `paper/main.tex` and checks each row there. It stops at the first value that differs. It needs only
`matplotlib`, which `requirements/main.txt` pins.

| Figure | File | Data |
|---|---|---|
| 2: accuracy change of the 21 detectors | `family-accuracy` | Table 4: `research/families/results/task_val.jsonl` |
| 3: speed-ups on the 21 detectors | `family-speed` | Table 5: `research/families/results/bench.jsonl` |
| 4: YOLO26n against PyTorch | `latency-engines` | Table 8: `torch_round16_wsl.jsonl`, `raw/console/round18_sparse_n.txt` |
| 5: speed after each step | `speed-progress` | Table 9 |
| 6: the seven YOLO26 tasks | `tasks-speed-acc` | Tables 13 and 14: `tasks_bench.jsonl`, `task_val_sweep_*.jsonl` |

## 2. Rebuild and re-measure accuracy and exactness

The commands below follow `docs/GUIDE.md` sections 4, 6, 7 and 11. They need the checkpoints
(`python scripts/fetch_checkpoints.py` and `python research/families/download_weights.py`, checked against
`docs/checkpoints.sha256`), COCO val2017, COCO128 and the 32 calibration images (`docs/datasets.sha256`).

### The 21 detectors (Section 7, Tables 4 and 6)

`docs/GUIDE.md` section 11 builds the 21 FPQ libraries, quantizes the static int8 baselines and the control, and
scores every engine on COCO val2017 (`yfam_pipeline.py`). Expected, per model and engine, the `map50_95` recorded
under the tag `fam_<stem>_<engine>` in `research/families/results/task_val.jsonl`; `yfam_summary.py` rebuilds
Table 4 from them. The control prints, for every convolution, that its int8 weights equal FPQ's
(`research/families/results/yfam_logs/quant_ortg_<stem>.txt`).

`yfam_band.py` builds a band variant of each detector and checks it against the default build, bit for bit, on
letterboxed, random and synthetic edge-case inputs at 1 and 8 threads. Expected: 21 of 21 identical
(`research/families/results/yfam_band_check.txt`).

### YOLO26: weight codes and final builds (Section 8)

GPTQ runs once per model. Every later build reuses its codes:

```powershell
python research/qbuild.py --wq gptq --suffix _c12                       # YOLO26n
python research/qbuild.py models/yolo26s.pt --wq gptq --suffix _r5      # YOLO26s
python research/qbuild.py models/yolo26m.pt --wq gptq --suffix _r5      # YOLO26m
```

Every YOLO26n build in Section 8 uses the codes of `_c12`, and every s or m build the codes of its `_r5`
build. We checked that their `codes.npz` arrays are identical across all the builds used.

| Model | Builds | Flags |
|---|---|---|
| YOLO26n | `_r18s`, its twin `_r18st` (`--transpose`), the combined library `_r18sc` (`--twin ..._r18st`) | `--attn 1 --rfw --band "--sparse=300,0.001"` |
| YOLO26s, YOLO26m | the same three | the same, plus `--wino` |

The exact command lines are in `docs/GUIDE.md`, "The paper's final builds".

### YOLO26 accuracy (COCO val2017, 5,000 images)

| Row | Command (`docs/GUIDE.md` sections 7 and 9) | Run tag in `map.jsonl` | Paper |
|---|---|---|---|
| fp32 reference | `native_map.py --engine torch` (`--weights` for s, m) | `e2e_fp32_torch`, `s_e2e_fp32_torch`, `m_e2e_fp32_torch` | 0.40278 / 0.47730 / 0.52506 |
| FPQ int8, final builds | `native_map.py --engine native --lib <_r18s> --lib-t <_r18st>` | `r18sparse`, `s_r18sparse`, `m_r18sparse` | 0.40176 / 0.47648 / 0.52437 |
| PyTorch PT2E int8 (Table 8) | `run_tc.sh TC_NO_BINARY=1 -- --mode int8 ... --map` (WSL) | `research/results/torch_round16_wsl.jsonl`, third row | 0.39016 |

`native_map.py --engine native` with the plain fp32 build (`qbuild.py --fp32`) reproduces PyTorch's 0.40278 (tag
`e2e_native_fp32`), which checks the harness itself. With `--ref-lib <dense> --ref-lib-t <dense twin>`, the
final-build run also checks that every row the validator reads equals the dense build's. The paper reports
0 differing images on all 5,000 for n, s and m. The earlier ONNX Runtime and OpenVINO int8 runs of the final
YOLO26 builds' round 5 (tags `e2e_ort_qdq_int8`, `e2e_openvino_nncf_int8`) stay in `map.jsonl`; the paper compares
the toolchains on the family builds instead (Table 4).

### Exactness of the accelerations (Section 4)

| Acceleration | Check | Paper |
|---|---|---|
| Band reuse, YOLO26's final builds | `band_check.py REF.dll BAND.dll --inputs research/results/band_inputs200.npz --n 60 --threads 1 8 16`, and `native_map.py` with and without `--band`, comparing the two `predictions.json` byte for byte | byte-identical on 5,000 images (raw outputs: `research/results/raw/r13/map_*`) |
| Band reuse, the 21 family builds | `python research/families/yfam_band.py` | 21 of 21 bit-identical (Table 6) |
| Sparse box head | `sparse_check.py DENSE.dll SPARSE.dll --inputs ... --n 200 --threads 1 8 16 [--select]`, and the `--ref-lib` run above | no visible row differs |
| Scheduler changes (round 14) | `native_map.py` before and after, `predictions.json` compared | identical (report, round 14; scores in `research/results/raw/r14/map_*`) |
| Carry-sparse Winograd | in the network: build with `--wino --cflags=-DQ8W_CHECK`, then `python research/kernels/wcs_q8w_netcheck.py <engine.dll>`; on dumped layers: `research/kernels/wcs_q8w_test.c` (instructions in its header) | exact on every output against direct convolution on the same 2-row grids |

### The per-model certificates (Section 5, Table 16)

Follow `docs/GUIDE.md` section 12 to regenerate `proofs/Proofs/Cert/Yolo26{n,s,m}.lean` from a fresh build's
bias and scale bit patterns. Expected: every entry equals the committed module's. Only two layer labels in comments
differ, because graph nodes are numbered differently since the certificate was made. The committed bit patterns are in
`research/results/fp_cert_yolo26*_bits.jsonl`. The other 18 modules come from `research/families/yfam_cert.py`
(data in `research/families/results/certs/`).

### The exhaustive fp32 checks (Section 5)

Compile and run the C programs of `docs/GUIDE.md` section 6 (all 2^32 inputs each). Compare their output with
`research/results/gce_check_d3.txt`, `gce_check_d3_ftz.txt`, `silu_relerr_check.txt` and `gce2_check.txt`. For the
deployed SiLU, expect a minimum of −0.278444 and an absolute error of at most 6.79e-5.

### The accuracy of each step (Table 11)

| Item | Command | Record |
|---|---|---|
| Table 11, the ablation (PyTorch emulation of each quantization step) | `python research/extra/abl_map.py` (see `research/extra/README.md`) | `research/results/abl_map.jsonl` |
| Each round's builds | the report's "Reproduce" commands, scored with `native_map.py` | `map.jsonl` (tags in `predictions_manifest.csv`) |

## 3. Re-measure speed

Timings depend on the CPU, and the paper's come from one machine whose cores it shared with an unrelated server,
which is why the harnesses wait for quiet. On another machine, set `FPQ_P_CORES` and `FPQ_SINGLE_CORE`
(`docs/GUIDE.md` section 8) and compare ratios between engines, not absolute times.

| Paper item | Command | Record |
|---|---|---|
| Table 5: the 21 detectors, seven engines | `python research/families/yfam_sweep.py` (steps 1 to 3) | `research/families/results/bench.jsonl`, labels `yfam_sweep_*` |
| Table 6, time column | `yfam_sweep.py` step 4 (`band_bench.py`, default against band build) | `research/families/results/yfam_band_bench.txt` |
| Section 7.5: profiles of the n models | `yfam_sweep.py` step 5 (`prof_layers.py`) | `research/families/results/prof_<stem>_q8_yfam.json` |
| Table 7: NMS | `yfam_sweep.py` step 6 (`yfam_nms.py`) | `research/families/results/yfam_nms.json` |
| Table 8: PyTorch rows | `research/eval/run_tc.sh` (three commands, `docs/GUIDE.md` section 9) and `research/eval/tc_sweep.sh` for eager | `torch_round16_wsl.jsonl`, `torch_compile_wsl.jsonl` |
| Table 8: FPQ rows | `band_bench.py 1 5 <_r15c> <_r18sc> --inputs ... --n 100 --select --select-all`, and likewise at 8 and 16 threads | `research/results/raw/console/round15_twin_n.txt`, `round18_sparse_n.txt` |
| Table 9: the speed progression | each round's `qbench.py`, `qbench_ab.py` or `band_bench.py` runs | `fpq_bench_pinned.json`, `fpq_round3_bench.json`, `fpq_round*_bench.jsonl`, `fpq_round13b_band_*.txt` |
| Table 10: the accelerations | `research/extra/time_band.py` (band reuse), `band_bench.py` pairs | `fpq_round13b_band_*.txt`, `research/results/raw/r13`-`r18` |

`docs/DATA.md` describes every record file. The `raw/` folder holds the console output of the runs as printed.
Four outputs were only printed to the console at the time; they are in `raw/console/`, copied from the run log,
each with the command that produced it.

## 4. The YOLO family, the other tasks and the classifiers

| Paper item | Commands | Records |
|---|---|---|
| Section 7, Tables 4 to 7: the 21 detectors | `docs/GUIDE.md` section 11, "The 21 detectors" | `research/families/results/` (`yfam_summary.md`; `yfam_tables.tex` and `yfam_numbers.json` hold the paper's table bodies and numbers) |
| Section 8.7, Tables 12 to 14: seven YOLO26 tasks at five scales | `docs/GUIDE.md` section 10: `export_all.py`, `tasks_builds.py`, `run_val_all.py`, `run_bench_all.py`, then `summarize_val.py` and `summarize_bench.py` | `task_val_sweep_*.jsonl`, `tasks_bench.jsonl`, `tasks_builds.jsonl`, `task_val_summary.md`, `tasks_bench_summary.md` |
| Appendix D, Table 17: six ImageNet classifiers | `docs/GUIDE.md` section 11, "The ImageNet classifiers" | `research/families/results/` (`summary.md` holds the tables) |

The summary scripts rebuild the paper's tables from the records, so a rerun can be compared table for table.

## 5. Checked from a fresh clone

Before the v1.0.0 release, the repository was cloned into an empty folder on the paper's machine. The checkpoint came
from `fetch_checkpoints.py`, and the COCO and calibration data were the same files. Running the commands above gave:

| Step | Result |
|---|---|
| GPTQ (`qbuild.py --wq gptq --suffix _c12`) | `codes.npz` identical to the paper's: all 188 arrays, bit for bit |
| The final builds `_r18s`, `_r18st`, `_r18sc` | outputs bit-identical to the paper's builds on 42 inputs at 1 and 8 threads (`bitexact.py`) |
| Accuracy of `_r18s` with its twin, 5,000 images | mAP50-95 0.40176141924939673, as in the paper; `predictions.json` byte-identical to the published `r18sparse` file |
| The Python example of `docs/GUIDE.md` section 5 | runs; portrait images go to the twin |
| The YOLO26n certificate | all 160 records of bit patterns identical; two comment labels differ (above) |
| The proofs, on GitHub's runners (`proofs.yml`) | build passes; 193 theorems at v1.0.0; only the standard axioms; no `sorry` |

The family study (Section 7) was run from the working tree that produced the paper, not from a fresh
clone.

## 6. Known limits

- Reproduction has been checked only on the paper's machine. The int8 arithmetic is integer and exact, but the
  fp32 parts (depthwise convolutions, the activation, the stem) are compiled with `-march=native`, so on another
  CPU they may round differently and change mAP in the last digits.
- Cityscapes and the ImageNet validation set need registration and are not downloaded by any script here. The
  paper uses the public cityscapes8 sample and ImageNetV2 instead (Section 8.7 and Appendix
  D).
- The PyTorch baselines need Linux or WSL2. The Linux build of the engine (`.so`) exists but has not been tested.
