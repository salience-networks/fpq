# YOLO26 task baselines: the 35 official checkpoints as fp32 ONNX, parity-checked, plus a latency harness

Date: 2026-12-13. Ultralytics 8.4.234, torch 2.15.0+cpu, onnx 1.23.2, onnxruntime 1.32.0, onnxslim 0.1.99,
thop 2.2.5, Python 3.12.14; OpenVINO 2026.5.1 in `toolchain/ov`. Other agents' CPU-heavy jobs and a WSL
llama-server shared the machine the whole time, so **this report makes no latency claims**. The only timings taken
were labelled smoke tests of the harness.

## Files

| Path | Contents |
|---|---|
| `research/tasks/export_all.py` | export, params/GFLOPs, ONNX I/O, parity; one manifest line per model |
| `research/tasks/bench.py` | latency harness (engines `torch`, `ort`, `native`, `ov`), for a later run on a quiet machine |
| `artifacts/tasks/onnx/<stem>.onnx` | 35 files, 2,819 MiB in all (6 MiB `yolo26n-sem` to 240 MiB `yolo26x-seg`) |
| `research/results/tasks_manifest.jsonl` | 35 lines: stem, task, imgsz, params, gflops, ONNX path/opset/I/O/metadata, parity, timings, warnings |
| `research/results/tasks_bench.jsonl` | the labelled smoke test only (`"smoke": true`, label `SMOKE TEST ...`) |

## Result

- **All 35 exports succeeded** on the first attempt, through Ultralytics' own `Exporter`. No workarounds were needed.
- **All 35 pass parity** (ONNX Runtime vs the PyTorch module the exporter traced; criteria below).
- **Params and GFLOPs match the official table** for all 35, to its 0.1 precision. I compared them with the docs
  numbers transcribed in `docs/reports/2026-12-13-yolo26-task-comparison.md`.
- **The preprocessing is the real one.** For all 35, the parity input is bit-identical to what Ultralytics' own
  predictor feeds the exported ONNX file (`AutoBackend`).
- **`models/` is unchanged.** File names, sizes and modification times were identical before and after the full
  run. The exporter ran on copies in a scratch directory and the `.onnx` was moved to `artifacts/tasks/onnx/`.
- **OpenVINO 2026.5.1 cannot compile 15 of the 35 files as exported**: every segment, pose and obb model. This is an
  OpenVINO problem, not an export problem (details below). `bench.py` works around it with a rewrite that leaves
  the outputs bit-identical.

## Export settings

`Exporter(overrides={format: onnx, imgsz, batch: 1, nms: False}, ...)`, the same call `YOLO.export()` makes:

- fp32, batch 1, static shape, default opset (18 with torch 2.15; IR version 8), default `simplify=True`
  (onnxslim). The legacy TorchScript exporter (`dynamo=False`) is Ultralytics' default.
- **`nms=False`.** In 8.4.234 the export default `nms=None` means "external NMS" and exports the raw one-to-many
  output (e.g. `[1, 84, 8400]` for detect). `nms=False` keeps YOLO26's NMS-free one-to-one end2end head.
  `default.yaml` documents it: "False: NMS-free head if available". The ONNX metadata says `end2end: True` for the
  20 detect/segment/pose/obb files. The flag does not apply to semantic, depth or classify.
- **`max_det` is 1000**, the export/predict default (`PREDICT_MAX_DET`). It is not 300, which is the train/val
  default; `cfg/default.yaml` says "defaults: predict/export=1000, train/val=300". The existing
  `models/yolo26{n,s,m}_e2e.onnx` baselines also have 1000 rows.
- Input for every model: `images`, float32 `[1, 3, H, W]`, RGB in [0, 1].
- Input sizes (H x W): detect/segment/pose 640x640, obb 1024x1024, classify 224x224, semantic 1024x2048
  (Cityscapes protocol, imgsz=2048 long side), depth 768x768.

**Params / GFLOPs** follow the docs footnote: the fused model with the unused one-to-many branch removed
(`end2end=True`, then `fuse()`), non-export eval mode, batch 1, at the input size above. They come from
`ultralytics.utils.torch_utils.get_num_params` and `get_flops`, which uses thop with a stride-aware
extrapolation. A direct thop count at the full input size (`gflops_direct`) agrees for all 35. The manifest also
has the unfused checkpoint count (`params_checkpoint`, e.g. 2,572,280 vs 2,408,932 fused for yolo26n). The GFLOPs
of obb, semantic and depth are at their larger inputs, so they are not comparable with the 640 models.

## The 35 models

"dets match" counts the top torch detections that ORT reproduces. Top detections are those at score >= 0.25
(Ultralytics' predict default), or the 5 highest-scoring for pose and obb. The criteria are in the next section. "pre-top-k rel" is the max |ort - torch| / max |torch| over the decoded
predictions before the top-k. "kpt" is the max keypoint x/y difference.

| model | task | input (HxW) | params (M) | GFLOPs | ONNX outputs | parity |
|---|---|---|---:|---:|---|---|
| yolo26n | detect | 640x640 | 2.41 | 5.5 | `output0` 1x1000x6 float32 | PASS: 12/12 dets match; pre-top-k rel 5e-06 |
| yolo26s | detect | 640x640 | 9.50 | 20.9 | `output0` 1x1000x6 float32 | PASS: 14/14 dets match; pre-top-k rel 1e-05 |
| yolo26m | detect | 640x640 | 20.41 | 68.4 | `output0` 1x1000x6 float32 | PASS: 16/16 dets match; pre-top-k rel 1e-05 |
| yolo26l | detect | 640x640 | 24.81 | 86.8 | `output0` 1x1000x6 float32 | PASS: 19/19 dets match; pre-top-k rel 2e-05 |
| yolo26x | detect | 640x640 | 55.73 | 194.4 | `output0` 1x1000x6 float32 | PASS: 20/20 dets match; pre-top-k rel 7e-06 |
| yolo26n-seg | segment | 640x640 | 2.72 | 9.3 | `output0` 1x1000x38 float32<br>`output1` 1x32x160x160 float32 | PASS: 13/13 dets match, mask IoU 1.000; pre-top-k rel 6e-05 |
| yolo26s-seg | segment | 640x640 | 10.40 | 34.5 | `output0` 1x1000x38 float32<br>`output1` 1x32x160x160 float32 | PASS: 17/17 dets match, mask IoU 1.000; pre-top-k rel 4e-05 |
| yolo26m-seg | segment | 640x640 | 23.57 | 121.7 | `output0` 1x1000x38 float32<br>`output1` 1x32x160x160 float32 | PASS: 16/16 dets match, mask IoU 1.000; pre-top-k rel 2e-05 |
| yolo26l-seg | segment | 640x640 | 27.97 | 140.1 | `output0` 1x1000x38 float32<br>`output1` 1x32x160x160 float32 | PASS: 19/19 dets match, mask IoU 1.000; pre-top-k rel 4e-05 |
| yolo26x-seg | segment | 640x640 | 62.82 | 314.0 | `output0` 1x1000x38 float32<br>`output1` 1x32x160x160 float32 | PASS: 17/17 dets match, mask IoU 1.000; pre-top-k rel 2e-05 |
| yolo26n-sem | semantic | 1024x2048 | 1.63 | 23.8 | `output0` 1x1024x2048 uint8 | PASS: 99.9998% px agree (4 differ); logits rel 3e-06 |
| yolo26s-sem | semantic | 1024x2048 | 6.49 | 91.0 | `output0` 1x1024x2048 uint8 | PASS: 99.9999% px agree (2 differ); logits rel 3e-06 |
| yolo26m-sem | semantic | 1024x2048 | 14.30 | 305.5 | `output0` 1x1024x2048 uint8 | PASS: 99.9999% px agree (3 differ); logits rel 3e-06 |
| yolo26l-sem | semantic | 1024x2048 | 17.85 | 388.2 | `output0` 1x1024x2048 uint8 | PASS: 100.0000% px agree (1 differs); logits rel 9e-07 |
| yolo26x-sem | semantic | 1024x2048 | 40.13 | 866.9 | `output0` 1x1024x2048 uint8 | PASS: 100% px agree (0 differ); logits rel 2e-06 |
| yolo26n-depth | depth | 768x768 | 6.35 | 46.9 | `output0` 1x1x768x768 float32 | PASS: max rel 1e-05 |
| yolo26s-depth | depth | 768x768 | 13.21 | 68.0 | `output0` 1x1x768x768 float32 | PASS: max rel 1e-05 |
| yolo26m-depth | depth | 768x768 | 23.26 | 130.4 | `output0` 1x1x768x768 float32 | PASS: max rel 1e-05 |
| yolo26l-depth | depth | 768x768 | 27.65 | 157.0 | `output0` 1x1x768x768 float32 | PASS: max rel 2e-05 |
| yolo26x-depth | depth | 768x768 | 56.98 | 301.7 | `output0` 1x1x768x768 float32 | PASS: max rel 2e-05 |
| yolo26n-cls | classify | 224x224 | 2.81 | 0.4 | `output0` 1x1000 float32 | PASS: top-5 same; prob max abs 2e-06 |
| yolo26s-cls | classify | 224x224 | 6.72 | 1.5 | `output0` 1x1000 float32 | PASS: top-5 same; prob max abs 2e-06 |
| yolo26m-cls | classify | 224x224 | 11.62 | 4.8 | `output0` 1x1000 float32 | PASS: top-5 same; prob max abs 3e-07 |
| yolo26l-cls | classify | 224x224 | 14.10 | 6.0 | `output0` 1x1000 float32 | PASS: top-5 same; prob max abs 2e-06 |
| yolo26x-cls | classify | 224x224 | 29.61 | 13.5 | `output0` 1x1000 float32 | PASS: top-5 same; prob max abs 9e-07 |
| yolo26n-pose | pose | 640x640 | 2.93 | 7.6 | `output0` 1x1000x57 float32 | PASS: 5/5 dets match, kpt 9e-05 px; pre-top-k rel 4e-06 |
| yolo26s-pose | pose | 640x640 | 10.36 | 24.1 | `output0` 1x1000x57 float32 | PASS: 5/5 dets match, kpt 6e-05 px; pre-top-k rel 1e-06 |
| yolo26m-pose | pose | 640x640 | 21.54 | 73.3 | `output0` 1x1000x57 float32 | PASS: 5/5 dets match, kpt 6e-05 px; pre-top-k rel 1e-06 |
| yolo26l-pose | pose | 640x640 | 25.93 | 91.7 | `output0` 1x1000x57 float32 | PASS: 5/5 dets match, kpt 6e-05 px; pre-top-k rel 3e-06 |
| yolo26x-pose | pose | 640x640 | 57.56 | 202.3 | `output0` 1x1000x57 float32 | PASS: 5/5 dets match, kpt 6e-05 px; pre-top-k rel 2e-06 |
| yolo26n-obb | obb | 1024x1024 | 2.45 | 14.8 | `output0` 1x1000x7 float32 | PASS: 5/5 dets match, angle 6e-07 rad; pre-top-k rel 9e-06 |
| yolo26s-obb | obb | 1024x1024 | 9.76 | 56.7 | `output0` 1x1000x7 float32 | PASS: 5/5 dets match, angle 1e-06 rad; pre-top-k rel 8e-06 |
| yolo26m-obb | obb | 1024x1024 | 21.21 | 184.9 | `output0` 1x1000x7 float32 | PASS: 5/5 dets match, angle 3e-07 rad; pre-top-k rel 2e-05 |
| yolo26l-obb | obb | 1024x1024 | 25.61 | 232.4 | `output0` 1x1000x7 float32 | PASS: 5/5 dets match, angle 3e-07 rad; pre-top-k rel 1e-04 |
| yolo26x-obb | obb | 1024x1024 | 57.56 | 520.1 | `output0` 1x1000x7 float32 | PASS: 5/5 dets match, angle 1e-07 rad; pre-top-k rel 3e-05 |

Output layouts: detect `[x1, y1, x2, y2, score, class]`; segment the same plus 32 mask coefficients, with
`output1` the 32 prototype masks at 160x160; pose the same 6 plus 17 x (x, y, visibility); obb
`[cx, cy, w, h, score, class, angle]`; classify softmax probabilities; semantic the class map after the head's 8x
bilinear upsample and ArgMax (uint8); depth metric depth after exp and 4x bilinear upsample. The yolo26x-pose and
yolo26x-obb parameter counts really are this close (57,557,832 vs 57,559,452).

## Parity method

- **Image.** `datasets/coco/images/val2017/000000000139.jpg` for every task. This is a numerical check only.
- **Preprocessing.** As Ultralytics' predictor does it for a static export. Detect, segment, pose, obb and semantic
  use LetterBox to the export size (centred, pad 114). Depth stretches the image to 768x768
  (`DepthPredictor.scale_fill`). Classify uses `classify_transforms` (shorter side to 224, bilinear with
  antialias, centre crop). All tasks then convert BGR to RGB and divide by 255. Each tensor was compared
  bit-for-bit with the real predictor's `preprocess()` on the exported file, and all 35 matched.
- **Engines.** PyTorch eager runs `Exporter.model`, the module the exporter traced (fused, export mode, same
  head). ONNX Runtime runs on the CPU EP with ORT_ENABLE_ALL, sequential, 6 threads. The harness's own replica of
  the export-mode module (`export_mode_model`, used by `bench.py`) is bit-identical to `Exporter.model` for all 35.
- **Per output.** Max abs and relative differences. For end2end heads, the decoded predictions before the top-k
  are also compared; they are exposed as an extra output of an in-memory copy of the ONNX graph. For semantic,
  the upsampled logits before the ArgMax are compared the same way.
- **Task-level criteria.**
  - det/seg/pose/obb: every top detection (score >= 0.25, or the 5 highest when fewer pass) must be matched by
    the same class with IoU >= 0.99 (probiou for obb) and a score difference <= 1e-3. Segment adds mask IoU >= 0.99,
    pose adds keypoints within 0.5 px.
  - classify: the same top-5.
  - semantic: >= 99.99% of the class-map pixels agree.
  - depth: max |ort - torch| / torch <= 1e-3.
- **Verdict.** PASS needs the task-level check, a numerical max rel <= 1e-3 on the order-free tensors and equal
  shapes. WARN means the task-level check passed but the numerical one did not. FAIL is anything else. All 35 are
  PASS. The worst order-free relative difference is 1.1e-4 (yolo26l-obb, pre-top-k).

## Caveats

- **The top-k row order is only stable at the top.** The `[1, 1000, k]` end2end outputs are identical in order for
  the leading 257-600 rows (detect), 229-344 (segment), 39-125 (pose) and 82-136 (obb). Past that, rows with
  near-tie scores (around 1e-3 and below) swap places. The full-tensor `output0` max abs is therefore large, for
  example 457 for yolo26n, because the coordinates belong to different boxes. That is why parity compares the
  order-free pre-top-k tensor and the matched top detections. Anyone comparing whole outputs should compare rows
  as sets, or only the high-score rows.
- **OBB probiou tops out below 1.** Identical rotated boxes give probiou 0.99953 because of the epsilon in
  Ultralytics' `batch_probiou`. Every matched obb box reached that value, and the coordinates differ by about
  1e-4 px.
- **Pose and obb were checked on their top 5.** Image 139 has fewer than 5 detections at score >= 0.25 for the
  pose and obb models (obb is a DOTA model), so the 5 highest-scoring detections were compared instead.
- **Semantic pixel disagreements are ties.** The 0-4 differing pixels per model are near-ties, with a top-2 logit
  margin of at most about 1.2e-5.
- **Exporter warnings** (recorded per model in the manifest). All 35 raise torch's DeprecationWarning for the
  legacy TorchScript-based ONNX export, plus "The feature will be removed...". The 20 end2end models also raise a
  TracerWarning (tensor converted to a Python bool). That warning is harmless for a static-shape trace, and the
  parity results confirm the graphs.

## Export failures

None: 35/35 `status: ok`, 35/35 PASS, so nothing needed special handling. If an export or a parity run had
failed, `export_all.py` would have written a manifest line with `status: error` and the traceback, then moved on
to the next model.

## OpenVINO

I compiled all 35 files with OpenVINO 2026.5.1 (CPU, f32). The detect, semantic, depth and classify files compile
as exported (20/35). Every segment, pose and obb file fails (15/35) with the same error:

```
While validating node 'opset6::GatherElements /model.23/GatherElements_2 (opset1::Transpose ...:f32[1,8400,116],
opset3::Broadcast ...:i64[1,1000,4])': Shapes [1,8400,116] and [1,1000,4] are not consistent
```

The ONNX files are valid. The box `GatherElements` reads from a constant `Slice` (last axis, 0:4), so its data
is `[1, N, 4]`. OpenVINO's compile pipeline drops that Slice and then rejects the GatherElements node it produced:
in the error, the node's data input is the Transpose in front of the Slice. A `simplify=False` export fails the
same way (checked on the three n models), so onnxslim is not the cause. Detect compiles; its head feeds the
GatherElements from a `Split` instead.

When OpenVINO rejects the original file, `bench.py`'s `ov` engine runs a temporary copy instead. In the copy, each
such Slice feeding a GatherElements becomes a `Gather` of the same elements (constant indices start..end-1 on the
same axis). For all 15 affected files:

- ONNX Runtime gives bit-identical outputs on the rewritten copy.
- OpenVINO compiles the copy.
- On the n models, OpenVINO's outputs agree with ONNX Runtime's to within 2.4e-4 in the leading 10 rows (pixel
  coordinates).

The rewrite is recorded in `engine_info.rewrite`, and every bench run checks each engine's outputs against ONNX
Runtime.

## Latency harness: `research/tasks/bench.py`

This is meant to run later, on a quiet machine. For each model and thread count it starts one fresh worker
process. Inside that worker the engines run interleaved, round by round, so slow drift and foreign load hit all of
them alike.

### Engines

All engines run fp32, batch 1, at the static input size. The input is the parity image, preprocessed as above;
`--input random` uses noise instead.

| engine | what runs |
|---|---|
| `torch` | Eager PyTorch with `torch.set_num_threads(T)` and `inference_mode`. The default, `--torch-mode export`, is the export-mode forward: the module the ONNX exporter traces (fused, one-to-one head with its top-k, the export upsampling), so the work matches the ONNX graph. `--torch-mode plain` runs the ordinary `YOLO().model` forward (unfused, one-to-many head, no top-k); that is different work and is for reference only. |
| `ort` | ONNX Runtime CPU EP: `intra_op_num_threads=T`, `inter_op_num_threads=1`, `ORT_SEQUENTIAL`, `ORT_ENABLE_ALL`. |
| `native` | A compiled DLL of our engine, called through ctypes the way `research/qbench_ab.py` and `research/bitexact.py` call it (qnative `NativeModel`'s C API, copied): `pt2n_init_spin(T, spin_us)` (or `pt2n_init(T)`), then `pt2n_run` on caller-owned buffers sized from `pt2n_signature()`. Give `--native stem=path` (repeatable) or `--native-dir` (`<stem>.dll` or `<stem>/<stem>.dll`). Models without a DLL skip this engine. |
| `ov` | Optional task 3: OpenVINO in `toolchain/ov`'s own Python, as a subprocess (latency hint, 1 stream, `INFERENCE_NUM_THREADS=T`, f32 precision hint, P-cores only when pinned), configured like `research/ov/ov_bench.py`. Includes the rewrite fallback above. |

### Method

- **Pinning**, as in `qbench_ab.py`, by process affinity. T=1 runs on CPU 10 (a P-core). T<=8 runs on the first T of
  P-cores 1, 10, 11, 12, 13, 22, 23, 0. More threads run unpinned. `--no-pin` turns it off.
- **Warm-up.** `--warmup` runs per engine, capped at `--warmup-s` seconds.
- **Output check.** Each engine's outputs are compared with ONNX Runtime's (`output_check`): all outputs, the first
  10 rows of an end2end `output0`, and pixel agreement for the semantic map.
- **Rounds.** `--rounds` rounds of `--iters` timed runs per engine. The engine order rotates every round and
  reverses every other round. Before each block there is a `--pause-ms` sleep (default 250 ms, longer than
  Intel OpenMP's 200 ms spin). Engines with a warm median <= `--wake-max-ms` also get one untimed wake-up run.
  `--block-ms` sizes the blocks for slow models instead of a fixed `--iters`.
- **Foreign load.** The other processes' CPU load is recorded for every block. `--gate` adds `qbench_ab.py`'s gate:
  - before each round, wait until the foreign load stays under 1.5 cores for 0.3 s (at most `--gate-wait` s);
  - wait while a `native_map.py` evaluation runs;
  - add statistics over the quiet rounds (`stats_quiet`: every block under 2.5 cores).
- **Output.** One JSON line per (model, threads, engine) is appended to `research/results/tasks_bench.jsonl`. It
  holds:
  - `stats_all`: min / median / p90 / mean over all timed runs, plus per-round medians and their median;
  - the paired per-round ratio to ORT;
  - foreign load, `output_check`, `engine_info` (versions, configuration, rewrite) and `skipped` engines;
  - `settings` and `machine` (CPU, P-cores, OS, versions);
  - `smoke` and `label`.

### How to run (quiet machine)

```
:: all 35 models; torch, ORT, OpenVINO; 1 thread pinned to CPU 10 and 8 threads on the P-cores; with the gate
toolchain\py\Scripts\python.exe research\tasks\bench.py --models all --engines torch,ort,ov --threads 1,8 --gate
:: with our engine: one DLL per model
toolchain\py\Scripts\python.exe research\tasks\bench.py --models n --engines torch,ort,native,ov --threads 1,8 --gate --native-dir <dir>
toolchain\py\Scripts\python.exe research\tasks\bench.py --models yolo26n --engines torch,ort,native --threads 1,8 --gate --native yolo26n=artifacts\qnative\yolo26n_fp32\yolo26n_fp32.dll
:: large models at 1 thread take seconds per run: size blocks by time, fewer rounds
toolchain\py\Scripts\python.exe research\tasks\bench.py --models l,x --engines torch,ort,ov --threads 1,8 --gate --block-ms 3000 --rounds 10
```

`--models` takes stems, a scale letter (its 7 models) or `all`; the defaults are 10 warm-up runs, 20 rounds and
10 runs per block. Each worker is killed with its children after `--worker-timeout` (default 7200 s) and recorded
as an error. That bound matters at T=1 for the largest models: yolo26x-sem is 867 GFLOPs per run.

### Smoke test (labelled; not a latency measurement)

The command (run `20261213T074713`; 2 warm-up runs, 3 rounds x 3 runs):

```
bench.py --smoke --models yolo26n,yolo26n-cls,yolo26n-seg --engines torch,ort,native,ov --threads 1,6
         --native yolo26n=artifacts/qnative/yolo26n_fp32/yolo26n_fp32.dll --gate --gate-wait 3 --worker-timeout 600
```

It wrote 20 records to `research/results/tasks_bench.jsonl`, all with `"smoke": true` and the SMOKE label.

- **Every engine ran in every worker.** torch, ort and ov ran all three models at T=1 and T=6. native ran yolo26n
  (the existing qnative fp32 detection library is the only DLL given); for cls and seg it is recorded as skipped.
  OpenVINO ran yolo26n-seg through the rewrite.
- **Outputs agree with ONNX Runtime.**

  | engine | output0, first 10 rows (pixel units) | seg prototypes (`output1`) | classify probabilities |
  |---|---|---|---|
  | torch | <= 3.1e-4 | <= 9.9e-5 | <= 1.7e-6 |
  | OpenVINO | <= 2.7e-4 | 3.1e-5 | 1.0e-6 |
  | native (yolo26n only) | <= 7.6e-5 | n/a | n/a |

- **The machine was saturated, so the numbers mean nothing.** Foreign load was 13-24 cores (median per engine
  and worker). The gate never found a quiet round (`quiet_rounds` 0); each round waited its 3 s cap and then ran.
  For example, torch at 6 threads was far slower than at 1 thread because the P-cores it was pinned to were
  oversubscribed.

Two scratch checks outside the official file also passed. yolo26n-pose and -obb ran on ort and ov, with the
rewrite. yolo26n-sem, -depth and -pose ran on torch, ort and ov. Semantic class maps differed from ORT's in 5 pixels
(torch) and 2 pixels (OpenVINO) out of 2,097,152. Depth max abs was 5.4e-5 (torch) and 4.6e-5 (OpenVINO).

The earlier smoke runs found three problems, all fixed before this run:

1. **A hang.** With `--gate`, the worker waited on itself. The gate's process match (`native_map.py` anywhere in a
   command line) matched the worker's own venv launcher, whose command line carried `--gate-procs native_map.py`.
   - Now this run's own process family is excluded.
   - Only a script argument matches, not the value after `--gate-procs`.
   - The gate logs what it is waiting for.
2. **OpenVINO could not compile yolo26n-seg.** The rewrite fallback above fixes it.
3. **OpenVINO outputs were not checked.** The sub-worker now returns its outputs, and every engine's outputs are
   compared on all output tensors.

Robustness changes made at the same time:

- Each worker has a timeout and is killed with its children (the venv launcher and the OpenVINO sub-worker).
- Reader threads drain the OpenVINO pipes, and every answer has a timeout.
- Each worker gets its own temporary directory under `--work`, and the coordinator removes it afterwards, even
  after a kill. A forced timeout (`--worker-timeout 4`) left no processes and no files behind.
- Workers start with the environment from before Ultralytics was imported (that import sets `OMP_NUM_THREADS=1`).

## Reproduce

```
toolchain\py\Scripts\python.exe research\tasks\export_all.py                     # all 35; n of every task first
toolchain\py\Scripts\python.exe research\tasks\export_all.py --only yolo26n-seg  # one model; manifest line upserted
```

The full run took about 3 minutes of wall time at 6 threads on the shared machine.
