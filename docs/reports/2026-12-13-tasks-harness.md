# Task accuracy harness: torch fp32 vs ONNX Runtime fp32 vs native int8, through Ultralytics' own validators

Date: 2026-12-13. Ultralytics 8.4.234, torch 2.15.0+cpu, onnxruntime 1.32.0, Python 3.12.14. All runs at 6 threads
on a shared machine; this report makes no latency claims.

Files:
- `research/eval/task_val.py`: the CLI (all 7 tasks, engines `torch`, `ort`, `native`)
- `research/eval/native_engine.py`: ctypes wrapper of a native library, output adapter, ONNX Runtime session
  stand-in, native-vs-ORT check, ONNX Runtime loopback self-test (`--lib @ort`)
- `research/eval/test_native_engine.py`: synthetic unit checks of the adapter and the check (no DLL needed)
- `research/results/task_val.jsonl`: one JSON record per run (smoke runs are tagged `smoke_*`, full runs `full_*`)
- run directories: `research/results/runs/task_val/<tag>/` (plots are off). COCO-style sets make Ultralytics write
  a `predictions.json` of about 100 MB; the harness deletes it after scoring unless `--keep-json` is given

## 1. Result in one paragraph

All three engines run through `YOLO(path, task=...).val(...)` and share every line of Ultralytics except the forward
pass. On the seven tiny Ultralytics sets, torch and ONNX Runtime give the same metrics to 5 decimals for every task
(worst gaps: 1e-5 on segment mask mAP and on depth silog). The existing detection DLL
(`yolo26n_q8gptq_r13rfw`) runs end to end behind the hook: coco8 box mAP50-95 0.69078 int8 vs 0.69272 fp32.
For the other six tasks there is no native build yet. There, the native path was tested with `--lib @ort`, which
routes the input through a second ONNX Runtime session acting as the library. On all 7 tasks it gives the same
metrics dict as `ort`, with bit-identical outputs.
On full COCO val2017 (5000 images, 640x640 letterbox, rect=False) the box mAP50-95 is **0.402782 torch, 0.402780
ONNX Runtime and 0.401775 native int8**. The earlier numbers in `research/results/map.jsonl` (old detection harness
`native_map.py`) are 0.402779 for e2e torch fp32 and 0.40177549898167825 for r13rfw. The new harness reproduces the
r13rfw number bit for bit, and mAP50 matches too (0.5580186289373684). So the hook adds no error of its own.

## 2. The native engine contract

**Input**, every task: the ONNX export's input `images`, float32 `[1, 3, H, W]`, RGB, values in [0, 1], NCHW,
batch 1. It is preprocessed exactly as Ultralytics feeds the ONNX model (the harness passes the same tensor).

**Outputs**: exactly the ONNX export's outputs, in the same order, with the same shapes, dtypes and meaning. The
table describes the official exports in `artifacts/tasks/onnx/`. Every scale has the same contract except for the
model size. I checked the n-scale files: their metadata is `nms=False`, `dynamic=False`, `batch=1`, `simplify=True`,
and their contracts are identical to my scratch exports.

| Task | Input [H, W] and preprocessing (done by Ultralytics) | ONNX outputs | What the export bakes in | What Ultralytics' validator does with it |
|---|---|---|---|---|
| detect | 640x640. The long side is resized to 640 (cv2 linear; small images are upscaled), then the image is center-padded with 114 | `output0` [1, 1000, 6] f32 | One-to-one head. Boxes are decoded to xyxy in input pixels; scores are sigmoids. Top-k with k = max_det = 1000 (this version's export default `PREDICT_MAX_DET`): first the anchors by their best class score, then the (anchor, class) pairs. Rows are sorted by descending score: `[x1, y1, x2, y2, score, class]` | No NMS (end2end). It keeps rows with score > conf (0.001), up to max_det (300, raised to the dataset's largest per-image object count), and scales the boxes back to the original image |
| segment | 640x640, letterboxed as detect | `output0` [1, 1000, 38] f32 and `output1` [1, 32, 160, 160] f32 | Detect rows plus 32 mask coefficients. `output1` holds the stride-4 prototypes | Filters rows as detect, then builds masks as sigmoid(coef @ proto), cropped to the box and upsampled (`process_mask`; `process_mask_native` when scoring against the COCO JSON) |
| pose | 640x640, letterboxed as detect | `output0` [1, 1000, 57] f32 | Detect rows plus 17 x (x, y, visibility). x and y are decoded to input pixels, (k + anchor) * stride; visibility is a sigmoid | Filters rows as detect, reshapes the keypoints to (17, 3), then OKS mAP |
| obb | 1024x1024, letterboxed as detect | `output0` [1, 1000, 7] f32 | `[cx, cy, w, h, score, class, angle]` in input pixels. The angle is the raw OBB26 head output in radians (no sigmoid) | Filters rows as detect, but the default conf is 0.01. Then rotated-IoU mAP |
| classify | 224x224. torchvision Resize (short side to 224, bilinear), CenterCrop 224, ToTensor; no mean/std normalization | `output0` [1, 1000] f32 | Softmax probabilities | Top-1 and top-5 via argsort |
| semantic | 1024x2048. The long side is resized to 2048, then the image is letterboxed to 1024x2048, so Cityscapes frames are used at native resolution | `output0` [1, 1024, 2048] **uint8** | Logits at stride 8, then 8x bilinear upsampling (align_corners=False), then argmax, then cast to uint8. The output is int32 when there are more than 256 classes | Uses the class map as is. It is nearest-resized only if its shape differs from the mask. Then mIoU and pixel accuracy (ignore index 255) |
| depth | 768x768. The long side is resized to 768, then the image is **stretched** to 768x768 (LetterBox `scale_fill`), with no padding | `output0` [1, 1, 768, 768] f32 | Metric depth in meters: exp(cal_a * clamp(log_depth, -4, 5) + cal_b) at stride 4, then 4x bilinear upsampling (align_corners=True) | Bilinear resize (align_corners=True) to the ground-truth size, only if the sizes differ. Then delta1-3, abs_rel, rmse and silog. **Per-image median scale alignment** applies by default (`DepthMetrics(align="median")`) |

The `.pt` model returns lower-resolution outputs: semantic logits at H/8, depth at H/4, and a (probs, logits) tuple
for classify. In that case the validator does the upsampling itself, with the same interpolation the export bakes
in. That is why torch and ORT match.

Consequences for native builds:
- **End2end needs `nms=False` at export.** With the default `nms=None`, this Ultralytics version exports the
  one-to-many head as raw `[1, 84, 8400]`-style output and runs NMS in the validator. The official exports are
  end2end. A native build must then emit the top-k rows **sorted by descending score**, because the validator reads
  the first rows that pass conf. `--native-check` counts images with unsorted native rows (`unsorted`); r13rfw has
  none.
- **Row count**: the export has 1000 rows. The existing detection DLLs also return `[1, 1000, 6]`, so no adaptation
  is needed. The adapter takes the first N rows if a library returns more rows than the export, because
  top-K[:N] == top-N. It zero-pads if a library returns fewer rows; that is exact only while the validator's
  max_det does not exceed the library's row count, and the harness warns otherwise. I tested the slicing on a
  scratch export made with `max_det=300` (`[1, 300, 6]`). The plan printed "first 300 of the library's 1000 top-k
  rows". On coco8 that export gives native 0.69078 and ORT 0.69272, the same as the 1000-row export (tags
  `smoke_det_md300_*`). Padding and the rejection cases are covered only by the synthetic checks in
  `research/eval/test_native_engine.py`.
- **Semantic**: the native output must be the uint8 class map itself: upsampling and argmax happen inside the
  engine. Logits are rejected. An int32 or int64 class map is accepted with a range-checked cast.
- **Depth**: because of the median alignment, the metrics cannot see a global scale or calibration error. Run
  `--native-check` and look at `max_abs` for depth.
- **Evaluation resolution is part of the contract.** The same yolo26n-sem gets mIoU 0.73519 at 1024x2048 and 0.61037
  from a square 1024 export (a scratch export; cityscapes8, torch and ORT agree at both sizes).

## 3. The hook

`BaseValidator.__call__` builds `ultralytics.engine.validator.AutoBackend(model=...)` and keeps it in a local
variable. The callbacks receive the validator, not the backend, so they cannot reach it. `ONNXBackend.forward` ends in
`self.session.run(self.output_names, {input_name: im.cpu().numpy()})`. The harness therefore replaces that one
module-level name with a subclass, only for the ort and native engines:

```python
class HarnessONNXBackend(ONNXBackend):          # research/eval/task_val.py: install_hook()
    def __init__(self, weight, device, fp16=False, format="onnx", session_options=None, cuda_options=None):
        session_options = session_options or SessionOptions(intra_op_num_threads=T, inter_op_num_threads=1)
        super().__init__(weight, device, fp16, format, session_options, cuda_options)
        if engine == "native":                    # same get_inputs()/get_outputs(); run() calls the DLL
            self.session = NativeSession(self.session, NativeLib(dll, threads=T), task, self.end2end, check_k)

class HarnessAutoBackend(AutoBackend):
    _BACKEND_MAP = {**AutoBackend._BACKEND_MAP, "onnx": HarnessONNXBackend}

ultralytics.engine.validator.AutoBackend = HarnessAutoBackend
```

- `ort` and `native` load the same ONNX file. AutoBackend metadata, its static-batch splitting, `from_numpy`, the
  dataloader, postprocessing and metrics run as the same code. Only `session.run` differs.
- `NativeSession` checks the contract at load time: input shape and dtype, number of outputs, and output
  shapes/dtypes, mapped by position or else by a unique shape. Anything other than the allowed adaptations raises
  `ContractError`. The library's C calls mirror `qnative.compiler.NativeModel` (`pt2n_signature`,
  `pt2n_init_spin`, `pt2n_run`). `native_engine.py` does not import `research/qnative`, so edits there by the
  other agent cannot break it.
- ONNX Runtime threads are pinned through the injected SessionOptions. Without them, Ultralytics picks up to 8
  intra-op threads itself.
- `--native-check K` also runs ONNX Runtime on the first K inferences. Per output it records max and mean |diff|
  (or the mismatch fraction for class maps) and the number of bit-identical calls. For end2end tensors it adds a
  matched comparison that is robust to rank swaps. ORT rows with score >= 0.25 are matched one to one, in score
  order, to native rows of the same class whose box is within max(2 px, 5% of the longer side) in L-inf. Each takes
  the highest-scoring such row. Matching the nearest box instead would often pick a near-zero-score duplicate from a
  neighbouring anchor, which the one-to-one head also emits, and report a false score error close to 1. The check
  reports matched and unmatched counts, the worst box error, the worst and mean score error, the worst error of the
  extra columns of matched rows (`match_extra_max`: mask coefficients, keypoints, or the obb angle), and
  `unsorted`, the number of images whose native rows are not sorted by score. For classify it adds top-1
  agreement.
- `--lib @ort` is a harness self-test. A second ONNX Runtime session stands in for the library, so the contract
  checks, adapter, `NativeSession` and check all run without a DLL. Its metrics must equal `--engine ort` exactly.
- `--contract-only` prints the mapping and the check on a letterboxed `bus.jpg` and a seeded random input, then
  exits. How to read the check: a contract error (wrong column order, box format, class offset, missing sort) leaves
  most rows unmatched or flags `unsorted`. A few unmatched rows and large score errors on single rows are ordinary
  int8 deviations (see section 4).

Settings pinned for every engine of a task. Each record stores the values the validator actually used, under
`settings`:
- imgsz = the ONNX input [H, W]. It is forced for `.pt` too: Ultralytics' val would squash [H, W] to max(H, W), so a
  validator subclass restores it.
- rect=False; batch 1 (exports are static batch 1, and `--batch` only applies to torch).
- The same head: the ONNX metadata `end2end` maps to `nms=False` for torch, so the `.pt` uses its one-to-one top-k
  head.
- Ultralytics' val defaults for conf, iou and max_det (0.001 or 0.01 for obb; 0.7; 300 raised to the dataset
  maximum).
- No TTA (`--augment` is torch-only and Ultralytics ignores it for exports), plots off, fp32, device cpu,
  workers 0, single_cls False.
- `YOLO_AUTOINSTALL=false`, so nothing is pip-installed during a run.
- `--subset N` uses Ultralytics' own per-split count, `fraction=[1, N, 1]`. That is the first N images in sorted
  order for YOLO-format sets and N evenly spaced samples for classification folders. On COCO the official
  annotation-file scoring still applies, restricted to the subset's image ids (`coco_evaluate` sets
  `params.imgIds` from the dataset's files; tested with `--subset 200`). N=1 is refused, because Ultralytics reads a
  count of 1 as "all".

## 4. Smoke results (n scale, official exports, 6 threads)

| task | data (images) | imgsz | metric | torch | ort | native (r13rfw int8) |
|---|---|---|---|---|---|---|
| detect | coco8 (4) | 640x640 | box mAP50-95 | 0.69272 | 0.69272 | 0.69078 |
| detect | coco8 (4) | 640x640 | box mAP50 | 0.90899 | 0.90899 | 0.90591 |
| segment | coco8-seg (4) | 640x640 | box mAP50-95 | 0.64941 | 0.64941 | |
| segment | coco8-seg (4) | 640x640 | mask mAP50-95 | 0.58080 | 0.58079 | |
| pose | coco8-pose (4) | 640x640 | box mAP50-95 | 0.69249 | 0.69249 | |
| pose | coco8-pose (4) | 640x640 | pose mAP50-95 | 0.46933 | 0.46933 | |
| obb | dota8 (4) | 1024x1024 | box mAP50-95 | 0.72761 | 0.72761 | |
| obb | dota8 (4) | 1024x1024 | box mAP50 | 1.00000 | 1.00000 | |
| classify | imagenet10 (12) | 224x224 | top-1 | 0.25000 | 0.25000 | |
| classify | imagenet10 (12) | 224x224 | top-5 | 0.41667 | 0.41667 | |
| semantic | cityscapes8 (4) | 1024x2048 | mIoU | 0.73519 | 0.73519 | |
| semantic | cityscapes8 (4) | 1024x2048 | pixel acc | 0.97483 | 0.97483 | |
| depth | depth8 (4) | 768x768 | delta1 | 0.85350 | 0.85350 | |
| depth | depth8 (4) | 768x768 | abs_rel | 0.09825 | 0.09825 | |
| depth | depth8 (4) | 768x768 | rmse | 0.20473 | 0.20473 | |
| depth | depth8 (4) | 768x768 | silog | 11.40733 | 11.40734 | |
| semantic, square scratch export | cityscapes8 (4) | 1024x1024 | mIoU | 0.61037 | 0.61037 | |
| detect, 300-row scratch export | coco8 (4) | 640x640 | box mAP50-95 | | 0.69272 | 0.69078 |
| detect, `--subset 200` | COCO val2017 (200) | 640x640 | box mAP50-95 | | 0.45757 | |

Full COCO val2017, detection, yolo26n (5000 images, 640x640, rect=False, conf 0.001, iou 0.7, max_det 300):

| engine | tag | box mAP50-95 | box mAP50 | earlier, `research/results/map.jsonl` |
|---|---|---|---|---|
| torch fp32 | `full_det_n_torch` | 0.4027819 | 0.5581684 | e2e_fp32_torch 0.4027794 / 0.5581632 |
| ONNX Runtime fp32 | `full_det_n_ort` | 0.4027798 | 0.5581631 | none (closest: the fp32 native DLL, 0.4027796 / 0.5581629) |
| native int8 r13rfw | `full_det_n_native_r13rfw` | 0.4017755 | 0.5580186 | r13rfw 0.4017755 / 0.5580186, identical to all 17 digits |

Notes:
- Native path self-test (`--lib @ort --native-check 4`, tags `smoke_*_loop_native`): for all 7 tasks the
  metrics and results dicts are identical to the `ort` records above, and every checked output is bit-identical.
  This covers the segment two-output case, the uint8 semantic map, the classify probabilities and the depth map.
- Classify top-1 0.25 on imagenet10 is real, not a label bug. A direct `predict` of the 12 images gives the same 3
  hits and 5 top-5 hits. The set holds three copies of one goldfish image that the model misreads.
- Native check on coco8 (4 images): 13 ORT rows with score >= 0.25, all 13 matched, worst box error 3.0 px, worst
  score error 0.032, no unsorted rows. The raw element-wise max |diff| of about 630 comes from rank swaps among
  low-score rows and is expected.
- Native check on the first 200 COCO images (`--native-check 200` in the full run): 983 ORT rows, 982 matched,
  mean score error 0.020, no unsorted rows. The one unmatched row is a 51-px potted plant whose left edge moved
  3.4 px (tolerance 2.6 px; IoU 0.92). The worst score error, 0.70, is an anchor swap in the one-to-one head. ORT
  scores a motorcycle 0.698. Native scores it 0.683, but its box (IoU 0.94 with the ORT box) moved past the L-inf
  tolerance, so the row matched is a zero-score duplicate at the ORT position. The worst box error, 31 px, is on a
  638-px dining table that int8 scores 0.13 instead of 0.51. Use these numbers as a reference when reading the
  check for other int8 builds.
- The torch and ORT fp32 runs differ from each other and from the earlier torch run only in the 6th decimal. The
  native run reproduces `native_map.py` exactly. The fp32 differences fit rounding differences between kernels and
  thread counts that occasionally flip an IoU or score threshold. I did not trace them further.
- Full COCO scoring: in this Ultralytics version the validator's own matcher scores against the official COCO JSON
  (`_coco_stats`), and faster-coco-eval runs afterwards. They agree to float precision (0.40277983430929426 in
  both for ORT). The record's `metrics` holds the faster-coco-eval values, with fitness = 0.9 AP + 0.1 AP50.
  `results` holds Ultralytics' own values, which is what `native_map.py` recorded as `m.box.map`.

## 5. Commands for the full runs

Use the venv python (`toolchain/py/Scripts/python.exe`) from the workspace root. The ONNX file defaults to
`artifacts/tasks/onnx/<weights stem>.onnx`. For torch, the harness reads imgsz and head from that file, so all three
engines see the same settings. Append `--tag <name>` to each command. Add `--subset N` for a quick look.

```
# per task, per scale s in {n, s, m, l, x}; suffix: detect "", segment -seg, pose -pose, obb -obb,
# classify -cls, semantic -sem, depth -depth
python research/eval/task_val.py --task TASK --engine torch  --weights models/yolo26<s><suffix>.pt --data DATA --threads 6
python research/eval/task_val.py --task TASK --engine ort    --weights models/yolo26<s><suffix>.pt --data DATA --threads 6
python research/eval/task_val.py --task TASK --engine native --weights models/yolo26<s><suffix>.pt --data DATA --threads 6 \
    --lib artifacts/qnative/<build>/<build>.dll --native-check 200
```

| task | DATA (full run) | notes |
|---|---|---|
| detect | `research/eval/coco_val.yaml` | COCO val2017 with official JSON scoring. This report: `full_det_n_ort` |
| segment | `research/eval/data/coco-seg-val.yaml` | COCO JSON scoring. The `-yololabels` variant scores the converted polygons instead |
| pose | `research/eval/data/coco-pose-val.yaml` | COCO keypoints JSON (2346 images with people) |
| obb | `research/eval/data/dota-val.yaml` | DOTAv1 val split into 1024 crops (5297 crops, 3066 with labels). The validator raises max_det to the per-crop object maximum, 616 here, which is below the export's 1000 rows. The torch head gets the same max_det (`set_head_attr`), so the engines stay comparable |
| classify | `datasets/imagenetv2-mf` (directory) | ImageNetV2 matched-frequency stand-in for ImageNet val (10,000 images, 1000 classes), prepared by `research/eval/data/prepare_imagenetv2.py` |
| semantic | `research/eval/data/cityscapes8-val.yaml` | The full Cityscapes val (500 images) needs registration. Only the 4-image set is available, as a pipeline check |
| depth | `research/eval/data/nyu-depth-val.yaml` | NYU Depth V2 Eigen test (654 images) |

These datasets and YAMLs were prepared by another agent (`research/eval/data/prepare_*.py`). The counts above are
what was on disk on 2026-12-13; coco-seg has 5000 images, 4952 of them with labels. Example, reproducing this
report's COCO numbers:

```
python research/eval/task_val.py --task detect --engine ort --data research/eval/coco_val.yaml --threads 6 --tag full_det_n_ort
python research/eval/task_val.py --task detect --engine torch --data research/eval/coco_val.yaml --threads 6 --tag full_det_n_torch
python research/eval/task_val.py --task detect --engine native --lib artifacts/qnative/yolo26n_q8gptq_r13rfw/yolo26n_q8gptq_r13rfw.dll \
    --data research/eval/coco_val.yaml --threads 6 --native-check 200 --tag full_det_n_native_r13rfw
python research/eval/task_val.py --task detect --engine native --lib X.dll --contract-only   # mapping and diff only
python research/eval/task_val.py --task TASK --engine native --lib @ort --native-check 4 --tag <t>_loop   # self-test
```

## 6. Limits

- The transposed twin libraries (`--lib-t` in `native_map.py`) are not supported here. They are a native-side
  speed path that changes results slightly (map.jsonl r15twin). For twins, keep using `native_map.py`.
- Dynamic or batch>1 exports are refused, because the contract is fixed-shape.
- Exports with embedded NMS (`nms=True`) run, but torch cannot reproduce them. The record carries a warning.
- `speed_ms` in the records is Ultralytics' own timing under concurrent load. It is bookkeeping, not a latency
  measurement.
