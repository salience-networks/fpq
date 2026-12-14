# qnative FPQ int8 for every YOLO26 task family: compiler changes, builds and fidelity

Status: complete (2026-12-13). All 35 checkpoints built and checked; nothing open blocks use.

## Summary

- `python research/qbuild.py models/<stem>.pt [flags]` now builds an FPQ int8 engine (and with `--fp32` the fp32
  engine) for every YOLO26 checkpoint: detect, segment, pose, obb, classify, semantic and depth at n, s, m, l and x
  (35 checkpoints, 70 engines under `artifacts/qnative/<stem>_q8t` and `<stem>_f32t`). Each engine's input and
  outputs equal the Ultralytics ONNX export's (order, shapes, dtypes, meaning; 1000 rows for the row heads), checked
  against `artifacts/tasks/onnx/<stem>.onnx` for every build.
- New lowering: ConvTranspose2d(k2, s2) as two int8 1x1 convs writing the interleaved rows in place; cos / sin; the
  dense tails on the kernel agent's `q8_dense.h` (bilinear with fused skip add, fused upsample + argmax to the uint8
  class map, fused depth tail); `split_wide_convs` for int8 convs over 512 outputs (the crash of the first classify
  build); end2end heads with extra per-anchor columns ride through the existing detection head rewrites.
- fp32 engines against the PyTorch export forward (10 images): every row with score > 0.25 matched, element error
  <= 7.3e-4 (detect / segment / pose) and <= 1.6e-3 (obb, 1024 px coordinates); classify / depth relative error
  <= 1.1e-5; semantic maps equal on every pixel.
- int8 engines against fp32 (20 real images): matched rows 97.3-100%, mean IoU 0.981-0.997, mean score difference
  0.007-0.025; mask IoU 0.990-0.992; keypoints 0.34-0.49 px; obb angle 0.0012-0.0015 rad; classify top-1 agreement
  0.95-1.0; semantic pixel agreement 99.19-99.73%; depth mean relative error 0.25-0.45% (at least 99.999% of
  pixels within 5%, worst pixel 7.3%).
  The outliers are the one-to-one head's anchor twins, not lost objects (section 5).
- All 35 int8 engines also run end to end in the accuracy harness (`task_val.py --engine native`) with the 1:1
  contract.
- Detection with the old flags is bit-identical to before the change; the new default n / s / m detection engines are
  bit-identical to the earlier evaluated r13 builds.
- Flags: n, s `--attn 1 --rfw`; m, l, x `--attn 1 --wino --rfw` (Winograd selects 13 layers on m, 19 on l, none on
  x). Calibration: 32 coco128 images at the task's input size with the task's preprocessing.

## 1. Contract and naming

Every engine takes the ONNX export's input, float32 `[1, 3, H, W]`, RGB in [0, 1], and returns exactly the outputs of
`artifacts/tasks/onnx/<stem>.onnx` (Ultralytics 8.4.234, `nms=False`, static size), in the same order, shapes, dtypes
and meaning. `research/tasks_check.py` compares the output signature of every build with the ONNX file (onnxruntime)
and records `contract_equal`.

| task | input | outputs |
|---|---|---|
| detect | 640x640 | `[1, 1000, 6]` f32: x1, y1, x2, y2, score, class (one-to-one head, top-k sorted by score) |
| segment | 640x640 | `[1, 1000, 38]` f32 (detect + 32 mask coefficients), `[1, 32, 160, 160]` f32 prototypes |
| pose | 640x640 | `[1, 1000, 57]` f32 (detect + 17 x (x, y, visibility)) |
| obb | 1024x1024 | `[1, 1000, 7]` f32: cx, cy, w, h, score, class, angle (raw radians) |
| classify | 224x224 | `[1, 1000]` f32 softmax probabilities |
| semantic | 1024x2048 | `[1, 1024, 2048]` uint8 class map (bilinear x8, argmax inside the engine) |
| depth | 768x768 | `[1, 1, 768, 768]` f32 metric depth (exp of the calibrated log-depth, bilinear x4) |

Rows: the exports use Ultralytics' default end2end `max_det` (`PREDICT_MAX_DET` = 1000), so `qbuild.py` now defaults
to `--max-det 1000` (the brief's "300" was corrected by the coordinator). `--max-det 300` builds the 300-row variant
(the first 300 rows of the 1000-row output, as the top-k is sorted). Our older detection builds already emitted 1000
rows, so for detection the contract did not change.

Builds: `artifacts/qnative/<stem>_q8t/` (FPQ int8) and `artifacts/qnative/<stem>_f32t/` (fp32 reference engine), each
with `build_stdout.txt`; the int8 directory also holds `codes.npz` (GPTQ codes), `check.json` and `check_stdout.txt`.
One JSON line per checkpoint in `research/results/tasks_builds.jsonl` (flags, build times, DLL paths, contract,
fidelity, status).

```
python research/tasks_builds.py yolo26n-pose yolo26s-seg ...      # build both engines, check, append the JSON line
python research/qbuild.py models/yolo26n-pose.pt --attn 1 --rfw --name yolo26n-pose_q8t   # int8 engine
python research/qbuild.py models/yolo26n-pose.pt --fp32 --name yolo26n-pose_f32t          # fp32 engine
python research/tasks_check.py models/yolo26n-pose.pt --f32 F.dll --q8 Q.dll             # fidelity checks
python research/bitexact.py A.dll B.dll                                                  # any task now
```

## 2. What changed, file by file

Every edited file was first copied to `<file>.bak_tasks`. Nothing under `pt2native/` was touched.

| file | change |
|---|---|
| `research/qnative/zoo.py` | `TASK_IMGSZ` (export size per task), `task_of(path)`; `load_ultralytics(path, imgsz=int or (H, W), end2end, max_det)` sets the export-mode flags of every head (Detect family: `export`, `format="onnx"`, `end2end`, `max_det = min(max_det, anchors)`; Classify / SemanticSegment / Depth: `export`, `format="onnx"`), so the traced graph is the ONNX export's graph |
| `research/qnative/frontend.py` | `aten.cos` / `aten.sin` (OBB decode); `ConvTranspose2d(k=2, s=2)` lowered to two 1x1 convs (dy = 0, 1; 2*Cout outputs (dx, o) each) plus reshape / permute / cat views that interleave them, so the layout planner places both convs straight into the output (each writes the rows of one parity: an NHWC view with row stride 2*yh, zero copies); `upsample_bilinear2d` (attrs align_corners, the scale factors torch received, and the CPU kernel order torch takes: CL when OH + OW <= 128, else G); `argmax`; uint8 tensors |
| `research/qnative/refeval.py` | torch semantics of cos / sin and of the new ops (upsample_bilinear, argmax, argmax_u8, upargmax, depth_tail) |
| `research/qnative/passes.py` | `flatten_head_cat` (end2end heads with per-anchor extras build `cat([cat([boxes, scores]), extra])`; the inner cat is merged so the detection head rewrites see the Detect pattern plus extra parts); `lazy_box_decode` generalised: the extra parts (mask coefficients) are carried through the gather (per-part permutes), the two-part Detect case creates the same nodes as before; `split_wide_convs` (int8 convs with more than 512 outputs split into near-equal 16-multiple OC ranges concatenated in place: the q8 two-phase bodies hold 32 panels of 16 OC; exact, per-OC codes/scales/bias/act, residual sliced alike); `fuse_dense_heads` (semantic upsample + argmax + cast -> `upargmax`, only when the upsample enlarges both axes (OH >= IH, OW >= IW: the kernel's precondition) and C <= 32, else `argmax_u8` after a separate bilinear; depth clamp -> mul -> add -> exp -> upsample -> `depth_tail`; a bilinear upsample whose only user is an add with a same-shape tensor -> one bilinear op with a fused residual, the depth decoder's `up(x) + feat`, exact as the kernel adds after the interpolation) |
| `research/qnative/compiler.py` | `lower()` runs `fuse_dense_heads` first, `flatten_head_cat` before the head rewrites, `split_wide_convs` after the upsample commute (int8 only) |
| `research/qnative/layout.py` | `head_topk` wants its scores input with contiguous class rows (OBB built a strided scores view and tripped the codegen assertion); the bilinear op is an NHWC writer and wants its fused residual NHWC (a copy is inserted if the residual's channel stride is not 1); the dense ops are placeable (the depth tail writes the `[1, 1, 768, 768]` output directly: no output copy) |
| `research/qnative/ir.py` | the dense ops read NHWC (`CHANNELS_LAST_OPS`) |
| `research/qnative/codegen.py` | cosf / sinf; `op_upsample_bilinear` (torch's kernel order, `.clv = 8` = torch's AVX2 vector width for the channels-last tail split, optional fused residual), `op_upargmax`, `op_argmax_u8`, `op_depth_tail` on the kernel agent's `runtime/q8_dense.h` (constants emitted exactly); their per-axis tables are static arrays filled once by `pt2n_dense_prepare()` (called by `pt2n_init*` and, idempotently, by `pt2n_run`); the header and the prepare function are emitted only when such ops exist, so other builds' C is unchanged |
| `research/quant/ptq.py` | `calib_images(n, imgsz=(H, W), mode)` with modes `letterbox` (detect, segment, pose, obb, semantic), `crop` (classify: short side to 224, centre crop) and `stretch` (depth: LetterBox scale_fill), as the task predictors preprocess; `calibrate_hessians(..., imgsz, mode)` (the 640 letterbox call is unchanged); im2col rows sampled by index when the full unfold would exceed 2^26 elements (only at the large task sizes; 640 detection never takes it, so its Hessians are unchanged); ConvTranspose2d(k2, s2) Hessians over input pixels and GPTQ codes of its lowered `[4*Cout, Cin]` weight |
| `research/qbuild.py` | task-aware: task from the checkpoint, input size from `TASK_IMGSZ` (or `--imgsz H,W`), `--max-det` (default 1000 = the export), `--name`, the task's calibration mode, `split_d2s_codes` (the lowered ConvTranspose codes split into the two 1x1 convs), for non-detect tasks a native-vs-torch check of every output on bus.jpg, and it refuses `--band` / `--sparse` / `--transpose` / `--twin` for non-detect checkpoints (letterbox / contract-specific detection features, not validated on the other heads) |
| `research/bitexact.py` | every output, any input size (the task engines); unchanged results for detection |
| `research/tasks_check.py` (new) | the fidelity checks (section 5) |
| `research/tasks_builds.py` (new) | builds both engines per checkpoint, runs the checks, appends to `research/results/tasks_builds.jsonl` |

## 3. How each head is handled

- **Detect (n, s, m, l, x).** Unchanged pipeline. The head rewrites (sigmoid after the class max and the gathers,
  gather + sigmoid + top-k fused, box decode fused, decode after the gather) fire as before. l and x are new: l uses
  19 Winograd layers (all of them shape classes measured on m), x none (no 1.5x-width shape was measured) and 24 of
  its 768-output convs are split by `split_wide_convs`.
- **Segment26 + Proto26.** The flattened head has three parts (boxes, scores, 32 mask coefficients); all head
  rewrites fire and the coefficients ride through the lazy gather. Proto: nearest x2 / x4 upsamples (existing kernel),
  the ConvTranspose2d(k2, s2) as two int8 1x1 convs writing the interleaved output rows in place (GPTQ on the lowered
  `[4*Cout, Cin]` weight with a Hessian over the input pixels), then the last conv. Outputs `[1, 1000, 38]` and
  `[1, 32, 160, 160]` in the export's order.
- **Pose26.** Flattened head (boxes, scores, 51 keypoint values). nc = 1, so the scores gather has no class expand and
  `fuse_head_topk` does not apply; the sigmoid commute, the box decode fusion and the lazy box decode fire. Keypoints
  are decoded on all anchors before the gather, as in the export (`(k_xy + anchor) * stride`, sigmoid on visibility;
  RealNVP is training-only). Exact either way; a lazy keypoint decode would only save time.
- **OBB26.** Flattened head (boxes, scores, angle); the rotated decode (cos / sin of the angle, new unary ops) runs on
  all anchors, then the fused gather + top-k. `fuse_box_decode` / `lazy_box_decode` do not match the rotated decode and
  stay off. The angle column is the raw head output in radians, as exported.
- **Classify.** Conv 1x1 (to 1280 channels: split into three int8 parts of <= 512 outputs) -> global average pool
  -> Linear (an fp32 1x1 conv) -> softmax. No head rewrites.
- **SemanticSegment.** Backbone / neck / classifier int8; the export tail F.interpolate(x8, bilinear,
  align_corners=False) -> argmax -> uint8 is one `upargmax` node (q8_dense.h `pt2n_upargmax`: never materialises the
  19 x 1024 x 2048 logits, bit-identical to torch's interpolate().argmax(1)).
- **Depth.** Backbone / decoder int8; the decoder's bilinear x2 (align_corners=True) upsamples use `pt2n_bilinear`
  in torch's kernel order (CL for 24 -> 48, G for 48 -> 96), each with the following skip add fused (`up(x) + feat`,
  two per model); the ConvTranspose2d(k2, s2) as in Proto; the tail
  clamp(-4, 5) -> cal_a * x + cal_b -> exp -> bilinear x4 (align_corners=True) is one `depth_tail` node
  (`pt2n_depth_tail`).

## 4. Calibration and flags

**Calibration (GPTQ Hessians only; FPQ's activation grids are dynamic).** The first 32 coco128 train images for every
task, at the task's input size and with the task predictor's preprocessing: letterbox 640 (detect, segment, pose),
letterbox 1024 (obb), letterbox 1024x2048 (semantic), centre crop 224 (classify), stretch to 768 (depth). 4096 random
im2col rows per image (generator seed 0), as before. The task sample sets (dota8, imagenet10, cityscapes8, depth8,
coco8-pose) were downloaded into `datasets/` but used only as fidelity-check images, not for calibration, so the
checks stay out-of-sample. Detection n, s, m reuse their FPQ codes (`yolo26n_q8gptq_r13b`, `yolo26{s,m}_q8gptq_r13bw`:
the same calibration), so their int8 engines are the evaluated detection engines with the 1000-row contract.

**Flags (exact, input-independent only; no --band / --twin / --sparse, which `qbuild.py` now refuses for
non-detect checkpoints).** n, s: `--attn 1 --rfw`; m, l, x:
`--attn 1 --wino --rfw`. Winograd follows the measured-shape rule of `research/kernels/wcs_select.py`: a 3x3 layer
runs the carry-sparse Winograd body only if its exact (stride, C, OC, OH, OW, residual) class was measured faster at
1 thread (warm and cold >= 1.05x) on m / s at 640; unmeasured shapes stay direct. So the rule carries over to l
(same widths as m: 19 layers, all measured m classes) and is inert where nothing matches: x (1.5x widths) selects
none (its generated C contains no Winograd code), and so do obb (1024 input), classify (224 input), semantic and
depth at every scale; pose and segment at m / l select the same backbone / neck classes as detection, segment two
more in its prototype branch (m: detect / pose 13 layers, segment 15; l: 19 and 21).

Note that `--wino` is exact on its own grid, not bit-identical to a build without it: the Winograd body needs each
pair of output rows to share one input grid (`q8_wino.h`; the FPQ report, round 13: "changes 4.5-17.6% of those
layers' output codes by 1.0-1.5 codes"). Its convolution equals the direct convolution on that 2-row grid bit for
bit (`-DQ8W_CHECK`). So `yolo26l_q8t` and the same codes built without `--wino` (`yolo26l_q8t_nowino`) differ
(bitexact 0/10, rank swaps in the 1000 rows); both are valid FPQ engines, and the fidelity numbers of the wino
builds (table below) are of the same size as those of the direct n / s builds. Smoke check only (shared machine,
`research/qbench_ab.py 1 8 2`, 1 thread, 6 of 8 rounds quiet, foreign load median 1.0 core): `yolo26l_q8t`
154.4 ms against 161.5 ms without `--wino` (paired -4.4%), so `--wino` stays on for l. Final timing is separate.

**32-bit overflow / kernel limits on l and x.** The q8 two-phase conv bodies keep 32 panels of 16 output channels
per tile on the stack (`Q8_PW_ABUF`); the 1280-output classify conv overflowed it (the first int8 classify build
crashed). `split_wide_convs` now splits every int8 conv with more than 512 outputs: the classify head conv at
every scale, and in the x models the 768-output convs (24 in detect, pose, obb and depth, 26 in segment, 17 in
semantic, 14 in classify). No overflow showed up in the l / x checks (fp32 engines match torch, int8 engines match
fp32); the task-count arithmetic was already 64-bit after the earlier tiles*macs fix. The largest arena (x semantic)
is 482 MiB.

## 5. Fidelity checks (`research/tasks_check.py`)

(a) **fp32 engine vs the PyTorch export-mode forward** (`zoo.load_ultralytics`, the graph the ONNX export traces) on
10 real images, plus the output signature and 3 images against the ONNX file itself (onnxruntime). For the
detection-style outputs the element-wise maximum over all 1000 rows is not meaningful (fp32 rounding swaps the ranks
of near-equal low scores, so whole rows move); what is checked is that every row with score > 0.25 has a same-class
partner with IoU >= 0.9 (`rows` = matched fraction) and the largest element difference over matched rows (`max`).
Dense outputs: maximum error relative to the output's maximum; class maps: fraction of equal pixels.

(b) **int8 engine vs fp32 engine** on 20 real images (out of sample: none is a calibration image). Detection-style:
COCO-style greedy matching, the fp32 rows (score > 0.25) as ground truth, int8 rows (score > 0.125) in descending
score order, same class, IoU >= 0.5 (OBB: probiou); `match` = matched fraction, `IoU`, `dscore` = mean score
difference of matched rows. Segment adds the mask IoU of matched rows after Ultralytics' mask assembly
(`ops.process_mask(..., upsample=True)`, 640x640), pose the keypoint error in input pixels (keypoints visible in the
fp32 row), obb the angle difference modulo pi, classify top-1 agreement / top-5 overlap / probability error, semantic
the fraction of equal pixels, depth the per-pixel relative error and the fraction of pixels within 5%.

Images: COCO val2017 (detect, segment, pose; classify after the 12 distinct imagenet10 images), dota8 + flips (obb),
cityscapes8 + the 200 street crops of `datasets/street-fidelity` (semantic), depth8 + NYU val (depth).

| stem | int8 flags | fp32 vs torch | fp32 vs ONNX | int8 vs fp32 (20 images) | GPTQ s | int8 compile s | status |
|---|---|---|---|---|---|---|---|
| yolo26n | `--attn 1 --rfw` | rows 1, max 0.00061 | contract equal, rows max 9.2e-05 | match 1, IoU 0.991, dscore 0.023 | 0 | 137.9 | ok |
| yolo26s | `--attn 1 --rfw` | rows 1, max 0.00061 | contract equal, rows max 6.1e-05 | match 0.99, IoU 0.99, dscore 0.013 | 0.1 | 129.8 | ok |
| yolo26m | `--attn 1 --wino --rfw` | rows 1, max 0.00024 | contract equal, rows max 0.00012 | match 1, IoU 0.99, dscore 0.019 | 0.2 | 166.9 | ok |
| yolo26l | `--attn 1 --wino --rfw` | rows 1, max 0.0003 | contract equal, rows max 0.00012 | match 1, IoU 0.993, dscore 0.02 | 139.6 | 183.4 | ok |
| yolo26x | `--attn 1 --wino --rfw` | rows 1, max 0.00018 | contract equal, rows max 6.1e-05 | match 1, IoU 0.993, dscore 0.015 | 223.4 | 175.1 | ok |
| yolo26n-seg | `--attn 1 --rfw` | rows 1, max 0.00073, proto rel 2.5e-05 | contract equal, rows max 6.1e-05 | match 1, IoU 0.989, dscore 0.015, mask IoU 0.99 (min 0.938) | 0 | 138.2 | ok |
| yolo26s-seg | `--attn 1 --rfw` | rows 1, max 0.00024, proto rel 2.2e-05 | contract equal, rows max 0.00018 | match 1, IoU 0.992, dscore 0.012, mask IoU 0.991 (min 0.945) | 103 | 113 | ok |
| yolo26m-seg | `--attn 1 --wino --rfw` | rows 1, max 0.00021, proto rel 2.5e-05 | contract equal, rows max 0.00012 | match 0.992, IoU 0.99, dscore 0.014, mask IoU 0.99 (min 0.886) | 426.2 | 161.6 | ok |
| yolo26l-seg | `--attn 1 --wino --rfw` | rows 1, max 0.00049, proto rel 4.1e-05 | contract equal, rows max 6.1e-05 | match 0.977, IoU 0.99, dscore 0.02, mask IoU 0.992 (min 0.928) | 263.1 | 177.3 | ok |
| yolo26x-seg | `--attn 1 --wino --rfw` | rows 1, max 0.00049, proto rel 1.8e-05 | contract equal, rows max 0.00012 | match 0.992, IoU 0.991, dscore 0.018, mask IoU 0.99 (min 0.729) | 352.1 | 154.6 | ok |
| yolo26n-pose | `--attn 1 --rfw` | rows 1, max 0.00034 | contract equal, rows max 6.1e-05 | match 1, IoU 0.992, dscore 0.0081, kpt 0.49 px (max 3.058) | 0 | 105.5 | ok |
| yolo26s-pose | `--attn 1 --rfw` | rows 1, max 0.00018 | contract equal, rows max 3.1e-05 | match 1, IoU 0.991, dscore 0.024, kpt 0.477 px (max 4.073) | 61.5 | 134.7 | ok |
| yolo26m-pose | `--attn 1 --wino --rfw` | rows 1, max 0.00021 | contract equal, rows max 3.1e-05 | match 1, IoU 0.981, dscore 0.00678, kpt 0.416 px (max 4.415) | 121.6 | 161.2 | ok |
| yolo26l-pose | `--attn 1 --wino --rfw` | rows 1, max 0.00018 | contract equal, rows max 6.1e-05 | match 1, IoU 0.994, dscore 0.014, kpt 0.393 px (max 2.065) | 679.3 | 210.7 | ok |
| yolo26x-pose | `--attn 1 --wino --rfw` | rows 1, max 0.00037 | contract equal, rows max 6.1e-05 | match 0.973, IoU 0.994, dscore 0.025, kpt 0.342 px (max 1.625) | 394 | 217 | ok |
| yolo26n-obb | `--attn 1 --rfw` | rows 1, max 0.00037 | contract equal, rows max 0.00024 | match 0.994, IoU 0.994, dscore 0.016, angle 0.00154 rad (max 0.031) | 0 | 118.4 | ok |
| yolo26s-obb | `--attn 1 --rfw` | rows 1, max 0.00024 | contract equal, rows max 0.00012 | match 0.998, IoU 0.996, dscore 0.017, angle 0.00132 rad (max 0.058) | 116.9 | 142.6 | ok |
| yolo26m-obb | `--attn 1 --wino --rfw` | rows 1, max 0.00037 | contract equal, rows max 0.00011 | match 0.998, IoU 0.996, dscore 0.00901, angle 0.0013 rad (max 0.0075) | 265.6 | 107.4 | ok |
| yolo26l-obb | `--attn 1 --wino --rfw` | rows 1, max 0.0016 | contract equal, rows max 0.00018 | match 0.996, IoU 0.997, dscore 0.00722, angle 0.00121 rad (max 0.00721) | 456.1 | 172.6 | ok |
| yolo26x-obb | `--attn 1 --wino --rfw` | rows 1, max 0.00095 | contract equal, rows max 0.00024 | match 0.998, IoU 0.997, dscore 0.00782, angle 0.00133 rad (max 0.00814) | 894.6 | 240.8 | ok |
| yolo26n-cls | `--attn 1 --rfw` | rel 9.7e-06 | contract equal, rel 6.1e-06 | top-1 0.95, top-5 overlap 0.95, max dprob 0.081 | 0 | 62.5 | ok |
| yolo26s-cls | `--attn 1 --rfw` | rel 1e-05 | contract equal, rel 3.5e-06 | top-1 1, top-5 overlap 0.98, max dprob 0.048 | 6.4 | 56.8 | ok |
| yolo26m-cls | `--attn 1 --wino --rfw` | rel 1e-05 | contract equal, rel 8.9e-06 | top-1 1, top-5 overlap 0.99, max dprob 0.037 | 11.3 | 68.8 | ok |
| yolo26l-cls | `--attn 1 --wino --rfw` | rel 7e-06 | contract equal, rel 7.3e-06 | top-1 0.95, top-5 overlap 1, max dprob 0.043 | 43.7 | 112.8 | ok |
| yolo26x-cls | `--attn 1 --wino --rfw` | rel 8e-06 | contract equal, rel 3.1e-06 | top-1 0.95, top-5 overlap 0.97, max dprob 0.038 | 58.1 | 120.2 | ok |
| yolo26n-sem | `--attn 1 --rfw` | equal 1 | contract equal, equal 1 | pixels 0.9962 | 0 | 89.2 | ok |
| yolo26s-sem | `--attn 1 --rfw` | equal 1 | contract equal, equal 1 | pixels 0.9919 | 236 | 92.3 | ok |
| yolo26m-sem | `--attn 1 --wino --rfw` | equal 1 | contract equal, equal 1 | pixels 0.9959 | 354.3 | 80.7 | ok |
| yolo26l-sem | `--attn 1 --wino --rfw` | equal 1 | contract equal, equal 1 | pixels 0.9945 | 311.5 | 126.9 | ok |
| yolo26x-sem | `--attn 1 --wino --rfw` | equal 1 | contract equal, equal 1 | pixels 0.9973 | 824.8 | 161 | ok |
| yolo26n-depth | `--attn 1 --rfw` | rel 4.4e-06 | contract equal, rel 2.9e-06 | mean rel 0.004469, max rel 0.04, delta<1.05 1 | 0.1 | 129.2 | ok |
| yolo26s-depth | `--attn 1 --rfw` | rel 4.8e-06 | contract equal, rel 2.6e-06 | mean rel 0.003258, max rel 0.035, delta<1.05 1 | 336.9 | 106.5 | ok |
| yolo26m-depth | `--attn 1 --wino --rfw` | rel 3.2e-06 | contract equal, rel 2.8e-06 | mean rel 0.002566, max rel 0.032, delta<1.05 1 | 131.3 | 138.4 | ok |
| yolo26l-depth | `--attn 1 --wino --rfw` | rel 1.9e-06 | contract equal, rel 3.9e-06 | mean rel 0.003027, max rel 0.073, delta<1.05 1 | 497.7 | 166.1 | ok |
| yolo26x-depth | `--attn 1 --wino --rfw` | rel 2.1e-06 | contract equal, rel 3.4e-06 | mean rel 0.00253, max rel 0.048, delta<1.05 1 | 352.7 | 160.4 | ok |

Reading the table:

- **fp32 engines reproduce the export.** Every row with score > 0.25 has its partner (rows 1); the largest element
  error over matched rows is <= 1.6e-3 (obb, coordinates up to 1024 px; detect / segment / pose <= 7.3e-4);
  classify probabilities and depth maps are within ~1e-5 of the output's maximum; the semantic maps are equal to
  torch's (10 images) and to ORT's (3 images) on every pixel. Against the ONNX file the output signatures are equal
  for all builds.
- **int8 engines agree with fp32 at the task level.** Mean score differences of matched rows are 0.007 to 0.025. The
  worst single values (`max_dscore` 0.1 to 0.59 in the JSON) are all the one-to-one head's anchor competition, not
  lost objects: the fp32 engine splits an object's confidence over two neighbouring anchors (yolo26x-pose,
  `000000001000.jpg`: one person at 0.518 and 0.252, IoU 0.98 with each other) and the int8 engine gives one anchor
  the whole score (0.841, the twin 0.015), or the reverse. The matcher then pairs the confident int8 row with the
  better-overlapping fp32 twin and leaves the other twin unmatched; this is also the one unmatched row behind
  yolo26x-pose's `match 0.973`. The harness report describes the same effect for detection (`2026-12-13-tasks-harness.md`,
  a 0.70 score error that is an anchor swap). The same holds for the largest obb values (yolo26m-obb: a vehicle at
  0.492 + 0.349 in fp32, 0.894 in int8).
- Classify top-1 agreement 0.95 means one of 20 images (n, l, x); see open problems.
- The lower segment rows have the same cause: yolo26l-seg's three unmatched rows (`match 0.977`) are each the
  weaker of two fp32 twins (IoU >= 0.98) whose int8 counterpart took the whole score; yolo26x-seg's worst mask
  (IoU 0.729) is a phone that fp32 reports as two overlapping boxes (0.443, 0.384) and int8 as one box between them
  (0.580). With the fp32 prototypes and the int8 coefficients that mask stays at 0.733, so it is the anchor, not
  the int8 prototype branch.
- GPTQ s near 0: codes reused (detection n / s / m: their evaluated codes; n-scale tasks and n-depth / n-sem: the
  first build's codes, rebuilt for the 1000-row contract).

(c) **The harness end to end** (`research/eval/task_val.py --engine native --lib <int8 dll> --native-check 4` on
Ultralytics' tiny sets, records kept out of `research/results/task_val.jsonl`). The metrics come from 4 to 12
images and are only a sanity check (the harness's fp32 n-scale values on the same sets: detect 0.6927, segment
0.6494 / 0.5808, pose 0.6925 / 0.4693, obb 0.7276 (mAP50 1.0), classify 0.25 / 0.4167, semantic 0.7352, depth
delta1 0.8535). The native check runs the harness's own ORT session of the ONNX file next to the DLL on the same
input: all 35 int8 engines plug in with the 1:1 contract, every ORT row with score >= 0.25 finds its int8 row, no
image has unsorted rows. The larger score maxima are again anchor twins (yolo26s-seg 0.387: a person at 0.654 and
0.646 in fp32, 0.627 and 0.259 in int8).

| stem | data | int8 engine metrics (tiny set) | native check vs ORT fp32 (4 images) |
|---|---|---|---|
| yolo26n | coco8 (4) | box mAP50-95 0.6908 | 13/13 rows matched, unsorted 0, score err mean 0.010 / max 0.032 |
| yolo26s | coco8 (4) | box mAP50-95 0.6702 | 13/13 rows matched, unsorted 0, score err mean 0.011 / max 0.061 |
| yolo26m | coco8 (4) | box mAP50-95 0.7529 | 14/14 rows matched, unsorted 0, score err mean 0.008 / max 0.022 |
| yolo26l | coco8 (4) | box mAP50-95 0.7618 | 15/15 rows matched, unsorted 0, score err mean 0.012 / max 0.037 |
| yolo26x | coco8 (4) | box mAP50-95 0.7570 | 15/15 rows matched, unsorted 0, score err mean 0.018 / max 0.101 |
| yolo26n-seg | coco8-seg (4) | box 0.6481, mask mAP50-95 0.5768 | 9/9 rows matched, unsorted 0, score err mean 0.014 / max 0.047, proto max abs 1.016 |
| yolo26s-seg | coco8-seg (4) | box 0.7351, mask mAP50-95 0.6087 | 18/18 rows matched, unsorted 0, score err mean 0.031 / max 0.387, proto max abs 0.268 |
| yolo26m-seg | coco8-seg (4) | box 0.7277, mask mAP50-95 0.6084 | 15/15 rows matched, unsorted 0, score err mean 0.010 / max 0.024, proto max abs 0.788 |
| yolo26l-seg | coco8-seg (4) | box 0.6992, mask mAP50-95 0.5859 | 14/14 rows matched, unsorted 0, score err mean 0.016 / max 0.065, proto max abs 0.686 |
| yolo26x-seg | coco8-seg (4) | box 0.7591, mask mAP50-95 0.6478 | 18/18 rows matched, unsorted 0, score err mean 0.013 / max 0.065, proto max abs 1.396 |
| yolo26n-pose | coco8-pose (4) | box 0.7091, pose mAP50-95 0.4754 | 14/14 rows matched, unsorted 0, score err mean 0.015 / max 0.038 |
| yolo26s-pose | coco8-pose (4) | box 0.7082, pose mAP50-95 0.4781 | 15/15 rows matched, unsorted 0, score err mean 0.006 / max 0.029 |
| yolo26m-pose | coco8-pose (4) | box 0.7477, pose mAP50-95 0.5523 | 13/13 rows matched, unsorted 0, score err mean 0.010 / max 0.037 |
| yolo26l-pose | coco8-pose (4) | box 0.7857, pose mAP50-95 0.6516 | 13/13 rows matched, unsorted 0, score err mean 0.009 / max 0.029 |
| yolo26x-pose | coco8-pose (4) | box 0.7863, pose mAP50-95 0.7096 | 15/15 rows matched, unsorted 0, score err mean 0.033 / max 0.253 |
| yolo26n-obb | dota8 (4) | box mAP50 1.0000, mAP50-95 0.6990 | 9/9 rows matched, unsorted 0, score err mean 0.009 / max 0.035 |
| yolo26s-obb | dota8 (4) | box mAP50 1.0000, mAP50-95 0.6521 | 9/9 rows matched, unsorted 0, score err mean 0.009 / max 0.065 |
| yolo26m-obb | dota8 (4) | box mAP50 1.0000, mAP50-95 0.6943 | 9/9 rows matched, unsorted 0, score err mean 0.054 / max 0.290 |
| yolo26l-obb | dota8 (4) | box mAP50 0.9646, mAP50-95 0.7116 | 12/12 rows matched, unsorted 0, score err mean 0.023 / max 0.191 |
| yolo26x-obb | dota8 (4) | box mAP50 1.0000, mAP50-95 0.7139 | 9/9 rows matched, unsorted 0, score err mean 0.051 / max 0.231 |
| yolo26n-cls | imagenet10 (12) | top-1 0.2500, top-5 0.4167 | top-1 agrees 4/4, prob max abs 0.019 |
| yolo26s-cls | imagenet10 (12) | top-1 0.2500, top-5 0.7500 | top-1 agrees 3/4, prob max abs 0.023 |
| yolo26m-cls | imagenet10 (12) | top-1 0.3333, top-5 0.5000 | top-1 agrees 4/4, prob max abs 0.032 |
| yolo26l-cls | imagenet10 (12) | top-1 0.4167, top-5 0.7500 | top-1 agrees 4/4, prob max abs 0.011 |
| yolo26x-cls | imagenet10 (12) | top-1 0.6667, top-5 0.7500 | top-1 agrees 4/4, prob max abs 0.021 |
| yolo26n-sem | cityscapes8 (4) | mIoU 0.7339, pixel acc 0.9748 | class map: at most 0.10% pixels differ |
| yolo26s-sem | cityscapes8 (4) | mIoU 0.7761, pixel acc 0.9770 | class map: at most 0.05% pixels differ |
| yolo26m-sem | cityscapes8 (4) | mIoU 0.7858, pixel acc 0.9785 | class map: at most 0.05% pixels differ |
| yolo26l-sem | cityscapes8 (4) | mIoU 0.7884, pixel acc 0.9792 | class map: at most 0.06% pixels differ |
| yolo26x-sem | cityscapes8 (4) | mIoU 0.7972, pixel acc 0.9800 | class map: at most 0.05% pixels differ |
| yolo26n-depth | depth8 (4) | delta1 0.8517, abs_rel 0.0990 | depth max abs 0.057, mean abs <= 0.0123 |
| yolo26s-depth | depth8 (4) | delta1 0.8318, abs_rel 0.1044 | depth max abs 0.046, mean abs <= 0.0069 |
| yolo26m-depth | depth8 (4) | delta1 0.7958, abs_rel 0.1054 | depth max abs 0.037, mean abs <= 0.0051 |
| yolo26l-depth | depth8 (4) | delta1 0.8872, abs_rel 0.0804 | depth max abs 0.036, mean abs <= 0.0052 |
| yolo26x-depth | depth8 (4) | delta1 0.8535, abs_rel 0.0866 | depth max abs 0.033, mean abs <= 0.0040 |

## 6. Detection builds stay bit-identical

The task changes create no nodes in detection graphs (the new passes match nothing there, and node / tensor names
come from a global counter), so the generated C must not change. Check: `qbuild.py --codes
artifacts/qnative/yolo26n_q8gptq_r13b/codes.npz --attn 1 --rfw --band --max-det 1000` (the flags of the latest
pre-change build, `yolo26n_q8gptq_r18n`) gives C source identical to r18n's except the build name in the header and
the weights path, an identical `weights.bin` and `band.json`, and `bitexact.py r18n.dll new.dll`: 10/10 inputs
bit-identical. Repeated after the last code change (`yolo26n_q8gptq_tkchk2`): same result (C identical up to the
name, weights identical, 10/10 bit-identical).

The new detection engines are also the earlier evaluated ones, now with the export contract by default
(`bitexact.py`, 2 random + 8 letterboxed COCO inputs, every output):

| new build (flags, codes) | earlier build | result |
|---|---|---|
| `yolo26n_q8t` (`--attn 1 --rfw`, r13b codes) | `yolo26n_q8gptq_r13rfw` (the harness's full-COCO int8 run, box mAP50-95 0.40178) | 10/10 bit-identical |
| `yolo26s_q8t` (`--attn 1 --rfw`, r13bw codes) | `yolo26s_q8gptq_r13r` | 10/10 bit-identical |
| `yolo26m_q8t` (`--attn 1 --wino --rfw`, r13bw codes) | `yolo26m_q8gptq_r13wr` | 10/10 bit-identical |

(`yolo26s_q8t` follows the brief's flags for s, without `--wino`; the earlier s Winograd builds differ from it by
the 2-row grids of their 5 Winograd layers, see section 4.)

## 7. Open problems and next steps

- **Accuracy is not measured here.** These are engine-vs-engine fidelity checks on 20 images plus the harness smoke
  runs on 4-12 images; the full task metrics are the harness's job.
- **Classify is the most sensitive task to int8.** n: top-1 agreement 0.95 on 20 images (19/20; 94/100 on 100
  images); every disagreement is an image whose fp32 top-2 margin is below 0.03 (5 of the 6 are COCO images). If
  the harness shows a real top-1 drop, the first thing to try is keeping the 1280-channel head conv (or its input)
  in fp32 / finer grids; it is cheap (a 7x7 map).
- **Winograd selection is shape-measured.** l takes 19 layers (all measured m classes; smoke A/B -4.4% at 1
  thread); x, obb, classify, semantic and depth take none because their shapes were never measured. Measuring the x
  and 1024 / 768 / 1024x2048 shape classes with `research/kernels/wcs_q8w_test.c` would extend the rule. On x the
  `--wino` flag is therefore a no-op today.
- **Calibration is coco128 for every task.** Domain sets (DOTA crops, Cityscapes, NYU) could change the GPTQ
  Hessians for obb / semantic / depth; worth a try only if the harness shows a gap to fp32.
- **Speed-only items, not done:** a lazy keypoint decode for pose (keypoints are decoded on all anchors, as in the
  export) and a lazy rotated decode for obb; FPQ codes as `pt2n_bilinear` input; the 1-output depth conv runs a
  16-wide panel for one channel.
- **The dense tails are fp32 by design** (q8_dense.h). The fp32 depth map differs from torch only through MKL's exp
  (<= 3 ulp in the tail) plus the network's own fp32 rounding; the fp32 semantic map equalled torch's on every
  checked pixel.
- **Extra build directories:** `yolo26n_q8gptq_tkchk2` (the identity check of section 6) and `yolo26l_q8t_nowino`
  (the Winograd A/B of section 4) can be deleted; the earlier debug builds were removed.
