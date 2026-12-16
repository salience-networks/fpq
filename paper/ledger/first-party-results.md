# First-party results (quarantined: not literature, never in `sources.tsv`, never `\cite`d)

This file collects the project's own measurements, proofs and negative results that the paper reports. Every item
points at the file that records it. Paths are relative to the repository root.
The primary record is `docs/reports/2026-12-11-fpq-int8-results.md`
(below "the report"), written round by round from 2026-12-11 to 2026-12-13. Raw data is in `research/results/`.
Lean sources are in `proofs/Proofs/`.

## 1. Setup

| Item | Value | Locator |
|---|---|---|
| CPU | Intel Core Ultra 7 270K Plus: 8 Lion Cove P-cores + 16 Skymont E-cores, AVX-VNNI, no AVX-512 | report, opening lines |
| OS | Windows 11; torch baselines under WSL (Ubuntu 24.04, torch 2.15.0+cpu) | report, "Round 16: stronger torch baselines" |
| Models | Ultralytics YOLO26n/s/m, 640x640, NMS-free end2end head with top-k, output [1, 1000, 6] | report, "Against the standard CPU int8 toolchains" |
| Accuracy | full COCO val2017 (5,000 images), Ultralytics DetectionValidator, rect=False; native fp32 reproduces 0.40278 | `research/eval/native_map.py`, `research/results/map.jsonl` |
| Timing, round 5 | `research/qbench.py`: 1 thread on one P-core, 8 threads on the 8 P-cores, 16 unpinned; median of >= 2 s after warm-up; square input | report, round 5 section |
| Timing, rounds 13-18 | `research/band_bench.py`: builds interleaved in one process, quiet-gated; 100 letterboxed COCO val images; per image the minimum over its passes, then the mean | report, rounds 13-18 |
| Timing, torch | `research/eval/tc_int8.py`: one letterboxed image, 15 warm-up runs, fastest and median of 30 runs | report, round 16; `research/results/torch_round16_wsl.jsonl` (round 1 eager and torch.compile modes: `torch_compile_wsl.jsonl`) |
| Machine noise | a WSL llama-server (not ours) bursts to 11-16 cores; `research/qbench_ab.py` starts rounds only when other load < 1.5 cores | report, round 13 "Timing on this machine" |
| Calibration | GPTQ: 32 COCO128 train images; ORT/OpenVINO: all 128; PT2E: 64 COCO val images | report, rounds 5 and 16 |

## 2. The method as built (FPQ)

- Weights: GPTQ int8 codes in [-127, 127], one fp32 scale `sw` per output channel.
- Bias fold: `b' = b + sw * L * sum(Wq)` with `L = -0.28`. Lean: `QOnce.floor_fold`, `QOnce.silu_floor`
  (`-0.28 <= z*sigmoid(z)` for all real z), `residual_floor`.
- Per-pixel floor-pinned u8 grid written once by the producer: `x ~ L + D*U`, `D = (max(m,0) - L)/255`,
  `U = rne((y - L)/D)`; error <= D/2, no saturation (`floor_grid_err`, `step_ge`).
- 1x1 consumers read the codes zero-copy; `z = sw*D*acc + b'` with exact int32 `acc` (`segment_exact`,
  `Wrap.accum_exact_i32`, `Wrap.dot_fits_i32`: u8 x s8 dot products of length <= 65,793 fit int32).
  Concatenations are split-K by segment (`splitK_error`).
- KxK consumers: tile step `D_T` = max over a 6-pixel tile's receptive field; re-grid
  `U' = (U*M + 2^14) >> 15`, `M = min(2^15 - 1, rne(2^15 * D / D_T))` (`regrid_le_255`, `regrid_identity`,
  `kernel_multiplier`, `regrid_err`: added error <= `D_T/2 + 255*D_T/2^15`); padding code `rne(-L/D_T)`
  (`pad_code`).
- Per-tap KxK variant (`--taps`): round 2 21.2 ms vs re-grid 21.3 ms, mAP 0.40197 vs 0.40212; after round 3
  the re-grid was faster (18.0 vs 18.8-19.1 ms), the per-tap setup never vectorized (report, "Novelty").
- Per-layer bound: `|kernel - sum x*(sw*Wq) - b| <= |sw| * sum_k |Wq_k| * e_k` (`layer_error`,
  `pointwise_error`, `kxk_error`, `splitK_error`).
- Deployed fp32 arithmetic: standard model `|r - x| <= u|x| + eta`, `u = 2^-24`, `eta = 2^-126` (FTZ/DAZ);
  `Fp32.quant_fp`, `dequant_fp`, `fma_chain`, `splitK_fp`, `multiplier_fp`, `pad_code_fp`, `silu_lipschitz`
  (32/25), `deployed_pointwise`, `deployed_kxk`, `deployed_splitK`.
- Per-model certificates (generated Lean, checked by `decide +kernel`): YOLO26n 82 consumers / 5,988 channels,
  bias error <= 7e-7, |b'| <= 21; YOLO26s 82 / 11,724, <= 1e-6, |b'| <= 28; YOLO26m 92 / 17,916, <= 7e-7,
  |b'| <= 21 (`proofs/Proofs/Cert/Yolo26{n,s,m}.lean`, `ok`, `bias_cert`; data
  `research/results/fp_cert_yolo26*_bits.jsonl`).
- GCE SiLU: `silu(z) = max(z,0) - phi(|z|)`, `phi(t) = t/(1+e^t)` in [0, 0.28] (`silu_split`, `phi_bounds`);
  8 bits-indexed half-binade segments, cubic per segment. Exhaustive check over all 2^32 fp32 inputs: minimum
  -0.278444, absolute error <= 6.79e-5, i.e. <= 0.062 code steps by `surrogate_licence`
  (`research/results/gce_check_d3.txt`, `gce_check_d3_ftz.txt`).
- Engine: an AOT compiler emits one standalone DLL; VNNI 6x16 microkernels; per-layer specialized tasks;
  banded scheduler (report, rounds 6, 11, 12, 14).

## 3. YOLO26n headline (report "Result" table)

| Engine | 1 thread | 8 threads | 16 threads | mAP50-95 | Locator |
|---|---|---|---|---|---|
| torch.compile fp32, freezing (fastest of 30; median) | 57.2 (58.4) ms | 16.5 (18.9) ms | 15.6 (17.1) ms | 0.4028 | round 16 |
| torch int8 PT2E + torch.compile | 25.8 (27.3) | 8.04 (9.87) | 8.28 (9.16) | 0.39016 | round 16 |
| torch int8 PT2E + AOTInductor | 24.8 (26.2) | 5.97 (7.17) | 7.00 (7.76) | same model | round 16 |
| torch.compile, earlier best mode (no freezing) | 78.2 | 33.3 | 17.5 | 0.4028 | report Result table |
| torch eager, best layout | 70.2 | 29.6 | 21.2 | 0.4028 | report Result table |
| FPQ int8, round 15 (twin), 100 letterboxed images | 12.30 | 1.98 | 1.67 | 0.40176 | round 15/16 |
| FPQ int8, round 18 (+ sparse head), same stream | 11.80 | 1.92 | 1.65 | 0.40176 | round 18 |

Same-harness comparison against the CPU int8 toolchains (round 5, one session, square input, `qbench.py`,
`research/results/ort_bench.jsonl`, `ov_bench.jsonl`, `map.jsonl`):

| YOLO26n | 1 thread | 8 threads | 16 threads | mAP50-95 | mAP50 |
|---|---|---|---|---|---|
| ONNX Runtime 1.32 fp32 | 46.95 | 9.90 | 9.16 | not re-scored | - |
| ONNX Runtime 1.32 static int8 (QDQ, u8 act., per-channel s8 weights, MinMax) | 24.29 | 8.41 | 8.25 | 0.37335 | 0.52959 |
| OpenVINO 2026.5 fp32 | 46.46 | 7.66 | 8.71 | not re-scored | - |
| OpenVINO 2026.5 + NNCF 3.5 int8 (MIXED preset, Ultralytics recipe) | 21.68 | 4.05 | 5.53 (4.03 own defaults) | 0.39326 | 0.55197 |
| FPQ int8, round 5 | 16.02 | 2.76 | 2.32 | 0.40207 | 0.55769 |
| qnative fp32 (same AOT compiler, no quantization) | 37.6 | 6.5 | 5.2 | 0.40278 | - |

Later FPQ rounds on the same square input: round 12 14.03-14.10 / 2.36-2.51 / 1.96-1.99 ms; round 13 (RFW)
13.51-13.57 / 2.13-2.14 / 1.78 ms, mAP 0.40178 (report Result table).

## 4. YOLO26s and YOLO26m

| | 1 thread | 8 threads | 16 threads | mAP50-95 | Locator |
|---|---|---|---|---|---|
| s fp32 (PyTorch) | - | - | - | 0.47730 | round 5 |
| s OpenVINO NNCF int8 | 57.28 | 9.28 | 11.26 | 0.46364 | round 5 |
| s FPQ round 5 | 46.62 | 7.70 | 6.04 | 0.47669 | round 5 |
| s FPQ round 18 (band + sparse, letterboxed stream) | 38.16 | 5.907 | 4.761 | 0.47648 | round 18 |
| m fp32 (PyTorch) | - | - | - | 0.52506 | round 5 |
| m OpenVINO NNCF int8 | 156.30 | 23.36 | 24.22 (23.10 own defaults) | 0.51216 | round 5 |
| m FPQ round 5 | 132.71 | 20.31 | 14.77 | 0.52460 | round 5 |
| m FPQ round 18 (Winograd + RFW + band + sparse) | 107.10 | 16.33 | 12.41 | 0.52437 | round 18 |

Note: OpenVINO was timed on the square input (round 5); round-18 FPQ on 100 letterboxed images. The round-18 s/m
timings are without the twin, while their mAP (0.47648 / 0.52437) is scored with portrait images on the twin;
without the twin the round-13/14 builds scored 0.47672 / 0.52460 (report, rounds 13, 15 and 18).

## 5. Speed progression, YOLO26n, 1 thread (report "Why this beats" and Result table)

torch.compile (old best mode) 78.2 -> qnative fp32 37.6 -> int8 with per-consumer dynamic grids 21.8 -> FPQ
21.3 -> round 3 (GCE SiLU, small-channel path, upsample rewrite) 17.6 -> round 4 16.0 -> round 12 14.03 ->
round 13 RFW 13.5 (square input) -> band reuse 12.53 (letterboxed) -> twin 12.30 -> sparse head 11.80 ms.
FPQ's own representation step: 21.8 -> 21.3 ms (2.4%) at 1 thread, 3.59 -> 3.40 ms (5%) at 8 threads.

## 6. Exact accelerations (each bit-identical where stated)

- **Receptive-field row windows (RFW), round 13.** Producer stores, per input row and consumer tile, the
  pixels one kernel row reads (6 + halo) on the window's own floor-pinned grid; halo bytes 1.35-1.4x.
  `Rfw.window_le_tile`, `rfw_kxk_error`, `rfw_tap_bound_half` (bound at most half the re-grid's). One-edge
  bench (16->16, 80x80): consumer 91.4 -> 75.3 us, pair -8.7%; consumer RMS error 0.75x the re-grid's
  (per-tap 0.00308, re-grid 0.00568, RFW 0.00427). Network (n): 13.80-14.00 -> 13.51-13.57 ms at 1 thread;
  mAP 0.40178. 30 of 64 quantize-once tensors stored as windows.
- **Letterbox band reuse, round 13.** Rows whose receptive field lies in the constant padding band equal an
  all-pad reference image's rows (`Band.band_reuse`, `rows_comp`, `rows_top`, `rows_bottom`; the C row plan
  transcribed and proven: `topC_spec`, `botC_spec`, `gtop_spec`, `gbot_spec`, `read_spec`, `top_reuse`,
  `bottom_reuse`; transcription checked on 211,320 argument combinations). Applies to 32 layers holding 51-53%
  of the MACs in n and s, 42 layers (57%) in m; on the 100-image stream it skips 7.1% (n), 7.2% (s) and 6.7% (m)
  of all MACs. n: 13.54 -> 12.53 ms (-7.4%) at 1 thread, 2.18 -> 2.09 (-4.4%) at 8,
  1.85 -> 1.78 (-3.7%) at 16 (second independent run). Prediction files byte-identical on all 5,000 images.
- **Transposed twin, round 15.** Every spatial kernel transposed and box channels permuted, so portrait
  images' padding falls in rows. Exact in real arithmetic (`Twin.lean`); int8 rounding differs.
  n mixed stream 12.48 -> 12.30 ms at 1 thread (portrait -8.1%); no gain at 8 threads in a mixed stream.
  mAP n 0.40176, s 0.47649, m 0.52437.
- **Contract-exact sparse box head, round 18.** Box branch evaluated only on masks built from the visible
  rows' anchors (conf >= 0.001 among the first 300 rows). `Sparse.visible_prefix`, `sparse_layer`, `closure`,
  `sparse_box_exact`, `w0_first_col`, `w0_le`, `wend_spec`. Full COCO: n 738,421 visible rows, 0 images
  differ; s 629,024, 0; m 553,019, 0. Median visible rows per image 112 / 80 / 61. n: 12.256 -> 11.803 ms
  (-3.7%), 1.977 -> 1.920 (-2.9%), 1.695 -> 1.651 (-2.6%). Hidden rows get box 0 (output-contract change).
- **Carry-sparse Winograd, round 13 (s and m only).** 25 products per 2x2 output block and input channel
  instead of 36; operands are raw codes or same-channel differences fed as `(t+128) mod 256` with exact carry
  `floor((t+128)/256)`; weight sums outside int8 split into clamp8 + residual tiles (`Wino.core_exact`,
  `wino25_stride1`, `wino25_stride2`, `wino25_channels`, `carry_split`, `no_carry_iff`, `class_sum_split`,
  `main_fits_i32`, `operand_not_affine`). Layer benches exact on every output; m 512->512 s2 1.23x,
  256->256 s2 1.18x, carries 0.041 and 0.125 per (block, channel); n 128->128 s2 1.10-1.11x, 64->64 s2
  0.90-0.93x. Network m `--wino`: -5.6% / -3.6% / -0.4% at 1/8/16 threads (quiet-gated paired medians);
  `--wino --rfw`: -5.7% / -3.0% / -1.1%, mAP 0.52460. On n: -0.3% at 1 thread, +1.7% at 8 (not adopted).
  The Winograd layers use 2-row grids: 4.5-17.6% of their output codes change by 1.0-1.5 codes on average.
- **Upsample-commute rewrite, round 3.** `conv1x1(cat(up2 x, y)) = conv1x1(y; W_hi) + up2(conv1x1(x; W_lo))`
  (`QOnce.commute_upsample`, `conv1_append`, `accum_append`, `pixelwise_up2`); removes 78.6 MMAC, the
  upsample and the concatenation.
- **int8 attention, round 7.** Dynamic int8 GEMM with per-row floor-pinned u8 and per-column symmetric s8
  grids (`Attn.dgemm_fold`, `dgemm_error`); softmax fused into P's codes (`smq_grid_err`); attention
  1.04 -> 0.47 ms at 1 thread.

## 7. Accuracy ablation (round 17, PyTorch emulation, full COCO val2017)

| Variant | mAP50-95 | Delta (points) |
|---|---|---|
| fp32 reference | 0.40278 | - |
| GPTQ int8 weights only | 0.40198 | -0.080 |
| floor-pinned per-pixel activation grids only | 0.40250 | -0.028 |
| round-to-nearest int8 weights only | 0.39855 | -0.42 |
| GPTQ + grids (emulation) | 0.40151 | -0.127 |
| the real engine | 0.40178 | -0.100 |

GPTQ on four 32-image calibration slices: mean 0.40208, sd 0.028 points.

## 8. Formal results (Lean 4 + Mathlib; `proofs/`, `lake build`)

Counting rule: declarations introduced by `theorem` or `lemma` (with or without attributes) in the modules
imported by `proofs/Proofs.lean`. Total **229**, of which 42 are in the 21 generated certificate modules (one per
detector of Section 7; 187 in the hand-written modules). The v1.0.0 release had 193, with three certificate modules.
Not imported, not counted: `Refine.lean` (6, a draft), `Smoke.lean` (1), `Scratch.lean` (0). The report's
Round 19 line said 192; the difference is `@[simp] theorem tr_apply` in `Twin.lean`.

| Module | Count | Content |
|---|---|---|
| Wrap | 6 | wraparound int32 accumulation exact when the result fits; u8 x s8 length <= 65,793 fits |
| Q8 | 6 | the earlier per-consumer dynamic-grid engine |
| QOnce | 30 | FPQ arithmetic: floor, grid, re-grid, fold, layer bounds, licences, upsample rewrite |
| Fp32 | 19 | deployed binary32 arithmetic under the standard model with FTZ |
| Fp32Cert | 3 | exact binary32 decoding; certificate checker |
| Cert.* (21 modules) | 2 each | kernel-checked per-model bias certificates, one per detector |
| Barrier | 8 | 8-bit exactness barrier: `(2^q - 1) N <= (2^b - 1) R`; `conv2d_direct_optimal` |
| Wino | 24 | carry-sparse Winograd exactness (25 products), carries, class split; F(4,3)/64-product variants |
| WrapClass | 18 | wraparound-safe operands: `wrap_lower` (m + r), `wrap_lower_2d` ((m+r-1)^2 + 1 = 17 for F(2x2,3x3), tight by `f2x2_3x3_wrap_min`), `weight_support`, `weight_single_tap` |
| Gemm | 5 | 1x1 layers: `gemm_weight_support`, `gemm_single_entry`, `gemm_channel_local` |
| Rfw | 7 | row-window grids, half the re-grid bound |
| Band | 16 | band reuse and the deployed row plan |
| Sparse | 7 | sparse box head exactness |
| Head | 11 | exact top-k head rewrites |
| Twin | 15 | transposed-twin equivariance |
| Attn | 5 | int8 attention arithmetic |
| Sched | 7 | scheduler task partition |

Axioms: only `propext`, `Classical.choice`, `Quot.sound` (report, "What is proven"; per-round checks); no
`sorry` (re-checked 2026-12-13 by `lake build` and a grep).

Trust base (report "Limitations"): no C semantics (kernel-to-hypothesis correspondence by inspection); the
certificate's bit patterns are trusted to be those stored in the weight blob; GPTQ weight error measured, not
bounded; unquantized fp32 layers (depthwise, stem grid, attention's fp32 parts) unproven.

## 9. Exhaustive machine checks outside Lean

- Round-2 fast SiLU (`q8_silu_ps`) over all 2^32 inputs (`research/kernels/silu_floor_check.c`): found a real
  bug (inputs below about -1e25 returned values down to -3e12); after a zero-cost clamp the minimum is
  -0.278464. Relative error <= 3.50e-6 where |SiLU| >= 1e-30 (`research/results/silu_relerr_check.txt`),
  i.e. <= 0.0009 code steps by `surrogate_licence_rel`.
- GCE SiLU: as in section 2.
- exp for the fused softmax codes: max relative error 6.43e-6 on [-86, 0] over 1,118,765,064 inputs
  (`research/kernels/exp2_cert.c`).

## 10. Negative results (all measured unless marked)

- int8 Winograd SPW 1.02x, Karatsuba 1.00x, polyphase Toom-Cook <= 1.01x (rounds 1-2).
- Carry-sparse Winograd on YOLO26n: network -0.3% at 1 thread, +1.7% at 8 threads (round 16).
- Strassen for 1x1 layers: weight sums leave int8 in 1.76% / 0.94% / 0.70% of entries but touch 66.4% /
  65.5% / 60.3% of input-channel rows (n/s/m), about 10.2 products' worth of work against 8 (round 19;
  `research/extra/strassen_w.py`, numbers in the report).
- 4:8 structured sparsity without retraining: mAP 0.0004 (all eligible layers) or 0.082 (wide layers only),
  against 0.403 (round 16).
- Constant-channel folding: 0 of 6,424 channels qualify (round 16).
- Certified head pruning: 0.2% of anchors pruned (round 13).
- GCE-2 (clamp-free) SiLU: 15% cheaper alone; no network gain in round 4; in round 11 1.2% faster on YOLO26n at
  1 thread but -0.076 points on YOLO26s (0.47690 -> 0.47614), so it stays opt-in (`-DQ8_SILU_GCE2`).
- Degree-2 SiLU: 1.23 code steps, rejected (round 3).
- Removing 1,223 zeroing idioms: bit-identical, no speed-up (round 13).

## 11. Novelty assessment (from the report's prior-art audits, re-verified this run)

The floor pin, producer-fused dynamic fine-grained quantization, max-scale alignment, exact region reuse and
sparse-head evaluation each have published precedents (see `claims.tsv` C-11 to C-22, C-30 to C-32). The
report's reviewers rated the code-to-code re-grid, RFW, carry-sparse Winograd and band reuse "partially known";
the barrier, wraparound-class and GEMM bounds "partially known" (classical techniques); the per-model certificate
"known". Two citations from earlier rounds could not be verified and are excluded (arXiv 2404.15778,
arXiv 2609.27453; `sources.tsv` S-55, S-56).

## 12. All seven YOLO26 task variants at five scales (added 2026-12-13 for the paper update)

Primary record: `docs/reports/2026-12-13-yolo26-task-comparison.md` (below "the task report"); compiler details in
`docs/reports/2026-12-13-tasks-compiler.md`. Exact values recomputed from the result files by
`research/tasks/summarize_val.py` and `research/tasks/summarize_bench.py`.

| Item | Value | Locator |
|---|---|---|
| Checkpoints | 35 official v8.4.0 files (7 variants x n/s/m/l/x), ultralytics 8.4.234; parameter and FLOP counts match the documentation | task report, opening lines and Part 2 setup |
| Builds | `artifacts/qnative/<stem>_q8t/` (int8: `research/qbuild.py --attn 1 --rfw`, plus `--wino` for m/l/x) and `<stem>_f32t/`; band reuse, twin and sparse head off | task report, Part 2 setup and Part 3; `research/results/tasks_builds.jsonl` |
| Compiler work | ConvTranspose2d(k=2, s=2) as two int8 1x1 convolutions; cos and sin; bilinear upsampling, bit-identical to PyTorch in both align_corners modes; fused 8x upsample + argmax (class map bit-identical to PyTorch's given the same logits); fused depth tail (clamp, exp, 4x upsample) with a correctly rounded exp (94-97% of pixels identical to PyTorch, at most 3 ulp elsewhere); int8 convolutions with more than 512 outputs split | task report, Part 3 |
| Calibration | GPTQ on the same 32 COCO images for every task, preprocessed for each task's input; activation grids need none | task report, Limitations |
| Timing | PyTorch 2.15 eager fp32; ONNX Runtime 1.32 fp32 on the official export (`nms=False`, 1000 rows); OpenVINO 2026.5.1 fp32 (Slice rewritten as Gather for the 15 segmentation, pose and OBB exports, bit-identical ONNX Runtime outputs); FPQ int8. Batch 1, documented input sizes; 1 thread pinned to P-core 10, 8 threads unpinned; 8 rounds with the engine order rotated; medians; median outside load 0.6-0.7 cores | task report, Part 2; `research/results/tasks_bench.jsonl` (labels `tasks_sweep_n` ... `tasks_sweep_x`) |
| Accuracy harness | Ultralytics validator, same loader, preprocessing, decoding and metrics for both engines; int8 runs replace only the ONNX Runtime session's `run()` with the library; batch 1, `rect=False`, conf 0.001, IoU 0.7, max_det 300, no TTA; 70 runs | task report, Part 4; `research/eval/task_val.py`; `research/results/task_val_sweep_*.jsonl` |
| Data | COCO val2017 (detection, segmentation: 5,000 images; pose: 2,346 images with people); DOTAv1 val, first 2,000 of 5,297 crops of 1024x1024, single-scale, scored per crop; NYU Depth V2 Eigen test (654), 768, single-scale, per-image median alignment; ImageNetV2 matched-frequency (10,000), 224; cityscapes8 (4 Cityscapes train-split frames), 1024x2048. Cityscapes and the ImageNet validation set need registration and were not downloaded | task report, Part 4 tables and Limitations |
| Street scenes | 200 unlabelled street scenes cut from COCO at Cityscapes' 1:2 aspect, resized to 1024x2048; int8 vs the fp32 (ONNX Runtime) class map | task report, Part 3; `research/tasks/street_fidelity.py`; `research/results/tasks_street_fidelity.jsonl` |

FPQ int8 speed-up, geometric mean over the five scales, and FPQ latency (ms) at n and x:

| Kind | Input | vs ORT fp32, 1t / 8t | vs OpenVINO fp32, 1t / 8t | FPQ 1 thread, n / x | FPQ 8 threads, n / x |
|---|---|---|---|---|---|
| Detection | 640 | 3.74 / 4.10 | 3.85 / 3.81 | 13.7 / 349.7 | 2.02 / 50.2 |
| Instance segmentation | 640 | 3.64 / 3.83 | 3.74 / 3.51 | 22.8 / 557.2 | 4.19 / 79.0 |
| Semantic segmentation | 1024x2048 | 4.05 / 5.00 | 4.23 / 4.32 | 64.3 / 1575.6 | 9.65 / 220.1 |
| Depth | 768 | 3.85 / 4.24 | 4.00 / 4.03 | 85.9 / 523.9 | 11.5 / 73.3 |
| Classification | 224 | 3.17 / 3.48 | 3.44 / 3.15 | 1.13 / 27.9 | 0.22 / 5.84 |
| Pose | 640 | 3.68 / 3.97 | 3.80 / 3.74 | 18.2 / 365.5 | 2.67 / 52.2 |
| Oriented boxes | 1024 | 3.70 / 4.13 | 3.70 / 3.74 | 38.2 / 947.5 | 5.60 / 132.0 |
| All 35 | | 3.68 / 4.09 | 3.82 / 3.74 | | |

Per model, FPQ is the fastest engine on all 35: 2.54-6.20x against ONNX Runtime, 2.57-4.91x against OpenVINO and
3.89-30.84x against PyTorch eager (task report, per-model tables).

fp32 (ONNX Runtime) and the int8 change on each kind's main metric, n / s / m / l / x:

| Kind (metric, data) | fp32 | int8 - fp32 |
|---|---|---|
| Detection (mAP50-95, COCO) | 40.28 / 47.73 / 52.51 / 54.07 / 56.85 | -0.10 / -0.08 / -0.05 / -0.05 / -0.13 |
| Segmentation (mask mAP50-95, COCO) | 33.75 / 39.83 / 43.73 / 45.22 / 46.72 | -0.08 / -0.04 / -0.04 / -0.02 / -0.04 |
| Segmentation (box mAP50-95, COCO) | 39.67 / 47.39 / 52.27 / 54.31 / 56.31 | -0.14 / -0.08 / -0.11 / -0.06 / -0.10 |
| Semantic (mIoU, cityscapes8) | 73.52 / 77.71 / 78.54 / 78.86 / 79.65 | -0.13 / -0.10 / +0.05 / -0.02 / +0.07 |
| Depth (delta1, NYU Eigen test) | 0.7834 / 0.7932 / 0.8404 / 0.8529 / 0.8600 | -0.0001 / +0.0002 / +0.0002 / +0.0001 / +0.0001 |
| Classification (top-1, ImageNetV2) | 58.20 / 63.29 / 66.07 / 67.50 / 68.87 | -0.17 / +0.06 / 0.00 / +0.06 / 0.00 |
| Pose (pose mAP50-95, COCO) | 56.85 / 62.78 / 68.63 / 69.93 / 71.47 | -0.25 / -0.12 / -0.16 / +0.03 / -0.03 |
| Oriented boxes (mAP50-95, DOTAv1 val subset) | 50.90 / 54.21 / 55.34 / 56.26 / 55.49 | -0.01 / -0.01 / -0.07 / +0.08 / -0.08 |

- int8 changes the main metric by at most 0.25 points (pose n); 28 of 35 models are within +-0.10 (23 of the 30
  point-scored models, all 5 depth models within +-0.0002 delta1); the mean over the 30 point-scored models is
  -0.047. Pose mAP50 stays within +-0.07 at n/s/m. Depth AbsRel within +-0.00005, RMSE within +-0.0004 m.
- fp32 against the documentation (S-10): detection -0.33 to +0.18; masks 0.15-0.37 below; segmentation boxes -0.23
  to +0.09; pose 0.13-0.47 below; all 15 COCO models within 0.5 points. Classification on ImageNetV2 is 11.0-13.2
  points below the documented ImageNet values.
- Single-scale depth: fp32 delta1 0.783 / 0.793 / 0.840 / 0.853 / 0.860, equal at three decimals to the depth page's
  single-scale values (S-66) at all five scales (checked for the paper update; the task report's Part 4 and
  Limitations now say the same).
- Oriented boxes on the 2,000-crop subset: x (55.49) below l (56.26) in fp32.
- Street scenes: int8 and fp32 assign the same class to 99.34 / 99.41 / 99.54 / 99.52 / 99.59% of pixels; mIoU
  of int8 against the fp32 map 0.978 / 0.983 / 0.987 / 0.987 / 0.989.
- Output fidelity on 20 images per model (task report, Part 3): objects, persons or rotated boxes matched 97.3-100%;
  mean box, mask or rotated-box IoU at least 0.990; keypoint error 0.34-0.49 px; depth mean relative error
  0.25-0.45%; top-1 agreement 95-100%, with the fp32 top-1 always in the int8 top-5. The worst mismatches
  inspected were score splits between neighbouring anchors, not lost objects.
- Depth's decoder is 256 channels wide at every scale: 85% of depth-n's multiply-adds are in the head, and depth-x
  has 6.4x depth-n's FLOPs (27-36x for the other kinds) (task report, Part 1, measured on the checkpoints).

## 13. Older detectors and ImageNet classifiers (added 2026-12-13 for the paper update)

Primary record: `docs/reports/2026-12-13-model-families.md` (below "the families report"). Its tables are
recomputed from the result files by `research/families/summarize.py` into `research/families/results/summary.md`.

| Item | Value | Locator |
|---|---|---|
| Models | 12 Ultralytics detectors at n (YOLOv9: t) and s: YOLOv5u, YOLOv8, YOLOv9, YOLOv10, YOLO11, YOLO12; 6 torchvision classifiers with DEFAULT weights: ResNet-18, ResNet-50, MobileNetV2, MobileNetV3-Large, EfficientNet-B0, ConvNeXt-Tiny | families report, Part 1; `research/families/results/model_info.json` |
| Attention | YOLOv10 and YOLO11 one attention block each, YOLO12 eight; attention products run on int8 | families report, Parts 1-2 |
| Compiler work | average pooling (YOLOv9); batched matmul with several batch dims (YOLO12); LayerNorm over channels and exact GELU (ConvNeXt); input Normalize compiled into the graph; BatchNorm folded. Floors (analytic minima rounded down, not Lean-checked): -2^-20 for ReLU, ReLU6, sigmoid, hard sigmoid; -0.3751 for hard swish (minimum -0.375); -0.1701 for GELU, opt-in. fp32: depthwise convolutions, SE gates, final classifier | families report, Part 2 |
| Calibration | GPTQ on the same 32 COCO128 images for all 18 models | families report, Part 1 |
| Accuracy harness | COCO val2017 (5,000) through the Ultralytics validator, ONNX Runtime on the official export as fp32; ImageNetV2 matched-frequency (10,000) with each model's own preprocessing | families report, Part 3; `results/task_val.jsonl`, `results/imagenet.jsonl`, `results/agreement.md` |
| Timing | PyTorch eager, ONNX Runtime 1.32, OpenVINO and our library in fp32, FPQ int8; batch 1 on COCO 000000000139.jpg; 1 thread pinned to a P-core, 8 threads on the P-cores; 8 interleaved rounds of about 1.5 s; medians; each step waits until outside load stays below 2 cores for 60 s; median outside load 0.5-0.7 cores | families report, Part 4; `results/bench.jsonl` |
| Contended run (discarded) | 13-17 cores of outside load; on YOLOv5nu at 1 thread it inflated PyTorch by 25%, ONNX Runtime 10%, OpenVINO 12%, our fp32 13%, FPQ int8 2.5% (speed-ups 7-22% too high) | families report, Limitations; `results/bench_contended.jsonl` |
| Agreement | int8 top-1 equals our fp32 top-1 on 96.6-99.3% of images; our fp32 equals ONNX Runtime's top-1 on 100%; paired standard error 0.05-0.13 points; no default change statistically clear | families report, Part 3 |
| Profiles (1 thread) | MobileNetV2: fp32 depthwise 24% of int8 time for 7% of MACs, stem 10%. YOLO12n: attention 7.9 of 24.4 ms with 14% of MACs; int8 matmuls 127 vs 230 GMAC/s for 3x3 convs; softmaxes 2.7 ms, fp32 7x7 depthwise 1.4 ms. YOLO11n attention about 0.2 of 16.1 ms | families report, Summary; `results/prof_*_q8.json` |
| ResNet-50 bug | first build -0.83 top-1; outputs differed between runs at 6 threads (identical at 1); a stride-2 1x1 conv read a 1024-channel tensor from two 512-channel producer parts and the generic path set only the first part's steps; fixed in `q8_kernels.h` and `q8plan.py`, then -0.09; all 18 libraries bit-reproducible at 6 threads; a scan of all generated libraries found the pattern only in ResNet-50 | families report, Part 5 |
| Tile waste | 6-pixel row tiles waste 26.2% (ResNet-18) and 15.1% (ResNet-50) of dense-conv work, worst on 7x7 maps; 2.7-5.8% for the 12 detectors | families report, Part 5; `results/tile_waste.md` |
| Row-crossing tiles (opt-in) | ResNet-18 and ResNet-50 8% faster at 1 thread, 2-4% at 8; top-1 +0.06 each | families report, Summary and Part 5 |

Accuracy (COCO mAP50-95 or ImageNetV2 top-1, ONNX Runtime as fp32; differences before rounding), FPQ int8 latency
(ms, 1 / 8 threads) and speed-ups over ONNX Runtime and OpenVINO fp32 (1 / 8 threads):

| Model | fp32 | int8 - fp32 | FPQ ms | vs ORT | vs OpenVINO |
|---|---|---|---|---|---|
| YOLOv5nu | 34.28 | -0.03 | 18.1 / 2.50 | 3.15 / 4.17 | 3.23 / 3.61 |
| YOLOv8n | 37.34 | -0.07 | 18.9 / 2.62 | 3.50 / 4.70 | 3.49 / 3.93 |
| YOLOv9t | 38.01 | -0.01 | 21.0 / 3.02 | 3.15 / 4.68 | 3.11 / 3.55 |
| YOLOv10n | 38.40 | -0.04 | 16.3 / 2.38 | 3.42 / 5.08 | 3.37 / 3.63 |
| YOLO11n | 39.31 | -0.00 | 15.9 / 2.32 | 3.38 / 4.73 | 3.35 / 3.81 |
| YOLO12n | 40.73 | +0.01 | 24.0 / 3.88 | 2.65 / 3.51 | 2.67 / 2.77 |
| YOLOv5su | 42.90 | +0.02 | 48.1 / 6.83 | 3.40 / 3.60 | 3.53 / 3.64 |
| YOLOv8s | 44.99 | -0.03 | 54.1 / 7.81 | 3.65 / 3.82 | 3.72 / 3.72 |
| YOLOv9s | 46.40 | -0.02 | 56.7 / 7.89 | 3.39 / 4.07 | 3.45 / 3.68 |
| YOLOv10s | 46.04 | -0.03 | 44.9 / 6.48 | 3.56 / 4.03 | 3.58 / 3.62 |
| YOLO11s | 46.64 | -0.01 | 43.9 / 6.54 | 3.62 / 3.95 | 3.69 / 3.68 |
| YOLO12s | 47.70 | -0.00 | 62.0 / 9.35 | 2.88 / 3.17 | 2.94 / 2.94 |
| ResNet-18 | 57.28 | -0.01 | 8.55 / 1.28 | 2.71 / 2.82 | 2.74 / 2.69 |
| ResNet-50 | 69.89 | -0.09 | 18.1 / 4.10 | 2.92 / 2.02 | 2.98 / 2.00 |
| MobileNetV2 | 59.67 | -0.12 | 2.63 / 0.55 | 1.78 / 1.67 | 1.76 / 1.60 |
| MobileNetV3-Large | 62.10 | -0.20 | 2.37 / 0.65 | 1.71 / 1.70 | 1.64 / 1.49 |
| EfficientNet-B0 | 66.05 | -0.12 | 4.75 / 1.19 | 1.87 / 1.98 | 1.84 / 1.47 |
| ConvNeXt-Tiny | 71.44 | +0.01 | 29.5 / 6.58 | 2.42 / 2.22 | 2.46 / 1.78 |
| Geometric mean, YOLO n | | | | 3.20 / 4.45 | 3.19 / 3.53 |
| Geometric mean, YOLO s | | | | 3.40 / 3.76 | 3.47 / 3.53 |
| Geometric mean, classifiers | | | | 2.19 / 2.04 | 2.18 / 1.80 |

FPQ is the fastest of the five engines on all 18 models at both thread counts (families report, Part 4).

## 14. The YOLO family: 21 detectors (added 2026-12-14 for the paper's family framing)

Primary record: `docs/reports/2026-12-14-yolo-family-study.md` (below "the family report"). Its tables are
recomputed from the result files by `research/families/yfam_summary.py` (`results/yfam_summary.md`); the paper's
table bodies and named numbers come from `research/families/yfam_tex.py` (`results/yfam_tables.tex`,
`results/yfam_numbers.json`).

| Paper item | What it reports | Locator |
|---|---|---|
| Table 1 (generations) | release dates and documented mAP from each generation's documentation (cited in the paper); parameters, multiply-adds and attention blocks from the census of the traced checkpoints | `research/families/results/yfam_census.json` (`yfam_census.py`) |
| Section 2.2, census facts | every activation a SiLU; dense convolutions 85.7-100% of multiply-adds; YOLO12's attention 13% (n) and 5% (m) | `yfam_census.json` |
| Observation O1 | static int8 losses and their own-engine speed gains | `task_val.jsonl` tags `fam_<stem>_{ort,ortq,ovq}`; `bench.jsonl` labels `yfam_sweep_*` |
| Observation O2 | lowered dense multiply-adds of the n models and the 333 G MAC/s peak bound | `yfam_census.json` (lowered graph), `yfam_tex.py` (`n_dense_g_*`, `n_bound_*`, `n_ratio_*`) |
| Table 2 (applicability) | row windows, quantize-once tensors, band reach, int8 attention, upsample commute, Winograd layers per model | `yfam_passes.json` (`yfam_passes.py`), `yfam_census.json` |
| Section 5.3 and Table 16 (certificates) | one Lean module per detector; consumers, channels, largest bias error, \|b_s\| bound | `proofs/Proofs/Cert/*.lean`, `research/families/results/certs/summary.json` (`yfam_cert.py`); YOLO26 from its final builds |
| Table 4 (accuracy) | fp32 (ONNX Runtime), FPQ int8, ONNX Runtime int8, OpenVINO int8 and the control, COCO val2017 5,000 images | `research/families/results/task_val.jsonl`, tags `fam_<stem>_{ort,q8,ortq,ovq,ortg}`; job logs in `results/yfam_logs/` |
| Section 7.3 (control) | ONNX Runtime static int8 with FPQ's GPTQ weights, all weights reproduced | `research/ov/ort_int8_gptq.py` (check printed in `yfam_logs/quant_ortg_<stem>.txt`), tags `fam_<stem>_ortg` |
| Table 5 (latency) | medians of the seven engines at 1 and 8 threads, outside load per run | `research/families/results/bench.jsonl`, labels `yfam_sweep_{n,s,m}` (`yfam_sweep.py`) |
| Sections 7.1 and 10, outside load | another process bursts to 11-17 cores: 11-16 in the YOLO26 rounds, 13-17 in the discarded contended run | `docs/reports/2026-12-11-fpq-int8-results.md` ("Timing on this machine"); `research/families/results/bench_contended.jsonl` and section 13 above |
| Section 7.5 (where the time goes) | compiler and int8 factors; per-node profiles of the n models | `bench.jsonl`; `results/prof_<stem>_q8_yfam.json` |
| Table 6 (band reuse) | band builds bit-identical to the default builds; reach, skipped work, time change | `results/yfam_band_check.txt`, `results/yfam_band_bench.txt` (`yfam_band.py`, `yfam_sweep.py` step 4), `yfam_census.json` |
| Table 7 (NMS) | Ultralytics NMS on FPQ's outputs, predictor and validator settings | `results/yfam_nms.json` (`yfam_nms.py`) |
| Lean count | theorem and lemma declarations in the modules `proofs/Proofs.lean` imports | `release/fpq/proofs/count_theorems.py` rule, `yfam_tex.py` (`lean_*`) |
