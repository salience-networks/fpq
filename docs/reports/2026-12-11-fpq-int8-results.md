# FPQ: floor-pinned quantize-once int8 inference, proven in Lean 4 (2026-12-11)

Goal: a new weight-conversion method, built from first principles and proven in Lean 4, that beats the
torch.compile pipeline (Dynamo → AOTAutograd → PrimTorch → Inductor) with no significant accuracy drop.

Test case: Ultralytics YOLO26n at 640×640 with the NMS-free end2end top-k head. Hardware: Intel Core Ultra 7
270K Plus (8 Lion Cove P-cores + 16 Skymont E-cores, AVX-VNNI, no AVX-512), Windows 11.

## Result

| | 1 thread | 8 threads | 16 threads | COCO val2017 mAP50-95 |
|---|---|---|---|---|
| torch.compile, best mode (WSL, torch 2.15 CPU; earlier rounds' baseline) | 78.2 ms | 33.3 ms | 17.5 ms | 0.4028 (fp32) |
| **torch.compile fp32 with weight freezing (round 16 re-measure, WSL; fastest of 30 runs, median in brackets)** | **57.2 ms** (58.4) | **16.5 ms** (18.9) | **15.6 ms** (17.1) | 0.4028 |
| **torch int8: PT2E (torchao 0.18 X86InductorQuantizer) + torch.compile, round 16** | **25.8 ms** (27.3) | **8.04 ms** (9.87) | **8.28 ms** (9.16) | **0.39016** |
| **the same int8 model through AOTInductor, round 16** | **24.8 ms** (26.2) | **5.97 ms** (7.17) | **7.00 ms** (7.76) | same model as above |
| torch eager, best layout | 70.2 ms | 29.6 ms | 21.2 ms | 0.4028 |
| ONNX Runtime | 47.2 ms | 10.8 ms | 9.6 ms | fp32 model (not re-measured) |
| ONNX Runtime 1.32, static int8 (QDQ), same graph | 24.3 ms | 8.41 ms | 8.25 ms | 0.37335 |
| OpenVINO 2026.5, NNCF int8 (Ultralytics' recipe), same graph | 21.7 ms | 4.05 ms | 5.53 ms (4.03 with its own defaults) | 0.39326 |
| qnative fp32 (this repo's AOT compiler) | 37.6 ms | 6.5 ms | 5.2 ms | 0.40278 |
| **qnative FPQ int8, round 18: + contract-exact sparse box head (`--sparse=300,0.001`), one library with the twin, mixed stream of 100 letterboxed COCO val images** | **11.80 ms** (round 15 same run: 12.26) | **1.92 ms** (1.98) | **1.65 ms** (1.70) | **0.40176 (the rows the validator reads are bit-identical to round 15 on all 5000 images; other rows' boxes are 0)** |
| **qnative FPQ int8, round 15: + transposed twin for portrait images in one library (`qbuild --twin`), mixed stream of 100 letterboxed COCO val images** | **12.30 ms** (round 14 same run: 12.48) | 1.98 ms (no gain at 8 threads in a mixed stream: use round 14) | 1.67 ms (likewise) | **0.40176** |
| **qnative FPQ int8, round 14: finer tasks, equal shares on the P-cores (`--attn 1 --rfw --band`), mean over 100 letterboxed COCO val images** | **12.53 ms** (round 13 same session: 12.55) | **1.98 ms** (2.09) | **1.68 ms** (1.78) | **0.40178 (byte-identical predictions to round 13)** |
| **qnative FPQ int8, round 13 + letterbox band reuse (`--attn 1 --rfw --band`), mean over 100 letterboxed COCO val images** | **12.53 ms** (13.54 without `--band`) | **2.09 ms** (2.18) | **1.78 ms** (1.85) | **0.40178 (bit-identical to round 13)** |
| **qnative FPQ int8, round 13: receptive-field row windows (`--attn 1 --rfw`; quieter machine, see Round 13)** | **13.51–13.57 ms** (round 12 same session: 13.80–14.00) | **2.13–2.14 ms** (2.14–2.15) | **1.78 ms** (1.81) | **0.40178** |
| **qnative FPQ int8, round 12: per-layer specialized tasks (this work, `--attn 1`)** | **14.03–14.10 ms** | **2.36–2.51 ms (min 2.09)** | **1.96–1.99 ms** | **0.40191 (bit-identical to rounds 7–11)** |
| qnative FPQ int8, round 11: two-phase tiles (`--attn 1`) | 14.65–14.72 ms | 2.41–2.47 ms (min 2.21) | 1.96–2.05 ms | 0.40191 (bit-identical to rounds 7–10) |
| qnative FPQ int8, round 8: exact head rewrites (`--attn 1`) | 15.09–15.16 ms | 2.49–2.65 ms (min 2.27) | 1.98 ms | 0.40191 (bit-identical to round 7) |
| qnative FPQ int8, round 7: int8 attention, fused softmax → u8 codes (`--attn 1`) | 15.3–15.55 ms | 2.54–2.55 ms | 2.01–2.04 ms | 0.40191 |
| qnative FPQ int8, round 6: banded thread scheduler, sampled top-k | 16.0 ms | 2.68–2.80 ms | 2.11 ms | 0.40207 (bit-identical to round 3) |
| qnative FPQ int8, round 4: dedicated stem and pointwise tile loops | 16.0 ms | 2.73 ms | 2.30 ms | 0.40207 (bit-identical to round 3) |
| qnative FPQ int8, round 3: GCE SiLU, small-channel path, upsample rewrite | 17.6 ms | 2.96 ms | 2.44 ms | 0.40207 |
| qnative FPQ int8, round 2, re-grid K×K | 21.3 ms | 3.40 ms | 2.72 ms | 0.40212 |
| qnative FPQ int8, round 2, per-tap K×K | 21.2 ms | 3.38 ms | 2.76 ms | 0.40197 |
| qnative int8, per-consumer grids (no FPQ) | 21.8 ms | 3.59 ms | – | 0.40227 |

- **Baselines corrected (round 16):** the torch.compile baseline of earlier rounds (78.2 / 33.3 / 17.5 ms) was
  weaker than torch.compile can do. Re-measured in the same WSL environment with Inductor's weight freezing on,
  fp32 torch.compile takes **57.2 / 16.5 / 15.6 ms**. torch's own int8 path also had never been measured: PT2E
  quantization (torchao's X86InductorQuantizer: static per-tensor u8 activations, per-channel s8 weights, oneDNN
  int8 kernels) takes **25.8 / 8.04 / 8.28 ms** under torch.compile and **24.8 / 5.97 / 7.00 ms** under
  AOTInductor, at **mAP 0.39016** (−1.26 points). Against these stronger baselines FPQ int8 (12.30 / 1.98 /
  1.67 ms, mAP 0.40176) is **4.7× / 8.3× / 9.3× faster than fp32 torch.compile** and **2.0× / 3.0× / 4.2× faster
  than torch's best int8**, with 1.16 points more mAP. Earlier rounds' multipliers (for example "6.4×" below) are
  against the old baseline. Comparing FPQ's mean over 100 images with torch's fastest run is conservative for
  FPQ. Details, the torch 2.15 workarounds and commands: "Round 16: stronger torch baselines".
- **Speed (round 15):** portrait photos can now run on a transposed twin of the network (every kernel transposed,
  box channels permuted), so their letterbox padding falls in rows that band reuse skips. The twin's weights sit in
  the same library as a second set (`pt2n_select`), bit-identical to two separate DLLs. In a mixed stream of 100
  letterboxed COCO images YOLO26n takes **12.30 ms at 1 thread** against 12.48 ms for round 14 (−1.5%; portrait
  images −8.1%), **6.4× faster than torch.compile**. At 8 threads the stream gains nothing (1.98 ms both): each
  switch between weight sets finds the other set's weights cold in the caches, which costs about as much as the
  skipped rows save. So the twin is for single-thread use, or for batches sorted by orientation (grouped: −5% on
  portrait images at 8 threads). mAP: n 0.40176, s 0.47649, m 0.52437 (−0.001 to −0.02 points: the twin rounds
  differently). See "Round 15: a transposed twin for portrait images".
- **Speed (round 14):** finer tasks at 8 and 16 threads, and equal shares per thread when the threads fit on the
  P-cores; nothing else changed. On 100 letterboxed COCO images YOLO26n takes **12.53 / 1.98 / 1.68 ms** at 1 / 8 /
  16 threads against 12.55 / 2.09 / 1.78 ms for round 13: **6.2× / 16.8× / 10.4× faster than torch.compile**
  (1.49–1.56 ms on all 24 cores). YOLO26s gains about 6% / 6.5% and YOLO26m 1% / 5% at 8 / 16 threads.
  Predictions are byte-identical to round 13 on all 5,000 COCO images for all three models (finer tasks; the equal
  shares were checked bit for bit on 60–80 inputs). See "Round 14: where the multi-thread time goes, and finer
  tasks".
- **Speed (round 13):** YOLO26n with receptive-field row windows takes 13.51–13.57 ms at 1 thread against
  13.80–14.00 ms for round 12 in the same session (−2 to −3%), 2.13–2.14 ms at 8 threads and 1.78 ms at 16:
  **5.8× / 15.6× / 9.8× faster than torch.compile** (the machine was quieter than during round 12, so compare
  rounds only within a session). YOLO26m with carry-sparse Winograd and row windows is 5.7% / 3.0% / 1.1%
  faster than round 12 at 1 / 8 / 16 threads; YOLO26s is 3.0% faster at 1 thread, even at 8 and 1.5% slower
  at 16. mAP: n 0.40178, s 0.47672, m 0.52460. On real letterboxed COCO images, letterbox band reuse
  (`--band`, exact: byte-identical predictions on all 5,000 images) brings n to **12.53 / 2.09 / 1.78 ms**
  (−7.4% / −4.4% / −3.7%), **6.2× / 15.9× / 9.8× faster than torch.compile**, and s and m 5.8–6.8% faster at
  1 thread. The other table rows use a square noise input, on which band reuse does nothing; torch.compile's
  time does not depend on the image. See "Round 13: new ideas from first principles".
- **Speed (round 12):** **5.5–5.6× / 13.3–14.1× / 8.8–8.9× faster than torch.compile** at 1 / 8 / 16 threads.
  Round 12 compiles each layer as its own task, with its shape as constants, without changing an output bit.
  Against round 11, interleaved: 14.68–14.80 → 14.03–14.10 ms at 1 thread (−4.6%); at 8 threads the minimums
  go from 2.20–2.21 to 2.09–2.10 ms (the medians are noisy); at 16 threads, 2.02–2.06 → 1.96–1.99 ms. YOLO26s
  and m gain 3.3% and 2.0% at 1 thread. See "Round 12: per-layer specialized tasks".
- **Speed (round 11):** **5.3× / 13.5–13.8× / 8.5–8.9× faster than torch.compile** at 1 / 8 / 16 threads.
  Round 11 runs each batch of tiles in two phases, microkernels then epilogues, without changing an output bit.
  Against round 10, interleaved: 15.03–15.16 → 14.65–14.72 ms at 1 thread (−2.6%) and 2.46–2.52 →
  2.41–2.47 ms at 8 threads; no change at 16 threads. YOLO26s and m gain 1.1% and 0.8% at 1 thread. See
  "Round 11: two-phase tiles".
- **Speed (round 8):** **5.2× / 12.6–13.4× / 8.8× faster than torch.compile** at 1 / 8 / 16 threads. Round 8
  rewrites the detection head without changing an output bit. Against round 7, interleaved: 15.37–15.40 →
  15.09–15.16 ms at 1 thread; at 8 threads the minimums go from 2.33 to 2.27 ms (the medians are noisy); at
  16 threads, 2.00–2.02 → 1.98 ms. The head drops from 140–151 to 104–115 µs at 1 thread and from 112–119 to
  67–76 µs at 8 threads. See "Round 8: the detection head, exactly".
- **Speed (round 7):** with int8 attention the build is **5.0–5.1× / 13.1× / 8.6–8.7× faster than
  torch.compile** at 1 / 8 / 16 threads. Against round 6, interleaved in one session: 15.96–15.98 →
  15.31–15.55 ms, 2.65 → 2.54–2.55 ms and 2.07–2.15 → 2.01–2.04 ms (`research/results/fpq_round7_bench.jsonl`).
  The attention block (4 matmuls and 2 softmaxes) drops from 1.04 to 0.47 ms at 1 thread. mAP moves from
  0.40207 to 0.40191 (−0.016 points); YOLO26s and m move by +0.02 and −0.02 points. See "Round 7: int8
  attention".
- **Speed (round 6):** the round-6 build is **4.9× / 11.9–12.4× / 8.3× faster than torch.compile** at 1 / 8 / 16
  threads. Round 6 changes only the runtime: in interleaved runs in one session it is 1% / 6–10% / 13% faster
  than the round-5 build (medians 16.00–16.17 → 15.97–15.98 ms, 2.96–2.98 → 2.68–2.80 ms, 2.42–2.43 →
  2.11 ms; `research/results/fpq_round6_bench.jsonl`). See "Round 6: multi-thread scaling".
- **Earlier rounds:** the round-4 build was 4.9× / 12.2× / 7.6× faster than torch.compile and 3.0–4.2× faster
  than ONNX Runtime. Against round 3, in interleaved runs in one session, it was 11% / 8% / 7% faster:
  17.81–18.06 → 15.95–15.99 ms, 2.95–3.01 → 2.72–2.74 ms and 2.45–2.49 → 2.29–2.30 ms. Round 3 was itself
  17% / 13% / 9% faster than round 2 (`research/results/fpq_round3_bench.json`).
- **Against the standard CPU int8 toolchains** (round 5, same graph, calibration pool, pinning and harness):
  - On YOLO26n, FPQ is 1.35× / 1.47× faster than OpenVINO's NNCF int8 at 1 / 8 threads (1.74× best against
    best) and 0.88 mAP points more accurate. Against ONNX Runtime's static int8 it is 1.5–3.6× faster and
    2.9 points more accurate.
  - On YOLO26s and YOLO26m, FPQ is 1.15–1.23× faster than OpenVINO int8 at equal thread counts (about 1.55×
    best against best). It loses 0.05–0.06 mAP points to fp32, where OpenVINO loses 1.3–1.4.
  - See "Against the standard CPU int8 toolchains".
- **Accuracy:** mAP drops by **0.071 points** (0.18% relative) on the full 5000-image COCO val2017. mAP50 is
  0.55769 vs 0.55816. Every variant in rounds 2–4 lands in 0.4019–0.4027. The round-4 engine produces
  bit-identical outputs to round 3 (`research/bitexact.py`), so its mAP is the round-3 value.
- **Proofs:** the arithmetic of every quantize-once layer is proven in Lean 4: integer, fixed-point, and the fp32
  epilogue under flush-to-zero (`proofs/`, `lake build`, 161 theorems; round 15 adds 14 for the transposed twin
  in `Twin.lean`; round 14 adds 7 for the task split in `Sched.lean`; round 7 adds 5 for the int8 attention
  in `Attn.lean`, round 8 adds 11 for the head rewrites in `Head.lean`, round 13 adds 47: carry-sparse
  Winograd and its two-level form in `Wino.lean` (24), row windows in `Rfw.lean` (7), band reuse and the
  engine's row plan in `Band.lean` (16)). Each converted model also ships a
  certificate that the Lean kernel checks: YOLO26n, s and m cover 5,988, 11,724 and 17,916 output channels.
  The only axioms are
  `propext`, `Classical.choice` and `Quot.sound`; there is no `sorry`. Outside the proofs: the fp32 layers
  (depthwise, stem; attention and softmax in the default build) and the GPTQ weight error. With `--attn 1`
  the attention matmuls' integer arithmetic and grids are proven (`Attn.lean`) and the softmax's exp is
  checked exhaustively; their fp32 rounding is not modeled.
- **Novelty:** a new combination of known parts. The prior-art audit (round 5, under "Novelty") lists what
  was and was not found before.
- **A proven limit** (`Barrier.lean`): among exact algorithms whose multiplier operands are 8-bit, no
  Winograd-, Karatsuba- or Strassen-style method can use fewer multiplications than direct convolution,
  which is what FPQ's int8 kernels run. Halving the multiplications costs at least one bit of activation
  precision. See "A proven limit: the 8-bit exactness barrier". The barrier covers operands that are affine
  in the codes; round 13's carry-sparse Winograd steps outside that model on purpose (wrapped differences plus
  sparse exact carries) and is exact on every input, but cheaper only when carries are rare.

How the numbers were measured:
- Latency is the median of ≥ 4 s of runs.
- 1 and 8 threads are pinned to P-cores; 16 threads is unpinned.
- Raw data: `research/results/fpq_bench_pinned.json`, `fpq_bench_16t.json`, `fpq_taps_bench_*.json` and
  `torch_compile_wsl.jsonl`.
- mAP comes from `research/eval/native_map.py` (Ultralytics `DetectionValidator`, rect=False, end2end
  outputs) and is logged in `research/results/map.jsonl`.
- Native fp32 reproduces PyTorch's 0.40278 exactly, which validates the harness.
- Rows from different rounds were measured in different sessions, and the machine is shared. During round 6
  it was busier: the round-5 build, whose engine is the same as round 4's, measured 2.96–2.98 ms at 8
  threads that day, against 2.73 ms for round 4 earlier. Compare rounds with the interleaved same-session
  numbers in the Speed bullets, not across table rows.
- Caveat: torch.compile was measured under WSL (Inductor needs a Linux C++ toolchain). Every other row was
  measured on Windows.

## The method

### Weight conversion (offline)

1. **Weights:** GPTQ int8 codes `Wq ∈ [-127, 127]` with one fp32 scale `sw` per output channel.
2. **Bias:** the bias absorbs the *certified floor* `L` of the tensor the layer reads:
   `b' = b + sw · L · Σ Wq`, with the sum over input channels and taps (`QOnce.floor_fold`).
   - For SiLU outputs, `L = -0.28`; `QOnce.silu_floor` proves `-0.28 ≤ z·σ(z)` for every real `z`.
   - A post-activation residual sum has floor `L + L_r` (`residual_floor`).
   - For a concatenated input, each segment gets its own producer's floor.
3. **Packing:** codes are packed into `[panel][K/4][16][4]` VNNI panels.

### Activation representation (at run time)

Every int8 convolution writes its output **once**, as u8 codes `U` plus one step `D` per pixel. The grid is
pinned at the static floor:

    x ≈ L + D·U,   D = (max(m, 0) − L)/255,   U = rne((y − L)/D)

Here `m` is the pixel's largest output. The producer tracks it with a running vector max in the epilogue,
then quantizes the tile's L1-resident outputs once. Every grid's range contains 0. The code never saturates
and the error is at most `D/2` (`floor_grid_err`).

### Consumers

- **1×1 convolutions** use the producer's codes directly as GEMM rows, with zero copies and no
  quantization pass. The result is `z = sw·D·acc + b'`, where `acc` is an exact int32 accumulator
  (`segment_exact`, built on `Wrap.accum_exact_i32`).
  - The zero-point correction `zp·Σw` of ordinary asymmetric quantization is gone: it became the static
    `b'`.
  - A concatenated input is accumulated **segment by segment** (split-K). Each segment is exact and keeps
    its own producer's step (`splitK_error`).
- **K×K convolutions** take the tile step `D_T = max D` over the receptive field of a 6-pixel tile. Each
  pixel's codes are re-gridded with one rounding multiply-high (`vpmulhrsw`):
  `U' = (U·M + 2^14) >> 15`, where `M = min(2^15 − 1, rne(2^15·D/D_T))`.
  - It never saturates (`regrid_le_255`).
  - It is the exact identity on the pixel that set `D_T` (`regrid_identity`).
  - The added error is at most `D_T/2 + 255·D_T/2^15` (`regrid_err`, `kernel_multiplier`).
  - Padding is the code `rne(−L/D_T)`. It is always in `[0, 255]` because every producer grid contains
    0 (`pad_code`, `step_ge`).
- **K×K convolutions, per-tap variant** (`--taps`) do without the re-grid. Each receptive-field tap is its
  own split-K segment: an exact int32 dot product over the input channels, read zero-copy from the
  producer's codes and scaled by that pixel's own step.
  - Padding taps are skipped, and the conversion-time bias drops their floor terms (`pad_bias_split`).
  - The error per tap is `D_k/2` (`splitK_error`).
  - Measured, it matches the re-grid within noise: 0.7–1% faster on the whole network, mAP 0.40197 vs
    0.40212.
- **The image stem** reads the input pixels as exact u8 codes on the grid `1/255`, so it has no
  quantization error at all.

### Per-layer guarantee

`layer_error`, `pointwise_error`, `kxk_error` and `splitK_error` compose the pieces above. For one output:

    |kernel output − Σ x·(sw·Wq) − b| ≤ |sw| · Σ_k |Wq_k| · e_k

Here `x` is the producer's real output and `e_k` is the per-tap grid error:
- `D/2` for 1×1 consumers;
- `D_k/2 + D_T/2 + 255·D_T/2^15 ≤ D_T·(1 + 255/2^15)` for re-gridded K×K taps;
- `D_T/2` for padding taps.

The bound holds for any number of taps `K ≤ 65793`, including int32 wraparound inside the VNNI lanes.

## What is proven

| File | Theorems | Content |
|---|---|---|
| `proofs/Proofs/Wrap.lean` | `accum_eq_wrap_sum`, `accum_exact`, `accum_exact_i32`, `abs_dot_le`, `dot_fits_i32` | Wraparound int32 lane accumulation equals the exact dot product whenever the result fits. Every u8×s8 dot product of length ≤ 65793 fits. |
| `proofs/Proofs/Q8.lean` | `dequant_factor`, `code_err`, `quant_err`, `dot_err`, `tile_output_error` | The earlier per-consumer dynamic-grid engine: zero-point factorization and the tile error bound. |
| `proofs/Proofs/QOnce.lean` | `silu_floor`, `silu_split`, `phi_bounds`, `residual_floor`, `floor_grid_err`, `step_ge`, `pad_code`, `regrid_le_255`, `regrid_identity`, `mulhrs_round`, `kernel_multiplier`, `regrid_err`, `tap_err`, `tap_err_tile`, `floor_fold`, `segment_exact`, `layer_error`, `splitK_error`, `pointwise_error`, `kxk_error`, `pad_bias_split`, `surrogate_licence`, `surrogate_licence_rel`, `surrogate_licence_grid`, `pixelwise_up2`, `conv1_append`, `accum_append`, `commute_upsample`, `silu_psi_split`, `psi_tail` | The FPQ arithmetic above, from the certified activation floor to the per-layer output bound. The licence lemmas turn any activation approximation with absolute error `ε` (relative `δ`) into at most `255·ε/|L|` (`255·δ`) extra code steps on every floor-pinned grid; `surrogate_licence_grid` measures the error against the grid that actually holds the value (round 4). `silu_split`/`phi_bounds` are the exact decomposition the GCE SiLU evaluates, and `silu_psi_split`/`psi_tail` the one GCE-2 evaluates (round 4). Section 8 proves the upsample rewrite exact (round 3). |

| `proofs/Proofs/Fp32.lean` | `silu_lipschitz`, `quant_fp`, `dequant_fp`, `fma_chain`, `splitK_fp`, `multiplier_fp`, `pad_code_fp`, `tap_err_fp`, `deployed_compose`, `deployed_pointwise`, `deployed_kxk`, `deployed_splitK` (plus 7 helpers) | **The deployed fp32 arithmetic** (round 5): every fp32 operation the kernels run, under the IEEE-754 standard model with the runtime's flush-to-zero. It composes with the integer theorems into whole-layer bounds against the exact real layer. See below. |
| `proofs/Proofs/Fp32Cert.lean` | `hb_of_check` (plus `sum_val`, `le_of_nat`) | **The per-model certificate checker** (round 5): exact decoding of binary32 bit patterns, and an integer check whose success gives the bias hypothesis `hb` of the deployed theorems, the range of `b'`, and the DAZ side conditions. |
| `proofs/Proofs/Cert/Yolo26n.lean` (generated) | `ok`, `bias_cert` | **YOLO26n's certificate:** all 82 quantize-once consumers, 5,988 output channels, checked by the Lean kernel (`decide +kernel`, about 14 s). |
| `proofs/Proofs/Barrier.lean` | `operand_l1`, `coef_of_exact`, `tradeoff`, `structured_tradeoff`, `conv1d_direct_optimal`, `conv2d_direct_optimal`, `conv1d_direct_attains` (plus `card_support_le`) | **The 8-bit exactness barrier** (round 5): exact algorithms with 8-bit activation operands need at least as many multiplications as direct convolution; `(2^q − 1)·N ≤ (2^b − 1)·R` for q-bit codes into b-bit operands. |
| `proofs/Proofs/Cert/Yolo26s.lean`, `Yolo26m.lean` (generated) | `ok`, `bias_cert` | **YOLO26s and YOLO26m's certificates:** 82 consumers / 11,724 channels (bound 10⁻⁶, `\|b'\| ≤ 28`) and 92 consumers / 17,916 channels (bound 7·10⁻⁷, `\|b'\| ≤ 21`). |

To check: `cd proofs && lake build` (83 theorems in ten files, no `sorry`; the only axioms are
`propext`, `Classical.choice` and `Quot.sound`, `pixelwise_up2` needs none, and the kernel-evaluated
`Yolo26n.ok`, `Yolo26s.ok` and `Yolo26m.ok` need only `propext`, so no compiler is trusted).

### The deployed fp32 arithmetic (round 5)

`QOnce` treats the dequantization and quantization arithmetic as exact real arithmetic, while the kernels run it
in IEEE-754 binary32. `Fp32.lean` closes that gap.

**The model.** Each fp32 operation whose exact result is `x` returns some `r` with `|r − x| ≤ u·|x| + η`.
- `u = 2^-24`.
- `η = 2^-126`, because the runtime sets flush-to-zero and denormals-are-zero (MXCSR `0x8040`, on the
  calling thread and every worker).
- Under DAZ, a subnormal input would be read as 0. No input is subnormal:
  - codes are integers, and steps are at least `0.28/255`;
  - the converter checks every stored bias and weight scale: the smallest weight scale is 3.5e-4, and the
    smallest nonzero bias is 2.7e-4.

**The operations modeled, each against the kernel line that computes it:**
- **Output quantization** (`q8_qo_flush`, `q8_qo_tile`, `q8_floor_quant_row`):
  - `rng = fl(max − L)`, `D = fl(rng·fl(1/255))`, `inv = fl(255/rng)`, `off = fl(−L·inv)`;
  - per value, `U = clamp8(rne(fma(y, inv, off)))`.
- **Dequantization:**
  - the one-grid form `fma(cvt(acc), fl(D·sw), b)`;
  - the split-K chain `f ← fma(cvt(acc_s), D_s, f)`, then `fma(f, sw, b)`.
- **K×K setup:**
  - the multiplier `min(rne(fl(D·fl(fl(1/D_T)·2^15))), 2^15 − 1)`;
  - the padding code `clamp8(rne(fl(−L·fl(1/D_T))))`.

**Results:**
- **`quant_fp`:** the stored code is within `D·(1/2 + 10^-4)` of its fp32 value, against `D/2` in exact
  arithmetic. The clamp never cuts. The stored step keeps `255·D ≥ −L·(1 − 10^-6)`, the fp32 form of
  `step_ge`.
  - Key fact: the stored step times the fp32 reciprocal is `(1+δ₂)(1+δ₃)(1+δ₄)`, within `2.4·10^-7` of 1,
    whatever the pixel's range.
- **`dequant_fp`, `fma_chain`, `splitK_fp`:** the epilogues are within `((1+u)^(n+2) − 1)` relative of the
  exact real epilogue, plus `u·|b|` and underflow terms.
- **`multiplier_fp`:** the fp32 multiplier still satisfies `regrid_err`'s hypothesis `|M − 2^15·D/D_T| ≤ 1`.
  Rounding moves it by less than 0.01.
- **`pad_code_fp`:** the fp32 padding code encodes 0 within `D_T·(1/2 + 10^-4)`.
- **`silu_lipschitz`:** `|silu a − silu b| ≤ (32/25)·|a − b|`.
  - Proof: `silu' = (1 + E + zE)/(1 + E)²` with `E = e^-z`, and `zE = φ(z)·(1 + E) ≤ 0.28·(1 + E)`.
  - It carries fp32 pre-activation error through the activation.
- **`deployed_pointwise`, `deployed_kxk`, `deployed_splitK`:** a whole quantize-once layer (1×1, K×K, or a split-K concatenation) as the kernel runs it, integer and fp32
  parts together. Its output code represents `silu(Σ x·(sw·Wq) + b)`, the layer evaluated in exact real
  arithmetic on its real inputs, within:

      D_o·(1/2 + 10^-4) + εa + (32/25)·( |sw|·Σ_k |Wq_k|·e_k + εb
                                        + ((1+u)^3 − 1)·|D·sw·acc| + u·|b'| + ((1+u)^2·|acc| + 1)·η )

  The terms:
  - `εa = 6.79e-5`: the GCE certificate, re-run under the deployed MXCSR (`gce_check.c ftz`), with the same
    result: minimum −0.278444 and error 6.7884e-5.
  - `εb`: the error of the stored converted bias `b'` against the runtime grid. It covers both the fp32
    rounding and the converter folding the float64 floor −0.28 while the runtime uses the fp32 constant
    −0.28000000119.
  - `acc`: the exact int32 accumulator.

**The per-model certificate.**
- The code generator writes, for every quantize-once consumer, the exact `εb` (computed in rational arithmetic
  from the stored fp32 values) and `max |b'|`. Enable it with `PT2N_FP_CERT=file.jsonl`.
- `research/fp_cert_summary.py` converts them into code steps of the layer's own output grid.
- **Checked in Lean.** The generator also writes, per output channel, the raw binary32 bit patterns of the stored
  `b'`, the model bias, the weight scale and each segment's floor, with the segment's integer column sum.
  `research/fp_cert_lean.py` turns them into `proofs/Proofs/Cert/Yolo26n.lean`. In Lean:
  - `Fp32Cert.z` decodes a pattern exactly: every finite binary32 value times `2^149` is an integer;
  - `check` evaluates `hb` in integer arithmetic, together with `|b'| ≤ 21`, zero-or-normal `b'`, and normal
    weight scales and floors (nothing DAZ would alter);
  - the kernel decides `check` for all 5,988 channels (`Yolo26n.ok`), and `hb_of_check` turns that into the
    real-valued hypothesis `|b' − (b + sw·Σ_s L_s·Σ Wq_s)| ≤ 7·10^-7` for every channel (`Yolo26n.bias_cert`).
  - Still trusted: that the emitted patterns and column sums are those of the arrays stored in the weight blob
    (the converter emits them from the same arrays where it stores them).
  - YOLO26s and YOLO26m are certified the same way (11,724 and 17,916 channels). The generator splits long
    layers into list literals of at most 128 entries joined by `++`, because Lean's elaborator cannot take a
    512-element literal.

For YOLO26n's 82 quantize-once consumers:
- largest `εb` 6.96e-7, largest `|b'|` 20.5;
- worst model-specific fp32 term 0.0022 code steps (node n211).

Altogether, fp32 adds per layer, in output grid steps:
- 0.0001 from the output quantization;
- 0.062 from the activation certificate (already counted in round 3);
- at most 0.0022 from the bias terms;
- at most 0.012% of the input-quantization term from the dequantization epilogue, because
  `|acc| ≤ 255·Σ|Wq|`.

The instrumented builds (`_r4cert`, and `_r5cert`, which also writes the Lean certificate) are bit-identical to round 4.

**Still outside the theorems:**
- **Kernel-to-hypothesis correspondence:** checked by inspection. Lean has no C semantics; the docstrings
  name the kernel functions.
- **Unquantized layers:** the stem's image grid, the fp32 depthwise convs, attention, softmax, and the
  residual adds of non-FPQ outputs run in plain fp32 with no proven bound.
- **Weight conversion error:** GPTQ's error (original weights against `sw·Wq`) is measured by COCO mAP,
  not bounded.

**Machine checks outside Lean.** Lean reasons about real numbers; the kernels run in fp32.
- `research/kernels/silu_floor_check.c` evaluates the deployed fast SiLU (`q8_silu_ps`, degree-4 minimax
  exp2) on **all 2^32 float inputs**.
  - It found a real bug: inputs below about −1e25 returned values down to −3e12, because only the exponent
    argument was clamped.
  - After a zero-cost fix (clamp the multiplicand at −60), the minimum over all finite inputs is −0.278464.
    No output is below the floor and no finite input gives NaN.
- `research/kernels/silu_relerr_check.c` measures the same routine's error on all 2^32 inputs against a
  double-precision reference. Output: `research/results/silu_relerr_check.txt`.
  - Relative error is at most **3.50e-6** wherever |SiLU| ≥ 1e-30 (1.76e9 inputs with |x| ≤ 60).
  - Absolute error is at most 3.8e-37 on tinier outputs, and at most 1.2e-7 for |x| > 60.
  - By `surrogate_licence_rel`, the deployed approximation adds **at most 0.0009 code steps** on every
    pixel's grid, so the per-layer bound covers the real kernel's SiLU, not just the ideal one.
  - (These two checks are for the round-2 exp SiLU, still selectable with `-DQ8_SILU_EXP`.)
- `research/kernels/gce_check.c` certifies the round-3 default, the **GCE SiLU**, on **all 2^32 float
  inputs** against a double-precision reference (`research/results/gce_check_d3.txt`): minimum output
  −0.278444 (none below the floor), no non-finite output for finite input, absolute error at most
  **6.79e-5**. By `surrogate_licence` (every floor-pinned step is at least `0.28/255`), that is **at most
  0.062 code steps** on every pixel's grid. The degree-4 table (`gce_coeffs_d4.h`) is certified at 1.80e-5
  (0.017 steps, `gce_check.txt`).
- The fp32 rounding of the pre-activation and epilogue arithmetic (about 1e-7 relative) was outside Lean through
  round 4. Round 5 models it (`Fp32.lean`, above).

## Why this beats the torch.compile pipeline

The four torch.compile stages capture the graph, trace it with AOTAutograd, decompose it with PrimTorch and
generate code with Inductor. All four keep PyTorch's fp32 arithmetic; Inductor's CPU backend emits
C++/OpenMP over fp32 vectors. They can reschedule the math, but they cannot change the number system.

FPQ changes the arithmetic itself, ahead of time, under a proof:
1. **Throughput:** 64 int8 MACs per cycle per core on VNNI vs 16 fp32 FMAs.
2. **Exactness:** every integer dot product is exact.
3. **Lean-certified bounds:** activation grids adapt per pixel, and the error bound is proven in Lean.
4. **Quantize once:** each activation is quantized once, by its producer. Consumers never re-read fp32 to
   re-quantize, and 45 of 64 inter-layer tensors exist only as u8, which is 4× less memory traffic.

Everything compiles to one standalone native DLL, with no Python or framework at run time.

**Where the speed comes from:**
- **fp32 AOT compiler:** whole-graph lowering, in-place concatenation, fused epilogues and a static arena
  (the pt2native lineage). torch.compile 78.2 ms → qnative fp32 37.6 ms at 1 thread.
- **int8 VNNI with dynamic grids and exact accumulation:** 37.6 → 21.8 ms.
- **The FPQ representation:** 21.8 → 21.3 ms at 1 thread (2.4%) and 3.59 → 3.40 ms at 8 threads (5%). It is
  largest on K×K layers: 3×3 s2 64→64 runs 1.40 → 1.04 ms, and 128→128 runs 1.12 → 0.93 ms.
- **Round 3:** the GCE SiLU, the small-channel path and the exact upsample rewrite take 21.3 → 17.6 ms at 1
  thread and 3.40 → 2.96 ms at 8 threads.

## Against the standard CPU int8 toolchains (round 5)

torch.compile is the goal's baseline, but it runs fp32. The harder test for a CPU int8 converter is the standard
int8 toolchains: OpenVINO (Intel's own inference stack, with NNCF post-training quantization) and ONNX Runtime
(static QDQ quantization). Both got the same work and the same conditions:
- **The same graph:** `models/yolo26n_e2e.onnx`, the NMS-free head plus top-k with output [1, 1000, 6], which
  is exactly what the native engines compile.
- **The same calibration pool:** COCO128 train2017, the pool of our GPTQ conversion. They used all 128 images;
  GPTQ used 32.
- **Their standard recipes:**
  - OpenVINO follows Ultralytics' own OpenVINO int8 export (`ultralytics/utils/export/openvino.py`): NNCF
    MIXED preset, with the head decode and every sigmoid kept in float. NNCF also quantizes the attention
    MatMuls, which FPQ keeps in fp32.
  - ONNX Runtime keeps the same ops in float and uses u8 activations, per-channel s8 weights and MinMax
    calibration.
- **The same measurement:** `research/qbench.py`'s pinning and timing (1 thread on one P-core, 8 threads on
  the 8 P-cores, 16 unpinned; median of ≥ 2 s after warm-up), and the same COCO harness
  (`research/eval/native_map.py`, full val2017, rect=False). All runs were in one session.

| YOLO26n, ms | 1 thread | 8 threads | 16 threads | best | mAP50-95 | mAP50 |
|---|---|---|---|---|---|---|
| torch.compile, best mode (fp32, WSL) | 78.2 | 33.3 | 17.5 | 17.5 | 0.4028 | – |
| ONNX Runtime 1.32, fp32 | 46.95 | 9.90 | 9.16 | 9.16 | fp32 (not re-scored) | – |
| ONNX Runtime 1.32, static int8 (QDQ) | 24.29 | 8.41 | 8.25 | 8.25 | 0.37335 | 0.52959 |
| OpenVINO 2026.5, fp32 | 46.46 | 7.66 | 8.71 | 7.66 | fp32 (not re-scored) | – |
| OpenVINO 2026.5, NNCF 3.5 int8 | 21.68 | 4.05 | 5.53 | 4.03 (its own latency defaults: 8 P-core threads) | 0.39326 | 0.55197 |
| **FPQ int8 (this work)** | **16.02** | **2.76** | **2.32** | **2.32** | **0.40207** | **0.55769** |

- **Against OpenVINO int8:** 1.35× faster at 1 thread, 1.47× at 8 threads, 1.74× best against best. It is
  also 0.88 mAP points more accurate: FPQ loses 0.07 points to fp32, OpenVINO loses 0.95.
- **Against ONNX Runtime int8:** 1.52× / 3.05× faster at 1 / 8 threads, 3.56× best against best, and 2.87
  points more accurate.
- OpenVINO's bf16 inference-precision option does not help on this CPU (21.93 / 4.19 ms at 1 / 8 threads).
- **Caveats:**
  - Both toolchains ran their standard static post-training flows. Their accuracy-aware and
    quantization-aware-training flows were not tried.
  - Most of FPQ's accuracy edge comes from per-pixel dynamic activation grids, which neither static flow
    offers for convolutions.
  - One model family and one CPU.
### YOLO26s and YOLO26m

The same procedure on the larger models:
- FPQ: `research/qbuild.py models/yolo26{s,m}.pt --wq gptq` (41 s for s).
- OpenVINO: `research/ov/ov_int8.py` on `models/yolo26{s,m}_e2e.onnx`.
- fp32: the PyTorch end2end reference through the same harness.

| | 1 thread | 8 threads | 16 threads | best | mAP50-95 | vs fp32 |
|---|---|---|---|---|---|---|
| YOLO26s fp32 (PyTorch) | – | – | – | – | 0.47730 | – |
| YOLO26s OpenVINO NNCF int8 | 57.28 | 9.28 | 11.26 | 9.28 | 0.46364 | −1.37 |
| **YOLO26s FPQ int8** | **46.62** | **7.70** | **6.04** | **6.04** | **0.47669** | **−0.06** |
| YOLO26m fp32 (PyTorch) | – | – | – | – | 0.52506 | – |
| YOLO26m OpenVINO NNCF int8 | 156.30 | 23.36 | 24.22 | 23.10 (its defaults) | 0.51216 | −1.29 |
| **YOLO26m FPQ int8** | **132.71** | **20.31** | **14.77** | **14.77** | **0.52460** | **−0.05** |

- **Against OpenVINO int8:**
  - s: 1.23× / 1.21× faster at 1 / 8 threads, 1.54× best against best.
  - m: 1.18× / 1.15×, 1.56× best against best.
  - Both models: about 1.3 mAP points more accurate.
- **The margin narrows with model size,** from 1.35× (n) to 1.18× (m) at 1 thread. Larger models spend
  more of their time in big int8 convolutions, where both engines approach the VNNI peak. FPQ's lead is
  largest where overheads dominate: small channel counts, activation quantization, and the fp32 epilogue.
- **A bug this comparison found.** Before the fix, FPQ's YOLO26m took 42.96 ms at 8 threads, slower than
  OpenVINO.
  - Cause: the K×K task planner computed tiles × MACs-per-tile in a 32-bit `long`, which is 32-bit on
    Windows (LLP64). On YOLO26m's two largest 3×3 stride-2 layers (256→256 and 512→512) the product exceeds
    2^31 and wrapped negative. Each of those layers then ran as a single serial task, 13 ms apiece at 8
    threads.
  - Fix: 64-bit arithmetic (`q8_kernels.h`). The outputs are bit-identical on n, s and m, so mAP is
    unchanged, and m went from 42.96 → 20.31 ms at 8 threads and 40.53 → 14.77 ms at 16.
  - The fp32 conv planner (`pt2n_kernels.h`) has the same product, and is fixed in the `research/qnative`
    copy. pt2native's own copy is unchanged here: that project belongs to another session. Its YOLO26m build
    scales 6.6× from 1 to 8 threads, since that planner can still split over output panels, so the impact
    there looks small.
- torch.compile was measured on YOLO26n only.

- Scripts: `research/ov/ov_int8.py`, `ort_int8.py`, `ov_bench.py`, `ort_bench.py`, and the `openvino` / `ort`
  engines of `research/eval/native_map.py`. OpenVINO runs in its own environment, `toolchain/ov`
  (openvino 2026.5.1, nncf 3.5.0, with the main environment's torch and Ultralytics versions), so the shared
  environment is unchanged.
- Raw data: `research/results/ov_bench.jsonl`, `ort_bench.jsonl` and `map.jsonl`.

## Novelty: what is new and what is known

We ran two rounds of first-principles idea generation.
- Round 1 completed 3 lenses (nonlinearity, combinatorics/tables, logic synthesis) before it was stopped.
- Round 2 had 21 agents: 9 lenses (spatial signal, information theory, contrarian, numerics, number theory,
  weight structure, algebraic complexity, geometry, silicon-first), 9 critics, 2 reviews of round 1 and a
  synthesis.
- The lenses produced 25 ideas. Each idea got an adversarial critic who searched prior art, re-checked the
  math and re-measured the speedup on this machine.

**Prior art (as found by the critics):**
- **Static floor fold:** pinning a grid at SiLU's infimum and folding it into the bias is PowerQuant (Yvinec
  et al., ICLR 2023) and AdaLog (ECCV 2024); both use static grids.
- **Producer-fused dynamic quantization:** ZeroQuant (Yao et al., NeurIPS 2022), vLLM's fused SiLU+quant and
  Atom do this per token. (The round-2 critics also cited "BASS, arXiv 2404.15778"; the round-5 search found that
  this ID is a speculative-decoding paper with no quantization, so that citation was wrong.)
- **Rounding requantization multipliers:** gemmlowp/TFLite (Jacob et al., CVPR 2018).
- **Per-group dynamic scales with integer partial sums:** VS-Quant (MLSys 2021) and llama.cpp Q8_0.
- **Weight codes:** GPTQ (Frantar et al., 2022).

**New here, to the critics' knowledge:**
- **Code-to-code receptive-field re-gridding:** a K×K tile's grid is derived from producer metadata alone
  (the max of per-pixel steps), with proven no-saturation, argmax-identity and padding-in-range properties.
  The critics rated this the most original and most useful piece.
- **Dynamic grids with a certified static zero point:** the floor turns the zero-point correction into a
  conversion-time bias, and concatenations become exact split-K accumulations, each on its own producer's
  grid.
- **A machine-checked guarantee:** a Lean 4 per-layer error bound for the whole pipeline (wraparound, grid,
  re-grid, padding, floor fold, split-K), plus a certified activation floor. The floor is checked
  exhaustively against the deployed fp32 code.

Round 17 prior-art update: the reviewers found closer prior art for all three. The re-grid has FP8-Flow-MoE
(arXiv 2511.02302, dequantization-free alignment of codes to a block's max scale) and I-LW-DETR (branches rescaled to
the max scale by dyadic multipliers). The per-layer theorem has QuantCert, PallasLean and LAProof. The per-model
certificate mechanism has FloVer, QuantCert and PallasLean. All three are now "partially known" (the certificate
"known"). See "Round 17: literature first, then the gaps".

Honest assessment: the critics rated the method "partially novel", as a new combination built on known
parts. It is not a new number system. Most of the margin over torch.compile comes from exact int8 arithmetic
with dynamic grids, compiled ahead of time. FPQ adds a few percent on top, with a smaller error bound per
operation and a proof. In round 2 the re-grid, the most original piece, did not beat the known per-tap
alternative: the two were equal within noise in both speed and mAP. After rounds 3 and 4 the re-grid path is
the faster one (18.0 against 18.8–19.1 ms at round 3), but the per-tap setup was never vectorized, so part of
that gap is engineering effort rather than the method. The value of the re-grid is that a K×K tile needs one
grid, which matters on hardware or formats where per-tap fp32 rescaling is expensive.

**Round 5 (the deployed fp32 arithmetic):**
- The per-layer guarantee now covers the arithmetic the CPU actually executes:
  - integer exactness;
  - every fp32 operation of the quantize-once epilogues, under the IEEE standard model with the runtime's
    flush-to-zero;
  - the activation's exhaustive certificate, run under the same MXCSR;
  - a per-model certificate for the stored biases, which the converter writes.
- To our knowledge no ML compiler (torch.compile, TVM, ONNX Runtime) ships proofs of any kind for its
  kernels.
- The techniques themselves are classical: Higham's standard model, and checking compiler output case by case
  in the spirit of translation validation. This is a verification contribution, not new mathematics, and it
  adds no speed.

### Prior-art audit (round 5)

Three independent agents searched for prior art (papers, arXiv, proceedings, GitHub), each told to try to refute
the claims rather than support them. Verdicts, with the closest work each found:

| Claim | Verdict | Closest prior work |
|---|---|---|
| Floor pinned at SiLU's infimum, folded into the bias | Covered | PowerQuant (ICLR 2023), LSQ+ (2020), Q-YOLO (2023), AdaLog (ECCV 2024) |
| Per-pixel dynamic step written by the producer | Covered | VS-Quant (MLSys 2021), ZeroQuant (2022), vLLM `silu_mul_token_quant` |
| The two combined (static floor + dynamic per-pixel step, zero-point correction becomes a constant bias) | Not found; a reviewer may call it obvious | — |
| Code-to-code re-grid of a K×K tile to the max step of its receptive field | Partially covered: block-floating-point alignment with arbitrary ratios instead of shifts. Static-scale versions exist; a dynamic per-tile version was not found | Song et al. (AAAI 2018), shared microexponents (ISCA 2023), TFLite quantized ADD, I-LW-DETR (2026), QServe (2024) |
| Concatenation as split-K, each segment on its own grid | Covered | I-LW-DETR, llama.cpp Q8_0, VS-Quant |
| Wraparound int32 accumulation proven exact (Lean) | Covered in idea | QuantCert (Lean 4, Nov 2026; s8×s8, affine/ReLU layers) |
| fp32 rounding of NN layers mechanised (standard model, fma chains) | Partly covered; flush-to-zero and the reciprocal quantizer epilogue not found | LAProof (ARITH 2023), Murray (Rocq, 2026), TorchLean (Lean 4, 2026) |
| One whole-layer theorem over an optimized int8 kernel: per-pixel grids, re-grid, padding codes, FTZ fp32 epilogue, stored code against SiLU of the exact layer | Not found (moderate confidence, about 65%) | — |
| Exhaustive 2^32 SiLU check under FTZ+DAZ, combined with a proven error-to-code-steps licence | Combination not found; exhaustive float32 sweeps and rounding-interval fitting are established | RLIBM-32 (PLDI 2021), CORE-MATH accuracy tables, XNNPACK ulp evals |
| A converter that emits a per-model certificate checked against general proof-assistant theorems | Partially covered: the certificate-checking architecture is established (FloVer, PRECiSA, TorchLean); no ML compiler or int8 converter doing it was found | FloVer (FMCAD 2018), PRECiSA (VMCAI 2018), Aster (TECS 2023) |
| The upsample → concat → 1×1 conv rewrite | Composition of known identities (TASO's conv/concat axiom, 1×1/nearest-upsample commutation); a machine-checked proof involving conv and upsample was not found | TASO (SOSP 2019), Tensat (MLSys 2021), Lean-MLIR (ITP 2024) |

Reading of the verdicts:
- Every component of the speed path is known. The method is a new combination, and the one algorithmic piece
  without a found precedent is the dynamic per-tile re-grid.
- What has no found precedent is mostly on the verification side: the composed whole-layer theorem for the
  deployed int8 kernel, and a converter that ships a Lean-checked certificate with each model. The area is
  moving fast (QuantCert appeared three weeks ago), so that window is narrow.
- Nothing here is a new number system or a new algorithmic principle, and "revolutionary" is not a claim
  the evidence supports.
- What the evidence does support is state-of-the-art results on this CPU:
  - on all three YOLO26 sizes the converter is faster and more accurate than Intel's OpenVINO with NNCF;
  - on YOLO26n, the only size measured with it, it also beats ONNX Runtime's static int8;
  - see "Against the standard CPU int8 toolchains".
- Each converted model (n, s, m) also ships with a Lean-checked certificate.

**Ideas explored and rejected on measurement**, each with the critic's revised speedup over the int8
engine:
- **Static-table SiLU epilogues:** DPX 1.07× and BDSE 1.1×. Per-pixel grids are 4–30× finer than the
  static grids these need.
- **Algebraic reductions of the VNNI work:**
  - int8 Winograd SPW: 1.02×.
  - Karatsuba DKV: 1.00×.
  - Polyphase Toom-Cook PEEL-TC: ≤ 1.01×.
  - "VNNI frontier": a negative result; GPTQ codes have no exploitable sharing.
- **Log-family and exponent-only grids:** LGF-T 1.44× modeled; OQA and EWA. They cost more accuracy than
  they gain, or their gain comes from known parts.
- **Bit-sliced constant-weight networks:** 0.07×.
- **Head-level laziness or sparsification:** CLH, CMBH and ODC, at ≤ 1.06×.
- **Kept** as directions or engineering: TSG (1.3× modeled, adds an int16 table epilogue), FOG, SEG-RC, and
  memoization.

Per-idea files are in the session scratchpad (`ideas/`) and in the workflow journals.

## A proven limit: the 8-bit exactness barrier (round 5)

Every exact algebraic shortcut tried in rounds 1–2 failed: int8 Winograd (SPW, 1.02×), Karatsuba (DKV,
1.00×) and polyphase Toom-Cook (PEEL-TC, ≤ 1.01×). The cause was the same each time: the shortcut feeds the
multiplier sums of several inputs, and those sums do not fit in 8 bits. `proofs/Proofs/Barrier.lean`
proves that this is a limit of the hardware's operand width, not of the ideas tried.

**The model.** An algorithm forms `R` products `a_k(x) · b_k(w)` and recombines them:
`y_j = Σ_k λ_jk · a_k(x) · b_k(w) + p_j(x) + q_j(w)`.
- Each activation operand `a_k` is an integer affine form of the input codes, and it must fit the
  multiplier's 8-bit operand register for every possible input.
- Each weight operand `b_k` may be any function of the weights, computed offline.
- The recombination coefficients `λ_jk` are fixed numbers; `p_j` and `q_j` are any terms in the inputs
  alone or the weights alone.
- The algorithm must be exact for every input code and every int8 weight.

This is the class of uniform fast algorithms: Winograd / Toom-Cook, Karatsuba and Strassen, with any
offline weight transform.

**The results** (all proven, standard axioms only, no `sorry`):
- `operand_l1`: an operand that fits for every input has `Q·Σ|cᵢ| ≤ B`, for codes in `[0, Q]` and a
  register holding `B + 1` values. With 8-bit codes into an 8-bit register, an operand reads one input.
- `tradeoff` and `structured_tradeoff`: for convolutions (any stride, dilation and channel count) and
  matrix products, `(2^q − 1)·N ≤ (2^b − 1)·R`. Here `N` is the direct algorithm's multiplication count
  and q-bit codes feed b-bit operands. The proof is a rank argument: for each input, the products whose
  operand reads it factor an identity matrix, one row per (output, weight) pair that uses the input, so
  there are at least that many of them. A fitting operand reads at most `(2^b − 1)/(2^q − 1)` inputs.
- `conv2d_direct_optimal`: for a multi-channel 2-D convolution with 8-bit codes into 8-bit operands,
  `R ≥ OC·H·W·IC·KH·KW`. That is the count of the direct algorithm FPQ's int8 kernels run.
- `conv1d_direct_attains`: the direct algorithm meets the hypotheses, so they can be satisfied and the
  bound is tight.

**What it means here:**
- **The multiplication count is already minimal.** On this hardware FPQ's convolutions already use as few
  multiplications as any exact method in this class can.
  - YOLO26n's dense convolutions need 2.587 G multiply-adds. At the measured int8 VNNI peak (about
    333 G/s on one P-core) that is at least 7.8 ms.
  - FPQ runs them in 14.0 ms including their epilogues, and the whole network in 16.0 ms.
  - So the exact headroom left is at most about 2×, and all of it is in the work around the
    multiplications: activation quantization, the SiLU, data movement and small-channel overheads.
    That is where rounds 3–4 found their gains.
- **Fewer multiplications cost precision.** Each halving of the multiplication count needs at least one
  bit of activation precision. With 7-bit codes the bound allows at most about 2× fewer multiplications.
  1-D Winograd F(2,3) reaches 1.5× in the model; on the hardware its transformed weights must also fit
  in 8 bits, which needs about 6.4-bit weights. That accuracy trade is the territory of quantized-Winograd
  methods such as LoWino, which are known.
- **Outside the model:**
  - Operands that are not affine in the codes. A multi-modular number-theoretic transform (residues mod
    primes below 256) is exact and needs fewer pointwise products. By my estimate, which I have not
    measured, it does not pay on YOLO26's shapes: it needs four primes to cover the int32 range,
    frequency-domain weights roughly 100× larger than the 3×3 kernels, and the largest 3×3 layers are
    stride 2. Splitting a wide operand into bytes doubles the products.
  - Wider multipliers. An int16 VNNI instruction does half as many multiplications as an int8 one
    (`vpdpwssd`: 16 per 256-bit instruction, against 32 for `vpdpbusd`). So at equal instruction
    throughput, an exact F(2×2,3×3) Winograd in int16 gains at most 2.25/2 = 1.125× before its transforms.
  - Algorithms tailored to particular weight values, such as skipping zeros or low rank. Round 2's "VNNI
    frontier" study found no exploitable sharing in the GPTQ codes.
- **For the goal:** in the standard class, a revolutionary exact int8 convolution algorithm does not exist
  on this hardware, and that is now a theorem rather than a judgment. Any much faster exact method would
  have to leave the class: non-affine operands, wider multipliers, or weight-specific structure.
- **Status of the theorem itself:** it is elementary, and close in spirit to lower bounds for
  bounded-coefficient circuits (Morgenstern 1973 for the FFT; Raz 2003 for matrix products). I have not
  searched for this exact statement and do not claim it as a discovery.

## Chief-scientist synthesis (round 2, 21 agents)

The closing synthesis re-profiled the builds independently: re-grid 21.56 ms, per-tap 21.29 ms, no FPQ
22.09 ms, which agrees with the numbers above. Its conclusions:

**Ranking:**
1. FPQ is the best idea from both rounds, and it is built.
2. No remaining idea offers a large speedup from new mathematics. Round 2 found no exact program that
   does the MAC work more cheaply than VNNI on GPTQ codes.

**Where the remaining time goes** (1 thread, 21.1 ms total):
- VNNI MACs at the hardware floor: 8.3 ms (39%).
- SiLU evaluation: 3.0 ms (measured by substituting a 1-op activation).
- Dequantize / max / requantize and loop overhead: about 3 ms.
- Small-channel tile overhead: about 2.7 ms.
- Non-conv ops: about 2.6 ms.

**Recommended next steps:**
1. **GCE, a grid-certified epilogue.** A SiLU = ReLU − φ(|z|) surrogate, scheduled off the multiply pipes
   so it overlaps the VNNI loop. Its accuracy is licensed by `surrogate_licence`.
   - Projected 1.10–1.18× if the overlap works, otherwise 1.03–1.05×.
   - The overlap failed once before (register spills), so the synthesis gates it after half a day.
2. **A small-channel 3×3 path:** row-cell grids, an 8-wide-OC microkernel and 2-row tiles. Projected
   1.06–1.10×.
3. **Exact graph rewrites:** commute the 1×1 conv with the nearest upsample (−78.6 MMAC) and run the
   box branch lazily on the top-k. Projected 1.015–1.04×.

**Tried and rejected:** the synthesis suggested choosing quantize-once per edge for the narrow stem
output. It measured as noise. With minimum producer widths of 0, 12 and 32 channels (`Q8_ONCE_MIN_OC`),
the network ran in 21.17, 21.14 and 21.12 ms at 1 thread and 3.40, 3.42 and 3.36 ms at 8 threads.

## Round 3: the SiLU, the small-channel layers and the recommended next steps

Targets from round 2: small-channel layers at 160–320 px took about 25% of single-thread time, the fp32 SiLU
about 15%, plus the three recommended next steps above. Each step was A/B-timed against the previous build
in the same session (interleaved, pinned P-core; ms at 1 / 8 threads), checked for bit-exactness on 10
inputs (`research/bitexact.py`: 2 random + 8 COCO images) and, where the numerics change, re-scored on the
full COCO val2017.

| Step | Change | Numerics | 1 thread | 8 threads | mAP50-95 |
|---|---|---|---|---|---|
| 1 | **GCE SiLU**, degree 4 (below) | certified, ≤ 0.017 steps | 21.14 → 20.56 | 3.37 → 3.33 | 0.40265 |
| 2 | Vectorized K×K quantize-once setup: masked step loads, vector max, vector multipliers, branch-free re-grid | bit-identical | 20.44 → 19.78 | 3.34 → 3.23 | same |
| 3 | Batch-deferred producer quantization: tiles record their row maxima; grids and codes are written once per 48 pixels, which removes the per-tile max → divide → quantize chain | bit-identical | 19.74 → 19.43 | 3.22 → 3.19 | same |
| 4 | GCE degree 3 (5 table lookups and 3 FMAs instead of 6 and 4) | certified, ≤ 0.062 steps | 19.37 → 19.05 | 3.19 → 3.17 | 0.40241 |
| 5 | Half panels: a 6×8 VNNI microkernel for panels with ≤ 8 real output channels; the epilogue skips the 8 padding lanes | exact (1) | 19.16 → 19.09 | same | – |
| 6 | Register-blocked fp32 depthwise 3×3 (8 pixels × 8 channels, every input vector loaded once per kernel row) with the GCE SiLU | certified | 18.80 → 18.52 | 3.11 → 3.08 | 0.40255 |
| 7 | **Upsample-commute graph rewrite** (below) | exact in ℝ (Lean) | 18.75 → 18.14 | 3.10 → 2.98 | 0.40207 |
| 8 | 12 accumulator chains in the 6×8 kernel; separable stride-1 maxpool; vectorized class max | bit-identical | 18.10 → 17.75 | same | 0.40207 (identical) |

(1) The padding lanes used to feed `act(0)` into each pixel's max. For GCE that is within 6.8e-5 of 0 but
not exactly 0, so skipping them changed 3 of 10 test outputs. Skipping them is the intended semantics.

Totals: 21.28 → 17.63 ms at 1 thread (−17%), 3.40 → 2.96 ms at 8 threads (−13%), 2.68 → 2.44 ms at 16
threads (−9%). The six small-channel layers (stem 3→16, 16→32 s2, 48→64 1×1, 8→16, 16→8, 32→32 1×1) went
from 5.52 to 4.40 ms in the per-node profile, and the SiLU's share from about 3.0 to about 2.2 ms. The
SiLU share was measured as in round 2, by swapping in a 1-op ReLU: exp SiLU 18.9–19.0 ms, GCE 18.0–18.2 ms,
ReLU stand-in 15.9 ms.

### GCE: a grid-certified SiLU

`silu(z) = max(z, 0) − φ(|z|)` exactly, with `φ(t) = t/(1 + e^t) ∈ [0, 0.28]` (`silu_split`, `phi_bounds`).
Only the bounded, smooth correction `φ` is approximated:
- `t' = min(|z|, 15) + 1` lies in `[1, 16)`, and its 8 half-binades are the segments. The segment index is
  `(bits(t') >> 22) & 7`, the exponent's low bits plus the top mantissa bit, so no comparisons are needed.
- Each coefficient row is one 8-lane table read with `vpermps`. A centered cubic per segment is evaluated
  with 3 FMAs (`research/kernels/gce_fit.py` fits minimax coefficients against a bit-faithful fp32 Horner
  model).
- The error budget is set in code steps, not in ulps. `surrogate_licence` converts an absolute error `ε`
  into at most `255·ε/|L|` code steps on every floor-pinned grid, because every step is at least `|L|/255`.
  The exhaustive check gives `ε = 6.79e-5`, i.e. 0.062 steps (degree 3); degree 2 would be 1.23 steps.
- The certificate covers the deployed fp32 code on all 2^32 inputs (floor, finiteness and error), so the
  Lean per-layer bound holds for the kernel's actual SiLU.

Piecewise-polynomial activations are standard. What is specific here: the bits-indexed half-binade
segmentation of the decomposition `relu − φ`, and an accuracy target derived from the proven grid geometry
and certified exhaustively, instead of a tolerance chosen by eye.

### The upsample-commute rewrite

In the YOLO neck, `conv1x1(cat(up2(x), y))` (model.13.cv1 and model.16.cv1) becomes
`act(conv1x1(y; W_hi) + b + up2(conv1x1(x; W_lo)))`:
- **Exact:** a 1×1 conv is a per-pixel linear map and nearest upsampling copies pixels
  (`QOnce.commute_upsample`, `conv1_append`).
- **Weights:** the int8 weight codes split along input channels with the same per-channel scale, so the
  converted weights are unchanged (`accum_append`).
- **Kernel:** the low-resolution product `z` is added before the activation through the conv's residual
  input, read at `(oh >> 1, ow >> 1)` (`rup` in `q8_kernels.h`).
- **Savings:** the conv over `x` runs at a quarter of the pixels (−78.6 MMAC). The upsample and the
  concatenation disappear. Both new convs read their inputs as quantize-once codes; the upsampled segment's
  codes would equal the low-resolution pixel's codes anyway (`pixelwise_up2`).
- **Numerics:** the only change is that each part now has its own floor-pinned grid, instead of one dynamic
  grid over the concatenation.

Implementation: `passes.commute_upsample_conv`, which runs for int8 builds (`--no-upcommute` disables it).
The identity is elementary. To my knowledge torch.compile/Inductor keeps upsample → cat → conv as is, but I
did not run a prior-art search for this pass.

### Tried this round and rejected

- **Per-tap K×K** (`--taps`), re-measured on the current code: 18.8–19.1 ms against 18.0 ms. Its scalar
  setup was never vectorized. It is more accurate on the test image (largest detection error against fp32:
  1.16 px vs 3.32 px), so it remains a candidate if its setup gets the same treatment.
- **Software-pipelining the K×K setup:** breaking the setup → re-grid dependency outright saved only 2%
  (16→8 layer: 450 → 441 µs). The tiles are throughput-bound, at about 1,500 uops per 6-pixel tile.
- **GCE segment centre from bit operations** (`(bits & 0xFFC00000) | 0x00200000` replaces one `vpermps`):
  bit-identical but 1% slower. In the network the SiLU is not bound by the shuffle port.
- **GCE degree 2:** 1.35e-3 error (1.23 code steps).
- **Lazy box branch on the top-k:** not built. The head keeps the top 1000 of 8400 anchors, and each
  anchor's 3×3 → 3×3 box branch needs a 5×5 input neighborhood. The first box conv would therefore still
  run on most of the map. Estimated net gain is 0.2–0.3 ms, for a new sparse-conv op plus a postprocess
  rewrite.
- **Per-node profiling at 8 threads** is unusable: every node reads about 14 ms, the Windows timer tick,
  because the per-node timers let worker threads sleep.

## Round 4: the small-channel layers and the SiLU, continued

Targets left by round 3: the six small-channel layers at 160–320 px (4.4 ms, 24% of single-thread time) and
the SiLU (about 2.2 ms, 12%). Same protocol as round 3: interleaved A/B runs on pinned P-cores, the
10-input bit-exactness check, and a full COCO re-score whenever the numerics change.

| Step | Change | Numerics | Effect (1 thread) |
|---|---|---|---|
| 1 | K×K interior fast path: 3×3 patch fills specialized per (input channels, stride) (`q8_fill3`), batched producer flush for 8- and 16-channel outputs, simpler re-grid indexing | bit-identical | network 17.74 → 16.86 ms |
| 2 | **Stem tile loop** (`q8_stem_body`): the 3×3 stride-2 stem reads the padded RGB0 image at constant offsets (pixel i of kernel row r at `row_r + 8i`), so a fully unrolled microkernel (`q8_ukr_stem`) replaces the 18-pointer table. The image grid is uniform (step 1/255, zero point 0), so dequantization is hoisted out of the tile loop. | bit-identical | stem 923 → 700 µs; network 16.79 → 16.61 ms (median of 6 alternations) |
| 3 | Image pre-pass: clamp by saturating packs, one `vpshufb` to interleave RGB0 | bit-identical | no change: the pass is bound by memory, at about 52 GB/s (126 µs) |
| 4 | **Pointwise tile loop** (`q8_pw_body`) for 1×1 quantize-once consumers with 1 or 2 producer segments: flat pixel indices instead of (row, column) bookkeeping, producer steps loaded directly, and the split-K partials and epilogue at a constant 6 rows for full tiles | bit-identical | 32→32 @160: 359 → 299 µs; 48→64 @160 (2 segments): 833 → 645 µs; 96→128 @80 (2 segments): 466 → 427 µs; network 16.7 → 15.9 ms |

Totals against round 3, interleaved in one session: 17.81–18.06 → 15.95–15.99 ms at 1 thread (−11%),
2.95–3.01 → 2.72–2.74 ms at 8 threads (−8%) and 2.45–2.49 → 2.29–2.30 ms at 16 threads (−7%). The final engine
(`artifacts/qnative/yolo26n_q8gptq_r4/`) is bit-identical to round 3 on all 10 test inputs, so the COCO
mAP stays at 0.40207. In the per-node profile (15.95 ms in total), the six small-channel layers went from 4.40
to 3.19 ms:
- stem: 0.79 ms;
- 16→32 s2: 0.69 ms;
- 48→64 1×1: 0.65 ms;
- 8→16: 0.40 ms;
- 32→32 1×1: 0.35 ms;
- 16→8: 0.31 ms.

The SiLU, measured as before by swapping in a 1-op ReLU, now costs about 1.6 ms (10%): 15.95–16.01 ms against
14.16–14.62 ms.

### What limits the small layers

A port probe of the Lion Cove P-core (`research/extra/cpu/ports*.c`) found:
- **Two "FP" ports** carry FMA, VNNI `vpdpbusd`, every conversion, and 32/16-bit integer min/max, shifts and
  compares.
- **Two shuffle ports** carry `vpermps`, `vpshufb`, packs and unpacks.
- **Four ALU ports** carry only add/sub, logic and blends.

The epilogue's float work therefore competes directly with the VNNI work. On the 32→32 1×1 layer, though,
the measurements show the SiLU's FP-op count is not what binds:
- GCE-2 below saves 2 of its 9 FP ops and 1 of its 5 lookups, and the layer does not move (358 → 360 µs).
- Removing all table lookups saves 44 µs.
- A ReLU stand-in saves 85 µs.

With every multiply, epilogue and quantization step skipped, a tile still cost about 90 cycles before
round 4. Hence the two dedicated tile loops, which remove most of that bookkeeping.

### GCE-2: a clamp-free SiLU surrogate with a grid-relative licence

`silu(z) = z/2 + ψ(|z|)` exactly, with `ψ(t) = t/2 − φ(t)` (`QOnce.silu_psi_split`):
- **Segments:** with `a = |z|`, the segment index is `min(bits(fma(a, α, S)) >> 22, HTOP) & 7`. The argument
  is stretched by an FMA, and the index saturates.
- **Polynomial:** a cubic is evaluated in `a` itself, and `y = fma(z, 1/2, P)`.
- **Top segment:** it is exactly linear, `a/2 − c` (`QOnce.psi_tail` bounds that tail by `c`), so no clamp is
  needed.
- **Cost:** 7 FP ops and 4 `vpermps`, against 9 and 5 for GCE-1.
- **Licence:** `QOnce.surrogate_licence_grid` licenses an error measured relative to the grid that actually
  holds the value, `255·|ŷ − silu|/(max(ŷ, 0) + 0.28)` code steps, instead of the worst-case grid.
- **Fit:** an (S, α) search fixed S = 1.09375, α = 0.95 (`research/kernels/gce2_fit.py`).
- **Certificate** (`research/kernels/gce2_check.c`, `research/results/gce2_check.txt`): exhaustive over all
  4,278,190,080 finite fp32 inputs.
  - Minimum output −0.278456; no output below −0.28; no non-finite output.
  - At most 0.0590 grid-relative code steps; absolute error 6.48e-5 on |x| < 16.

**Result:**
- 15% cheaper in isolation.
- In the network within noise: 16.65–16.71 ms against 16.73–16.89 ms.
- mAP 0.40190 against 0.40207.

GCE-1 therefore stays the default. GCE-2 is kept behind `-DQ8_SILU_GCE2`.

### Tried in round 4 and rejected

- **In-register output quantization:** codes are made from the registers per tile instead of the deferred
  flush. It was slower everywhere (stem +18%, 8→16 +8%, 16→8 +4%), because it puts a divide and two
  reductions on every tile's dependency chain. It is kept off, behind a debug bit.
- **Software pipelining of tiles** (synthetic tile with the real microkernel and epilogue): 2–4%.
- **A constant row count for the generic K×K panel loop:** no change on four 3×3 layers. The pointwise gain
  comes from that loop's own structure.
- **Border tiles** are not a bottleneck. Per-tile cost grows only from 91 to 101 ns as the border fraction
  rises from 9% to 55% (16→16 3×3 at 160 down to 20 px).
- **GCE in the fp32 kernels:** this was a no-op. The depthwise convs already run the round-3 blocked kernel
  (`q8_dwconv`), which uses GCE. A ReLU substitution test confirmed the fp32 activation path does not run in
  this network.

**Novelty of round 4:** this round is engineering, two dedicated tile loops and a constant-offset
microkernel. Its one new mathematical piece is GCE-2 with the grid-relative licence. That piece is proven and
certified, but it did not speed up the network.

## Round 6: multi-thread scaling

At 8 threads YOLO26n took about 1 ms more than perfect scaling of its 1-thread time. Round 6 changes only
the runtime (thread pool, top-k, one loop order), so every output stays bit-identical on n, s and m
(`research/bitexact.py`) and mAP is unchanged.

### Measuring it

`research/qscaling.py` profiles every node 120 times at 1 and at 8 threads (8 P-cores) and compares the
**median** per node with perfect scaling. Medians are needed on this shared machine. A first, mean-based
profile showed the small-channel layers scaling only about 3×, but that came from occasional OS preemptions
inflating the means. With medians those layers already scaled 6.5–7.4× under the old scheduler. The raw
profiles are in `research/results/fpq_round6_scaling*.txt`.

| YOLO26n, 8 threads | Sum of per-node medians | Excess over perfect (1.97–1.98 ms) |
|---|---|---|
| Old pool: one shared task counter | 2.610 ms | 0.632 ms |
| New pool, bands rotated on every layer (no locality) | 2.510 ms | 0.531 ms |
| **New pool, aligned bands** | **2.415–2.433 ms** | **0.442–0.457 ms** |

The rotated-band control separates the two effects: about 0.10 ms comes from cheaper synchronization and
about 0.09 ms from keeping each core on its own band of the image.

### What changed

- **Banded scheduler** (`research/qnative/runtime/pt2n_runtime.h`, on by default; `-DPT2N_SCHED_STATIC=0`
  restores the old pool):
  - Thread *i* first runs its home tasks [*i n/T*, (*i*+1) *n/T*) front to back. Each layer's tasks are
    contiguous row bands in the same order, so a core keeps the same band of the image from layer to layer,
    and much of its input is still in its own L2.
  - An idle thread reads every other band's counter with independent loads, then steals from the back of
    the band with the most work left.
  - Claims are uncontended compare-and-swaps on the thread's own cache line. Each line is tagged with the
    job's generation, so a late worker can never take a task from a later job.
  - Each thread reports completion once, in its own line, instead of adding to a shared counter after every
    task.
  - An empty 8-thread region now costs 0.5–0.6 µs with 8 tasks and 0.87–0.92 µs with 32, down from 0.99 and
    2.1–2.2 µs.
- **Sampled exact top-k** (`pt2n_topk_row` in `pt2n_kernels.h`). YOLO26's 80000 → 1000 class-score top-k
  ran on one thread in 77 µs.
  - A stride-37 sample picks a key threshold. One AVX2 pass collects the keys at or above it, in index
    order, and the previous algorithm runs on those candidates only.
  - When at least k keys reach the threshold, the k-th largest key is above it. So every selected element
    and every tie at the cut-off is a candidate, and values, indices and tie order are identical.
  - Otherwise, or with more than n/4 candidates, it falls back to the full algorithm.
  - Time: 77.1 → 13.9 µs; the 8400 → 1000 anchor top-k goes from 13.3 to 8.2 µs.
  - `research/kernels/topk_test.c` compares 2,880 cases against the full algorithm, with 0 mismatches. The
    cases cover heavy ties, NaN, ±0, ±inf, sorted inputs, largest and smallest, and k from 1 to 2100.
- **Box-decode loop order** (`emit_generic` in `codegen.py`). The 4 × 8400 box scaling writes into the
  8400 × 84 output. It looped coordinate-major: four passes, each store on a different cache line. Now it
  makes one anchor-major pass, with contiguous writes: about 0.04 → 0.02 ms at 1 thread (the before value is a
  mean, the after value a median).

### Results

Interleaved round-5 and round-6 builds, same session, ms. Medians, with the minimum in parentheses
(`research/results/fpq_round6_bench.jsonl`):

| Model | Threads | Round 5 | Round 6 |
|---|---|---|---|
| YOLO26n | 1 | 16.00–16.17 (15.83) | 15.97–15.98 (15.76) |
| YOLO26n | 8 | 2.96–2.98 (2.66) | 2.68–2.80 (2.41) |
| YOLO26n | 16 | 2.42–2.43 (2.19) | 2.11 (1.92) |
| YOLO26s | 8 | 8.94 (7.47) | 8.65 (7.17) |
| YOLO26s | 16 | 6.27 (5.72) | 5.87 (5.45) |
| YOLO26m | 8 | 23.12 (20.02) | 23.67 (19.86) |
| YOLO26m | 16 | 15.40 (14.71) | 15.09 (14.19) |

Other work was running on the machine during these runs. The 8-thread p90s of s and m reached 1.7–2.1× their
minimums, so for s and m the minimums are the steadier comparison: −4% / −5% on s and −1% / −4% on m at
8 / 16 threads. The larger models gain less, because their layers are longer and the fixed per-layer
costs matter less.

### What is left at 8 threads (YOLO26n)

- **The large convolutions:** by layer type they scale 6.8–7.4× and hold about half of the remaining
  0.45 ms excess. This was not traced further. The all-core clock being lower than the 1-thread turbo is one
  candidate; it was not measured.
- **Interference:** a whole run's median exceeds the sum of per-node medians by 0.17–0.42 ms across three
  profiles. In most runs a few nodes are hit by other processes on the same 8 cores.
- **Top-k:** it still takes 0.033 ms at 8 threads against 0.019 ms at 1. It runs on one thread, and its
  input was just written by all eight cores, so it pulls 320 KB from their caches. A parallel candidate scan
  would save about 0.03 ms.

### Tried in round 6 and rejected

- **Pinning each worker to a core** (opt-in, `PT2N_PIN=1`): 2.78–2.81 ms against 2.65–2.69 ms unpinned at
  8 threads. A pinned thread cannot move away from a core that another process wants.
- **The isolated-layer benchmark** (`research/kernels/q8_mt_bench.c`) was misleading for this question. It
  showed the 16→8 3×3 layer going from 5.6× to 7.75×. Inside the network the change for that layer is small
  (0.044 → 0.042 ms), because calling one layer repeatedly is not the network's access pattern.

**Novelty of round 6:** none claimed. Static loop schedules with stealing for cache affinity are classic
(affinity scheduling, Markatos & LeBlanc, IEEE TPDS 1994), and selecting by a sampled threshold is the idea
of Floyd & Rivest's SELECT (CACM 1975).

## Round 7: int8 attention

After round 6 the attention block was the largest fp32 piece left at 1 thread: YOLO26n's two attention
layers (2 heads, 400 tokens, key dim 32, value dim 64) spent 0.787 ms in four fp32 matmuls, at the fp32 FMA
peak, and 0.255 ms in two softmaxes. Round 7 moves both onto the int8 path. It is opt-in (`--attn 1` in
`qbuild.py`, `BuildOptions.q8_attn`), so the round 1–6 builds and their reproduce commands are unchanged.

### What changed

- **A dynamic int8 GEMM for activation × activation matmuls** (`q8_dgemm`, `q8_kernels.h`):
  - The row operand gets a per-row floor-pinned u8 grid: `L = min`, `D = (max − min)/255`.
  - The column operand gets a per-column symmetric s8 grid: `E = max|w|/127`.
  - The kernel runs the conv layers' 6×16 VNNI microkernel and returns `α·E·(D·acc + L·Σv)`.
  - `Attn.lean` proves this expression equals `α·Σ(L + D·c)(E·v)` exactly (`dgemm_fold`), and bounds the
    error of every output (`dgemm_error`, with the int32 accumulation exact by `segment_exact`).
  - The code generator chooses which operand plays the row role. In Q·Kᵀ the operands are symmetric; in
    P·V the softmax rows P take the u8 grid, whose floor sits at the row minimum, so the nonnegative P loses
    no code range.
- **Softmax fused into P's quantization** (`q8_smq`):
  - The row grid of `P = e/s`, with `e = exp(x − max)` and `s = Σe`, is `L = e_min/s`,
    `D = (e_max − e_min)/(255·s)`, with codes `rne((e − e_min)·255/(e_max − e_min))`.
  - The codes do not depend on `s`. The softmax therefore writes u8 codes and the two grid scalars per row
    straight into its own output buffer, and the matmul reads them. No fp32 P is written or re-read, and the
    normalisation pass disappears. `smq_grid_err` proves this grid is P's own floor-pinned grid, so the
    half-step bound holds.
  - The buffer is the softmax output, live from the softmax to its single consumer, and 4× larger than the
    codes need. The code generator fuses only when the softmax output, through views, feeds exactly one int8
    matmul as its contiguous row operand.
- **A cheaper exp for those codes** (`q8_exp_p4`):
  - `2^t` with a magic-number round and a degree-4 relative-minimax polynomial: about 11 vector ops, against
    about 20 for the Cephes exp used elsewhere.
  - An exhaustive check over all 1,118,765,064 fp32 inputs in [−87.5, 0] (`research/kernels/exp2_cert.c`)
    gives a maximum relative error of 6.43e-6 on [−86, 0]; below −86 the result is under 4.5e-38.
  - Against a code half-step of 1/510 relative to `e_max ≈ 1`, that error is about 0.3% of the rounding
    the grid already allows.

### Measurements

Standalone kernel test on one P-core (`research/kernels/dgemm_test.c`), YOLO26n's shapes and strides, one
attention layer (2 heads), µs:

| Step | fp32 | int8 |
|---|---|---|
| Q·Kᵀ (400×400, K = 32) | 134 | 77 (quantize 16 + GEMM 60) |
| P·V (400×64, K = 400), P quantized separately | 255 | 129–143 (quantize 61–75 + GEMM 67) |
| softmax: fp32 / fused → u8 codes (Cephes exp) / fused (degree-4 exp) | 123 | 115 / 74 |

- **Errors against a double reference**, on random Q, K, V and peaked softmax rows:
  - RMS error is 0.71% of the outputs' RMS for Q·Kᵀ and 1.19% for P·V.
  - The worst output reaches 40% (Q·Kᵀ) and 14% (P·V) of its proven bound; no output exceeds it.
- **Fused codes against fp32 P quantized afterwards:**
  - With the Cephes exp, 2 of 320,000 codes differ; with the degree-4 exp, 17 do. All differ by one step.
  - The grids agree to 1.7e-5 of a step.
- **In the network:** 1-thread profile of YOLO26n, means of 30 runs, ms:

| Build | 4 matmuls | 2 softmaxes | Attention total |
|---|---|---|---|
| round 6 (fp32) | 0.787 | 0.255 | 1.042 |
| int8 GEMM (`_r7a1`) | 0.48–0.51 | 0.258 | 0.74–0.77 |
| + softmax fused into P's codes (`_r7b`) | 0.307 | 0.238 | 0.545 |
| + degree-4 exp (`_r7c`, final) | 0.309 | 0.156 | 0.465 |

Unpacking the first int8 build showed two slow paths, both fixed before `_r7b`. The column operand of Q·Kᵀ
was packed by scalar code; it now uses a 4×4 word transpose. The row quantizer's min/max pass ran one
4-cycle dependency chain per row; it now runs two.

Interleaved latency, same session, medians with the minimum in parentheses, ms
(`research/results/fpq_round7_bench.jsonl`):

| Model | Threads | Round 6 | Round 7 (`_r7c`) |
|---|---|---|---|
| YOLO26n | 1 | 15.96–15.98 (15.76) | 15.31–15.55 (15.12) |
| YOLO26n | 8 | 2.65 (2.42) | 2.54–2.55 (2.34) |
| YOLO26n | 16 | 2.07–2.15 (1.93) | 2.01–2.04 (1.88) |
| YOLO26s | 1 | 46.90–46.94 (46.30) | 45.85–46.06 (45.16) |
| YOLO26s | 8 | 7.76–7.79 (7.15) | 7.54–7.58 (6.93) |
| YOLO26m | 1 | 132.5–133.3 (131.7) | 131.1–131.3 (130.3) |
| YOLO26m | 8 | 23.1–23.9 (19.77) | 22.3–26.8 (19.49) |

The YOLO26m 8-thread medians are noisy (p90 31–36 ms); its minimums improve by 1–2%.

### Accuracy (full COCO val2017, 5000 images)

| Model | Round 6 | int8 GEMM | + fused softmax | + degree-4 exp (final) |
|---|---|---|---|---|
| YOLO26n | 0.40207 | 0.40201 | 0.40201 | 0.40191 |
| YOLO26s | 0.47669 | – | – | 0.47690 |
| YOLO26m | 0.52460 | – | – | 0.52439 |

All three models stay within 0.02 points of their round-6 scores. Single borderline detections are sensitive
to any perturbation: on `bus.jpg`, a person cut off at the image edge scores 0.477 with fp32 attention, 0.541
with the int8 GEMM and 0.452 with the degree-4 exp. The downstream per-pixel requantization turns tiny
changes into code flips, so the size of such a swing does not track the size of the change. The four
confident detections agree within 0.002.

### Proofs (`proofs/Proofs/Attn.lean`, 5 theorems, standard axioms only)

- `dgemm_fold`: the two-grid identity behind the kernel's epilogue (any commutative ring).
- `prod_err`: the error of one product of two rounded operands.
- `sym_grid_err`: the symmetric column grid's codes lie in [−127, 127], with error at most E/2.
- `dgemm_error`: the bound on each output of `q8_dgemm`, through the wrapped int32 accumulator.
- `smq_grid_err`: the fused softmax's codes and grid approximate P within half a step.

As elsewhere in this report, fp32 rounding of the epilogue, the exp and the sums is outside the Lean model;
the exp has the exhaustive check above instead.

**Novelty of round 7:** none claimed. Eight-bit attention with dynamic per-token scales is established
practice (SageAttention, 2024, quantizes Q and K to int8). Polynomial exp approximations for integer softmax
go back at least to I-BERT (2021). That the u8 codes of `e/s` do not depend on `s` is elementary.

## Round 8: the detection head, exactly

After round 7 the end2end head was the largest piece that does not scale with threads. It takes the 8400
anchors × 80 class scores, keeps the 1000 anchors with the largest class maximum, gathers their 80 scores and
keeps the 1000 largest of those 80,000. Round 8 rewrites it in three steps. **Every output bit stays the
same** (`bitexact.py` against `_r7c`: YOLO26n 42/42 inputs at 8 threads and 10/10 at 1 thread; YOLO26s and
YOLO26m 22/22 each), so mAP is unchanged by construction (YOLO26n 0.40191 with `--attn 1`). It is on by
default (`--no-head` in `qbuild.py` and `qprofile.py` turns it off).

### What changed

- **The sigmoid moves after the class maximum and the gather** (`passes.commute_sigmoid_head`).
  - The class convs now emit raw logits. The class maximum is taken on logits and mapped through the sigmoid
    once per anchor (`pt2n_sigmax_rows`), and the sigmoid runs on the 1000 gathered rows only. That is 84,000
    sigmoids per image instead of 672,000.
  - The catch: the deployed fp32 sigmoid (`pt2n_sigmoid_ps`) is **not monotone**. A walk over all 4,278,190,080
    finite floats (`research/kernels/sig_mono.c`) finds 890 inversions `x < y` with `σ(y) < σ(x)`. The largest
    drop is 6e-8, caused by the exp part.
  - A second walk (`sig_inv.c`) maps every inversion: each one is between adjacent floats, with the larger
    input in [2⁻⁵, 2⁻²).
  - So the maximum of `σ` over a row is `σ(z*)` for the row's largest logit `z*`, except when `z*` lies in that
    window and its predecessor float also occurs in the row. In that case it is `max(σ(z*), σ(pred z*))`.
    `pt2n_sigmax_rows` checks exactly that, and `Head.sup_image_inversions` proves the rule for any function
    whose inversions have this shape.
- **Gather, sigmoid and top-k fused into one pass** (`passes.fuse_head_topk`, `pt2n_head_gsig_filter`).
  - Each gathered row contains its own anchor maximum, so at least 1000 of the 80,000 scores are ≥ τ, the
    1000th-largest anchor maximum. Keeping only the scores ≥ τ, in index order, and selecting among them gives
    the same top-1000, including ties at the cut-off (`Head.topk_filter`, `row_witness_card`,
    `head_topk_exact`).
  - Each task filters the rows it gathers, in parallel; the selection then runs on the survivors.
  - On 200 COCO images the survivors number 1026–13,398 (median 3224). The noise input used by the benchmarks
    has 11,967.
- **The filter compares logits, not scores.**
  - Below 2⁻⁵ the fp32 sigmoid is monotone (no inversion has its larger input there), so τ has an exact
    logit cut-off `zlo`: the least float with `σ(zlo) ≥ τ`.
  - `pt2n_sigmoid_lowcut` finds it with 31 scalar sigmoids per image. Pass 1 keeps the logits with
    `¬(z < zlo)` using one compare per 8 values; pass 2 evaluates the sigmoid on those alone and keeps
    `σ(z) ≥ τ`.
  - Pass 1 keeps a superset, so the result is exactly the set above (`prefilter_superset`, `two_pass_filter`).
  - An independent exhaustive check (`lowcut_check.c`) walks all finite floats with a running maximum of `σ`.
    For 704 thresholds spanning the sigmoid's range, including the four measured below, no input below `zlo`
    reaches τ (14 s).
  - When τ is above the monotone range, the cut-off is −∞: no prefilter, still exact.
- **Box decode in one pass** (`passes.fuse_box_decode`). The `sub`/`add`/`cat`/`mul` chain that turns
  distances into xyxy boxes becomes a single node with the same fp32 operations per element.

The first fused version was slower than the three ops it replaced at 1 thread (59–124 µs against 46–51 µs in the
model). It extracted candidates with a branchy scalar loop and ran the sigmoid on all 80,000 values. A
standalone bench (`research/kernels/head_bench.c`, real head inputs) traced this to the scalar stores into
cold scratch lines and to the sigmoid itself. A branch-free left-pack (pdep/pext lane permutation, all 8 lanes
stored) fixed the first; the logit cut-off removed most of the second.

### Measurements

Head of YOLO26n, profile builds, means of 200 runs, µs per image. The ranges cover the noise input and two COCO
images (`prof_head.py`):

| Build | 1 thread | 8 threads |
|---|---|---|
| sigmoid moved only (three box-decode ops, gather, sigmoid, 80,000-value top-k) | 140–151 | 112–119 |
| + fused selection with the logit cut-off, fused box decode (`_r8d`) | 104–115 | 67–76 |

Moving the sigmoid out of the class convs saved about 0.11 ms in the P3 class conv (0.252 → 0.144 ms) and
0.07 ms in the class maximum (0.110 → 0.039 ms), at 1 thread.

Interleaved latency against round 7, pinned, medians with the minimum in parentheses, ms:

| Model | Threads | Round 7 (`_r7c`) | Round 8 (`_r8d`) |
|---|---|---|---|
| YOLO26n | 1 | 15.37–15.40 (15.18) | 15.09–15.16 (14.93) |
| YOLO26n | 8 | 2.55–2.61 (2.33) | 2.49–2.65 (2.27) |
| YOLO26n | 16 | 2.00–2.02 (1.88) | 1.98 (1.84) |
| YOLO26s | 1 | 45.68–45.86 (44.91) | 45.32–45.36 (44.49) |
| YOLO26s | 8 | 7.67–7.83 (6.94) | 7.57–7.76 (6.94) |
| YOLO26m | 1 | 132.1–132.5 (131.2) | 131.8–132.1 (130.8) |

- YOLO26n gains 1.7% at 1 thread and about 2.5% at 8 threads; the 8-thread medians are noisy, the minimums
  are not. At 16 threads the gain is 1–2%.
- YOLO26s and YOLO26m gain about 0.4 ms at 1 thread (0.9% and 0.3%); at 8 threads YOLO26s is within noise.

### Proofs (`proofs/Proofs/Head.lean`, 11 theorems, standard axioms only)

- `sup_image_inversions`: the row maximum of a function whose inversions are adjacent and in a window `R`.
- `topKBy_lower`, `topk_filter`: the top-K (larger first, ties by lower index) of a threshold-filtered set is
  the top-K of the whole set when at least K values pass.
- `row_witness_card`, `row_max_attained`, `head_topk_exact`: at least K₂ gathered scores pass τ, so the
  fused selection equals the original one.
- `mono_below_of_inversions`, `prefilter_superset`, `two_pass_filter`: the logit cut-off keeps a superset,
  and the two-pass filter selects exactly the scores ≥ τ.
- `hkey_le`, `hkey_injective`: properties of the (value, index) order.

Outside the model: that `pt2n_topk_row` implements the top-K specification (it is the existing kernel,
checked against the full radix sort in `topk_test.c`), and the fp32 sigmoid, which is covered by the
exhaustive walks above instead.

**Novelty of round 8:** none claimed. Applying a monotone activation after selection, and pruning a top-k with
a threshold known to lie below the k-th value, are standard. The only point needing care here is that the
deployed fp32 sigmoid is not monotone. The exhaustive inversion map is what keeps the rewrites exact.

## Round 9: box decode after the gather

Round 8 left the box decode running on all 8400 anchors, although only the 1000 gathered anchors reach the
output. `passes.lazy_box_decode` moves it behind the gather: the fused `box_decode` → `cat` → `permute` →
`slice` → `gather` chain becomes one `box_decode_gather` node. That node reads the distances, anchor and stride
of anchor `ai[j]` for each of the 1000 selected anchors and applies the same fp32 operations (x1 = ax − b0,
y1 = ay − b1, x2 = ax + b2, y2 = ay + b3, each times the stride). The class half of the `cat` becomes a plain
permute. Decoding commutes with the gather element by element, so the outputs cannot change.

- **Bit-identical** to round 7 (`bitexact.py`): YOLO26n 42/42 inputs at 8 threads and 10/10 at 1 thread;
  YOLO26s and YOLO26m 22/22 each. mAP is unchanged by construction.
- **Speed:** small. Interleaved and pinned against `_r8d`, YOLO26n goes from 15.11–15.23 to 15.09–15.10 ms at
  1 thread, and from 2.47–2.68 to 2.47–2.55 ms at 8 threads (minimums 2.26–2.28 both). That is about
  0.02–0.03 ms.
- On by default with the round-8 head rewrites (`BuildOptions.q8_head_lazy`). Builds:
  `artifacts/qnative/yolo26{n,s,m}_q8gptq_r9a/`.

**Novelty of round 9:** none; it is an elementwise commute.

## Round 10: a port-aware epilogue (negative result)

The round-8 profile, set against the 333 GMAC/s int8 peak of one P-core, puts most of the lost time in the
small-K layers. In the 1×1 layers the epilogue (dequantization, SiLU, running maximum, quantization) runs
about 12 floating-point ops per 8 outputs, against K/4 VNNI ops, e.g. 8 for K = 32. The hypothesis was
that the two must share execution ports.

### Which ops share ports with VNNI on this core

Round 4 had already mapped the ports roughly (two FP ports for FMA, VNNI and conversions) and found that
GCE-2's fewer FP ops did not move the 32→32 layer. Round 10 extends the map with a finer probe and tests the
remaining port-moving rewrites. The probe (`research/kernels/port_probe.c`) runs 6 accumulating `vpdpbusd`
chains next to 6 independent ops of one kind and checks whether the VNNI time grows. The new fact is that
float add/sub do not share the VNNI ports. On a Lion Cove P-core:

- **Share the VNNI ports:** `vfmadd`, `vmulps`, `vcvtdq2ps`, `vcvtps2dq`, `vmaxps`/`vminps`, `vcmpps`,
  `vpmaxsd`, `vpsrld`/`vpsrad`, `vpmulhrsw`, `vpmaddubsw`.
- **Run on two other ports:** `vaddps`/`vsubps`, `vpermps`, `vpackssdw`/`vpackuswb`; these compete with each
  other.
- **Run on any port:** `vpaddd`, `vpand`/`vpandn`.

### Three exact rewrites

Each rewrite moves a VNNI-port op to the other ports without changing a bit:

- **int32 → fp32 by a magic add.** `(float)a = bits(a + 0x4B400000) − 1.5·2²³` for |a| < 2²²: `vpaddd` +
  `vsubps` in place of `vcvtdq2ps`.
  - The code generator proves the range per layer. Every accumulator sums u8 codes in [0, 255] times the
    layer's weights, so |acc| ≤ 255·max(Σw⁺, Σw⁻) for its output channel.
  - That bound is below 2²² in 92 of YOLO26n's 96 int8 convs (`acc22`).
- **fp32 → int32 by a magic add.** `vcvtps2dq(v) = bits(v + 1.5·2²³) − 0x4B400000` for |v| < 2²²:
  `vaddps` + `vpsubd`.
  - In [2²³, 2²⁴) the float spacing is 1, and 1.5·2²³ is even, so round-to-nearest-even of the sum is that of
    v.
  - After the saturating packs the u8 code is the same for every v > −1.5·2²³. The floor-pinned producers
    have v ≥ 0.
- **Carry 2y instead of y.** A codes-only SiLU producer without a residual carries 2y = (z + |z|) − 2φ, with 2φ
  from the doubled coefficient table (`GCE_C2X`, exact). This drops the ReLU's `vmaxps`.
  - The grid uses max(2y)/2 and the codes use inv/2.
  - Scaling by 2 is exact, so the steps and codes are those of y.

`research/kernels/x2_check.c` checks all three exhaustively in 2.5 s. 2y equals twice the GCE output for all
4,278,190,081 fp32 inputs except NaN and −∞, bit for bit wherever it is nonzero. Both conversions match the
hardware ones over their whole ranges. The u8 codes match on all 2,587,885,568 inputs in (−1.5·2²³, 2³¹). A
network built with all three (`--cflags=-DQ8_PORTS`) is bit-identical to round 9: 42/42 inputs at 8 threads and
10/10 at 1 thread.

### Measurements

Layer bench, one P-core, variants interleaved, µs:

| Layer | Default | 2y carry only | All three |
|---|---|---|---|
| 1×1 32→32 @160, 1 segment (`q8_pw_body`) | 298–300 | 300–303 | 307–318 |
| 1×1 48→64 @160, 3 segments (generic body) | 922–923 | 924–925 | 953–961 |
| 3×3 s2 16→32 @320 | 683–685 | 684–686 | 691–694 |
| 3×3 s2 128→128 @80 | 819–822 | 822–824 | 821–824 |

Separately on the 32→32 layer: the int32 → fp32 add costs about +1.5% and the fp32 → int32 add about +1%. The
2y carry, which keeps the op count the same, is neutral. YOLO26n at 1 thread: 15.07–15.21 ms (round 9),
15.10–15.13 ms (round 10 default), 15.25–15.33 ms (all three).

**Conclusion:** the port hypothesis is wrong for these kernels. Taking ops off the VNNI ports does not help, and
adding cheap ops on idle ports costs time. The small-K layers are bound by the number of uops in flight (the
out-of-order window behind long epilogue dependency chains), not by port contention. Only removing uops or
shortening those chains can help there. The rewrites stay in the code behind `-DQ8_PORTS`, exact and checked,
for a core where the VNNI ports are the bottleneck. The default build is bit-identical to round 9 and equally
fast.

## Round 11: two-phase tiles

Round 10 left the small-K layers bound by uops in flight. Round 11 tests that reading directly: it times each
tile's two halves apart. On the 1×1 32→32 layer at 160×160, the microkernels alone and the epilogues alone add
up to less than the one-phase loop, where each tile's epilogue follows its microkernel. Our reading is that the
epilogue's long dependency chains (dequantize, SiLU, running maximum) fill the out-of-order window, and the next
tile's VNNI work cannot issue around them. This is measured, not proven.

### What changed

A tile loop now runs in two phases over a batch of tiles:
1. **Microkernels:** each tile's int32 accumulators go to a buffer in L1 (up to 32 tile-panels of 384 B).
2. **Epilogues:** a separate loop goes pixel by pixel across the panels (dequantize, residual, SiLU, running
   maximum, fp32 row), then the batch's codes are flushed as before.

Each output sees the same operations in the same order, so the outputs are bit-identical. The two-phase bodies:

| Body | Layers | Before |
|---|---|---|
| `q8_pw_body2s` | quantize-once 1×1 with an activation, 1–4 producer segments | `q8_pw_body` (1–2 segments), generic body (3–4) |
| `q8_kxk_body2s` | quantize-once K×K SiLU layers with a codes output | the generic tile loop |
| `q8_stem_body2` | the stem | `q8_stem_body` |
| `q8_pwx_body2s` | 1×1 SiLU layers on an fp32 input (residual sums, attention outputs) | the generic tile loop |

Two details mattered:
- **Layers without an activation stay one-phase.** Their epilogue is too short to gain, and the int32 round trip
  cost 0.4–4.8% (e.g. 80→80 @80: 140.9 → 147.2 µs).
- **The segment split is a compile-time constant.** As a runtime flag, the 32→32 layer took 286 µs instead of
  268 µs.

### Measurements

Layer bench, one P-core, µs (minimum of interleaved runs):

| Layer | One-phase | Two-phase | Change |
|---|---|---|---|
| 1×1 32→32 @160 | 298.4 | 268.1 | −10.2% |
| 1×1 64→64 @160 | 674.5 | 643.2 | −4.6% |
| 1×1 64→64 @160, 2 segments | 723 | 703 | −2.8% |
| 1×1 128→128 @80 | 480.1 | 465.1 | −3.1% |
| 1×1 64→80 @80, fp32 output | 180.2 | 167.3 | −7.2% |
| 1×1 48→64 @160, 3 segments | 922.8 (generic) | 706.8 | −23% |
| 1×1 96→128 @80, 3 segments | 508 (generic) | 427 | −16% |
| 1×1 80→80 @80, fp32 input | 322.1 | 298.3 | −7.4% |
| 1×1 64→80 @80, fp32 input and output | 257.5 | 228.0 | −11.5% |
| 1×1 512→256 @20, fp32 input | 200.7 | 196.7 | −2.0% |
| 3×3 8→16 @160 | 306.5 | 282.6 | −7.8% |
| 3×3 s2 16→32 @320 | 685.2 | 644.3 | −6.0% |
| 3×3 16→16 @80 | 104.2 | 97.3 | −6.6% |
| 3×3 s2 64→64 @160 | 895.5 | 889.3 | −0.7% |
| 3×3 s2 128→256 @40 | 455.1 | 453.9 | −0.3% |
| stem, with the 124 µs image pre-pass | 696.0 | 689.9 | −0.9% |

The gain shrinks as K grows: wide layers were already near the VNNI peak. YOLO26n has no 3- or 4-segment
layers, nor do s and m; `research/kernels/nseg_check.c` checks those bodies against the generic body on seven
layer shapes (1–4 segments, partial tiles, fp32 output), bit for bit.

The networks, pinned, builds interleaved in one session (`research/results/fpq_round11_bench.jsonl`):

| | Round 10 (YOLO26n) / round 9 (s, m) | Round 11 | Change |
|---|---|---|---|
| YOLO26n, 1 thread, medians | 15.03–15.16 ms | 14.65–14.72 ms | −2.6% |
| YOLO26n, 8 threads, medians (minimums) | 2.46–2.52 ms (2.25–2.28) | 2.41–2.47 ms (2.21–2.22) | −1 to −2% |
| YOLO26n, 16 threads, medians | 1.96–1.99 ms | 1.96–2.05 ms | none (order-dependent) |
| YOLO26s, 1 thread | 45.60–45.99 ms | 45.20–45.40 ms | −1.1% |
| YOLO26m, 1 thread | 131.10–131.55 ms | 130.24–130.62 ms | −0.8% |

At 8 threads, s and m are within noise: medians 7.52–7.94 vs 7.62–8.29 ms and 24.03–24.46 vs 23.23–24.41 ms;
minimums 6.98–7.03 vs 6.87–6.94 ms and 19.40–19.70 vs 19.23–19.55 ms.

**Bit-identical:** YOLO26n against round 10, 42/42 inputs at 8 threads and 12/12 at 1 thread; YOLO26s and m
against round 9, 22/22 and 6/6 each. mAP is unchanged: 0.40191, 0.47690 and 0.52439 (`--attn 1`).

### GCE-2, measured again

With the epilogues in their own phase, the clamp-free SiLU of round 4 (GCE-2) now shows on the network: YOLO26n
at 1 thread goes from 14.65–14.72 to 14.47–14.59 ms (−1.2%). Its accuracy on full COCO val2017:

| | GCE-1 (default) | GCE-2 | Change |
|---|---|---|---|
| YOLO26n | 0.40191 | 0.40189 | −0.002 points |
| YOLO26s | 0.47690 | 0.47614 | −0.076 points |
| YOLO26m | 0.52439 | 0.52451 | +0.012 points |

GCE-1 stays the default. The −0.076 points on s is as large as the whole int8 loss of s against fp32, and GCE-1
keeps the bits and certificates of rounds 7–10. GCE-2 is opt-in with `-DQ8_SILU_GCE2`.

### Where the time goes now

YOLO26n at 1 thread (`qprofile.py`): 14.84 ms in all; the dense convolutions do 2.59 GMAC in 13.58 ms, i.e.
190 GMAC/s against the 333 GMAC/s peak. The slowest layers relative to their MACs have few channels at high
resolution, where per-pixel work (the re-grid, the horizontal maximum, the output grid) is spread over 8–32
outputs:

| Node | Layer | Time | Rate |
|---|---|---|---|
| n207 | stem, 3→16 3×3 s2 @640 | 0.80 ms | 55 GMAC/s |
| n225 | 3×3 8→16 @160, residual | 0.40 ms | 73 GMAC/s |
| n221 | 3×3 16→8 @160 | 0.31 ms | 96 GMAC/s |
| n235 | 1×1 48→64 @160, 2 segments | 0.65 ms | 121 GMAC/s |
| n211 | 3×3 s2 16→32 @320 | 0.66 ms | 180 GMAC/s |
| n239 | 3×3 s2 64→64 @160 | 0.91 ms | 261 GMAC/s |

**Novelty of round 11:** none. Separating a GEMM's main loop from its epilogue through a buffer is standard
practice; what is specific here is the measurement that showed it pays on this core.

## Round 12: per-layer specialized tasks

Round 11 left the few-channel layers far from their port bound. Round 12 first looked for the cause inside the
tile loop and found no single part to blame. Most of the overhead went away once the compiler saw each layer's
shape as constants. The code generator now emits every int8 convolution and every fp32 depthwise layer as its
own task, with each field a compile-time constant.

### Looking for the overhead (negative results)

- **Per-part timing.** Benchmark-only builds of the two-phase 3×3 body each drop one part (they are not in the
  shipped header). On 16→8 @160 the layer takes 292 µs: 201 without the fills, 113 without the microkernels and
  255 without the flush.
  - Timed alone on L1-resident data (`research/kernels/ukr_bench.c`), the microkernels run at 96–100% of the
    VNNI bound: 112 core cycles per 6×8 tile with K = 144, against 108.
  - Inside the layer, they cost about twice that.
- **The fill → microkernel dependency is not the cause.** Filling into a buffer that nothing reads saves only
  2.7–5.2% on the 8- and 16-channel stride-1 layers, and nothing on the others.
- **One horizontal maximum per tile** (a transposed reduction of 8 pixels' maxima) gained 10–18% on an
  isolated epilogue bench, but little in the real layers:
  - The stem gained 2.1% and the fp32-input 1×1 body 3.1% (on 80→80); it is kept in those two bodies.
  - The 16→8 3×3 lost 1.8%, and the other bodies did not change.
- **No exact structure in the weights** (`research/kernels/weight_structure.py`). The n, s and m codes have no
  all-zero output channels, no unused input channels, no all-zero 4×16 VNNI blocks and no duplicate rows. 2.8–3.5%
  of the int8 weights are zero, scattered, so no multiply-add can be skipped exactly.

### What changed

1. **A task per layer.** For each int8 convolution, the code generator emits
   `Q8_SPEC_TASK(q8s_<node>, <the layer's initializer>)`.
   - The task builds its layer struct from that initializer, so every field is a compile-time constant:
     shapes, strides, segment tables, floors, flags, and the addresses in the static arena and weight blob.
   - Only the thread split is read at run time.
   - The derived fields (`q8_conv_derive`, factored out of `q8_conv`) fold.
   - `q8_conv_body_x(…, spec = 1)` calls the two-phase bodies inline, not through the shared noinline wrappers.
   - Each output sees the same operations, so the outputs are bit-identical.
2. **Two details mattered:**
   - **The flush is inlined.** Otherwise the struct's address escapes into `q8_qo_flush`, and every field is
     reloaded after the first batch. Inlining is neutral for the shared tasks (−0.1% to −0.3%).
   - **The microkernel loops stay rolled** (`Q8_NOUNROLL`, `#pragma clang loop unroll(disable)`). With
     constant trip counts the compiler unrolled them, and that made some layers much slower:
     - 3×3 layers with 16 output channels and a long K became up to 2.2× slower (n675, 64→16 @80: 0.253 → 0.479
       ms; n687 +110%; n699 +124%).
     - 1×1 layers with 64–384 channels became 6–14% slower.

     With the loops rolled, no layer is more than about 3% slower (within the profile's noise), and the shared
     build is unchanged (−0.003 ms).
3. **Depthwise layers** (fp32, in the head's class branch):
   - They get the same per-layer task (`Q8_DW_SPEC_TASK`).
   - They then run in pixel-major order: each block of 8 pixels runs all its channel groups before the next
     block, so its three input rows stay in L1.
   - The FMAs per output are unchanged. `-DQ8_DW_CHANNEL_MAJOR` restores the old order.

**Cost:** a YOLO26n build takes about 70 s instead of 17 s, and the DLL grows from 3.86 to 4.51 MB. `--spec 0`
restores the shared tasks.

### Measurements

The layer bench, with an early version that made only the shape fields constant (one P-core, µs, minimum of
interleaved runs):

| Layer | Shared | Specialized | Change |
|---|---|---|---|
| 3×3 16→8 @160 | 292.6 | 249.1 | −14.9% |
| 3×3 8→16 @160 | 282.5 | 259.5 | −8.1% |
| 1×1 32→32 @160 | 267.9 | 244.8 | −8.6% |
| 3×3 16→16 @80 | 97.3 | 90.3 | −7.2% |
| 3×3 s2 16→32 @320 | 642.6 | 604.1 | −6.0% |
| 1×1 64→64 @80 | 160.4 | 157.4 | −1.9% |
| 3×3 s2 64→64 @160 | 892.0 | 878.7 | −1.5% |
| 3×3 s2 128→128 @80 | 816.3 | 809.2 | −0.9% |

Control: the same binary on a shape it was not specialized for (16→8 at 160×161) runs within 0.3% of the shared
build.

The network profile at 1 thread (`qprofile.py`, per-node means of 40 runs), with the microkernel loops rolled
in both builds: the 104 convolution nodes take 14.07 ms with the shared tasks and 13.51 ms with specialized int8
tasks (−0.57 ms). The largest changes:

| Node | Layer | Shared | Specialized | Change |
|---|---|---|---|---|
| n514 | 3×3 16→16 @80, residual | 0.116 ms | 0.095 ms | −18.1% |
| n225 | 3×3 8→16 @160, residual | 0.403 ms | 0.331 ms | −17.9% |
| n221 | 3×3 16→8 @160 | 0.313 ms | 0.263 ms | −16.0% |
| n253 | 3×3 16→32 @80, residual | 0.195 ms | 0.172 ms | −11.8% |
| n500 | 1×1 128→64 @80, residual | 0.284 ms | 0.252 ms | −11.3% |
| n215 | 1×1 32→32 @160 | 0.307 ms | 0.278 ms | −9.4% |
| n725 | 1×1 80→80 @80, fp32 input | 0.303 ms | 0.280 ms | −7.6% |
| n211 | 3×3 s2 16→32 @320 | 0.649 ms | 0.616 ms | −5.1% |
| n235 | 1×1 48→64 @160, 2 segments | 0.654 ms | 0.629 ms | −3.8% |
| n207 | stem | 0.780 ms | 0.755 ms | −3.2% |
| 8 depthwise layers | per-layer task, then pixel-major | 0.556 ms | 0.428 ms | −23% |

The networks, pinned, builds interleaved in one session (`research/results/fpq_round12_bench.jsonl`):

| | Round 11 | Round 12 | Change |
|---|---|---|---|
| YOLO26n, 1 thread, medians | 14.68–14.80 ms | 14.03–14.10 ms | −4.6% |
| YOLO26n, 8 threads, medians (minimums) | 2.45–2.70 ms (2.20–2.21) | 2.36–2.51 ms (2.09–2.10) | −5% on the minimums |
| YOLO26n, 16 threads, medians (minimums) | 2.02–2.06 ms (1.80) | 1.96–1.99 ms (1.73–1.74) | −3% |
| YOLO26s, 1 thread | 45.10–45.61 ms | 43.66–44.06 ms | −3.3% |
| YOLO26s, 8 threads, medians (minimums) | 7.33–7.44 ms (6.85–6.90) | 7.23–7.24 ms (6.66–6.71) | −1% to −3% |
| YOLO26m, 1 thread | 130.48–131.29 ms | 128.06–128.15 ms | −2.0% |
| YOLO26m, 8 threads, medians (minimums) | 23.18–24.32 ms (19.54–19.60) | 20.79–22.35 ms (19.05–19.19) | −2.5% on the minimums |

The YOLO26m 1-thread rows are repetitions 3–5. In repetitions 1–2, a background disturbance slowed one run of
each build to about 138 ms; those runs are kept in the log.

**Bit-identical:** YOLO26n against round 11, 42/42 inputs at 8 threads and 12/12 at 1 thread; YOLO26s and m,
22/22 and 6/6 each. YOLO26n's COCO val2017 mAP50-95, re-measured on the round-12 build: 0.40191, unchanged.

### Where the time goes now

YOLO26n at 1 thread (`qprofile.py`): 14.03 ms in all. The dense convolutions do 2.59 GMAC in 12.93 ms, i.e.
200 GMAC/s (191 in round 11; the peak is 333). The few-channel layers are still the least efficient:

| Node | Layer | Time | Rate |
|---|---|---|---|
| n207 | stem, 3→16 3×3 s2 @640 | 0.755 ms | 59 GMAC/s |
| n225 | 3×3 8→16 @160, residual | 0.332 ms | 89 GMAC/s |
| n215 | 1×1 32→32 @160 | 0.271 ms | 97 GMAC/s |
| n221 | 3×3 16→8 @160 | 0.265 ms | 111 GMAC/s |
| n235 | 1×1 48→64 @160, 2 segments | 0.627 ms | 125 GMAC/s |
| n211 | 3×3 s2 16→32 @320 | 0.619 ms | 191 GMAC/s |

The fp32 depthwise layers (0.43 ms in all) run at 24–38 GMAC/s, about half of their port-bound estimate.

**Novelty of round 12:** none. Generating code for each shape is what Inductor, XLA and TVM do. What is
specific here is the measurement: the gain is concentrated in the few-channel layers, and it needs the
microkernel loops kept rolled.

### After round 12: what the remaining time is made of

Four diagnostics on the round-12 build, all negative for further exact tuning:

- **The epilogue is the largest non-MAC cost.** Over the 96 dense convolutions (12.94 ms at 1 thread), the
  multiply-adds at the VNNI peak (333 GMAC/s) would take 7.81 ms. The other 5.13 ms is about 13 core cycles per 8
  outputs over 16.2 M outputs: 13.9 cycles in the 81 SiLU layers, 3.1 in the 15 layers without an activation.
  So dequantization, the SiLU, the per-pixel maximum and the flush cost about 5 ms.
- **The few-channel 3×3 layers.** The microkernel has no register spills (assembly of n221's task: every
  pointer stays in a register, K and the tap count are constants). Padding the stack buffers against 4 KB
  aliasing changed nothing (−0.1% to +0.1%). The re-grid fill costs about 112 core cycles per 6-pixel tile, set
  by its uop count (about 130, against about 470 for the microkernel), not by latency. A cheaper fill needs
  larger tiles, which change each tile's grid and so the outputs.
- **8 threads.** With all 8 P-cores busy on VNNI, most cores hold 5.0–5.13 GHz (a dependent `vpdpbusd` chain
  timed against the TSC), so the clock is not the limit. Per node (`qprofile.py` at 1 and 8 threads), the 143
  nodes sum to 14.11 ms and 2.68 ms: 5.3× against 8× ideal, 0.91 ms lost. Nodes over 0.1 ms scale 5.7–5.9×
  (0.50 ms lost); the 66 nodes between 0.02 and 0.1 ms scale 4.4× (0.36 ms); the 38 under 0.02 ms scale 1.9×
  (0.05 ms). The scheduler already deals static bands with stealing, so the loss is per-layer start-up and
  memory traffic spread over many small layers.
- **An int16 epilogue cannot be exact here.** A pixel's step can be 0.0011 while pre-activations reach about 100
  elsewhere in the layer, so no single 16-bit fixed-point format covers both without per-pixel rescaling, which
  costs what it would save.

## Round 13: new ideas from first principles

Four agents each took one part of the computation and looked for new mathematics: the network graph, the
activation number system, the epilogue and the multiply-add count. A fifth searched the prior art for what
survived. Three ideas survived; all three turned out to be **partly known**.

### Carry-sparse Winograd (exact and proven; marginal on YOLO26n)

`Barrier.lean` (round 5) proves that with 8-bit codes in an 8-bit multiplier operand, no algorithm whose operands
are affine in the codes can use fewer multiplications than direct convolution. This algorithm steps outside that
model on purpose:

- **The algorithm.** A 3×3 kernel is split into a 2×2 part (nested `F(2,2)` with points {0, 1, ∞}, 9 products), a
  vertical and a horizontal 2-tap part (`F(2,2)` per column or row, 6 + 6) and one tap (4): **25 products per 2×2
  output block and input channel instead of 36**. Every activation operand is a raw code or a same-channel
  difference of codes, never a sum; every sum of weights is computed offline. Stride 2 runs through the four
  input phases.
- **Differences into 8 bits.** A difference `t` of u8 codes needs 9–10 bits. It is fed as `(t + 128) mod 256` and
  repaired exactly with the carry `⌊(t + 128)/256⌋`, which is zero whenever `t` fits a signed byte. Weight sums
  outside int8 are split into an int8 part and static residual tiles. The operand map is not affine, so
  `Barrier.lean` does not apply: the algorithm is exact on every input but cheaper only when carries are rare.
- **Proofs** (`proofs/Proofs/Wino.lean`, 16 theorems, standard axioms only): the 25-product formula for any inputs
  (`core_exact`), its instances for stride-1 and stride-2 3×3 correlations and over channels, the carry split, the
  carry range, the class split into a u8 × s8 dot product plus residuals, carries and a bias, int32 exactness, and
  that the operand map is not affine.
- **Measured** (`research/kernels/wcs_bench.c`, real COCO codes and GPTQ weights, 1 thread, 40 interleaved
  repetitions): **exact on every output** of 6 runs.

  | Layer (YOLO26n) | Direct | Carry-sparse Winograd | Speed-up | Carries per (block, channel) |
  |---|---|---|---|---|
  | model.5, 128→128 stride 2, 80→40 | 767–773 µs | 690–700 µs | **1.10–1.11×** | 0.12–0.14 |
  | model.3, 64→64 stride 2, 160→80 | 802–807 µs | 858–894 µs | 0.90–0.93× | 0.22–0.28 |

  The class GEMMs do 69% of the direct multiply-adds and run at the VNNI peak. The 30% saving is then spent on
  the input transform (43 µs on model.5), residual weight tiles (51 µs), carries (34–39 µs) and the output
  transform (12–21 µs). model.3 has twice the (block, channel) pairs and twice the carry rate, so it loses.
- **Verdict for YOLO26n:** only stride-2 layers with 128 or more output channels gain, about 0.1–0.2 ms of 14 ms
  in all; not integrated for n.
- **Wider layers (YOLO26m), same bench extended to stride 1, exact on every output:**

  | Layer (YOLO26m) | Shape | Speed-up (warm) | From DRAM (L3 swept) | Carries per (block, channel) |
  |---|---|---|---|---|
  | model.5 | 512→512, stride 2, 80→40 | **1.23×** | 1.20× | 0.041 |
  | model.3 | 256→256, stride 2, 160→80 | **1.18×** | 1.16× | 0.125 |
  | model.23 cv2.0.0 (head box branch) | 256→64, stride 1, 80 | **1.17×** | 1.13× | 0.0066 |
  | model.6.m.0.m.0.cv1 | 128→128, stride 1, 40 | 1.14× | 1.06× | 0.046 |
  | model.1 | 64→128, stride 2, 320→160 | 1.04–1.06× | 1.00× | 0.128 |
  | model.4.m.0.m.0.cv1 | 64→64, stride 1, 80 | 1.04× | 0.97× | 0.045 |

  Wide layers gain because the class GEMMs dominate. At 512 channels they run at 88% of the VNNI peak because
  the Winograd tables (about 50 bytes per input-output channel pair, against 9 for direct) stream from L3.
  Sharing one pass over the tables between 4 groups of output blocks lifted model.5 from 1.15× to 1.23×.
- **Network estimate at 1 thread** (each 3×3 layer gets the measured speed-up of a shape no wider than itself):
  YOLO26m 5.8–8.8 ms of 128 ms (4.5–6.9%; the low end is realistic, since m's tables do not fit the 36 MB L3),
  YOLO26s 0.5–1.5 ms of 43.7 ms, YOLO26n 0.14 ms. The 2-D algorithm needs pairs of output rows to share one
  tile grid, which changes those layers' outputs slightly.
- **Engine body** (`research/qnative/runtime/q8_wino.h`, converter `research/qnative/wino_prep.py`): a drop-in
  alternative to the K×K int8 body that reuses the production epilogue and quantize-once flush. On 36 real
  YOLO26m/s layers its fp32 outputs, output codes and steps are bit-identical to direct convolution on the same
  2-row grid in all 541 checks (1 to 16 threads, batches of two, forced int32 fallbacks). A layer is selected
  only if a measured shape no wider than it gains at least 1.05× both warm and with L3 swept
  (`research/kernels/wcs_select.py`): 13 layers of m (5.5–7.0 ms saved at 1 thread) and 5 of s (0.7–1.1 ms).
  The 2-row grid changes 4.5–17.6% of those layers' output codes (by 1.0–1.5 codes on average).
- **In the network** (opt-in `--wino`; Winograd layers keep per-pixel codes, so it combines with `--rfw`): with
  the flag off, n, s and m are bit-identical to round 12. A check build that also runs the 2-row direct
  reference inside every Winograd layer found no mismatch in 65 (m) and 25 (s) layer runs on 5 inputs, and the
  outputs are identical at 1, 8 and 16 threads. The weights file grows from 19.9 to 43.3 MiB (m) and from 9.4 to
  14.9 MiB (s).

  | Same-session, interleaved | 1 thread | 8 threads | 16 threads | mAP50-95 |
  |---|---|---|---|---|
  | YOLO26m round 12 | 127.2–127.7 ms | 19.04–19.06 ms | 14.00–14.08 ms | 0.52439 |
  | YOLO26m `--rfw` | 126.6–127.6 ms | 19.41–19.63 ms | 14.06–14.18 ms | – |
  | YOLO26m `--wino` | **120.6–121.3 ms (−5.2%)** | 19.35–19.39 ms (+1.7%) | 14.81–14.87 ms (+5.5%) | **0.52441** |
  | YOLO26m `--wino --rfw` | 120.2–121.0 ms | 19.26–19.86 ms | 14.71–15.14 ms | – |
  | YOLO26s round 12 | 43.2–43.5 ms | 6.71–6.76 ms | 5.28–5.32 ms | 0.47690 |
  | YOLO26s `--rfw` | 42.8–42.9 ms | 6.73–6.95 ms | 5.26–5.42 ms | – |
  | YOLO26s `--wino` | 42.5–42.6 ms | 6.94–7.00 ms | 5.61–5.63 ms | **0.47647** |
  | YOLO26s `--wino --rfw` | **42.4 ms (−2.1%)** | 6.96–7.15 ms | 5.58–5.65 ms | – |

  The single-thread gain matches the estimate, and the mAP changes (+0.002 and −0.043 points) are within the
  spread of earlier int8 variants. **With 8 and 16 threads this first body lost.** At 8 threads m's Winograd
  layers took 6.94 ms against 6.85 ms direct; the 512→512 layer, 1.24× faster alone, was 3% slower.
- **Fixing the multi-thread loss.** The cause was memory latency, not L3 bandwidth as first assumed. A proxy in
  which every panel of a class reads one panel's weights (the same instructions, with the weights resident in
  L2) recovered the full single-thread advantage at 8 threads on every layer. The tables were stored
  class-major, so each pass jumped between 9 sections and the hardware prefetchers never got ahead. Three
  changes, none to the grid or the arithmetic:
  - the tables are stored in the order a pass reads them (the same tables, byte for byte, re-laid out);
  - the microkernel prefetches 16 KB ahead;
  - each thread has its own scratch buffer (a shared pool handed out buffers whose lines were still dirty in
    another core's L2).

  On m's 512→512 layer at 8 threads this takes 2.06 ms to 1.38 ms (direct 1.73 ms, L2-resident proxy 1.37 ms).
  At 8 threads m's 13 Winograd layers now take 5.53 ms against 6.40 ms direct (−13.6%), and every one is
  faster than direct. Larger tasks (one weight pass per thread) lost at 16 threads to E-core imbalance. The
  outputs are bit-identical to the first body (`bitexact.py`, 10/10 inputs each for m and s), check builds
  find no mismatch at 8 and 16 threads, and outputs do not depend on the thread count.

  | Same session, quiet-gated (`research/qbench_ab.py`); medians, paired change against round 12 | 1 thread | 8 threads | 16 threads | mAP50-95 |
  |---|---|---|---|---|
  | YOLO26m round 12 | 127.5 ms | 18.91 ms | 14.14 ms | 0.52439 |
  | YOLO26m `--rfw` | 127.4 ms (+0.1%) | 19.14 ms (+3.3%) | 14.15 ms (+0.7%) | – |
  | YOLO26m `--wino` | 120.3 ms (−5.6%) | 18.22 ms (−3.6%) | 14.07 ms (−0.4%) | 0.52441 |
  | **YOLO26m `--wino --rfw`** | **119.9 ms (−5.7%)** | **18.21 ms (−3.0%)** | **13.91 ms (−1.1%)** | **0.52460** |
  | YOLO26s round 12 | 43.0 ms | 6.65 ms | 5.32 ms | 0.47690 |
  | YOLO26s `--rfw` | 42.5 ms (−1.3%) | 6.72 ms (−0.8%) | 5.33 ms (−0.5%) | 0.47650 |
  | YOLO26s `--wino` | 42.1 ms (−2.1%) | 6.69 ms (0.0%) | 5.50 ms (+3.9%) | 0.47647 |
  | **YOLO26s `--wino --rfw`** | **41.7 ms (−3.0%)** | 6.69 ms (−0.1%) | 5.42 ms (+1.5%) | **0.47672** |

  Differences under about 1% are within run-to-run noise (s `--rfw` at 8 threads: medians +1.1%, paired
  −0.8%). **For YOLO26m, `--wino --rfw` is faster at every thread count**, with mAP +0.02 points against round
  12. For YOLO26s it is 3.0% faster at 1 thread, even at 8 and 1.5% slower at 16, where `--rfw` alone is even.
  At 16 threads s's Winograd layers are themselves neutral; the loss is spread over the other nodes (about
  100 µs, about 60 µs of it only when Winograd runs, plausibly its 5.5 MiB of extra table traffic in a working
  set close to the 36 MB L3). Switching to the 2-row direct body above 8 threads did not help: that body is
  7.5% slower than the per-layer direct tasks on these layers. The int16 carry matrices are 2.67× the size of
  the direct weights and 8 of their 12 masks fit in int8, so the tables could shrink by about a third; not done.
- **Timing on this machine.** A WSL `llama-server` on this machine bursts to 11–16 cores, which wrecks
  `qbench.py`'s 1.5-second blocks at 8 and 16 threads. `research/qbench_ab.py` runs all builds in one process,
  rotates their order every round, starts a round only once the other load stays below 1.5 cores, and keeps
  only rounds in which every block saw less than 2.5 cores of other load.

### Two levels of nesting (proven; projected below the kill line, not built)

- **The algorithm.** Nesting `F(2,2)` once more, over pairs of taps and pairs of outputs, computes four
  outputs of a 3-tap correlation from 8 products (12 direct, 10 with one level). Its tensor product gives a
  4×4 output block of a stride-1 3×3 correlation from 64 products (144 direct, 100 with one level), so the
  class GEMMs would do 44% of direct's multiply-adds instead of 69%. It cannot help at stride 2, whose input
  phases are 2-tap and 1-tap kernels.
- **Proofs** (`Wino.lean`, 8 more theorems, standard axioms only): `f43`, `wino64` and `wino64_stride1` (the
  8- and 64-product identities); `v64_range` and `hi_range8` (for `u8` codes the operands stay within ±2040
  and the carries within ±8, so the carry split and class-GEMM theorems above apply unchanged);
  `tensor_exact` (any exact 1-D scheme gives an exact 2-D scheme by tensor product); `f43b` and `wino64b`
  (a form with the same count and smaller operands).
- **Measured on real COCO codes** (`research/kernels/wcs4_stats.py`: 16 YOLO26m and 7 YOLO26s stride-1 layers
  with at least 64 channels):
  - Under the current operand rule (at most 4 codes per operand), the best scheme has 81 products per 4×4
    block, 0.84 of the current class-GEMM work. It carries 2.7× as often per output (0.044 against 0.016 per
    output and channel): only 1 of its 81 operands is a raw code, and 52 are differences at distance 2.
  - Allowing 8- or 16-code operands gives 67 or 64 products, with still more carries. Weight sums of up to
    9 taps need up to 7 residual pieces.
  - `F(2,3)` with points {0, ±1, ∞} is worse: its sum operand carries 2–42% of the time.
  - A 4-row tile grid is not the obstacle. Against the 2-row grid it changes 17% of output codes, almost all
    by one step, and adds about 2% rms error.
- **Projection** (cost model calibrated on the current algorithm's measured time split):
  - The 81-product scheme: 1.05–1.12× over the current algorithm on m's widest stride-1 layers, 1.07–1.08× at
    the central estimate, below the 1.10× kill line.
  - The 67-product scheme: 1.11–1.22×, worth about 0.6% of m at 1 thread. Its tables are 2.7× larger, so by
    the multi-thread results above it would likely lose at 8–16 threads.
  - Not built: more multiply-adds saved means more operands that are differences, and on these feature maps
    their carries cost about what the products save.

### Receptive-field row windows (RFW)

The re-grid 3×3 consumer (round 2) moves every receptive field of a 6-pixel tile onto one tile step, at about
112 core cycles per tile. RFW moves that work into the producer:

- **The layout.** For every input row and every consumer tile, the producer stores the pixels that the tile's
  kernel row reads (the 6 pixels plus a one-pixel halo each side at stride 1), coded on that window's own
  floor-pinned grid. Halo pixels are coded once per window they belong to (1.35–1.4× the bytes). The consumer
  reads windows directly, accumulates each kernel row exactly and combines the three rows with their own steps
  (split-K by kernel row). Kernel rows that fall entirely in padding are skipped and their floor terms removed
  from the bias.
- **Proofs** (`proofs/Proofs/Rfw.lean`, 7 theorems, standard axioms only): every window value and every padding
  column is coded within half its window's step, as a u8, with one rounding (`window_code_err`,
  `window_pad_code`); a window's step is never larger than the step of any receptive field that contains it,
  in particular the tile step (`window_le_tile`); so the consumer's error bound is `|sw|·Σ_r (D_w,r/2)·Σ|w|`
  (`rfw_kxk_error`), **at most half of the re-grid bound** (`rfw_tap_bound_half`).
- **Measured on one edge** (16→16 3×3 stride 1 at 80×80 with SiLU and residual, 4 COCO images, 1 thread,
  interleaved; `research/kernels/rfw_bench.c`, bit-exact against a numpy model): the producer is unchanged
  (+0.3–0.5 µs), the consumer drops from 91.4 to 75.3 µs, **−8.7% for the pair**. The consumer's RMS error
  against exact arithmetic is 0.75× the re-grid's (per-tap 0.00308, re-grid 0.00568, RFW 0.00427).
- **In the engine** (opt-in `--rfw`, `BuildOptions.q8_rfw`): 30 of YOLO26n's 64 quantize-once tensors are stored
  as windows, read with stride 1 (28) or 2 (2). The other 34 keep per-pixel codes because of their readers:
  read only by 1×1 convolutions (16), concatenations of several producers (14), read at two strides (2), or
  read by both 1×1 and 3×3 convolutions (2). Producers of every body type (stem, 1×1 on codes with one or two
  segments, 1×1 on fp32, 3×3) write windows through a 64-pixel ring buffer, and tasks split on whole output
  rows so that results do not depend on the thread count. The arena shrinks from 17.72 to 17.50 MB.
- **Checks:** with the flag off the build is bit-identical to round 12 (10/10 inputs). The RFW build gives
  identical outputs at 1, 8 and 16 threads, and 16 layers dumped from the network, covering every producer type
  and reader, match their numpy models bit for bit (`research/kernels/rfw_edges.py`).
- **Measured** (`yolo26n_q8gptq_r13rfw`, same-session interleaved runs against round 12):

  | | 1 thread | 8 threads | 16 threads | mAP50-95 |
  |---|---|---|---|---|
  | round 12 | 13.80–14.00 ms | 2.14–2.15 ms | 1.81 ms | 0.40191 |
  | round 13, RFW | **13.51–13.57 ms** | 2.13–2.14 ms | **1.78 ms** | 0.40178 |

  The per-node profile agrees at 1 thread (13.906 → 13.536 ms, −0.37 ms): the 3×3 readers gain 361 µs (the
  two at 160×160 72 µs each), and a few producers lose up to 21 µs (the stem). At 8 threads the gain is within
  noise. The mAP difference (−0.00013) is within the spread of earlier int8 variants. The machine was quieter
  than during round 12's measurements (round 12 then: 14.03–14.10 / 2.36–2.51 / 1.96–1.99 ms), so only the
  same-session numbers above should be compared.
- **Why the first network build gained nothing:** the window flush must be compiled inside each layer's own task
  (through the shared dispatch it ran 15% slower), producers must keep a small ring of fp32 pixels rather than
  whole rows (40–80 KB rows cost the stem about 50 µs), and the flush must write 2–4 window slots per 32-byte
  store with a fast path for windows inside the image.

### Letterbox band reuse (`--band`)

A letterboxed COCO image has rows of constant padding (114). Every layer's output rows whose receptive field
lies inside that band equal the same rows of an all-114 reference image, so they can be copied instead of
computed, exactly. It gains nothing on the square benchmark input, so it is measured on real COCO images.

- **Detection.** At the start of every run the engine counts the input rows, from the top and from the
  bottom, that equal the pad value bit for bit in all three channels (float32(114)/255 = `0x3EE4E4E5`, what
  the validator's `uint8.float().div_(255)` produces). An input whose first and last rows are not padding
  costs two row compares.
- **What skips.** Every int8 convolution whose inputs are the image or other skipping convolutions: all
  convolutions of model.0–8 and SPPF's cv1 in n and s (32 layers, 51–53% of the multiply-adds), 42 layers in m
  (57%). Each computes only its output rows `[T, H − B)`, with `T` and `B` from its inputs by `rows_top` and
  `rows_bottom`; Winograd layers round to whole row pairs (`dependsOn_shared`). SPPF's pools, C2PSA and
  everything after it run in full.
- **Reference rows.** On the first banded input the engine runs once on an all-pad image and keeps every row
  of every skipping layer's output (fp32 rows, codes and steps, or row windows), storing identical rows once:
  2.18 MiB for n (697 distinct rows of 4,880), 3.68 MiB for s, 7.37 MiB for m. This first call costs about
  19 ms extra for n and 75 ms for m. After each skipping layer, the engine copies in only the reference rows
  that a later layer reads but that were not computed: on average 546 KiB per image for n, 1.8 MiB for m.
- **Checks.** With `--band` off, the compiled code and data are identical to the builds without the flag.
  With it on, the outputs are bit-identical to the same build without it on 220 inputs for n (200 COCO
  images, 2 random inputs and 18 synthetic band patterns, among them a band row one float step off the pad
  value) and 120 for s and m, at 1, 8 and 16 threads. Over the full COCO evaluation (5,000 letterboxed images)
  the prediction files of all four band builds are byte-identical to those of the builds without it, so the
  mAP values are unchanged (n 0.40178, s 0.47650, s with Winograd 0.47672, m 0.52460). Test builds that make
  the plan one row too aggressive, or that skip the copies, change the outputs in every applicable case, so
  the checks do catch an off-by-one row.
- **Measured** (`research/band_bench.py`: builds interleaved in one process, quiet-gated like `qbench_ab.py`;
  100 letterboxed COCO val images, per image the minimum over its passes, then the mean):

  | Change with `--band` | 1 thread | 8 threads | 16 threads |
  |---|---|---|---|
  | YOLO26n (`--attn 1 --rfw`) | **13.53 → 12.54 ms (−7.3%)** | 2.26 → 2.14 ms (−5.5%) | 1.91 → 1.85 ms (−2.9%) |
  | YOLO26n, landscape images only (75 of 100) | −1.32 ms (−9.8%) | −0.13 ms (−5.7%) | −0.09 ms (−4.8%) |
  | YOLO26s (`--attn 1 --rfw`) | 42.57 → 39.68 ms (−6.8%) | 7.01 → 6.43 ms (−8.2%) | 5.35 → 5.18 ms (−3.1%) |
  | YOLO26s (`--attn 1 --wino --rfw`) | 41.75 → 39.34 ms (−5.8%) | 6.74 → 6.48 ms (−3.9%) | 5.49 → 5.23 ms (−4.8%) |
  | YOLO26m (`--attn 1 --wino --rfw`) | 119.5 → 112.5 ms (−5.9%) | 18.77 → 17.69 ms (−5.8%) | 14.05 → 13.42 ms (−4.5%) |

  Portrait and square images neither gain nor lose (column bands were not built; their estimated gain is
  1.3% of n's multiply-adds). The saved time matches the share of multiply-adds skipped (n 7.1%, s 7.2%, m
  6.7%). The 8-thread figures for n and s are inflated by single slow samples of the build without `--band`
  on images that have no bands; from the landscape gain, n saves about 0.095 ms (−4.2%) and s about 0.41 ms
  (−5.9%) at 8 threads. m's figures carry about ±0.3 ms of offset between processes. A second, independent
  run on n (same harness and images, later session): 13.54 → 12.53 ms (−7.4%) at 1 thread, 2.18 → 2.09 ms
  (−4.4%) at 8 and 1.85 → 1.78 ms (−3.7%) at 16; landscape images −9.9%, −5.9% and −5.6%.

- **Proofs** (`proofs/Proofs/Band.lean`, 16 theorems, standard axioms only; elementary): a layer *depends on*
  `R` if its output at `q` is determined by its inputs at `R q`. Receptive fields compose by union through
  stacked layers and two-input layers (`DependsOn.comp`, `DependsOn.comb₂`); outputs that share a grid, such
  as a 6-pixel tile or a Winograd row pair, depend on everything that sets the grid (`dependsOn_shared`); an
  input that agrees with the reference on a band gives the reference's output wherever the receptive field
  lies in the band (`band_reuse`). `rows_comp`, `rows_top` and `rows_bottom` are the row arithmetic of
  stacked K-tap, stride-s layers.
- **The deployed row plan, proven.** The engine decides which rows to skip with four small C functions in
  `q8_band.h` that count rows with integer division. `Band.lean` transcribes them and proves that their counts
  are exactly the rows the theorems allow: `topC_spec` and `botC_spec` (skipped top and bottom rows read only
  band rows), `gtop_spec` and `gbot_spec` (rounding to row pairs that share a grid), `read_spec` (the recorded
  read range covers every row a computed row reads), and `top_reuse` / `bottom_reuse` (every skipped row has
  the reference's value). The transcription is checked by running both versions on the same 211,320 argument
  combinations (all strides 1–3, kernels 1–7, paddings 0–3, bands and heights up to 40/50/60 rows), with the C
  functions copied verbatim from the header: the outputs are identical line for line
  (`research/kernels/band_rowplan_check.c`, `BandRowPlanEval.lean`).

### Prior art

| Idea | Closest prior work | What it does not cover |
|---|---|---|
| Carry-sparse Winograd | oneDNN's AVX-512 u8s8s32 Winograd (byte-wrapped transform, +128 shift, static bias; lossy pre-scaling, no carry list); RNS-Winograd (ECCV 2020); fast FIR (Cheng & Parhi, TCAS-I 2020); stride-2 phase decomposition (Huang, ICFPT 2021) | the exact combination: difference-only operands, carry lists and residual weight tiles on u8 × s8 dot products |
| RFW | VS-Quant; NVIDIA US12045307B2; MicroQonv (arXiv:2609.28358); AMD WO2025250327A1 | grouping scales by receptive-field row with halo duplication |
| Band reuse | Krypton (SIGMOD 2019); SIGE (NeurIPS 2022) | the letterbox-specific all-fill base image |

The critic rated each as partly known, with 60–70% confidence that the specific combination is unpublished and a
real risk that it would be judged an obvious combination.

### Negative results

- **Certified head pruning.** Score bounds proven per anchor pruned only 0.2% of the anchors, at 20% of the
  layer's cost.
- **Zeroing idioms before permutes.** LLVM puts a `vxorps`/`vpxor` before 1,223 of the 2,581 permutes in the
  round-12 build, to break a false dependency. A microbenchmark shows `vpermd`, `vpermps` and `vpermilps` have
  no such dependency on this core. Removing the idioms (`-Xclang -target-feature -Xclang -false-deps-perm`) gave
  bit-identical outputs and no speed-up (14.00–14.09 ms against 13.99–14.08 ms).
- **GCE-1 is not monotone** (`research/kernels/gce_mono.c`, all fp32 inputs): 94.3 M non-negative inputs fall
  below the running maximum (at most 5.8e-5 below, at a segment join), and GCE(z) > 0 for 933 M inputs with
  z ≤ 0 (at most 9.2e-6). A pixel's grid can therefore not be set exactly from its pre-activation maximum; it
  would need a slack of up to 0.053 code steps.
- **The epilogue** is close to its arithmetic floor; the ideas found there were worth an estimated 0.4–0.6 ms
  under a port-slot model that the zeroing-idiom test did not bear out.
- **Grids shared by two rows of tiles** raise the tile step by 4.2% on average, so they change the outputs.

## Round 14: where the multi-thread time goes, and finer tasks

Round 14 measured, thread by thread, where YOLO26n loses time at 8 and 16 threads. The answer was the last task
of each layer, so the task counts went up. Outputs are bit-identical and one thread runs the same code path.

### Measuring it

- **Region trace** (`-DPT2N_REGION_TRACE`, diagnostics only; `research/qtrace.py`). For every `pt2n_parallel`
  call of a run it records the caller's publish and join times and, per thread: when the thread saw the job,
  its first task start, its last task end, its busy time, its task count and its CPU. In trace builds the code
  generator labels every region with its node. Default builds compile without any of it.
- **Round 13 build (`--attn 1 --rfw --band`), letterboxed COCO images, medians over 150–200 runs:**

  | | 8 threads (P-cores) | 16 threads (all cores) |
  |---|---|---|
  | Run time | 2.10 ms | 1.79 ms |
  | Task work divided by the thread count | 1.74 ms | 1.28–1.30 ms |
  | Idle inside the 128 parallel regions | 0.29 ms | 0.40 ms |
  | — start-up (first task after the publish) | 0.04 ms | 0.05 ms |
  | — **tail (last finisher minus the mean finisher)** | **0.20 ms** | **0.29 ms** |
  | — join | 0.02 ms | 0.02 ms |
  | Serial code between regions | 0.04 ms | 0.04–0.05 ms |

  - Start-up costs about 0.35 µs per region and join about 0.13 µs. A barrier-free schedule could save at most
    those, about 0.06 ms; the tail is three times larger.
  - Tasks run 11% slower at 8 threads than at 1 (13.9 thread-ms of task time against 12.5 ms): lower all-core
    clocks and shared memory, which no scheduler removes.
  - At 16 threads the efficiency cores do 53–57% of the task time.
- **Why the tail:** the int8 planners aimed for about 4 tasks per thread, and several layers got fewer. The
  row-window producers split by whole rows (an 80-row layer gets 27 tasks at 8 threads, a 20-row layer 20), the
  image quantization had one task per thread, depthwise tasks needed at least 120k multiply-adds (3 tasks on a
  20×20 layer), and the elementwise, pooling and head planners also aimed for 4 per thread. The last task of a
  layer, often on an efficiency core, then finished several microseconds after the others.

### What changed

- **Finer tasks, multi-thread runs only** (defaults in `q8_kernels.h` and `pt2n_runtime.h`):
  - `Q8_TPT_MULT` 16: the int8 conv, Winograd, row-window and attention planners aim for 16 tasks per thread.
  - `Q8_IMG_TPT` 4: image-quantization tasks per thread.
  - `Q8_DW_MIN_WORK` 30000: minimum multiply-adds per depthwise task.
  - `PT2N_NTASKS_SCALE` 4: the generic planner's per-thread cap.
  - `-DQ8_TPT_MULT=4 -DQ8_IMG_TPT=1 -DQ8_DW_MIN_WORK=120000 -DPT2N_NTASKS_SCALE=1` restores round 13. With one
    thread every planner makes the same tasks as before.
- **Exactness:** which thread runs a task, and how a layer is cut into tasks, never changes a result. The builds
  are bit-identical to round 13 on 10 inputs at 1, 7, 8 and 16 threads for n, and at 16 threads for s and m. On
  full COCO val2017 (6 threads) the `predictions.json` files of n, s and m are byte-identical to round 13's on all
  5,000 images: mAP50-95 n 0.40178, s 0.47672, m 0.52460.

### Measurements

- **YOLO26n on 100 letterboxed COCO val images** (`research/band_bench.py`, per image the minimum over 5 passes,
  then the mean; 3 passes at 1 thread):

  | | 1 thread | 8 threads | 16 threads |
  |---|---|---|---|
  | Round 13 (`_r13b`) | 12.545 ms | 2.086 ms | 1.782 ms |
  | **Round 14 (`_r14f`)** | **12.563 ms** (+0.1%, noise) | **2.000 ms** (−4.1%) | **1.676 ms** (−5.9%) |
  | Against torch.compile (78.2 / 33.3 / 17.5 ms) | 6.2× | **16.7×** | **10.4×** |

- **Noise input, quiet-gated, medians** (`research/qbench_ab.py`):

  | | 8 threads | 16 threads |
  |---|---|---|
  | YOLO26n | 2.14 → 2.05 ms (−4.2%) | 1.81 → 1.67 ms (−7.8%) |
  | YOLO26s (`--attn 1 --wino --rfw --band`) | 6.80 → 6.49 ms (−4.6%) | 5.52 → 5.16 ms (−6.5%) |
  | YOLO26m (`--attn 1 --wino --rfw --band`) | 18.30 → 18.11 ms (−1.0%) | 14.23 → 13.51 ms (−5.1%) |

- **Tasks per thread, YOLO26n** (int8 planners only, other settings as round 13): 4 / 8 / 16 gave 2.13 / 2.09 /
  2.07 ms at 8 threads and 1.78 / 1.69 / 1.67 ms at 16. With all four settings, 32 per thread was no better
  than 16 (2.06 against 2.05 ms; 1.68 against 1.67 ms).
- **YOLO26n at 1 thread** on noise input: 13.66 (round 13), 13.61 (round-14 runtime with the round-13
  settings) and 13.70 ms (round 14). The single-thread path does the same work; the spread is noise and code
  layout.

### Equal shares per thread (`Q8_TBAL`, default)

With finer tasks the 8-thread trace still showed 0.12 ms of tails. Part of it came from task counts that do not
divide by the thread count (an 80×80 layer got 114 tasks: two threads ran one more), and from the last task of
each layer being short.

- **What changed:** task k of n covers units [L + kS/n, L + (k+1)S/n) of the layer's span S (tiles, rows, or tile
  pairs for Winograd), so shares differ by at most one unit, and the planners raise n to the next multiple of the
  thread count when the layer has that many units. This applies to the int8 convs (all bodies, row windows), the
  image pre-pass, the int8 attention GEMMs and the Winograd layers.
- **Only when the threads fit on the fastest cores:** equal shares help only if every thread runs at the same
  speed. At pool start-up the runtime counts the logical CPUs of the highest `EfficiencyClass` that the process may
  run on (`pt2n_fast_cpus`: 8 here, all of them on a CPU with one core type). With more threads than that, the
  planners keep the previous split. `-DQ8_TBAL=0` turns equal shares off entirely.
- **Measured, YOLO26n** (`band_bench.py`, 100 letterboxed COCO images, quiet rounds). `band_bench.py` turned out
  to favour one position at 24 threads by 1–2%, so each comparison ran in both orders:

  | Equal shares against the previous split | 8 threads | 16 threads | 24 threads |
  |---|---|---|---|
  | Applied at every thread count (`_r14q`) | −0.7%, −0.8% | −0.7%, +0.3% | +1.9%, −0.5% |
  | Only up to the fast-core count (`_r14r`, default) | −0.6%, −0.9% | previous split | previous split |

  So: about −0.75% at 8 threads (1.99–2.00 → 1.98–1.99 ms), and nothing at 16 or 24. At 1 thread the split is
  unchanged (12.544 vs 12.534 ms). The 8-thread trace (`qtrace.py`): tail 0.119 → 0.103 ms. YOLO26s at 8 threads
  (`qbench_ab.py`, noise, medians, one order): 6.53 → 6.42 ms; YOLO26m 17.84 → 17.79 ms.
- **Rounding down was worse:** making n a multiple of T by lowering it gave fewer, larger tasks. At 16 threads the
  tail grew from 0.204 to 0.262 ms.
- **Exactness:** every unit is still computed once by the same code. `research/band_check.py` finds YOLO26n
  bit-identical to the no-band build on 60 inputs at 1, 4, 8, 9, 16 and 24 threads; s and m are bit-identical to
  `_r14f` on 12 inputs at 8 and 16 threads. On full COCO val2017 at 6 threads, where equal shares are active, the
  `_r14r` predictions files are byte-identical to round 13's for n, s and m (mAP50-95 0.40178, 0.47672, 0.52460).
- **Proofs** (`proofs/Proofs/Sched.lean`, 7 theorems, standard axioms only; elementary): the task bounds
  `kS/n` rise from 0 to S, every unit lies in exactly one task (`unique_task`), a task holds ⌊S/n⌋ or ⌊S/n⌋ + 1
  units (`share_len`), and with n = mT tasks thread i's home band covers units [iS/T, (i+1)S/T), so every thread
  starts with ⌊S/T⌋ or ⌊S/T⌋ + 1 units whatever m (`band_lo`, `band_len`).
- **All 24 cores:** with every core in use YOLO26n takes 1.49–1.56 ms on the letterboxed images (20 threads:
  1.57 ms), against 1.68 ms at 16 threads. The 16-thread column stays the comparison, because torch.compile was
  measured at 16 threads.

### Tried and rejected: scheduling for the hybrid cores

`-DPT2N_HYBRID=1` (opt-in, exact) detects efficiency cores (`GetLogicalProcessorInformationEx`, the lower
`EfficiencyClass`, and `GetCurrentProcessorNumber` per job). A worker on an efficiency core leaves the last task of
its band to the others and steals one task at a time, only from bands with at least 3 tasks left. With
`PT2N_E_WEIGHT=2` it also gets a half-size home band. The calling thread never leaves a task, so every task runs.
At 16 threads both variants were slower than finer tasks alone: 1.69 ms with equal bands and 1.74 ms with half
bands, against 1.66 ms.

### What is left at 16 threads

With the new defaults YOLO26n still spends 0.31 ms idle inside regions at 16 threads:
- 0.23 ms in the 105 conv regions, as tails of 2–4 µs each;
- 17 µs in the serial anchor top-k (8400 → 1000);
- 16 µs in the attention matmuls.

Only overlapping consecutive layers would remove most of the per-layer tails: a task of the next layer could start
as soon as the rows it reads are written. That schedule is not built. Its ceiling, replayed from the traces
(`dataflow_bound.py` in the session scratchpad: every thread keeps its measured work per region; letterboxed COCO
images, medians of 100 runs):

| | traced span | no barriers at all | thread i waits only for threads i−1, i, i+1 |
|---|---|---|---|
| 8 threads (equal shares) | 2.003 ms | 1.824 ms (−8.9%) | 1.927 ms (−3.8%) |
| 16 threads | 2.029 ms | 1.707 ms (−15.8%) | 1.880 ms (−7.3%) |

The neighbour-only column is the realistic one for row bands of 3×3 layers. It keeps each region's start-up
latency, and it ignores the layers whose readers need every row (attention, the head's top-k), which would keep
their barriers. So a dataflow executor would likely gain 3–4% at 8 threads and 5–7% at 16, at the cost of a new
runtime protocol and per-layer dependency maps. It has not been built.

Portrait images are the other remaining gap. Band reuse skips padding rows, which only landscape images have. On the
same 100 images at 1 thread, the 75 landscape images take 12.21 ms on average and the 22 portrait images
13.55 ms. Skipping padding columns as well would bring the portrait images close to the landscape ones: about
−0.23 ms (−1.8%) on the mix. That needs column ranges in every int8 conv body and is not built; round 15 gets
the same effect with a transposed twin of the network instead.

### Band reuse: the reference rows are now captured at load time

Round 13 ran the all-padding reference image on the first letterboxed input, which made that one call slow. A
`--band` build now runs it inside `pt2n_init` (`pt2n_band_prepare` in `band.py`, also exported). The capture run
returns before anything is written to the outputs, so it is passed no output buffer. YOLO26n, each number the
median of 7 fresh processes, measured from DLL load:

| | init, 1 thread | first image, 1 thread | init, 8 threads | first image, 8 threads |
|---|---|---|---|---|
| capture on the first letterboxed input (`_r14f`) | 0.7 ms | 30.1 ms | 0.9 ms | 14.1 ms |
| **capture at load time (`_r14p`)** | 17.5 ms | **13.3 ms** | 10.9 ms | **3.6 ms** |

From the second image on the two builds run the same code. `research/band_check.py` finds `_r14p` and `_r14f`
bit-identical to the no-band build on 80 inputs at 1, 8 and 16 threads: 60 COCO images, two random inputs and
16 edge cases, with the bands detected correctly on every input.

**Novelty:** none. Choosing the task granularity is standard practice. The trace is a measurement tool.

## Round 15: a transposed twin for portrait images

After round 14, portrait photos took 13.55 ms at 1 thread against 12.21 ms for landscape ones. Band reuse skips
padding rows, and a portrait photo letterboxed into the square input has its padding in columns. Instead of adding
column ranges to every conv body, the converter now also builds a second network, the *transposed twin*
(`qbuild --transpose`, `research/qnative/orient.py`):

- every spatial kernel is transposed, K_T[o, i, a, b] = K[o, i, b, a]. The int8 codes are the original's,
  transposed, with the same per-channel scales: no new quantization;
- the output channels (l, t, r, b) of the three box regression convs are permuted to (t, l, b, r).

All of YOLO26's spatial operators are square: 3×3 and 1×1 convs with equal strides and paddings, a 5×5 max pool,
×2 nearest upsampling. Its attention mixes all 400 tokens of the 20×20 map. So the twin, run on the transposed
image, computes the original network's output transposed, exactly in real arithmetic. Its boxes come out with x
and y exchanged, and the harness swaps them back. The transposed image has its padding in rows, which band reuse
skips. The harness writes a portrait input transposed into the input buffer, untimed, as it copies every input; a
pipeline's preprocessing can do the same in its HWC → CHW copy at no extra cost.

**Checks**
- **fp32 PyTorch:** on 8 portrait COCO images, the original and the twin on the transposed image (boxes swapped
  back) agree to 3e-4 px on every detection above 0.05, which is fp32 rounding. This checks the transform itself.
- **int8:** the twin is not bit-identical to the original on the same image. Its re-grid tiles, row windows and
  Winograd row pairs group pixels along the other axis, and its fp32 sums run in a different order. On those 8
  images the int8 twin differs from the int8 original about as much as either differs from fp32: borderline
  detections near the 0.25 threshold come and go.
- **Full COCO val2017** (6 threads; portrait inputs, by `orient.is_portrait`, run on the twin: 1,226 of 5,000).
  mAP50-95 is n 0.40176 (round 14: 0.40178), s 0.47649 (0.47672) and m 0.52437 (0.52460).

**Measurements:** `research/band_bench.py --twin`, 100 letterboxed COCO images, quiet rounds, per image the
minimum over its passes. Build B is a copy of the round-14 DLL that hands portrait images to the twin. Both builds
run each chunk's images in the same order: the other images, a 10 ms pause, then the portrait ones. The pause lets
the idle DLL's thread pool stop spinning.

| | 1 thread | 8 threads | 16 threads |
|---|---|---|---|
| n, portrait (22 images) | 13.50 → 12.43 ms (−7.9%) | 2.097 → 1.992 ms (−5.0%) | 1.726 → 1.664 ms (−3.6%) |
| n, all 100 | 12.51 → 12.27 ms (−1.9%) | 1.990 → 1.964 ms (−1.3%) | 1.674 → 1.643 ms (−1.9%) |
| n, landscape images (identical code: the noise control) | −0.1% | −0.3% | −1.4% |
| s, portrait | 41.65 → 38.55 ms (−7.4%) | 6.42 → 6.06 ms (−5.7%) | – |
| s, all 100 | 38.91 → 38.19 ms (−1.8%) | 6.09 → 6.02 ms (−1.1%) | – |
| m, portrait | 119.2 → 110.4 ms (−7.4%) | 17.80 → 16.72 ms (−6.0%) | – |
| m, all 100 | 111.8 → 109.6 ms (−1.9%) | 16.90 → 16.61 ms (−1.7%) | – |

- On the twin, a portrait image runs as fast as a landscape image with as many padding rows: 12.43 ms against
  12.43 ms for the landscape images with 120–199 padding rows (n, 1 thread).
- At 16 threads the noise control is not clean. It moved −1.4% in this run, and +2.6% and −3.8% in two earlier
  runs, when another process on the machine burst to 16–33 cores. Net of the control, the twin gives about −0.5%
  on the mix at 16 threads.
- The n 1-thread run predates the matched order: build A ran the images interleaved. Its control was −0.1%.

**Costs**
- A second set of weights: the n, s and m twins are 4.7, 17.4 and 45.9 MiB DLLs.
- In the table above the twin is a second DLL with its own thread pool, and each chunk's images run grouped by
  orientation with a pause between the groups. That leaves out what a mixed stream pays at each switch; the next
  part measures it.

### One library with both weight sets (`qbuild --twin`)

The twin's generated C is identical to the original's apart from the build name: every weight-derived value is
in the embedded weights blob, at the same offsets. So `qbuild --twin <twin dir>` builds the original model with
the twin's blob embedded as a second weight set (`-DPT2N_TWIN_PATH`). It checks that the two generated sources and
blob sizes match. `pt2n_select(k)` chooses the set before a run: it swaps the weights pointer and the band
reference store, since the twin captures its own reference rows at load time. Builds without the flag compile as
before. YOLO26n: `_r15c`, 7.2 MiB.

- **Exact:** set 0 is bit-identical to `_r14r` and set 1 to the separate twin, on 60 COCO images and 2 random
  inputs, at 1, 8 and 16 threads, with the sets alternating image by image (scratchpad `twin_sel_check.py`).
- **Set 0 alone costs nothing:** `_r15c` against `_r14r` with set 0 only is −0.3% at 1 and 8 threads (noise).
- **A mixed stream:** `band_bench.py --select`, the 100 images in their own order, `pt2n_select` timed with each
  run, one pool:

| YOLO26n | 1 thread | 8 threads |
|---|---|---|
| all 100 | 12.48 → 12.30 ms (−1.5%) | 1.979 → 1.980 ms (+0.0%) |
| portrait (22) | 13.48 → 12.39 ms (−8.1%) | 2.088 → 2.041 ms (−2.3%) |
| landscape (75): set 0, as round 14 | 12.15 → 12.22 ms (+0.5%) | 1.943 → 1.954 ms (+0.6%) |

Each switch between weight sets finds the other set's 2.6 MiB of weights cold in the caches. At 1 thread the
skipped rows still win, by 1.5% on the mix. At 8 threads a whole inference takes 2 ms, and reloading the weights
into eight cores' caches costs about what the skipped rows save. So the twin is for single-thread use, or for
batches sorted by orientation: grouped, the portrait images gained 5% at 8 threads (table above).

**Proofs** (`proofs/Proofs/Twin.lean`, 14 theorems, standard axioms only; elementary): a convolution with the
transposed kernel on the transposed input gives the transposed output (`conv_twin`); per-pixel maps, which include
the activations and the per-pixel grids and codes, two-input joins, nearest upsampling and max pooling commute with
the transpose (`pix_twin`, `pix₂_twin`, `up_twin`, `maxpool_twin`, with `sup'_swap`). Softmax attention is
equivariant under any permutation of its tokens (`attn_perm`, `attnQK_perm`), and the transpose of the token grid
is one (`grid_transpose`). Layers that commute compose (`Commutes.comp`, `Commutes.pair`). The twin's anchors and
permuted distances decode to the original boxes with x and y exchanged (`decode_twin`), and its detections are, as
a multiset, the original's with x and y exchanged (`detections_twin`). The top-k therefore chooses among the same
scores; only the order among equal scores can differ.

**Novelty:** none. That a convolution commutes with transposing both the input and the kernels is a known symmetry
(flip and rotation test-time augmentation, group-equivariant networks). Here it only moves the padding onto the axis
that band reuse already handles.

## Round 16: carry-sparse Winograd on YOLO26n (negative)

The Winograd body (round 13) runs on s and m only, because its shape rule admits measured shape classes and n's were
never measured. Measured now in the network: `QNATIVE_WINO_ALL=1` (research only, `q8plan.plan_wino`) puts every
3×3 layer the body supports on Winograd, and per-layer profiles at 1 thread compare it with the same build without.

- **All eligible layers:** the network is 2% slower. The largest layer, n239 (stride 2, 64→64 at 80×80), gets 17%
  slower; seven small stride-1 layers get 11–38% slower.
- **Five layers win** (6–10%): silu_11, silu_21, silu_53 and silu_63 (stride 2, 64–128 channels) and silu_65
  (128→64 at 20×20), 0.15 ms together in the profile.
- **Those five only** (`QNATIVE_WINO_ONLY=...`, build `_r16w5`, 8.3 MiB), against `_r14r` on 100 letterboxed COCO
  images: −0.3% at 1 thread (12.50 → 12.46 ms) and **+1.7% at 8 threads** (1.981 → 2.016 ms). Band reuse already
  skips the padding rows of these layers, and at 8 threads the larger tables cost more than the products saved.

Not adopted; the n builds stay direct. Its outputs would differ slightly too (the Winograd layers use 2-row grids),
so no mAP run was needed.

### Two more doors checked and closed

`Barrier.lean` leaves three ways past the 8-bit exactness barrier for 1×1 layers: non-affine operands
(number-theoretic transforms, estimated unprofitable in round 13), int16 arithmetic (prior art, and not exact for
F(4×4, 3×3) without splitting), and weight-specific structure. Round 16 tested the third, plus an exact relative of
it:

- **Exact folding of constant channels:** a post-SiLU channel that is constant up to rounding could be folded into its
  consumers' bias, with no products and no outputs. Over 48 letterboxed COCO images, **0 of 6,424 channels** in the 81
  SiLU convs vary by less than 2 code steps (`research/extra/dead_channels.py`). YOLO26n has no dead channels.
- **4:8 structured sparsity:** if each output channel kept 4 of every 8 consecutive input weights, one VNNI
  instruction could cover 8 inputs instead of 4. A per-lane `vpshufb` would pick each channel's 4 activations, on the
  two shuffle ports that the epilogue leaves idle (measured: `vpermps`, `vpermilps`, `vpshufb` and `vaddps` share two
  ports at 2 per cycle, separate from the two VNNI/FMA ports). That would halve the products of every pruned layer.
  But YOLO26n does not survive the pruning without retraining. Full COCO val, fp32, magnitude 4:8
  (`research/extra/prune48.py`): every eligible layer (49% of the products) gives **mAP 0.0004**. Only the 38 layers with at
  least 128 input channels (22% of the products) gives **0.082**, against 0.403. Error-compensated pruning
  (OBS/SparseGPT style) recovers part of such losses, but not a 0.32-point gap without retraining, and N:M sparse
  training is prior art.

So within training-free conversion the remaining speed is in known engineering of a few percent. The exact
arithmetic is at this CPU's floor for this network.

## Round 16: stronger torch baselines

The torch.compile row of earlier rounds was fp32 without weight freezing, and torch's int8 path was never run.
Both are measured here in the same WSL environment (Ubuntu 24.04, torch 2.15.0+cpu, its conda env `~/tcenv`),
YOLO26n with the same end2end head, one letterboxed COCO image, `torch.set_num_threads(T)`, 15 warm-up runs, then
the fastest and the median of 30 runs (`research/eval/tc_int8.py`, run through `research/eval/run_tc.sh`).

| | 1 thread | 8 threads | 16 threads | mAP50-95 |
|---|---|---|---|---|
| torch.compile fp32, `freezing=True` | 57.2 (58.4) ms | 16.5 (18.9) ms | 15.6 (17.1) ms | 0.4028 |
| torch int8 (PT2E) + torch.compile | 25.8 (27.3) ms | 8.04 (9.87) ms | 8.28 (9.16) ms | 0.39016 |
| torch int8 (PT2E) + AOTInductor | 24.8 (26.2) ms | 5.97 (7.17) ms | 7.00 (7.76) ms | same model |
| FPQ int8 (this work), mean over 100 letterboxed images | 12.30 ms | 1.98 ms | 1.67 ms | 0.40176 |

The int8 model is torchao 0.18's PT2E flow with `X86InductorQuantizer` and its default config: static per-tensor
u8 activations and per-channel s8 weights, calibrated on 64 COCO val images, lowered by Inductor to oneDNN int8
convolutions. Getting it through torch 2.15 took four workarounds, none of which changes the arithmetic:

- Inductor's C++ backend needs `~/tcenv/bin` (the env's own g++) on `PATH`.
- Ultralytics gives every Conv the same `nn.SiLU` instance, so the quantizer saw one SiLU "partition" with dozens of
  outputs and refused it. A private SiLU per Conv fixes that.
- `make_anchors` calls `.item()` on the strides, which torch.export turns into an unbacked symbol that Dynamo and
  Inductor then fail on. One eager forward pass caches the anchors first.
- Inductor's in-place conv + add fusion asserts on YOLO's residual adds ("QConv Binary Inplace Fusion requires accum
  is not an alias or mutation"), under both torch.compile and AOTInductor. The conv + add annotations are off
  (`TC_NO_BINARY=1`); every conv is still int8.

For the mAP run the validator needs torchvision, and tcenv's torchvision 0.29 does not load under torch 2.15 (no
matching wheel exists), so `tc_int8.py` stubs it. The end2end output needs no NMS. The labels are copied to
`~/coco_wsl` so the Windows label cache is not touched.

Result: FPQ int8 is **2.0× / 3.0× / 4.2× faster than torch's best int8** at 1 / 8 / 16 threads, with **1.16 points
more mAP**, and **4.7× / 8.3× / 9.3× faster than fp32 torch.compile**. Note also that torch int8 gets slower from 8
to 16 threads.

```bash
# in WSL; torchao (and nothing else) goes to a separate folder, tcenv is unchanged
~/tcenv/bin/python -m pip install --no-deps --target ~/tcq_extra torchao
bash research/eval/run_tc.sh -- --mode fp32 --threads 1,8,16 --runs 30
bash research/eval/run_tc.sh TC_AOTI=1 TC_NO_BINARY=1 -- --mode int8 --threads 1,8,16 --runs 30
bash research/eval/run_tc.sh TC_NO_BINARY=1 -- --mode int8 --threads 1,8,16 --runs 30 --map
```

## Round 17: literature first, then the gaps

This round worked the other way round. Six agents each read the 2019–2026 literature through one lens (certified
conversion, exact fast algorithms, accuracy without training, the epilogue, task-level work elimination, provable
optimality) and proposed ideas only where they found the literature silent. Two adversarial reviewers then checked
every idea, and four existing pieces of FPQ, for prior art.

### Where the int8 accuracy loss comes from (measured)

PyTorch emulation of FPQ on the full COCO val2017 (5,000 images, fp32 reference 0.40278), one source at a time
(`research/extra/abl_map.py`):

| Variant | mAP50-95 | Δ (points) |
|---|---|---|
| GPTQ int8 weights only (the deployed codes) | 0.40198 | −0.080 |
| floor-pinned per-pixel activation grids only | 0.40250 | −0.028 |
| round-to-nearest int8 weights only | 0.39855 | −0.42 |
| GPTQ weights + activation grids (emulation) | 0.40151 | −0.127 |
| the real engine | 0.40178 | −0.100 |

Quantizing only the backbone (0.40289), only the neck (0.40272), only the head (0.40240) or only the class branch
(0.40274) shows no single culprit: the loss is spread over many layers, and almost all of it is at strict IoU
thresholds (mAP50 barely moves). GPTQ calibrated on four different 32-image slices of coco128 gives 0.40198,
0.40175, 0.40240 and 0.40219: mean 0.40208, **standard deviation 0.028 points**. So the weight loss is 0.07 ± 0.03
points, and **differences under about 0.05 points between int8 variants are not measurable on COCO val**. A
GPTAQ-style asymmetric calibration (Hessian from quantized inputs, `scratchpad/r17/seq_gptq.py`) gave 0.40160
against 0.40151: no gain.

### New theorems: exact fast convolution with wrapped 8-bit operands (`Proofs/WrapClass.lean`)

`Barrier.lean` showed that with 8-bit *affine* operands no exact fast algorithm beats direct convolution, and left
wrapped operands outside its model. The deployed carry-sparse Winograd (round 13) lives exactly there: it feeds
`(c·x + 128) mod 256` and corrects the rare carries. An operand passes a wrap without carries on any narrow window
of codes exactly when it is a single code or has coefficient sum zero, because a nonzero sum moves with the local
image level. For that class this round proves, in Lean with the standard axioms only:

- **`wrap_lower`:** any exact algorithm for `F(m, r)` (`m, r ≥ 2`, `m + r ≥ 5`) whose activation operands are single
  codes or zero-sum needs **`m + r` products**, one more than Winograd's `m + r − 1`, with any weight functions,
  affine operands and activation-only or weight-only terms allowed. `f23_wrap`: the deployed 5-product `F(2,3)`
  attains it, so the bound is tight in 1-D.
- **`wrap_lower_2d`:** `F(m×m, r×r)` needs **`(m + r − 1)² + 1`** products: **17 for a 2×2 tile of a 3×3 conv**,
  against Winograd's 16 and the deployed tensor algorithm's 25. `wrap_attains_2d` / `f2x2_3x3_wrap_min`: Winograd's
  `F(2×2, 3×3)` has exactly one operand that is not zero-sum (`x₁₁ + x₁₂ + x₂₁ + x₂₂`), and splitting it into
  `4·x₁₁` plus a zero-sum rest gives 17 safe products, so **the minimum is exactly 17**. Its weight operands are
  sums of up to 9 taps with factors ½ and ¼, far outside int8, which is the price `weight_support` predicts.
- **`weight_support` / `weight_single_tap`:** with *any* activation operands, the weight operands' total support is
  at least `m·r`, so if each weight operand must be an int8 value for every int8 weight (one tap), the direct
  algorithm is optimal.

The proof is short. With at most as many products as inputs, the operands form a basis. The dual vectors then
have product form, so every row and column is a rank-one Hankel sequence, and such a sequence with a zero
vanishes at positions 1 and 2 (`hankel_vanish`). Some operand is not zero-sum (else the all-ones input would be
annihilated), so it is a single code. Every other dual vector vanishes at its cell and hence at two fixed cells,
and the reconstruction identity at those cells forces the single code to be nonzero at both, a contradiction.

What it means for the engine: an exact fast 3×3 algorithm on 8×8-bit multipliers must wrap the activations
*and* let weight operands overflow int8 (handled offline, as `clamp8` plus residuals already does). With wrapping
allowed, the activation side permits 17 products per 2×2 tile against the deployed 25, so the deployed scheme's
limit is weight growth, not its activation transform. Stride-2 2×2 tiles are already optimal at 25. The round
also found a **two-anchor `F(4,3)` with 8 products** whose operands are raw codes or differences of two codes
(`f43d`), and its tensor square, a **64-product 4×4 block with operands of at most 4 codes** (`wino64d`; the
earlier 64-product block needs 16-code operands). On 11 YOLO26m layers it does the same class-GEMM work as the
earlier 81-product scheme with 39% fewer carries, projected at about 0.5% of YOLO26m end to end. It was not built.

Reviewer verdict: **"partially known".** Theorem A and the two-anchor `F(4,3)` were "not found anywhere" and the
reviewer re-derived the proof, but both "follow from classical theory" (minimal algorithms are interpolation,
Winograd and de Groote, plus point counting). The weight-side budget is the transpose of `Barrier.lean`. They are
small, substantive results that do not make YOLO26n faster: Winograd is off on n.

### Verdicts on the other ideas

| Idea | Verdict | Why |
|---|---|---|
| Whole-network backward-error certificate | partially known | Beuzeville et al. (IMA JNA 2025) and Bean (PLDI 2025) give the backward form; the composition (`Proofs/Refine.lean` draft, not built) holds by definition. All content is in the per-edge radii. |
| QFloor: a Lean-certified per-model time floor | partially known | roofline plus textbook port and degree bounds; the new ~1.3 ms epilogue part depends on a cost model with loopholes |
| Two-key interleaved tile | known | modulo scheduling (Rau 1994); realistic gain 0.3–0.4 ms, and round 11 measured one-phase tiles up to 10% slower |
| Spatially dithered weights | known | coefficient dither in fixed-point FIR filters (Bolton 1981; Dey and Oppenheim); the predicted +0.005–0.02 points is below the noise above |
| Contract-exact sparse head | known (CGI3D, arXiv 2512.05663), **recommended** | engineering: about 0.53 ms at 1 thread from computing the box branch only around detections the validator can see |

Reviews of existing pieces:
- **Barrier theorem:** partially known. The parts are classical (l1 operand bound plus rank counting).
- **Per-layer kernel theorem:** partially known. It is new coverage of a new kernel design, using standard
  techniques; nearest are QuantCert, PallasLean and LAProof.
- **Per-model certificate:** known. FloVer, QuantCert and PallasLean have the same producer/checker split.
- **Code-to-code re-grid:** partially known. Closer prior art than this report listed: FP8-Flow-MoE (arXiv
  2511.02302) re-grids codes to a block's max scale without dequantizing, and I-LW-DETR rescales branches to the
  max scale with dyadic multipliers.

One citation was wrong: arXiv 2609.27453, listed under carry-sparse Winograd as "Ando & Nakashima, wrap plus
sparse exact correction", is a BitNet-on-CGLA paper with no Winograd; it is removed below.

## Round 18: the contract-exact sparse box head

Round 17's task lens and its reviewer recommended one item for speed: the detection head's box branch computes
boxes for all 8400 anchors, but the validator reads the boxes of at most 300 rows. This round builds it. It is
engineering, and the reviewer already placed it in known territory (sparse evaluation driven by the selected
outputs, e.g. CGI3D, arXiv 2512.05663); what is ours is the exact closure under this engine's tile and window
grids, its checks, and its Lean proof.

### What changed (`--sparse=ROWS,CONF`, `passes.sparse_box_head`, `runtime/q8_sparse.h`)

- **The contract.** Ultralytics val keeps the rows with conf > 0.001 among the first max_det = 300 rows of the
  end2end output. The rows are sorted by conf, so these rows are a prefix: the first nv rows with conf ≥ 0.001
  (≥ keeps a row at exactly float32(0.001) whether a validator compares in float32 or double).
- **Graph pass.** Per scale, the box branch is conv 3×3 → conv 3×3 → conv 1×1 (4 channels), reshaped and
  concatenated into B, read only by `box_decode_gather` at the selected rows' anchors (round 9). The pass moves
  the box branch after the selection (`head_topk`) and inserts a `box_mask` node.
- **Masks (`q8sp_build`, about 3 µs).** From the nv visible rows' anchor pixels P:
  - conv3 (1×1, tiles of 6 consecutive pixels): the tiles holding P.
  - conv2 (3×3, row tiles of 6 pixels): the tiles holding P.
  - conv1 (3×3, row tiles): the tiles of rows R−1..R+1 and tile columns t−1..t+1 of every conv2 tile (R, t).
    These hold the conv2 tile's 3 × 8 input patch and the receptive-field windows it reads (columns 6t−1..6t+6
    on one grid, round 13).
  - Each mask becomes a list of runs of consecutive tiles, split at row ends.
- **Runtime.** A conv with a run list computes only its runs: whole runs per task, balanced by tile count.
  A window producer (conv1) flushes, for a run starting at tile a ≥ 1, the windows w ≥ a/s + 1, exactly those
  whose columns are all computed in the run, so no run overwrites another run's window (`q8_kxk_body2r`).
  `box_decode_gather` decodes the nv visible rows and writes the box 0 for the other rows; every row's conf
  and class are unchanged.
- **Winograd (s, m).** A sparse box conv stays on the direct path (`plan_wino` skips it). In the dense s and m
  builds one (s) and two (m) box convs had been Winograd layers, so their sparse builds are checked against a
  dense build with the same Winograd set (`QNATIVE_WINO_ONLY`, builds `_r18d`).

### Exactness

A tile performs the same operations whatever other tiles run: its patch, grids and per-pixel output grids
depend on its own inputs only, and a window is flushed from its own pixels. The visible rows are therefore
bit-identical to the dense build's. Checked as follows (`research/sparse_check.py`,
`research/eval/native_map.py --ref-lib`):

| check | result |
|---|---|
| n, 200 letterboxed COCO val images + random + all-padding inputs, 1 / 8 / 16 threads | 203/203 bit-identical visible rows; conf and class of all 1000 rows identical; hidden boxes 0 |
| n, the same with the arena poisoned (0xFF) before every run (`-DQ8_BAND_POISON`) | 203/203: no visible row reads a value not computed in its own run |
| n, mutant: conv1 closure one tile column too small (`-DQ8SP_POISON=1`) | fails on 202/203 (garbage boxes) |
| n, mutant: every run flushes windows from w = 0 (`-DQ8SP_POISON=2`) | fails on 136/203 at 1 thread |
| n, one library with the twin, portrait images transposed on set 1 (`--select`), 1 / 8 / 16 threads | 203/203 |
| s and m against their same-Winograd dense builds, 1 / 8 / 16 threads | 203/203 each |
| full COCO val2017 (5000 images, twins for the 1226 portrait images), every image also run on the dense build | n: 738,421 visible rows, 0 images differ; s: 629,024, 0; m: 553,019, 0 |

Median visible rows per image: 112 (n), 80 (s), 61 (m).

### Accuracy (full COCO val2017, with the twins)

| model | dense (round 15) | sparse (round 18) | note |
|---|---|---|---|
| n | 0.40176141924939673 | 0.40176141924939673 | identical to the last digit |
| s | 0.47649 | 0.47648 | the P3 box conv1 is direct instead of Winograd (−0.001 points); sparse = its dense reference exactly |
| m | 0.52437 | 0.52437 (−0.0007 points) | two box convs direct instead of Winograd; likewise |

### Speed (`research/band_bench.py`, 100 letterboxed COCO val images, quiet rounds, per image the minimum over
the passes, builds interleaved)

| model | threads | dense | sparse | change |
|---|---|---|---|---|
| n (one library with twin, `--select --select-all`) | 1 | 12.256 ms | 11.803 ms | −0.453 ms (−3.7%) |
| n | 8 | 1.977 ms | 1.920 ms | −0.057 ms (−2.9%) |
| n | 16 | 1.695 ms | 1.651 ms | −0.044 ms (−2.6%) |
| s (no twin; dense = round 14 build) | 1 | 39.19 ms | 38.16 ms | −1.03 ms (−2.6%) |
| s | 8 | 6.098 ms | 5.907 ms | −0.191 ms (−3.1%) |
| s | 16 | 4.879 ms | 4.761 ms | −0.118 ms (−2.4%) |
| m (no twin; dense = round 14 build) | 1 | 111.89 ms | 107.10 ms | −4.79 ms (−4.3%) |
| m | 8 | 16.88 ms | 16.33 ms | −0.54 ms (−3.2%) |
| m | 16 | 12.73 ms | 12.41 ms | −0.31 ms (−2.5%) |

- The kill lines set before building (save ≥ 0.25 ms at 1 thread and ≥ 0.03 ms at 8 threads on n; no visible row
  may differ on any of the 5000 images) are met.
- On s and m, the same-Winograd dense builds are within ±0.5% of the round 14 builds: the box convs' Winograd
  bodies were worth almost nothing, and nearly all of the gain is the sparse head.
- Against the strongest torch baselines (round 16), n is now 4.8× / 8.6× / 9.4× faster than fp32 torch.compile
  with freezing (57.2 / 16.5 / 15.6 ms) and 2.1× / 3.1× / 4.2× faster than torch's PT2E int8 through
  AOTInductor (24.8 / 5.97 / 7.00 ms), at 1.16 mAP points more than that int8 model.

### What the output contract changes

The output tensor is no longer the dense one in every element: rows beyond the visible prefix keep their conf
and class but carry the box 0. A consumer that reads boxes of rows with conf ≤ 0.001, or beyond row 300, needs a
build without `--sparse` (or with larger ROWS / smaller CONF).

### Proofs (`proofs/Proofs/Sparse.lean`, 7 theorems, standard axioms only)

- `visible_prefix`: with confidences in decreasing order, every row the validator keeps lies in the computed
  prefix nv.
- `sparse_layer`: a layer computed on a mask, on an input exact where its targets depend, is exact on its
  targets whatever the stale values (on `Band.DependsOn`).
- `closure`: every pixel conv2 reads for an anchor pixel, through the windows of rows R−1..R+1 (columns
  6t−1..6t+6), lies in a tile of q8sp_build's conv1 mask.
- `sparse_box_exact`: the three layers together: conv3's outputs at the anchor pixels are the dense run's.
- `w0_first_col`, `w0_le`: the producer's first flushed window `a / s + 1` is exactly the least window whose
  first column is computed in the run (s = 1, 2).
- `wend_spec`: the flush bound `(cd − (5s + 1)) / (6s) + 1` admits a window exactly when its last column is
  computed.

The proofs, like Band.lean's, are about plain functions with given dependency sets; that the kernels compute
those functions tile by tile is what the bit-exactness checks above test. `lake build` passes with 187 theorems
and lemmas.

## Round 19: the 1 × 1 layers, and why Strassen does not pay (negative)

**Question.** Rounds 5, 13 and 17 settled the 3 × 3 kernels. Affine 8-bit operands cannot beat direct
convolution (`Barrier.lean`); wrapped operands can, down to 17 products per 2 × 2 block (`WrapClass.lean`), and
the deployed carry-sparse Winograd uses 25. For 1 × 1 layers, round 13 had only an argument for channel-local
operands. The one exact multiply-count idea left untested was a Strassen step on the matrix product
`codes × weights`. It needs 7 products for every 8, with sums such as `A₁₁ + A₂₂` on the activation side wrapped
and corrected exactly (as in carry-sparse Winograd), and sums such as `B₁₁ + B₂₂` on the weight side.

**Theory (`proofs/Proofs/Gemm.lean`, 3 theorems + 2 lemmas, standard axioms only).** For
`y p o = Σ_c x p c · w c o` and algorithms `Σ_k λ · a_k(x) · b_k(w)` over ℚ:

- `gemm_weight_support`: with any activation functions, including wrapped, carried, nonlinear or
  channel-mixing ones, and linear weight operands, every weight entry is read by at least `M` weight operands.
  Their total support is therefore at least `M · K · N`, the direct product count.
- `gemm_single_entry`: so if every weight operand reads a single entry (an int8 operand must, for every int8
  weight matrix), direct is optimal whatever the activations do.
- `gemm_channel_local`: with activation operands that each read one input channel (any pixels, any
  coefficients) and any weight functions, at least `K · M · N` products.

So an exact 1 × 1 saving needs activation operands that mix channels and, at the same time, weight operands
that add several int8 entries. This is the GEMM counterpart of `WrapClass.weight_support`. Both proofs are
rank arguments on unit inputs and are elementary.

**Measurement (`research/extra/strassen_w.py`, on the deployed GPTQ codes).** Strassen's five weight operands
that add two int8 entries leave int8 as follows (layers with K, N ≥ 32, MAC-weighted):

| model | entries outside int8 | input-channel rows with at least one | after pairing heavy with light rows |
|---|---|---|---|
| n | 1.76 % | 66.4 % | 67.1 % |
| s | 0.94 % | 65.5 % | 67.2 % |
| m | 0.70 % | 60.3 % | 61.8 % |

The overflows are few but spread out: per-output-channel int8 scaling puts a ±127 code in every column, and
about 4-20 % of codes exceed 63. Splitting them offline (clamp8 plus a residual, as carry-sparse Winograd does
for its 3 × 3 weight sums) adds one correction row per affected input channel. That is about +60-66 % on five
of the seven products: 2 + 5 × 1.63 ≈ 10.2 products' worth of work against 8 for direct, before the activation
carries and transforms. Handling the overflowing entries one by one instead costs scalar column updates over
M/2 pixels each, which also cancels the 1/8 saving. **Not built.** With this, every exact multiply-count axis
for this network has a theorem behind it plus a measurement: 3 × 3 (Barrier, WrapClass, deployed Winograd on
s/m) and 1 × 1 (Gemm, Strassen weight overflow).

`lake build` passes with 193 theorems and lemmas (built modules, certificates included). Counting rule:
declarations introduced by `theorem` or `lemma`, with or without attributes, in the modules imported by
`proofs/Proofs.lean`. An earlier count of 192 missed `@[simp] theorem tr_apply` in `Twin.lean`. Re-checked
2026-12-13: a fresh `lake build` completes, and no file contains `sorry`.

## Reproduce

```powershell
$py = "toolchain\py\Scripts\python.exe"
& $py research/qbuild.py --wq gptq --suffix _c12           # convert (GPTQ int8 + floor-folded biases) and build the round-3 DLL
& $py research/qbuild.py --codes artifacts/qnative/yolo26n_q8gptq_c12/codes.npz --suffix _r4   # round-4 kernels, same weight codes (skips GPTQ)
& $py research/kernels/gce2_fit.py 1.09375 0.95 --write    # regenerate the GCE-2 table; gce2_check.c certifies it like gce_check.c
& $py research/eval/native_map.py --engine native --lib artifacts/qnative/yolo26n_q8gptq_c12/yolo26n_q8gptq_c12.dll --tag fpq --threads 6
& $py research/qbench.py artifacts/qnative/yolo26n_q8gptq_c12/yolo26n_q8gptq_c12.dll --threads 1,8,16 --pin
& $py research/bitexact.py A.dll B.dll                     # output equality on 2 random + 8 COCO inputs
$ov = "toolchain\ov\Scripts\python.exe"                     # uv venv with openvino 2026.5.1, nncf 3.5.0
& $ov research/ov/ov_int8.py models/yolo26n_e2e.onnx artifacts/ov/yolo26n          # OpenVINO fp32 + NNCF int8 IR
& $py research/ov/ort_int8.py models/yolo26n_e2e.onnx artifacts/ort/yolo26n_int8.onnx  # ONNX Runtime static int8
& $ov research/ov/ov_bench.py artifacts/ov/yolo26n_int8/model.xml --threads 1,8,16 --pin
& $py research/ov/ort_bench.py artifacts/ort/yolo26n_int8.onnx --threads 1,8,16 --pin
& $ov research/eval/native_map.py --engine openvino --lib artifacts/ov/yolo26n_int8/model.xml --tag e2e_openvino_nncf_int8 --threads 6
& $py research/eval/native_map.py --engine ort --lib artifacts/ort/yolo26n_int8.onnx --tag e2e_ort_qdq_int8 --threads 6
& $py research/qbuild.py models/yolo26s.pt --wq gptq --suffix _r5    # likewise yolo26m; _r5b = rebuilt with --codes after the overflow fix
& $ov research/ov/ov_int8.py models/yolo26s_e2e.onnx artifacts/ov/yolo26s
& $py research/eval/native_map.py --weights models/yolo26s.pt --engine native --lib artifacts/qnative/yolo26s_q8gptq_r5b/yolo26s_q8gptq_r5b.dll --tag s_fpq_int8_r5 --threads 6
& $py research/qbuild.py --wq gptq --suffix _taps --taps   # per-tap K×K variant
& $py research/qbuild.py --wq gptq --suffix _noupc --no-upcommute      # without the upsample rewrite
& $py research/qbuild.py --wq gptq --suffix _exp --cflags=-DQ8_SILU_EXP  # round-2 exp SiLU instead of GCE
& $py research/qbuild.py --codes artifacts/qnative/yolo26n_q8gptq_c12/codes.npz --suffix _r13b --attn 1 --rfw --band   # round 13: row windows + band reuse
& $py research/qbuild.py models/yolo26m.pt --codes artifacts/qnative/yolo26m_q8gptq_r12u/codes.npz --suffix _r13bw --attn 1 --wino --rfw --band   # + carry-sparse Winograd
& $py research/qbench_ab.py 8 24 5 A.dll B.dll             # quiet-gated interleaved A/B (a WSL llama-server bursts on this machine)
& $py research/band_inputs.py --subset 200 --out band_inputs200.npz   # letterboxed COCO val inputs, validator preprocessing
& $py research/band_bench.py 1 3 A.dll B.dll --inputs band_inputs200.npz --n 100
# round 14: finer tasks at 8 and 16 threads (the default runtime); bit-identical to round 13. Round-13 tasks:
# --cflags="-DQ8_TPT_MULT=4 -DQ8_IMG_TPT=1 -DQ8_DW_MIN_WORK=120000 -DPT2N_NTASKS_SCALE=1"
& $py research/qbuild.py --codes artifacts/qnative/yolo26n_q8gptq_r13b/codes.npz --suffix _r14f --attn 1 --rfw --band
& $py research/qbuild.py models/yolo26m.pt --codes artifacts/qnative/yolo26m_q8gptq_r13bw/codes.npz --suffix _r14f --attn 1 --wino --rfw --band   # likewise s
& $py research/qbuild.py --codes artifacts/qnative/yolo26n_q8gptq_r13b/codes.npz --suffix _r14tr --attn 1 --rfw --band --cflags=-DPT2N_REGION_TRACE
& $py research/qtrace.py artifacts/qnative/yolo26n_q8gptq_r14tr/yolo26n_q8gptq_r14tr.dll 16 200 band 20   # per-region start-up, tail, join
& $py research/qbuild.py --codes artifacts/qnative/yolo26n_q8gptq_r13b/codes.npz --suffix _r14p --attn 1 --rfw --band   # + load-time band capture
& $py research/qbuild.py --codes artifacts/qnative/yolo26n_q8gptq_r13b/codes.npz --suffix _r14r --attn 1 --rfw --band   # current: + equal shares up to the P-core count
& $py research/qbuild.py models/yolo26m.pt --codes artifacts/qnative/yolo26m_q8gptq_r13bw/codes.npz --suffix _r14r --attn 1 --wino --rfw --band   # likewise s
& $py research/band_bench.py 8 5 B.dll A.dll --inputs band_inputs200.npz --n 100   # run A/B comparisons in both orders
# round 15: the transposed twin for portrait inputs (same codes, transposed); likewise s and m with --wino and their _r13bw codes
& $py research/qbuild.py --codes artifacts/qnative/yolo26n_q8gptq_r13b/codes.npz --suffix _r15t --attn 1 --rfw --band --transpose
& $py research/eval/native_map.py --engine native --lib artifacts/qnative/yolo26n_q8gptq_r14r/yolo26n_q8gptq_r14r.dll --lib-t artifacts/qnative/yolo26n_q8gptq_r15t/yolo26n_q8gptq_r15t.dll --tag r15twin --threads 6
& $py research/band_bench.py 1 5 A.dll A_copy.dll --inputs band_inputs200.npz --n 100 --twin T.dll   # A_copy + twin T for portrait images
& $py research/qbuild.py --codes artifacts/qnative/yolo26n_q8gptq_r13b/codes.npz --suffix _r15c --attn 1 --rfw --band --twin artifacts/qnative/yolo26n_q8gptq_r15t2   # one library, both weight sets
& $py research/band_bench.py 1 6 A.dll yolo26n_q8gptq_r15c.dll --inputs band_inputs200.npz --n 100 --select   # mixed stream, pt2n_select per image
& $py research/band_check.py <no-band>.dll <band>.dll --inputs band_inputs200.npz --n 60 --threads 1 8 16
# round 18: the contract-exact sparse box head (n; s and m with models/yolo26{s,m}.pt, their _r13bw codes and --wino)
& $py research/qbuild.py --codes artifacts/qnative/yolo26n_q8gptq_r13b/codes.npz --suffix _r18s --attn 1 --rfw --band "--sparse=300,0.001"
& $py research/qbuild.py --codes artifacts/qnative/yolo26n_q8gptq_r13b/codes.npz --suffix _r18st --attn 1 --rfw --band "--sparse=300,0.001" --transpose
& $py research/qbuild.py --codes artifacts/qnative/yolo26n_q8gptq_r13b/codes.npz --suffix _r18sc --attn 1 --rfw --band "--sparse=300,0.001" --twin artifacts/qnative/yolo26n_q8gptq_r18st
& $py research/sparse_check.py <dense>.dll <sparse>.dll --inputs band_inputs200.npz --n 200 --threads 1 8 16 [--select]
& $py research/band_bench.py 1 5 yolo26n_q8gptq_r15c.dll yolo26n_q8gptq_r18sc.dll --inputs band_inputs200.npz --n 100 --select --select-all
& $py research/eval/native_map.py --engine native --lib <sparse>.dll --lib-t <sparse twin>.dll --ref-lib <dense>.dll --ref-lib-t <dense twin>.dll --tag r18sparse --threads 6
# s, m: dense references with the sparse builds' Winograd set
$env:QNATIVE_WINO_ONLY = "silu_6,silu_11,silu_53,silu_65"   # s; m: silu_1,silu_11,silu_21,silu_24,silu_26,silu_47,silu_49,silu_63,silu_66,silu_68,silu_75
& $py research/qbuild.py models/yolo26s.pt --codes artifacts/qnative/yolo26s_q8gptq_r13bw/codes.npz --suffix _r18d --attn 1 --wino --rfw --band
& $py research/kernels/gce_fit.py 1 3 --write              # regenerate the GCE table (shift 1, degree 3)
& $py -m ziglang cc -O3 -march=native -std=gnu11 -fno-math-errno -I research/qnative/runtime research/kernels/gce_check.c -o gce_check.exe
.\gce_check.exe                                              # exhaustive GCE certificate (floor, finiteness, abs. error)
.\gce_check.exe ftz                                          # the same under the deployed MXCSR (FTZ + DAZ)
$env:PT2N_FP_CERT = "research/results/fp_cert_yolo26n_bits.jsonl"  # per-model fp32 certificate (Fp32.lean's hb)
& $py research/qbuild.py --codes artifacts/qnative/yolo26n_q8gptq_c12/codes.npz --suffix _r5cert   # bit-identical to _r4
& $py research/fp_cert_summary.py research/results/fp_cert_yolo26n_bits.jsonl
& $py research/fp_cert_lean.py research/results/fp_cert_yolo26n_bits.jsonl proofs/Proofs/Cert/Yolo26n.lean Yolo26n
# s and m: set PT2N_FP_CERT to fp_cert_yolo26{s,m}_bits.jsonl, build with --suffix _r5cert, then
& $py research/fp_cert_lean.py research/results/fp_cert_yolo26s_bits.jsonl proofs/Proofs/Cert/Yolo26s.lean Yolo26s 10 10000000 28
& $py research/fp_cert_lean.py research/results/fp_cert_yolo26m_bits.jsonl proofs/Proofs/Cert/Yolo26m.lean Yolo26m 7 10000000 21
cd proofs; lake build                                        # Lean 4 proofs (94 theorems, incl. three kernel-checked certificates, the barrier, Attn.lean and Head.lean)
& $py research/qprofile.py --codes artifacts/qnative/yolo26n_q8gptq_c12/codes.npz --top 3   # prints the MAC counts used for the 7.8 ms floor
# round 6: the default runtime is the banded scheduler; _r6d is bit-identical to _r5b (likewise s and m with their codes)
& $py research/qbuild.py --codes artifacts/qnative/yolo26n_q8gptq_c12/codes.npz --suffix _r6d
& $py research/qbuild.py --codes artifacts/qnative/yolo26n_q8gptq_c12/codes.npz --suffix _r6dyn --cflags=-DPT2N_SCHED_STATIC=0   # old pool
& $py research/qprofile.py --codes artifacts/qnative/yolo26n_q8gptq_c12/codes.npz --threads 8 --iters 5 --top 1   # profile build (add --cflags/--suffix for variants)
& $py research/qscaling.py artifacts/qnative/yolo26n_q8rtn_prof/yolo26n_q8rtn_prof.dll 8 120 all   # per-node median scaling
& $py -m ziglang cc -O3 -march=native -std=gnu11 -fno-math-errno -I research/qnative/runtime research/kernels/topk_test.c -o tk.exe
.\tk.exe                                                     # sampled top-k against the full algorithm (2,880 cases) + timing
# round 7: int8 attention (opt-in); same weight codes, so only the attention numerics change
& $py research/qbuild.py --codes artifacts/qnative/yolo26n_q8gptq_c12/codes.npz --suffix _r7c --attn 1
& $py research/qbuild.py models/yolo26s.pt --codes artifacts/qnative/yolo26s_q8gptq_r6d/codes.npz --suffix _r7c --attn 1   # likewise m
& $py research/eval/native_map.py --engine native --lib artifacts/qnative/yolo26n_q8gptq_r7c/yolo26n_q8gptq_r7c.dll --tag r7c_attn_smq_exp4 --threads 6
& $py research/qprofile.py --codes artifacts/qnative/yolo26n_q8gptq_c12/codes.npz --attn 1 --suffix _attn --top 200   # attention nodes
& $py -m ziglang cc -O3 -march=native -std=gnu11 -fno-math-errno -I research/qnative/runtime research/kernels/dgemm_test.c -o dg.exe
.\dg.exe 10 31                                               # q8_dgemm / q8_smq: error vs double, bound check, phase timing
& $py -m ziglang cc -O3 -march=native -std=gnu11 -fno-math-errno -I research/qnative/runtime research/kernels/exp2_cert.c -o e2.exe
.\e2.exe                                                     # exhaustive check of q8_exp_p4 (1.12e9 fp32 inputs)
# round 8: the exact head rewrites are on by default (--no-head turns them off); same weight codes
& $py research/qbuild.py --codes artifacts/qnative/yolo26n_q8gptq_c12/codes.npz --suffix _r8d --attn 1
& $py research/qbuild.py models/yolo26s.pt --codes artifacts/qnative/yolo26s_q8gptq_r7c/codes.npz --suffix _r8d --attn 1   # likewise m
& $py research/bitexact.py artifacts/qnative/yolo26n_q8gptq_r7c/yolo26n_q8gptq_r7c.dll artifacts/qnative/yolo26n_q8gptq_r8d/yolo26n_q8gptq_r8d.dll --threads 8 --images 40
& $py -m ziglang cc -O3 -march=native -std=gnu11 -fno-math-errno -I research/qnative/runtime research/kernels/sig_mono.c -o sm.exe
.\sm.exe                                                     # all finite floats: 890 inversions of the fp32 sigmoid
& $py -m ziglang cc -O3 -march=native -std=gnu11 -fno-math-errno -I research/qnative/runtime research/kernels/sig_inv.c -o si.exe
.\si.exe                                                     # every inversion: adjacent floats, larger input in [2^-5, 2^-2)
& $py -m ziglang cc -O3 -march=native -std=gnu11 -fno-math-errno -I research/qnative/runtime research/kernels/lowcut_check.c -o lc.exe
.\lc.exe                                                     # logit cut-offs of 704 thresholds against all finite floats
# round 9: box decode after the gather (on by default)
& $py research/qbuild.py --codes artifacts/qnative/yolo26n_q8gptq_c12/codes.npz --suffix _r9a --attn 1
# round 10: port-aware epilogue, opt-in (default build unchanged)
& $py -m ziglang cc -O2 -march=native research/kernels/port_probe.c -o pp.exe; .\pp.exe 10   # which ops share VNNI's ports
& $py -m ziglang cc -O2 -march=native -std=gnu11 -fno-math-errno -I research/qnative/runtime research/kernels/x2_check.c -o x2.exe
.\x2.exe                                                     # exhaustive: 2y carry and both magic conversions
& $py research/qbuild.py --codes artifacts/qnative/yolo26n_q8gptq_c12/codes.npz --suffix _r10p --attn 1 --cflags=-DQ8_PORTS
# round 11: two-phase tiles (default; bit-identical to round 10). Opt-outs: -DQ8_PW_ONEPHASE, -DQ8_KXK_ONEPHASE,
# -DQ8_STEM_ONEPHASE, -DQ8_PWX_ONEPHASE, -DQ8_PW_NSEG4=0; GCE-2 is opt-in with -DQ8_SILU_GCE2
& $py research/qbuild.py --codes artifacts/qnative/yolo26n_q8gptq_c12/codes.npz --suffix _r11f --attn 1
& $py research/qbuild.py models/yolo26s.pt --codes artifacts/qnative/yolo26s_q8gptq_r9a/codes.npz --suffix _r11f --attn 1   # likewise m
& $py research/qbuild.py --codes artifacts/qnative/yolo26n_q8gptq_c12/codes.npz --suffix _r11e --attn 1 --cflags=-DQ8_SILU_GCE2
& $py -m ziglang cc -O3 -march=native -std=gnu11 -fno-math-errno -I research/qnative/runtime research/kernels/nseg_check.c -o nc.exe
.\nc.exe                                                     # 1-4 segment two-phase 1x1 body against the generic body
& $py -m ziglang cc -O3 -march=native -std=gnu11 -fno-math-errno -I research/qnative/runtime research/kernels/q8_layer_bench.c -o lb.exe
.\lb.exe 10 32 32 160 160 1 1 2 3 1                          # layer bench: cpu IC OC H W K S act(2 = SiLU) mode(3 = codes in and out) segments
# round 12: per-layer specialized tasks (default; bit-identical to round 11). --spec 0 restores the shared tasks
# (the earlier rounds' builds above now get the specialized tasks too: same outputs, add --spec 0 for their timing);
# -DQ8_DW_CHANNEL_MAJOR restores the round-11 depthwise loop order
& $py research/qbuild.py --codes artifacts/qnative/yolo26n_q8gptq_c12/codes.npz --suffix _r12u --attn 1
& $py research/qbuild.py models/yolo26s.pt --codes artifacts/qnative/yolo26s_q8gptq_r9a/codes.npz --suffix _r12u --attn 1   # likewise m
& $py research/qprofile.py --codes artifacts/qnative/yolo26n_q8gptq_c12/codes.npz --attn 1 --iters 40 --top 200 --spec 0   # per node, shared tasks
& $py research/kernels/weight_structure.py artifacts/qnative/yolo26n_q8gptq_c12/codes.npz   # exact zero structure in the codes
& $py -m ziglang cc -O3 -march=native -std=gnu11 -fno-math-errno -I research/qnative/runtime research/kernels/ukr_bench.c -o ub.exe
.\ub.exe 10                                                  # microkernels alone: cycles per tile against the VNNI bound
```

Key code:
- `research/qnative/q8plan.py`: chooses shadows, producer slots, consumer segments and floors.
- `research/qnative/passes.py` (`commute_upsample_conv`): the exact upsample rewrite.
- `research/qnative/runtime/q8_kernels.h`: producer epilogue with batch-deferred quantization, zero-copy 1×1
  rows, vectorized re-grid, split-K, 6×16 and 6×8 microkernels, the GCE SiLU and the blocked depthwise conv.
  Round 4 adds the stem and pointwise tile loops (`q8_stem_body`, `q8_ukr_stem`, `q8_pw_body`), the
  specialized 3×3 fills (`q8_fill3`) and GCE-2 (`q8_silu_gce2_ps`, table in `gce2_coeffs.h`).
- `research/qnative/runtime/gce_coeffs.h`: the certified GCE table (generated).
- `research/qnative/runtime/pt2n_runtime.h` (`pt2n_parallel`, `pt2n_run_static`, `pt2n_slot_claim`): the
  round-6 banded scheduler; `pt2n_kernels.h` (`pt2n_topk_row`): the sampled exact top-k.
- `research/qnative/codegen.py` (`_q8conv`): floor-folded biases and wiring; `_fp_cert`/`_fp_cert_bias` write
  the per-model fp32 certificate.
- `proofs/Proofs/Fp32.lean`: the deployed fp32 arithmetic (round 5).
- `proofs/Proofs/Fp32Cert.lean`, `research/fp_cert_lean.py`, `proofs/Proofs/Cert/Yolo26n.lean`: the
  Lean-checked per-model certificate (round 5); `_fp_cert_entries` in `codegen.py` emits its bit patterns.
- Round 7: `q8_dgemm`, `q8_smq` and `q8_exp_p4` in `q8_kernels.h`; `_q8mm` (operand roles) and `_plan_smq`
  (softmax fusion) in `codegen.py`; `proofs/Proofs/Attn.lean`.
- Round 8: `commute_sigmoid_head`, `fuse_head_topk` and `fuse_box_decode` in `passes.py`; `op_head_topk` and
  `op_box_decode` in `codegen.py`; `pt2n_sigmax_rows` in `pt2n_runtime.h`; `pt2n_sigmoid_lowcut`,
  `pt2n_head_gsig_filter` and `pt2n_head_topk_finish` in `pt2n_kernels.h`; `proofs/Proofs/Head.lean`.
- Round 9: `lazy_box_decode` in `passes.py`; `op_box_decode_gather` in `codegen.py`.
- Round 10 (opt-in `-DQ8_PORTS`): `q8_i2f22`, `q8_f2i22`, `q8_silu2x_gce_ps` and `q8_conv_task_for` in
  `q8_kernels.h`; `GCE_C2X` in `gce_coeffs.h`; `acc22` in `codegen.py` (`_q8conv`); `research/kernels/x2_check.c`
  and `port_probe.c`.
- Round 11: `q8_pw_body2s`, `q8_pw_epi`, `q8_kxk_body2s`, `q8_kxk_fill`, `q8_stem_body2` and `q8_pwx_body2s` in
  `q8_kernels.h` (selected by `Q8_PW_BODY`, `kxk2`, `Q8_STEM_BODY` and `pwx2`); `research/kernels/twophase_bench.c`
  and `nseg_check.c`.
- Round 12: `Q8_SPEC_TASK`, `q8_conv_derive`, `q8_conv_actflags`, `q8_conv_body_x`, `Q8_NOUNROLL`,
  `q8_tile_hmax`, `Q8_DW_SPEC_TASK`, `q8_dwconv_with` and the pixel-major loop of `q8_dw3_body` in
  `q8_kernels.h`; `q8_spec` in `codegen.py` (`_q8conv`, `_dwconv`), `compiler.py`, `qbuild.py` and
  `qprofile.py`; `research/kernels/ukr_bench.c` and `weight_structure.py`.

## Limitations and next steps

- **Accuracy:** every FPQ variant scores 0.4020–0.4021 and the per-consumer-grid engine scores 0.4023;
  differences of about 0.0002 are within run-to-run decision noise. Per-tap scales remove the re-grid's
  double rounding, but they did not move mAP. The remaining 0.07 points to fp32 come from the GPTQ
  weights, the per-pixel u8 activations and the fast SiLU together.
- **Speed** (after round 4):
  - The six small-channel layers at 160–320 px take 3.2 ms (20%). The 3×3 ones are now near their port bound:
    on a 16→16 3×3 tile, the shared-port work (VNNI, epilogue, re-grid) comes to about 400 of the 458 cycles
    measured. The 16→8 layer is the exception: its 8 output channels amortize the per-tile work poorly.
  - Remaining leads, all expected to be small:
    - Put the remaining 1×1 layers (residual inputs, fp32 inputs) on the pointwise loop: about 0.1 ms.
    - A dedicated loop for interior 3×3 tiles.
    - Fuse the image pre-pass into the stem: under 0.1 ms.
  - The SiLU is about 1.6 ms (10%). GCE-2 shows that cutting its FP ops no longer pays. What remains is
    mostly the table lookups and the dependency chain.
  - Attention: done in round 7 (int8, 1.04 → 0.47 ms at 1 thread). What is left there is the Q·Kᵀ GEMM's
    epilogue (K = 32 leaves it epilogue-bound at about 170 GMAC/s) and the logits' round trip through L2. A
    fully fused per-row-block kernel (Q·Kᵀ → softmax codes → P·V in L1) might save another 0.05–0.1 ms.
- **Speed at 8 threads** (after round 6): the per-node medians sum to 2.42–2.43 ms, against 1.97 ms for
  perfect scaling. About half of the gap is in the large convolutions (6.8–7.4×). Removing the per-layer
  barriers (tile-level dataflow between neighbouring bands) would save at most the remaining synchronization,
  roughly 0.1 ms.
- **The head** (after round 9): what is left is the serial 8400 → 1000 anchor top-k (about 16 µs at 8 threads),
  the class maximum (14 µs) and the final selection on the survivors. The box decode runs after the gather
  since round 9.
- **The small-K epilogue** (round 10): it is bound by uops in flight, not by the VNNI ports, so the remaining
  lever is fewer uops or shorter dependency chains per output, not moving ops between ports. Round 11's
  two-phase tiles recover the overlap between microkernels and epilogues; the epilogue itself still costs
  about 10 cycles per 8 outputs on the 32→32 layer, against about 5.5 for its port-bound ops.
- **Few-channel layers** (after round 12): the stem and the 8-, 16- and 32-channel layers at 160–320 px run at
  59–191 GMAC/s and take 2.87 ms of 14.03 at 1 thread. Their per-pixel work (re-grid, horizontal maximum, output
  grid) is spread over only 8–32 outputs per pixel. Specialization removed the loop overhead; the microkernels
  still cost about twice their isolated time inside these layers, for reasons not yet identified.
- **Depthwise layers** (after round 12): fp32, 0.43 ms at 24–38 GMAC/s, about half of their port-bound
  estimate. An int8 depthwise path is untested.
- **Scope:**
  - 19 of 64 shadows still write an fp32 copy, for non-conv readers: maxpool, attention and residual
    inputs.
  - YOLO26n is the most studied model. YOLO26s and YOLO26m were converted and measured in round 5 (accuracy
    and latency against OpenVINO int8), but not profiled or tuned.
- **Not modeled in Lean:**
  - The GPTQ weight error, which is measured rather than bounded.
  - The unquantized fp32 layers: depthwise, the stem's image grid, and attention and softmax in builds
    without `--attn`. With `--attn 1`, the attention's integer arithmetic and grids are proven, but not its
    fp32 rounding.
  - The correspondence between kernel lines and the fp32 hypotheses, which is by inspection.
  - That the certificate's bit patterns and column sums are those stored in the weight blob (emitted from the
    same arrays).
  - The fp32 epilogue rounding of the quantize-once layers has been modeled since round 5 (`Fp32.lean`).
