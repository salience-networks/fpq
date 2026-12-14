# Dense-prediction head kernels (YOLO26 Depth / SemanticSegment): `q8_dense.h`

Date: 2026-12-13. torch 2.15.0+cpu (its AVX2 kernels on this CPU, no AVX-512), ultralytics 8.4.234, Python 3.12.14,
zig cc with the engine's flags. The machine was shared during every measurement (15 to 24 of 24 logical CPUs busy:
other agents and a WSL llama-server), so all timings are indicative.

Files (all new):
- `research/qnative/runtime/q8_dense.h`: every kernel. It is header-only like `q8_wino.h` and is included after
  `pt2n_runtime.h`.
- `research/kernels/dense_torch_order.py`: finds which fp32 operation order torch's CPU bilinear uses. It is a numpy
  replica of both CPU kernels and of the rule that picks one, compared bit for bit with `F.interpolate`.
- `research/kernels/dense_test.c`: a ctypes DLL with one entry point per kernel, plus benchmark loops timed in C.
- `research/kernels/dense_dump.py`: runs the yolo26{n,s,m}-depth / -sem checkpoints on two COCO val2017 images
  (000000000139, 000000000285), resized to 768x768 (depth) and 1024x2048 (sem). It saves every kernel's real input
  and the module's own export output.
- `research/kernels/dense_check.py`: exactness checks against torch on random and real maps. Exits 1 if a
  bit-exactness claim fails.
- `research/kernels/dense_bench.py`: benchmarks. Each child process is pinned (1 thread: CPU 10; 8 threads: the
  P-cores) and times our kernels and the torch ops.

Commands (repo root; `py` = `toolchain\py\Scripts\python.exe`; `D` = any scratch directory):
```
py -m ziglang cc -O3 -march=native -std=gnu11 -fno-math-errno -fno-trapping-math -shared -I research/qnative/runtime research/kernels/dense_test.c -o D/dense_test.dll
py research/kernels/dense_dump.py D/dumps --models n,s,m --images 2
py research/kernels/dense_check.py D/dense_test.dll --dumps D/dumps --threads 1,8 --exp-sweep
py research/kernels/dense_bench.py D/dense_test.dll --dumps D/dumps --reps 60
py research/kernels/dense_torch_order.py
```

## 1. Result in one paragraph

Every kernel is bit-identical to PyTorch except the exp in the depth tail. This covers:
- bilinear resize in both of torch's CPU rounding orders: any ratio, align_corners either way, scale_factor or size;
- the fused residual add `up(x) + feat`;
- argmax over channels to u8 (first maximum, NaN wins);
- the fused x8 bilinear + argmax of the semantic export: 0 differing pixels on 6 real 1024x2048 maps (n/s/m x 2
  images, compared with the module's own export output) and on 22 random cases (ties, NaN, +-inf, values near
  FLT_MAX, downscaling);
- the clamp, affine and interpolation steps of the depth tail.

The exp is the exception because torch's `exp` is MKL vmsExp (HA). That function is not correctly rounded: it is off
by 1 ulp on 4.1% of inputs. Our exp is correctly rounded on every float the depth models can reach (exhaustive check,
2.17e9 floats). As a result, the final 768x768 depth map equals torch's on 94.1-97.1% of pixels; the other pixels are
within 3 ulp (relative error < 2.7e-7).

ConvTranspose2d(k=2, s=2) lowers to two 1x1 convs written straight into strided views of the output (or one conv plus
depth-to-space). On the real maps this lowering is bit-identical to torch's ConvTranspose2d.

Single-thread timings (CPU 10, min):

| Op | ours | torch |
|---|---|---|
| Semantic export tail | 1.05 ms | 554 ms |
| Depth tail | 0.079 ms | 1.76 ms |
| Depth upsample + add, x2 at 24x24 | 0.097 ms | 1.32 ms |
| Depth upsample + add, x2 at 48x48 | 0.80 ms | 8.7 ms |

With 8 threads: the semantic tail takes 0.20 ms (torch 241 ms) and the depth tail 0.014 ms (torch 0.57 ms).

## 2. Conventions shared by all kernels

- **Layout.** fp32 activations are NHWC with channel stride 1 and arbitrary n / h / w element strides, the
  `pt2n_conv_t` x / y convention. Inputs, outputs and residuals may be channel slices of wider tensors (pixel
  stride > C); this is tested. u8 class maps are `[N, OH, OW]` with pixel stride 1.
- **Calling pattern.** Each kernel is a struct whose fields codegen fills in, plus one call that plans (filling the
  derived fields) and runs on the pool through `pt2n_parallel`.
- **Tasks.** A task is an output row band: n x bands, sized with `pt2n_ntasks(rows, min_rows, 4)`. Call the kernels
  from `pt2n_run`, not from inside another task.
- **Buffers.** All work buffers live on the task's stack: at most 110 KB (`pt2n_upargmax`; workers have 8 MB). No
  arena scratch and no memplan entries are needed.
- **Floating point.** Value arithmetic uses explicit mul / add intrinsics in torch's operation order, never FMA. The
  engine's flags are safe: clang's default `-ffp-contract=on` contracts only within one expression, and the scalar
  code carries `PT2N_FPB` contraction barriers. Never build with `-ffast-math` or `-ffp-contract=fast`.
- **FTZ/DAZ** (set by `pt2n_run`): results can differ from torch only where an operand or product is subnormal.

## 3. Kernel API

### 3.1 Axis tables

```c
typedef struct { const int32_t *i0, *i1; const float *l0, *l1; int in, out; } pt2n_axis_t;
#define PT2N_AXIS_WORDS(out)  /* 4 * (out + 16) 32-bit words of storage per axis */
static void pt2n_axis_init(pt2n_axis_t *a, void *mem, int in, int out, int align, double scale_factor);
```

These are torch's per-axis source indices and weights (UpSample.h), computed in float with torch's two roundings:
- `scale = align ? (in-1)/(out-1) : (sf > 0 ? (float)(1.0/sf) : in/out)`
- `real = align ? scale*d : max(scale*(d+0.5)-0.5, 0)`
- `i0 = min(floor(real), in-1)`, `i1 = i0 + (i0 < in-1)`
- `l1 = clamp(real-i0, 0, 1)`, `l0 = 1-l1`
- `out == in` is the identity.

`sf` is the scale factor torch received: `F.interpolate(scale_factor=s)` passes it, `size=...` passes none (use 0).
For the integer factors 2, 4 and 8 both give the same tables. The function is pure: compute it once into static
storage. Sixteen padding entries repeat the last one.

### 3.2 `pt2n_bilinear`: resize, plus an optional residual add

```c
typedef struct {
  const float *x; long xn, xh, xw; int N, IH, IW, C;
  float *y; long yn, yh, yw; int OH, OW;
  const float *r; long rn, rh, rw; /* optional: y = up(x) + r (torch's separate add: one more rounding); may alias y */
  pt2n_axis_t th, tw;              /* (IH -> OH), (IW -> OW) */
  int order;                       /* PT2N_BILIN_G / PT2N_BILIN_CL: pt2n_bilin_torch_order(C, OH, OW, 0, threads) */
  int clv;                         /* torch's Vectorized<float>::size() for the CL tail split: 8 here (0 = 8) */
  int direct;                      /* tests only: force the non-separable G evaluation */
  long rpt, ntr; int cw, cp;       /* derived */
} pt2n_bilin_t;
static pt2n_task_fn pt2n_bilinear(pt2n_bilin_t *u); /* plans + runs; returns the task function used */
```

Torch has two CPU orders (`aten/src/ATen/native/cpu/UpSampleKernel.cpp`):
- **G** (`upsample_non_separable_Nd_kernel_impl`): `y = (x00 lw0 + x01 lw1) lh0 + (x10 lw0 + x11 lw1) lh1`.
- **CL** (`upsample_linear_channels_last`): first `w00 = lh0 lw0` and so on, then
  `x00 w00 + (x01 w01 + (x10 w10 + x11 w11))` on channels `[0, C - C%8)`, and
  `((x00 w00 + x01 w01) + x10 w10) + x11 w11` on the tail channels.

Torch takes CL when (the input is channels-last and C > 3) or OH + OW <= 128 or (1 thread and C == 3); otherwise it
takes G. In YOLO26 depth, 24->48 is CL; 48->96, the 192->768 depth tail and the 128x256->1024x2048 semantic map are
G.

Our G is separable. Each task keeps a two-row ring of horizontally interpolated rows `T_h`, which are exactly
torch's inner sums, so each input row is interpolated once per task. If C > 8192 it falls back to the direct form.
Our CL is evaluated directly per pixel, with torch's two associations.

### 3.3 `pt2n_upargmax`: fused bilinear (G) + argmax to u8, the semantic export

```c
typedef struct {
  const float *x; long xn, xh, xw; int N, IH, IW, C;  /* NHWC logits, C <= PT2N_UPARG_MAXC (32) */
  uint8_t *y; long yn, yh; int OH, OW;              /* class map, pixel stride 1 */
  pt2n_axis_t th, tw;
  int dom;                                           /* 1: exact dominance shortcut (use it) */
  long rpt, ntr; int cw, xs, wide;                   /* derived */
} pt2n_upargmax_t;
static int pt2n_upargmax(pt2n_upargmax_t *u); /* 0, or -1 without running: C > 32 or extreme downscaling */
```

The result is `y[n, oh, ow] = argmax_c bilinear_G(x)[n, c, oh, ow]`, and the 19x1024x2048 fp32 tensor is never
materialised. Per task (an output row band) and column chunk, the kernel works as follows:
1. The two needed input rows are transposed to planar `X[c][col]`.
2. Each row is interpolated horizontally once into planar `T[c][ow]`. Eight output columns take one load of 8
   neighbouring input columns, two `vpermps` and torch's two products and sum.
3. Every output row of the band computes `T0 lh0 + T1 lh1` per channel, in torch's order. A running per-lane
   (max, index) keeps the first maximum. Each step handles 2 rows x 16 columns.

Dominance (section 4.3) skips most of the per-channel work. On the real logits, 82-95% of input cells have a single
possible class; the other cells average 2.1 candidate classes.

If a chunk's input rows contain NaN, inf or |v| >= 2^125, a scalar reference path takes over and reproduces torch's
NaN rule. With width ratios just above 1, or with downscaling, 8 output columns can span more than 8 input columns;
then the lane-by-lane path runs (same values). For OW >= IW and C <= 32 the call never returns -1.

### 3.4 `pt2n_argmax_u8`

```c
typedef struct { const float *x; long xn, xh, xw; int N, H, W, C; uint8_t *y; long yn, yh; long rpt, ntr; } pt2n_argmax_t;
static void pt2n_argmax_u8(pt2n_argmax_t *a);  /* C <= 256 */
```

This follows torch.argmax semantics: the first maximum wins, NaN counts as the largest (the first NaN wins), and
+0 == -0. It is a scalar loop, meant only for the unfused case (a CL-order upsample, or an argmax without an
upsample before it).

### 3.5 `pt2n_depth_tail`: clamp, exp(a x + b), bilinear x4, the depth export

```c
typedef struct {
  const float *x; long xn, xh, xw; int N, IH, IW;   /* the head's last conv output, 1 channel */
  float *y; long yn, yh; int OH, OW;                /* [N, 1, OH, OW], pixel stride 1 */
  float lo, hi, a, b;                               /* -4, 5, cal_a, cal_b */
  pt2n_axis_t th, tw;
  long rpt, ntr; int cw, wide;                      /* derived */
} pt2n_dtail_t;
static int pt2n_depth_tail(pt2n_dtail_t *u);         /* 0, or -1 only for > ~1000x downscaling */
PT2N_INLINE __m256 pt2n_exp_cr_ps(__m256 v);         /* exp of 8 floats, evaluated in double, rounded once */
```

The kernel computes `torch.exp(cal_a * out.clamp(-4, 5) + cal_b)` and then `F.interpolate(scale_factor=4,
bilinear, align_corners=True)`:
- The clamp propagates NaN.
- `a*x` and `+b` round separately, as torch's two ops do.
- The interpolation is torch's G order.
- Each exp is evaluated once per task and column chunk.

`pt2n_exp_cr_ps` works in double: Cody-Waite reduction, a degree-12 Taylor polynomial, a 2^n scale, then one rounding
to float. Its relative error before rounding is about 2^-51.

### 3.6 ConvTranspose2d(k = s, stride = s) and `pt2n_d2s`

The setting is ConvTranspose2d(Cin, Cout, k = s, stride = s, padding 0, output_padding 0, groups 1, dilation 1) with
`W: [Cin, Cout, s, s]`. It computes `y[co, s i + a, s j + b] = bias[co] + sum_ci x[ci, i, j] W[ci, co, a, b]`, so
each output pixel receives exactly one input pixel's contribution. It therefore equals a 1x1 conv to `s*s*Cout`
channels followed by depth-to-space:

```
W1[(a s + b) Cout + co, ci] = W[ci, co, a, b]     numpy: W.transpose(2, 3, 1, 0).reshape(s*s*Cout, Cin)
b1[(a s + b) Cout + co]     = bias[co]            numpy: np.tile(bias, s*s)
y[n, s i + a, s j + b, co]  = z[n, i, j, (a s + b) Cout + co]
```

The channel order is (a, b, co), not pixel_shuffle's (co, a, b). This makes the copy contiguous in NHWC: for fixed
(i, j, a), the `s*Cout` channels (b, co) are the s output pixels `s j .. s j + s - 1` of row `s i + a`, back to back.

That gives a zero-copy pattern of **s convs**. Conv a uses the weight rows `[a s Cout, (a + 1) s Cout)` of W1, and its
output (OC = s*Cout, OH = IH, OW = IW) is written straight into y with `.y = y + a*yh, .yh = s*yh, .yw = s*Cout`.

`pt2n_d2s` (struct `pt2n_d2s_t {x, xn, xh, xw, N, IH, IW, y, yn, yh, yw, Cout, s}`) does the copy when z was written
contiguously by a single conv. `dense_test.c` (`dt_convT_prepare` / `dt_convT_run`) implements both variants on the
engine's `pt2n_conv`.

## 4. Exactness

### 4.1 torch's order and its selection rule (`dense_torch_order.py`)

There were 10 cases x {scale_factor, size}: C = 1..256, s = 2/4/8, channels-last and NCHW inputs, C%8 tails. In every
case torch's output is bit-identical to the order the rule predicts (0 differing values), and the other order
differs. That the vectorised CL part uses V = 8 was confirmed on channels-last inputs.

### 4.2 Results (`dense_check.py --threads 1,8 --exp-sweep`: 0 failures at either thread count)

| Kernel | Inputs | Result |
|---|---|---|
| axis tables | 48 tables (12 shapes x align x sf/size) | bit-identical to the verified replica |
| `pt2n_bilinear` G / CL / direct G / CL V=16 | 12 random shapes (C 1..256, s 2/3/4/8, both align modes, sf and size, residual, strided in/out) plus 5 non-integer / downscaling sizes | bit-identical to torch (or to the numpy model where torch would take the other order) |
| `pt2n_bilinear` + residual | real depth up1 (CL) and up2 (G), n/s/m x 2 images | bit-identical to `interpolate(...) + feat` |
| `pt2n_argmax_u8` | ties, scattered NaN, an all-NaN pixel | identical to torch.argmax |
| `pt2n_upargmax` dom 0/1 | 11 random cases (gauss, coarse ties, smooth regions, NaN, +-inf, 3e38) plus 5 non-integer / downscaling cases | 0 pixels differ from interpolate + argmax |
| `pt2n_upargmax` dom 0/1 | real logits, n/s/m x 2 images | 0 of 2,097,152 pixels differ from the module's export output |
| `pt2n_upargmax` refusals | C = 40; a 154x downscale with 32 classes | returns -1 and writes nothing |
| `pt2n_depth_tail` | random 192x192, N=2 37x53, strided input, NaN, 2 non-integer sizes, real n/s/m x 2 | clamp, affine and interpolation bit-identical to `torch.interpolate(our exp)`; final map: 94.1-97.1% (real) / 98.0-98.3% (random) of pixels bit-identical to torch, max 3 ulp (4 on random), max relative error 2.63e-7; NaN pattern equal |
| exp | 2e7 uniform floats in [-6.5, 7.5]; exhaustive [-4.32, 6.72] (2.17e9 floats) | 0 differ from round_f32(exp_f64). torch.exp: 4.08% differ (max 1 ulp); ours vs torch: 95.9% identical, max 1 ulp |
| ConvTranspose (1 conv + d2s vs 2 strided convs) | random 128->128 and 24->40 s=3, real n/m (3 maps) | the two variants bitwise equal; max error / max\|y\| vs fp64 1.0e-7..6.3e-7 (same as torch's own); vs torch: bit-identical on all 128->128 maps, 5.7e-8 on 24->40 (summation order, not guaranteed) |

The depth tail's exp range is [-4.32, 6.72] because the clamp limits the input to [-4, 5], cal_a = 1, and cal_b lies
in [-0.317, 1.715] for n..x.

### 4.3 Why the dominance shortcut is exact

Take one class c and the four input corners of a "cell" (input columns w, w+1 and rows h0, h1). Let lo_c / hi_c be the
corners' min / max, A the largest |corner| over all classes, and u = 2^-24.

**Error bound.** With torch's operations,
`v = fl(fl(fl(T0 lh0) + fl(T1 lh1)))` and `T = fl(fl(x w0) + fl(x' w1))`. The weights are non-negative and each pair
sums to 1 within u. The rounding error of T is at most 2uA(1+u)^2, and the outer sum adds another 2uA(1+O(u)). The
weight sums move the exact interpolant at most 2uA outside [lo_c, hi_c]. So every logit of every output pixel in the
cell lies in `[lo_c - e, hi_c + e]` with `e <= 6.1 uA`.

**The test.** Let `M = max_c lo_c`, attained by class m. A class with `hi_c < thr = M - (2^-19 A + 2^-100)` is
excluded, where thr is computed in float with at most uA of error. For an excluded class,
`v_c < thr + e <= M - 32uA(1-u)^2 + uA + e < M - e <= v_m`. Since 32uA(1-u)^2 >= 13.2uA, the inequality is strict:
class c is below m at every pixel of the cell, so it can never be the argmax, not even through a tie.

**How the shortcut uses it.**
- A cell with one candidate fixes the class of all its output pixels.
- A 16-column group whose cells all have one candidate copies their classes.
- Any other group runs the argmax over the union of its cells' candidates, in ascending order, so ties still go to
  the lower index.

The 2^-100 term covers A = 0 and FTZ (absolute errors <= 2^-126 per operation). Because a chunk with |v| >= 2^125 or
NaN takes the reference path, nothing overflows.

## 5. Indicative timings (`dense_bench.py --reps 60`, final code; load 24 of 24 logical CPUs busy)

All times are milliseconds, given as median | min. Our times are measured in C. Torch times include its Python
dispatch, which is what a torch user pays. Real tensors from depth_n_0 / sem_n_0.

| op (YOLO26n shapes) | ours, 1 thread (CPU 10) | torch, 1 thread | ours, 8 threads (P-cores) | torch, 8 threads |
|---|---|---|---|---|
| depth up1: x2 bilinear (ac) + add, 256x24x24 (CL) | 0.100 \| 0.097 | 1.63 \| 1.32 | 0.008 \| 0.008 | 0.64 \| 0.48 |
| depth up2: same, 256x48x48 (G) | 1.90 \| 0.80 | 10.4 \| 8.7 | 0.042 \| 0.041 | 3.40 \| 2.12 |
| depth ConvTranspose 128->128 k2s2 at 96x96: 2 strided 1x1 convs | 12.4 \| 8.9 | 39.9 \| 31.0 (nn.ConvTranspose2d) | 1.05 \| 0.94 | 11.6 \| 8.1 |
| same: 1 conv to 512 + d2s (d2s alone: 2.9 \| 1.5) | 14.2 \| 10.2 | | 1.33 \| 1.06 (d2s 0.10) | |
| depth tail: clamp, exp, x4 (ac), 192->768 | 0.080 \| 0.079 | 2.43 \| 1.76 | 0.014 \| 0.014 | 0.80 \| 0.57 |
| sem: fused x8 bilinear + argmax -> u8, 19x128x256 | 1.12 \| 1.05 | 595 \| 554 | 0.23 \| 0.20 | 262 \| 241 |
| same, dominance off | 3.39 \| 3.03 | | 0.52 \| 0.51 | |
| sem unfused: bilinear 19 ch to 1024x2048 (159 MB) + argmax_u8 | 22.3 + 34.9 \| 12.1 + 23.2 | interp 150 \| 131, argmax 423 \| 386 | 6.4 + 5.7 \| 4.4 + 3.4 | 32 \| 19, 211 \| 205 |

Two earlier runs at 15-23 busy CPUs gave the same picture: sem fused 1.05-1.07 ms at 1 thread and 0.20-0.21 ms at 8;
depth tail 0.076-0.077 / 0.013; up2 min 0.54-0.76 ms.

up2 is memory-bound (19 MB of residual and output traffic), hence its wide spread between median and min. The
ConvTranspose time is the existing `pt2n_conv`. The zero-copy 2-conv form avoids the 1.5 ms d2s copy at 1 thread,
and it is what the frontend already emits.

## 6. Integration steps for the compiler agent

What already exists in the tree (I read it, did not change it):
- frontend handlers `upsample_bilinear` (attrs `align_corners`, `sf`, `order`), `argmax`, and `_conv_t2` (two 1x1
  convs plus reshape/permute/cat views);
- `passes.fuse_dense_heads`, which produces `upargmax` / `argmax_u8` / `depth_tail`;
- the op sets in `ir.py` / `layout.py`, and `refeval.py`.

The `_conv_t2` weights `W'_dy[(dx, o), c] = W[c, o, dy, dx]` equal the row block `dy` of W1 above, so its views are
the zero-copy pattern of section 3.6. That pattern is verified bit-identical to 1 conv + d2s and to torch.

While I was finishing, `codegen.py` gained emitters for all four ops (`op_upsample_bilinear`, `op_upargmax`,
`op_argmax_u8`, `op_depth_tail`), the include, and load-time axis tables (`dense_decl` / `dense_init`). I checked them
against the API: they match, and the default `.clv = 0` means 8. My kernels' later change to return `int` from
`pt2n_upargmax` / `pt2n_depth_tail` keeps those call sites compiling. Steps 1-3 and 5-7 below are already done that
way. The open items are step 5's fuse condition (`OW >= IW`), the optional step 4 and step 9.

The full list, for reference:

1. **Include.** If any of these four ops is present, emit `#include "q8_dense.h"` after `pt2n_runtime.h`, as for
   `q8_wino.h`.
2. **Axis tables, per node, computed once.** A static local inside the node's block works because `pt2n_run` is not
   re-entrant:
   ```c
   { static int32_t ax[PT2N_AXIS_WORDS(OH) + PT2N_AXIS_WORDS(OW)]; static pt2n_axis_t th, tw; static int rdy;
     if (!rdy) { pt2n_axis_init(&th, ax, IH, OH, AC, SH); pt2n_axis_init(&tw, ax + PT2N_AXIS_WORDS(OH), IW, OW, AC, SW); rdy = 1; }
     ...kernel struct with .th = th, .tw = tw...; }
   ```
   Here `SH, SW = attrs["sf"] or (0.0, 0.0)`, emitted with `repr()` (a C double; the kernel takes `(float)(1.0/sf)`
   like torch), and `AC = int(attrs["align_corners"])`.
3. **`upsample_bilinear`.** Emit `pt2n_bilin_t u = {.x, .xn = xs[0], .xh = xs[2], .xw = xs[3], .N, .IH, .IW, .C, .y,
   .yn = ys[0], .yh = ys[2], .yw = ys[3], .OH, .OW, .th, .tw, .order = attrs["order"] == "CL" ? PT2N_BILIN_CL :
   PT2N_BILIN_G, .clv = 8}; pt2n_bilinear(&u);`. Assert channel stride 1 on x and y, as `op_upsample` does.
4. **Optional residual fusion** (saves one pass over the output; about 9.4 MB at up2). This applies to
   `upsample_bilinear -> binary add(·, r)` where the upsample output's only user is the add and r has the output's
   shape. Set `.r, .rn, .rh, .rw` from r's NHWC strides and write into the add's output. r may be that output buffer
   itself (in place), but x must not alias y. `refeval` then needs `interpolate(x) + r`.
5. **`upargmax`.** Emit `pt2n_upargmax_t u = {x fields..., .y = (uint8_t *)ptr, .yn = ys[0], .yh = ys[1], .OH, .OW,
   .th, .tw, .dom = 1}; pt2n_upargmax(&u);` and assert `ys[2] == 1`. Add `OW >= IW` (and `OH >= IH`) to the fuse
   condition in `fuse_dense_heads`, next to `C <= 32`. The call can then never return -1, and the return value can
   be ignored.
6. **`argmax_u8`.** Emit `pt2n_argmax_t a = {.x, .xn, .xh, .xw, .N, .H, .W, .C, .y = (uint8_t *)ptr, .yn = ys[0],
   .yh = ys[1]}; pt2n_argmax_u8(&a);`.
7. **`depth_tail`.** Emit `pt2n_dtail_t u = {.x, .xn = xs[0], .xh = xs[2], .xw = xs[3], .N, .IH, .IW, .y,
   .yn = ys[0], .yh = ys[2], .OH, .OW, .lo, .hi, .a, .b, .th, .tw}; pt2n_depth_tail(&u);` and assert `ys[3] == 1`.
   Emit the constants as C99 hex floats (`float.hex(v) + "f"`) so they round-trip exactly. The kernel replaces the
   unfused path through `pt2n_expf1` (Cephes), whose accuracy I did not measure.
8. **Memplan.** Nothing to add: no scratch, and outputs are ordinary tensors (u8 maps are 2 MB). The semantic
   export's 159 MB full-resolution logits disappear from the arena.
9. **Validation.** Compare the built DLL with the PyTorch module in export mode.
   - Semantic (`model[-1].export = True; .format = "onnx"`): expect an identical u8 map for an fp32 build.
   - Depth: expect the depth map within 3 ulp, with the rest of the network contributing its own fp32 differences.
   - `dense_dump.py` shows how to set export mode and capture head inputs.

## 7. int8 (FPQ) notes

The new kernels are fp32 on purpose. They are cheap, and their exactness (argmax decisions, exp) is defined on fp32
values. The int8 gains are on the convs around them, with the existing machinery:
- **Semantic classifier.** Conv3x3(c, c) + SiLU can emit FPQ codes (floor L = -0.28). The 1x1 Conv(c -> 19) reads
  them zero-copy as a pointwise consumer. The 19 logits have no activation, are signed and have no floor, so they
  stay fp32 into `upargmax`. In an int8 build the logits differ from torch's, so the map is exact relative to the
  engine's own fp32 logits. The dominance proof does not depend on where the logits come from.
- **Depth.** The proj 1x1 convs read the backbone's SiLU codes. head[0] Conv3x3(256 -> 128) + SiLU emits codes that
  both ConvTranspose 1x1 halves read zero-copy; the int8 weight codes of the lowered `[4 Cout, Cin, 1, 1]` weight
  split by the same row blocks. head[2]'s SiLU codes feed head[3] (1x1, 64 -> 1).
- **Stays fp32.** The upsample + add outputs and the ConvTranspose output feed 3x3 convs, which re-grid per tile
  from fp32. head[3]'s output (no activation) feeds `depth_tail`.
- **Not implemented** (small gain): an FPQ-codes input to `pt2n_bilinear` (x = L + D U per pixel), useful if a
  refine conv emitted codes only. A codes output from upsample + add would need the add's floor (2L ≈ -0.56,
  q8plan `output_floor`).

## 8. Limits

- `pt2n_argmax_u8` is scalar (23 ms at 1 thread on the 159 MB tensor). The YOLO26 export never uses it, because the
  fused kernel covers that path.
- CL with torch's AVX-512 kernels would need `clv = 16`. It is implemented and tested against the numpy model, but
  this CPU's torch uses V = 8.
- The exp cannot match MKL bit for bit. If a bit-exact depth map is ever needed, the only option would be to call
  MKL's vmsExp (HA).
- Bit-exactness assumes FTZ/DAZ never matters (no subnormal logits / products) and the engine's compile flags.
