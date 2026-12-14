/* q8_dense.h: kernels of the YOLO26 dense-prediction heads (Depth and SemanticSegment exports), fp32.
 *
 * Included by generated code after pt2n_runtime.h (like q8_wino.h). Layout: the engine's fp32 activation layout, NHWC
 * with channel stride 1 and arbitrary n / h / w element strides (pt2n_conv_t's x / y convention). Every kernel runs on
 * the pool through pt2n_parallel (tasks = output row bands; call it from pt2n_run, not from inside a task); its
 * buffers live on the task's stack (<= ~110 KB, pt2n_upargmax), so no arena scratch is needed.
 *
 *   pt2n_axis_init      torch's per-axis bilinear source indices and weights (ATen/native/UpSample.h), once per shape
 *   pt2n_bilinear       bilinear resize (any ratio, align_corners either way) + optional residual add, bit-identical
 *                       to F.interpolate on this torch build in either of its two CPU rounding orders (see "orders")
 *   pt2n_upargmax       fused bilinear (order G) + argmax over channels -> u8 class map (the semantic export), never
 *                       materialising the upsampled logits; bit-identical to torch's interpolate().argmax(1)
 *   pt2n_argmax_u8      argmax over channels of an NHWC tensor -> u8 (torch semantics: first maximum, NaN wins)
 *   pt2n_depth_tail     fused clamp(lo, hi) -> a*x + b -> exp -> bilinear (order G), single channel (the depth export)
 *   pt2n_d2s            NHWC depth-to-space for the ConvTranspose2d(k = s, stride = s) lowering (see "ConvTranspose")
 *
 * Exactness rules (research/kernels/dense_check.py verifies them against torch on random and real feature maps):
 *   - value arithmetic uses explicit mul / add intrinsics in torch's operation order, never FMA; build with clang's
 *     default -ffp-contract=on (zig cc) or off, NOT -ffast-math / -ffp-contract=fast. The scalar table code also
 *     carries a contraction barrier (PT2N_FPB), so it is safe under any contraction mode.
 *   - the engine runs with FTZ/DAZ (pt2n_run): results can differ from torch only where an operand or a product is
 *     subnormal (|v| < 1.2e-38), which real activations never are.
 *
 * Orders. torch's CPU bilinear (aten/src/ATen/native/cpu/UpSampleKernel.cpp, torch 2.15) has two kernels:
 *   G  (upsample_non_separable_Nd_kernel_impl):  y = (x00 lw0 + x01 lw1) lh0 + (x10 lw0 + x11 lw1) lh1
 *   CL (upsample_linear_channels_last):          w00 = lh0 lw0, w01 = lh0 lw1, w10 = lh1 lw0, w11 = lh1 lw1;
 *        channels [0, C - C % V):  y = x00 w00 + (x01 w01 + (x10 w10 + x11 w11))      (Vectorized, V = 8 on AVX2)
 *        the C % V tail channels:  y = ((x00 w00 + x01 w01) + x10 w10) + x11 w11      (scalar loop)
 *   torch takes CL when (channels-last input and C > 3) or OH + OW <= 128 or (1 thread and C == 3), else G
 *   (_use_channels_last_kernel_2d). pt2n_bilin_torch_order() encodes the rule. YOLO26 depth: 24->48 is CL, 48->96 and
 *   the 192->768 export tail are G; the semantic 128x256->1024x2048 export is G.
 */
#ifndef Q8_DENSE_H
#define Q8_DENSE_H

#ifndef PT2N_DENSE_TBUF
#define PT2N_DENSE_TBUF 16384 /* floats (64 KB of stack): the two horizontally interpolated rows of one task */
#endif
#ifndef PT2N_DENSE_XBUF
#define PT2N_DENSE_XBUF 8192 /* floats (32 KB): planar input chunk of pt2n_upargmax / exp row of pt2n_depth_tail */
#endif
#ifndef PT2N_UPARG_MAXC
#define PT2N_UPARG_MAXC 32 /* pt2n_upargmax: channels (classes) supported; candidate masks are 32-bit */
#endif

/* contraction barrier: v must be materialised as a rounded fp32 value here (blocks a*b + c -> fma across it) */
#define PT2N_FPB(v) __asm__ volatile("" : "+x"(v))

/* ============================================================================ axis tables
 * torch, per output index d of one axis (float opmath; UpSample.h):
 *   scale = align ? (float)(in - 1) / (out - 1) : (sf > 0 ? (float)(1.0 / sf) : (float)in / out)
 *   real  = align ? scale * d : max(scale * (d + 0.5f) - 0.5f, 0)        (two roundings, no fma)
 *   i0 = min(floor(real), in - 1), i1 = i0 + (i0 < in - 1), l1 = clamp(real - i0, 0, 1), l0 = 1 - l1
 *   out == in: i0 = i1 = d, l0 = 1, l1 = 0.
 * sf is the scale factor torch received (F.interpolate(scale_factor=s) passes it; size=... passes none: sf = 0). For
 * the integer factors 2, 4, 8 both give the same tables. Stored structure-of-arrays with PT2N_AXIS_PAD entries after
 * the end that repeat the last one (8-wide loads past the end stay valid). Pure function of its arguments: compute
 * once (model init) into static storage of PT2N_AXIS_WORDS(out) 32-bit words. */
typedef struct {
  const int32_t *i0, *i1;
  const float *l0, *l1;
  int in, out;
} pt2n_axis_t;
#define PT2N_AXIS_PAD 16
#define PT2N_AXIS_WORDS(out) (4L * ((long)(out) + PT2N_AXIS_PAD))

static void pt2n_axis_init(pt2n_axis_t *a, void *mem, int in, int out, int align, double scale_factor) {
  const long st = (long)out + PT2N_AXIS_PAD;
  int32_t *i0 = (int32_t *)mem, *i1 = i0 + st;
  float *l0 = (float *)(i1 + st), *l1 = l0 + st;
  float scale;
  if (align)
    scale = out > 1 ? (float)(in - 1) / (float)(out - 1) : 0.0f;
  else
    scale = scale_factor > 0.0 ? (float)(1.0 / scale_factor) : (float)in / (float)out;
  for (long d = 0; d < st; d++) {
    const long e = d < out ? d : out - 1; /* padding repeats the last entry */
    if (out == in) {
      i0[d] = i1[d] = (int32_t)e;
      l0[d] = 1.0f, l1[d] = 0.0f;
      continue;
    }
    float real;
    if (align) {
      real = scale * (float)e;
    } else {
      float c = (float)e + 0.5f;
      PT2N_FPB(c);
      float p = scale * c;
      PT2N_FPB(p);
      real = p - 0.5f;
      if (real < 0.0f) real = 0.0f;
    }
    long k = (long)floorf(real);
    if (k > in - 1) k = in - 1;
    float lam = real - (float)k;
    lam = lam < 0.0f ? 0.0f : lam;
    lam = lam > 1.0f ? 1.0f : lam;
    i0[d] = (int32_t)k;
    i1[d] = (int32_t)(k + (k < in - 1 ? 1 : 0));
    l1[d] = lam;
    l0[d] = 1.0f - lam;
  }
  a->i0 = i0, a->i1 = i1, a->l0 = l0, a->l1 = l1, a->in = in, a->out = out;
}

enum { PT2N_BILIN_G = 0, PT2N_BILIN_CL = 1 };
/* torch's choice (UpSampleKernel.cpp, upsample_bilinear2d_kernel_impl_float) for a float input of C channels resized
 * to OH x OW; channels_last: the reference input tensor is channels-last contiguous (torch's own memory format, not
 * ours); torch_threads: at::get_num_threads() of the reference run (only matters for C == 3) */
static inline int pt2n_bilin_torch_order(long C, long OH, long OW, int channels_last, int torch_threads) {
  return ((channels_last && C > 3) || OH + OW <= 128 || (torch_threads == 1 && C == 3)) ? PT2N_BILIN_CL : PT2N_BILIN_G;
}

/* ============================================================================ bilinear resize (NHWC)
 * y[n, oh, ow, c] = bilinear(x)[n, c, oh, ow] (+ r[n, oh, ow, c] when r != NULL: torch's separate `out + feat`, one
 * more rounding after the interpolation), in torch's order `order` (PT2N_BILIN_G or _CL). clv: torch's
 * Vectorized<float>::size() for the CL tail split (8 for torch's AVX2 kernels, 16 for its AVX-512 ones; 0 = 8).
 *   G:  separable. Each task keeps the horizontally interpolated input rows T_h = x[h, i0] lw0 + x[h, i1] lw1 (exactly
 *       the inner sums of torch's G) in a two-row ring, so every T row is computed once per task, and writes
 *       y = T_h0 lh0 + T_h1 lh1. Columns are processed in chunks so the ring fits PT2N_DENSE_TBUF; when even one
 *       column does not (C > TBUF / 2), the direct per-pixel G evaluation (same operations) runs instead.
 *   CL: direct per output pixel with the four 2-D weights, vector part and tail in torch's two associations.
 * Tasks: n x bands of rpt output rows (G: >= 2 source-row steps per task so the ring is reused). */
typedef struct {
  const float *x;
  long xn, xh, xw;
  int N, IH, IW, C;
  float *y;
  long yn, yh, yw;
  int OH, OW;
  const float *r; /* optional residual, same shape as y */
  long rn, rh, rw;
  pt2n_axis_t th, tw; /* pt2n_axis_init(IH -> OH), (IW -> OW) */
  int order, clv;
  int direct; /* 1: force the direct (non-separable) G evaluation (tests) */
  /* derived by pt2n_bilinear */
  long rpt, ntr;
  int cw, cp;
} pt2n_bilin_t;

PT2N_INLINE __m256 pt2n_lerp2(__m256 a, __m256 wa, __m256 b, __m256 wb) {
  return _mm256_add_ps(_mm256_mul_ps(a, wa), _mm256_mul_ps(b, wb));
}

/* horizontal pass of one input row xr over output columns [ow0, ow0 + nc): T[j * cp + c], cp = C rounded up to 8 */
PT2N_INLINE void pt2n_bilin_hrow(const pt2n_bilin_t *u, const float *xr, long ow0, int nc, float *T) {
  const int C = u->C, cp = u->cp, full = C & ~7, rem = C & 7;
  const long xw = u->xw;
  const __m256i m = pt2n_mask(rem);
  for (int j = 0; j < nc; j++) {
    const long ow = ow0 + j;
    const float *p0 = xr + (long)u->tw.i0[ow] * xw, *p1 = xr + (long)u->tw.i1[ow] * xw;
    const __m256 w0 = _mm256_set1_ps(u->tw.l0[ow]), w1 = _mm256_set1_ps(u->tw.l1[ow]);
    float *t = T + (long)j * cp;
    int c = 0;
    for (; c < full; c += 8) _mm256_store_ps(t + c, pt2n_lerp2(_mm256_loadu_ps(p0 + c), w0, _mm256_loadu_ps(p1 + c), w1));
    if (rem) _mm256_store_ps(t + c, pt2n_lerp2(_mm256_maskload_ps(p0 + c, m), w0, _mm256_maskload_ps(p1 + c, m), w1));
  }
}

/* two-row ring: slot holding input row h (computing it with `fill` if absent) without evicting slot `keep` */
#define PT2N_RING_GET(rid, h, keep, slot_out, FILL)                                                                    \
  do {                                                                                                                 \
    int s_ = (rid)[0] == (h) ? 0 : ((rid)[1] == (h) ? 1 : -1);                                                         \
    if (s_ < 0) {                                                                                                      \
      s_ = (keep) >= 0 ? 1 - (keep) : ((rid)[0] <= (rid)[1] ? 0 : 1);                                                  \
      FILL;                                                                                                            \
      (rid)[s_] = (h);                                                                                                 \
    }                                                                                                                  \
    (slot_out) = s_;                                                                                                   \
  } while (0)

PT2N_INLINE void pt2n_bilin_g_body(const pt2n_bilin_t *u, long task) {
  const long n = task / u->ntr, rt = task % u->ntr;
  const long oh0 = rt * u->rpt, oh1 = PT2N_MIN((long)u->OH, oh0 + u->rpt);
  const int C = u->C, cp = u->cp, cw = u->cw, full = C & ~7, rem = C & 7;
  const __m256i m = pt2n_mask(rem);
  const float *xb = u->x + n * u->xn;
  float *yb = u->y + n * u->yn;
  const float *rb = u->r ? u->r + n * u->rn : NULL;
  _Alignas(32) float tb[PT2N_DENSE_TBUF];
  float *slot[2] = {tb, tb + (long)cw * cp};
  for (long ow0 = 0; ow0 < u->OW; ow0 += cw) {
    const int nc = (int)PT2N_MIN((long)cw, u->OW - ow0);
    long rid[2] = {-1, -1};
    for (long oh = oh0; oh < oh1; oh++) {
      const long h0 = u->th.i0[oh], h1 = u->th.i1[oh];
      int s0, s1;
      PT2N_RING_GET(rid, h0, (rid[0] == h1 ? 0 : (rid[1] == h1 ? 1 : -1)), s0,
                    pt2n_bilin_hrow(u, xb + h0 * u->xh, ow0, nc, slot[s_]));
      PT2N_RING_GET(rid, h1, s0, s1, pt2n_bilin_hrow(u, xb + h1 * u->xh, ow0, nc, slot[s_]));
      const __m256 a0 = _mm256_set1_ps(u->th.l0[oh]), a1 = _mm256_set1_ps(u->th.l1[oh]);
      const float *T0 = slot[s0], *T1 = slot[s1];
      float *yr = yb + oh * u->yh + ow0 * u->yw;
      if (rb) {
        const float *rr = rb + oh * u->rh + ow0 * u->rw;
        for (int j = 0; j < nc; j++) {
          const float *t0 = T0 + (long)j * cp, *t1 = T1 + (long)j * cp, *rp = rr + (long)j * u->rw;
          float *yp = yr + (long)j * u->yw;
          int c = 0;
          for (; c < full; c += 8)
            _mm256_storeu_ps(yp + c, _mm256_add_ps(pt2n_lerp2(_mm256_load_ps(t0 + c), a0, _mm256_load_ps(t1 + c), a1),
                                                   _mm256_loadu_ps(rp + c)));
          if (rem)
            _mm256_maskstore_ps(yp + c, m, _mm256_add_ps(pt2n_lerp2(_mm256_load_ps(t0 + c), a0, _mm256_load_ps(t1 + c), a1),
                                                         _mm256_maskload_ps(rp + c, m)));
        }
      } else {
        for (int j = 0; j < nc; j++) {
          const float *t0 = T0 + (long)j * cp, *t1 = T1 + (long)j * cp;
          float *yp = yr + (long)j * u->yw;
          int c = 0;
          for (; c < full; c += 8)
            _mm256_storeu_ps(yp + c, pt2n_lerp2(_mm256_load_ps(t0 + c), a0, _mm256_load_ps(t1 + c), a1));
          if (rem) _mm256_maskstore_ps(yp + c, m, pt2n_lerp2(_mm256_load_ps(t0 + c), a0, _mm256_load_ps(t1 + c), a1));
        }
      }
    }
  }
}

/* direct evaluation, one output pixel at a time: G (non-separable form of the same operations) or CL */
PT2N_INLINE __m256 pt2n_bilin_px_g(const float *p00, const float *p01, const float *p10, const float *p11, __m256i m,
                                   int full, __m256 w0, __m256 w1, __m256 a0, __m256 a1) {
  const __m256 x00 = pt2n_ldm(p00, m, full), x01 = pt2n_ldm(p01, m, full);
  const __m256 x10 = pt2n_ldm(p10, m, full), x11 = pt2n_ldm(p11, m, full);
  return pt2n_lerp2(pt2n_lerp2(x00, w0, x01, w1), a0, pt2n_lerp2(x10, w0, x11, w1), a1);
}
PT2N_INLINE void pt2n_bilin_direct_body(const pt2n_bilin_t *u, long task, const int cl) {
  const long n = task / u->ntr, rt = task % u->ntr;
  const long oh0 = rt * u->rpt, oh1 = PT2N_MIN((long)u->OH, oh0 + u->rpt);
  const int C = u->C;
  const int V = u->clv > 0 ? u->clv : 8;
  const int cv = cl ? C - C % V : C; /* CL: torch's vectorized channels; the rest take the scalar association */
  const float *xb = u->x + n * u->xn;
  float *yb = u->y + n * u->yn;
  const float *rb = u->r ? u->r + n * u->rn : NULL;
  for (long oh = oh0; oh < oh1; oh++) {
    const float *x0 = xb + (long)u->th.i0[oh] * u->xh, *x1 = xb + (long)u->th.i1[oh] * u->xh;
    const float lh0 = u->th.l0[oh], lh1 = u->th.l1[oh];
    const __m256 a0 = _mm256_set1_ps(lh0), a1 = _mm256_set1_ps(lh1);
    for (long ow = 0; ow < u->OW; ow++) {
      const long o0 = (long)u->tw.i0[ow] * u->xw, o1 = (long)u->tw.i1[ow] * u->xw;
      const float lw0 = u->tw.l0[ow], lw1 = u->tw.l1[ow];
      const float *p00 = x0 + o0, *p01 = x0 + o1, *p10 = x1 + o0, *p11 = x1 + o1;
      float *yp = yb + oh * u->yh + ow * u->yw;
      const float *rp = rb ? rb + oh * u->rh + ow * u->rw : NULL;
      if (!cl) {
        const __m256 w0 = _mm256_set1_ps(lw0), w1 = _mm256_set1_ps(lw1);
        for (int c = 0; c < C; c += 8) {
          const int nr = PT2N_MIN(8, C - c), full = nr == 8;
          const __m256i m = pt2n_mask(nr);
          __m256 v = pt2n_bilin_px_g(p00 + c, p01 + c, p10 + c, p11 + c, m, full, w0, w1, a0, a1);
          if (rp) v = _mm256_add_ps(v, pt2n_ldm(rp + c, m, full));
          pt2n_stm(yp + c, v, m, full);
        }
        continue;
      }
      const __m256 w00 = _mm256_set1_ps(lh0 * lw0), w01 = _mm256_set1_ps(lh0 * lw1);
      const __m256 w10 = _mm256_set1_ps(lh1 * lw0), w11 = _mm256_set1_ps(lh1 * lw1);
      int c = 0;
      for (; c < cv; c += 8) { /* cv is a multiple of V, hence of 8 */
        __m256 v = _mm256_add_ps(
            _mm256_mul_ps(_mm256_loadu_ps(p00 + c), w00),
            _mm256_add_ps(_mm256_mul_ps(_mm256_loadu_ps(p01 + c), w01),
                          _mm256_add_ps(_mm256_mul_ps(_mm256_loadu_ps(p10 + c), w10), _mm256_mul_ps(_mm256_loadu_ps(p11 + c), w11))));
        if (rp) v = _mm256_add_ps(v, _mm256_loadu_ps(rp + c));
        _mm256_storeu_ps(yp + c, v);
      }
      for (; c < C; c += 8) {
        const int nr = PT2N_MIN(8, C - c), full = nr == 8;
        const __m256i m = pt2n_mask(nr);
        __m256 v = _mm256_add_ps(_mm256_mul_ps(pt2n_ldm(p00 + c, m, full), w00), _mm256_mul_ps(pt2n_ldm(p01 + c, m, full), w01));
        v = _mm256_add_ps(v, _mm256_mul_ps(pt2n_ldm(p10 + c, m, full), w10));
        v = _mm256_add_ps(v, _mm256_mul_ps(pt2n_ldm(p11 + c, m, full), w11));
        if (rp) v = _mm256_add_ps(v, pt2n_ldm(rp + c, m, full));
        pt2n_stm(yp + c, v, m, full);
      }
    }
  }
}

static void pt2n_bilin_g_task(void *ctx, long task) { pt2n_bilin_g_body((const pt2n_bilin_t *)ctx, task); }
static void pt2n_bilin_gd_task(void *ctx, long task) { pt2n_bilin_direct_body((const pt2n_bilin_t *)ctx, task, 0); }
static void pt2n_bilin_cl_task(void *ctx, long task) { pt2n_bilin_direct_body((const pt2n_bilin_t *)ctx, task, 1); }

/* plan + run; returns the task function used (benchmarks) */
static pt2n_task_fn pt2n_bilinear(pt2n_bilin_t *u) {
  const long per_row = (long)u->OW * u->C;
  long min_rows = PT2N_MAX(1L, 32768L / PT2N_MAX(1L, per_row));
  u->cp = (u->C + 7) & ~7;
  const int sep = u->order == PT2N_BILIN_G && !u->direct && 2L * u->cp <= PT2N_DENSE_TBUF;
  if (sep) min_rows = PT2N_MAX(min_rows, 2 * PT2N_CDIV((long)u->OH, (long)u->IH));
  u->cw = sep ? (int)PT2N_MIN((long)u->OW, PT2N_DENSE_TBUF / 2 / u->cp) : 0;
  const long nt = pt2n_ntasks(u->OH, min_rows, 4);
  u->rpt = PT2N_CDIV((long)u->OH, nt);
  u->ntr = PT2N_CDIV((long)u->OH, u->rpt);
  const pt2n_task_fn fn = u->order == PT2N_BILIN_CL ? pt2n_bilin_cl_task : (sep ? pt2n_bilin_g_task : pt2n_bilin_gd_task);
  pt2n_parallel(fn, u, (long)u->N * u->ntr);
  return fn;
}

/* ============================================================================ argmax over channels -> u8
 * torch.argmax semantics (ReduceOps GreaterOrNan): the first maximum; NaN counts as the largest value (the first NaN
 * wins); +0 == -0. y[n, h, w] = argmax_c x[n, h, w, c] (pixel stride of y = 1). For C <= 256 (u8 indices). */
typedef struct {
  const float *x;
  long xn, xh, xw;
  int N, H, W, C;
  uint8_t *y;
  long yn, yh;
  long rpt, ntr;
} pt2n_argmax_t;

PT2N_INLINE int pt2n_argmax1(const float *p, int C) {
  int best = 0;
  float bv = p[0];
  if (bv != bv) return 0;
  for (int c = 1; c < C; c++) {
    const float v = p[c];
    if (v != v) return c;
    if (v > bv) bv = v, best = c;
  }
  return best;
}
static void pt2n_argmax_task(void *ctx, long task) {
  const pt2n_argmax_t *a = (const pt2n_argmax_t *)ctx;
  const long n = task / a->ntr, rt = task % a->ntr;
  const long h0 = rt * a->rpt, h1 = PT2N_MIN((long)a->H, h0 + a->rpt);
  for (long h = h0; h < h1; h++)
    for (long w = 0; w < a->W; w++) a->y[n * a->yn + h * a->yh + w] = (uint8_t)pt2n_argmax1(a->x + n * a->xn + h * a->xh + w * a->xw, a->C);
}
static void pt2n_argmax_u8(pt2n_argmax_t *a) {
  const long nt = pt2n_ntasks(a->H, PT2N_MAX(1L, 65536L / PT2N_MAX(1L, (long)a->W * a->C)), 4);
  a->rpt = PT2N_CDIV((long)a->H, nt);
  a->ntr = PT2N_CDIV((long)a->H, a->rpt);
  pt2n_parallel(pt2n_argmax_task, a, (long)a->N * a->ntr);
}

/* ============================================================================ fused bilinear (G) + argmax -> u8
 * The semantic export: y[n, oh, ow] = argmax_c bilinear(x)[n, c, oh, ow], x the NHWC logits (C <= PT2N_UPARG_MAXC).
 * Bit-identical to torch's F.interpolate(logits, ..., mode="bilinear") (order G; the caller checks that torch takes
 * G: pt2n_bilin_torch_order) followed by argmax(1): every logit is computed with torch's operations in torch's order,
 * v = (x00 lw0 + x01 lw1) lh0 + (x10 lw0 + x11 lw1) lh1, and the argmax keeps the first maximum. NaN (only from NaN
 * logits or from |logits| near FLT_MAX) would need torch's NaN-wins rule: a chunk whose input rows hold any value with
 * !(|v| < 2^125) is evaluated by the scalar reference path (pt2n_argmax1 on the same per-channel values) instead.
 *
 * Per task (a band of output rows) and column chunk: the two needed input rows are transposed to planar X[c][col]
 * (a two-row ring), each is interpolated horizontally once into planar T[c][ow] (8 output columns at a time: one load
 * of 8 neighbouring input columns, two vpermps for the i0 / i1 lanes, torch's two products and sum), and every output
 * row of the band computes v = T0 lh0 + T1 lh1 per channel with a running (max, index) per lane, 2 rows x 2 column
 * groups at a time (4 independent chains), writing 8 class bytes per group.
 *
 * Dominance (dom = 1, exact): every logit of the output pixels between input columns w, w + 1 and rows h0, h1 (a
 * "cell") lies in [lo_c - e, hi_c + e], lo_c / hi_c the min / max of the 4 corner values of class c and
 * e <= 6.1 u A (u = 2^-24, A = max |corner| over the classes; derivation in the report). A class whose hi_c is below
 * M - 2^-19 A - 2^-100 (M = max_c lo_c) is below the class attaining M at every pixel of the cell, so it is never the
 * argmax, not even by a tie: the cell's candidates are the other classes. A cell with one candidate fixes the class of
 * all its output pixels; an output column group whose cells all have one candidate copies their classes; any other
 * group runs the argmax over the union of its cells' candidates only (ascending, so ties still go to the first). */
typedef struct {
  const float *x;
  long xn, xh, xw;
  int N, IH, IW, C;
  uint8_t *y;
  long yn, yh;
  int OH, OW;
  pt2n_axis_t th, tw;
  int dom; /* 1: dominance shortcut (exact) */
  /* derived by pt2n_upargmax */
  long rpt, ntr;
  int cw, xs, wide;
} pt2n_upargmax_t;

/* input row h -> planar X[c * xs + j], j = column - iwlo, j < ncol (+ 8 padding columns); returns 1 if every value v
 * satisfies |v| < 2^125 (no NaN / inf / near-overflow) */
PT2N_INLINE int pt2n_uparg_xrow(const pt2n_upargmax_t *u, const float *xr, int iwlo, int ncol, float *X) {
  const int C = u->C, xs = u->xs;
  const long xw = u->xw;
  int j = 0;
  if (C >= 8) {
    /* 8 columns x 8 channels at a time: an 8 x 8 transpose */
    for (; j + 8 <= ncol; j += 8) {
      const float *p = xr + (long)(iwlo + j) * xw;
      int c = 0;
      for (; c + 8 <= C; c += 8) {
        const __m256 r0 = _mm256_loadu_ps(p + 0 * xw + c), r1 = _mm256_loadu_ps(p + 1 * xw + c);
        const __m256 r2 = _mm256_loadu_ps(p + 2 * xw + c), r3 = _mm256_loadu_ps(p + 3 * xw + c);
        const __m256 r4 = _mm256_loadu_ps(p + 4 * xw + c), r5 = _mm256_loadu_ps(p + 5 * xw + c);
        const __m256 r6 = _mm256_loadu_ps(p + 6 * xw + c), r7 = _mm256_loadu_ps(p + 7 * xw + c);
        const __m256 t0 = _mm256_unpacklo_ps(r0, r1), t1 = _mm256_unpackhi_ps(r0, r1);
        const __m256 t2 = _mm256_unpacklo_ps(r2, r3), t3 = _mm256_unpackhi_ps(r2, r3);
        const __m256 t4 = _mm256_unpacklo_ps(r4, r5), t5 = _mm256_unpackhi_ps(r4, r5);
        const __m256 t6 = _mm256_unpacklo_ps(r6, r7), t7 = _mm256_unpackhi_ps(r6, r7);
        const __m256 s0 = _mm256_shuffle_ps(t0, t2, 0x44), s1 = _mm256_shuffle_ps(t0, t2, 0xEE);
        const __m256 s2 = _mm256_shuffle_ps(t1, t3, 0x44), s3 = _mm256_shuffle_ps(t1, t3, 0xEE);
        const __m256 s4 = _mm256_shuffle_ps(t4, t6, 0x44), s5 = _mm256_shuffle_ps(t4, t6, 0xEE);
        const __m256 s6 = _mm256_shuffle_ps(t5, t7, 0x44), s7 = _mm256_shuffle_ps(t5, t7, 0xEE);
        float *q = X + (long)c * xs + j;
        _mm256_storeu_ps(q + 0 * xs, _mm256_permute2f128_ps(s0, s4, 0x20));
        _mm256_storeu_ps(q + 1 * xs, _mm256_permute2f128_ps(s1, s5, 0x20));
        _mm256_storeu_ps(q + 2 * xs, _mm256_permute2f128_ps(s2, s6, 0x20));
        _mm256_storeu_ps(q + 3 * xs, _mm256_permute2f128_ps(s3, s7, 0x20));
        _mm256_storeu_ps(q + 4 * xs, _mm256_permute2f128_ps(s0, s4, 0x31));
        _mm256_storeu_ps(q + 5 * xs, _mm256_permute2f128_ps(s1, s5, 0x31));
        _mm256_storeu_ps(q + 6 * xs, _mm256_permute2f128_ps(s2, s6, 0x31));
        _mm256_storeu_ps(q + 7 * xs, _mm256_permute2f128_ps(s3, s7, 0x31));
      }
      for (; c < C; c++)
        for (int k = 0; k < 8; k++) X[(long)c * xs + j + k] = p[k * xw + c];
    }
  }
  for (; j < ncol; j++) {
    const float *p = xr + (long)(iwlo + j) * xw;
    for (int c = 0; c < C; c++) X[(long)c * xs + j] = p[c];
  }
  /* padding = 8 copies of the last column (the right image edge reads only that column, so its cell stays tight),
   * then the finiteness check over the planar rows (padding included) */
  const __m256 lim = _mm256_set1_ps(0x1p125f), abm = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
  __m256 bad = _mm256_setzero_ps();
  for (int c = 0; c < C; c++) {
    float *q = X + (long)c * xs;
    _mm256_storeu_ps(q + ncol, _mm256_set1_ps(q[ncol - 1]));
    for (int k = 0; k < ncol; k += 8) bad = _mm256_or_ps(bad, _mm256_cmp_ps(_mm256_and_ps(_mm256_loadu_ps(q + k), abm), lim, _CMP_NLT_UQ));
  }
  return _mm256_movemask_ps(bad) == 0;
}

/* planar input row X -> planar horizontal row T[c * cw + j] for output columns ow0 + j, j < ncv (multiple of 8) */
PT2N_INLINE void pt2n_uparg_hrow(const pt2n_upargmax_t *u, const float *X, long ow0, int ncv, int iwlo, float *T) {
  const int C = u->C, xs = u->xs, cw = u->cw;
  for (int j = 0; j < ncv; j += 8) {
    const long ow = ow0 + j;
    const int base = u->tw.i0[ow];
    const __m256 w0 = _mm256_loadu_ps(u->tw.l0 + ow), w1 = _mm256_loadu_ps(u->tw.l1 + ow);
    if (!u->wide) { /* the 8 columns read input columns [base, base + 7] (checked by the planner) */
      const __m256i b = _mm256_set1_epi32(base);
      const __m256i k0 = _mm256_sub_epi32(_mm256_loadu_si256((const __m256i *)(u->tw.i0 + ow)), b);
      const __m256i k1 = _mm256_sub_epi32(_mm256_loadu_si256((const __m256i *)(u->tw.i1 + ow)), b);
      const float *xp = X + (base - iwlo);
      for (int c = 0; c < C; c++) {
        const __m256 v = _mm256_loadu_ps(xp + (long)c * xs);
        _mm256_store_ps(T + (long)c * cw + j,
                        pt2n_lerp2(_mm256_permutevar8x32_ps(v, k0), w0, _mm256_permutevar8x32_ps(v, k1), w1));
      }
    } else { /* downscaling-like tables: gather lane by lane (same operations) */
      _Alignas(32) float a[8], bb[8];
      for (int c = 0; c < C; c++) {
        for (int l = 0; l < 8; l++) {
          a[l] = X[(long)c * xs + u->tw.i0[ow + l] - iwlo];
          bb[l] = X[(long)c * xs + u->tw.i1[ow + l] - iwlo];
        }
        _mm256_store_ps(T + (long)c * cw + j, pt2n_lerp2(_mm256_load_ps(a), w0, _mm256_load_ps(bb), w1));
      }
    }
  }
}

PT2N_INLINE void pt2n_uparg_store8(uint8_t *dst, __m256i idx, int nv) {
  const __m128i w = _mm_packs_epi32(_mm256_castsi256_si128(idx), _mm256_extracti128_si256(idx, 1));
  const __m128i b = _mm_packus_epi16(w, w);
  if (nv >= 8) {
    _mm_storel_epi64((__m128i *)dst, b);
  } else {
    _Alignas(16) uint8_t t[16];
    _mm_store_si128((__m128i *)t, b);
    for (int k = 0; k < nv; k++) dst[k] = t[k];
  }
}

/* one channel step of the running argmax: v = t0 a0 + t1 a1; (m, idx) <- (v, c) where v > m */
#define PT2N_UA_UPD(m, idx, t0, a0, t1, a1, cv)                                                                        \
  do {                                                                                                                 \
    const __m256 v_ = pt2n_lerp2((t0), (a0), (t1), (a1));                                                              \
    const __m256 g_ = _mm256_cmp_ps(v_, (m), _CMP_GT_OQ);                                                              \
    (m) = _mm256_max_ps((m), v_);                                                                                      \
    (idx) = _mm256_max_epi32((idx), _mm256_and_si256(_mm256_castps_si256(g_), (cv)));                                  \
  } while (0)

/* argmax over the channels in list cl[0..nl) (ascending) of v = T0 a0 + T1 a1 for output rows (a, b) at columns
 * j .. j + 15 (2 x 2 chains); rows b may be absent (two = 0) */
PT2N_INLINE void pt2n_uparg_px16(const float *T0, const float *T1, int cw, const uint8_t *cl, int nl, int j, __m256 a0,
                                 __m256 a1, __m256 b0, __m256 b1, __m256i *ia, __m256i *ib) {
  const float *p0 = T0 + (long)cl[0] * cw + j, *p1 = T1 + (long)cl[0] * cw + j;
  __m256 t00 = _mm256_load_ps(p0), t01 = _mm256_load_ps(p0 + 8), t10 = _mm256_load_ps(p1), t11 = _mm256_load_ps(p1 + 8);
  __m256 ma0 = pt2n_lerp2(t00, a0, t10, a1), ma1 = pt2n_lerp2(t01, a0, t11, a1);
  __m256 mb0 = pt2n_lerp2(t00, b0, t10, b1), mb1 = pt2n_lerp2(t01, b0, t11, b1);
  __m256i xa0 = _mm256_set1_epi32(cl[0]), xa1 = xa0, xb0 = xa0, xb1 = xa0;
  for (int k = 1; k < nl; k++) {
    const int c = cl[k];
    const __m256i cv = _mm256_set1_epi32(c);
    p0 = T0 + (long)c * cw + j, p1 = T1 + (long)c * cw + j;
    t00 = _mm256_load_ps(p0), t01 = _mm256_load_ps(p0 + 8), t10 = _mm256_load_ps(p1), t11 = _mm256_load_ps(p1 + 8);
    PT2N_UA_UPD(ma0, xa0, t00, a0, t10, a1, cv);
    PT2N_UA_UPD(ma1, xa1, t01, a0, t11, a1, cv);
    PT2N_UA_UPD(mb0, xb0, t00, b0, t10, b1, cv);
    PT2N_UA_UPD(mb1, xb1, t01, b0, t11, b1, cv);
  }
  ia[0] = xa0, ia[1] = xa1, ib[0] = xb0, ib[1] = xb1;
}
PT2N_INLINE __m256i pt2n_uparg_px8(const float *T0, const float *T1, int cw, const uint8_t *cl, int nl, int j, __m256 a0,
                                   __m256 a1) {
  __m256 m = pt2n_lerp2(_mm256_load_ps(T0 + (long)cl[0] * cw + j), a0, _mm256_load_ps(T1 + (long)cl[0] * cw + j), a1);
  __m256i idx = _mm256_set1_epi32(cl[0]);
  for (int k = 1; k < nl; k++) {
    const int c = cl[k];
    PT2N_UA_UPD(m, idx, _mm256_load_ps(T0 + (long)c * cw + j), a0, _mm256_load_ps(T1 + (long)c * cw + j), a1,
                _mm256_set1_epi32(c));
  }
  return idx;
}

/* scalar reference path of one output row (non-finite inputs): torch's values, torch's NaN rule */
PT2N_INLINE void pt2n_uparg_row_ref(const float *T0, const float *T1, int cw, int C, float a0, float a1, int nc, uint8_t *dst) {
#ifdef __clang__
#pragma clang fp contract(off)
#endif
  float v[PT2N_UPARG_MAXC];
  for (int j = 0; j < nc; j++) {
    for (int c = 0; c < C; c++) {
      float p = T0[(long)c * cw + j] * a0;
      PT2N_FPB(p);
      float q = T1[(long)c * cw + j] * a1;
      PT2N_FPB(q);
      v[c] = p + q;
    }
    dst[j] = (uint8_t)pt2n_argmax1(v, C);
  }
}

/* candidate masks of the cells (w, w + 1), w = iwlo + k, k < ncell, for input rows X0, X1 (planar, stride xs):
 * cm[k] = classes that can be the argmax somewhere in the cell (dominance rule above) */
PT2N_INLINE void pt2n_uparg_cells(const pt2n_upargmax_t *u, const float *X0, const float *X1, int ncell, uint32_t *cm) {
  const int C = u->C, xs = u->xs;
  const __m256 abm = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
  for (int k = 0; k < ncell; k += 8) {
    /* lanes = 8 consecutive cells */
    __m256 M = _mm256_set1_ps(-INFINITY), A = _mm256_setzero_ps();
    __m256 hi[PT2N_UPARG_MAXC];
    for (int c = 0; c < C; c++) {
      const float *p0 = X0 + (long)c * xs + k, *p1 = X1 + (long)c * xs + k;
      const __m256 a = _mm256_loadu_ps(p0), b = _mm256_loadu_ps(p0 + 1), d = _mm256_loadu_ps(p1), e = _mm256_loadu_ps(p1 + 1);
      const __m256 lo = _mm256_min_ps(_mm256_min_ps(a, b), _mm256_min_ps(d, e));
      const __m256 h = _mm256_max_ps(_mm256_max_ps(a, b), _mm256_max_ps(d, e));
      hi[c] = h;
      M = _mm256_max_ps(M, lo);
      A = _mm256_max_ps(A, _mm256_max_ps(_mm256_and_ps(lo, abm), _mm256_and_ps(h, abm)));
    }
    /* thr = M - (2^-19 A + 2^-100): rounding of thr only lowers the bound's slack (32 u A vs the needed 12.2 u A) */
    const __m256 thr = _mm256_sub_ps(M, _mm256_fmadd_ps(A, _mm256_set1_ps(0x1p-19f), _mm256_set1_ps(0x1p-100f)));
    __m256i acc = _mm256_setzero_si256();
    for (int c = 0; c < C; c++)
      acc = _mm256_or_si256(acc, _mm256_and_si256(_mm256_castps_si256(_mm256_cmp_ps(hi[c], thr, _CMP_GE_OQ)),
                                                  _mm256_set1_epi32((int)(1u << c))));
    _mm256_storeu_si256((__m256i *)(cm + k), acc);
  }
}

PT2N_INLINE void pt2n_upargmax_body(const pt2n_upargmax_t *u, long task) {
  const long n = task / u->ntr, rt = task % u->ntr;
  const long oh0 = rt * u->rpt, oh1 = PT2N_MIN((long)u->OH, oh0 + u->rpt);
  const int C = u->C, cw = u->cw, xs = u->xs;
  const float *xb = u->x + n * u->xn;
  uint8_t *yb = u->y + n * u->yn;
  _Alignas(32) float tb[PT2N_DENSE_TBUF];
  _Alignas(32) float xbuf[PT2N_DENSE_XBUF];
  _Alignas(32) uint32_t cm[PT2N_DENSE_TBUF / 16 + 16]; /* per cell candidates (ncol <= xs - 8 <= XBUF / C / 2) */
  _Alignas(32) uint8_t cls[PT2N_DENSE_TBUF / 2 + 32];  /* per output column: its class when its cell has one, else 255 */
  uint8_t full_list[PT2N_UPARG_MAXC];
  for (int c = 0; c < C; c++) full_list[c] = (uint8_t)c;
  float *tslot[2] = {tb, tb + (long)cw * C};
  float *xslot[2] = {xbuf, xbuf + (long)xs * C};
  for (long ow0 = 0; ow0 < u->OW; ow0 += cw) {
    const int nc = (int)PT2N_MIN((long)cw, u->OW - ow0), ncv = (nc + 7) & ~7;
    const int iwlo = u->tw.i0[ow0], ncol = u->tw.i1[ow0 + ncv - 1] - iwlo + 1;
    long rid[2] = {-1, -1}, xid[2] = {-1, -1};
    int ok[2] = {0, 0};
    long band_h0 = -1, band_h1 = -1;
    int band_ok = 0, band_dom = 0;
    for (long oh = oh0; oh < oh1;) {
      const long h0 = u->th.i0[oh], h1 = u->th.i1[oh];
      if (h0 != band_h0 || h1 != band_h1) { /* a new band: rows h0, h1 (planar + horizontal), cell candidates */
        int s0, s1, k0, k1;
        PT2N_RING_GET(xid, h0, (xid[0] == h1 ? 0 : (xid[1] == h1 ? 1 : -1)), k0,
                      ok[s_] = pt2n_uparg_xrow(u, xb + h0 * u->xh, iwlo, ncol, xslot[s_]));
        PT2N_RING_GET(xid, h1, k0, k1, ok[s_] = pt2n_uparg_xrow(u, xb + h1 * u->xh, iwlo, ncol, xslot[s_]));
        PT2N_RING_GET(rid, h0, (rid[0] == h1 ? 0 : (rid[1] == h1 ? 1 : -1)), s0,
                      pt2n_uparg_hrow(u, xslot[k0], ow0, ncv, iwlo, tslot[s_]));
        PT2N_RING_GET(rid, h1, s0, s1, pt2n_uparg_hrow(u, xslot[k1], ow0, ncv, iwlo, tslot[s_]));
        band_h0 = h0, band_h1 = h1;
        band_ok = ok[k0] && ok[k1];
        band_dom = u->dom && band_ok;
        if (band_dom) {
          /* cell k = input columns (iwlo + k, iwlo + k + 1); output column ow lies in cell i0[ow] - iwlo. Where
           * i1 = i0 (the right image edge, or out == in) the cell's second column is a superset (exact); cell
           * ncol - 1 is only used at the right image edge, where the padding repeats that column (tight) */
          pt2n_uparg_cells(u, xslot[k0], xslot[k1], ncol, cm);
          for (int j = 0; j < ncv; j++) {
            const uint32_t msk = cm[u->tw.i0[ow0 + j] - iwlo];
            cls[j] = (msk & (msk - 1)) ? 255 : (uint8_t)__builtin_ctz(msk);
          }
        }
        (void)s1;
      }
      /* rows of this band in this task */
      long oe = oh + 1;
      while (oe < oh1 && u->th.i0[oe] == h0 && u->th.i1[oe] == h1) oe++;
      const int r0 = (int)(rid[0] == h0 ? 0 : 1), r1 = (int)(rid[0] == h1 ? 0 : 1);
      const float *T0 = tslot[r0], *T1 = tslot[r1];
      if (!band_ok) {
        for (long o = oh; o < oe; o++)
          pt2n_uparg_row_ref(T0, T1, cw, C, u->th.l0[o], u->th.l1[o], nc, yb + o * u->yh + ow0);
        oh = oe;
        continue;
      }
      for (long o = oh; o < oe; o += 2) {
        const int two = o + 1 < oe;
        const long ob = two ? o + 1 : o;
        const __m256 a0 = _mm256_set1_ps(u->th.l0[o]), a1 = _mm256_set1_ps(u->th.l1[o]);
        const __m256 b0 = _mm256_set1_ps(u->th.l0[ob]), b1 = _mm256_set1_ps(u->th.l1[ob]);
        uint8_t *ya = yb + o * u->yh + ow0, *yo = yb + ob * u->yh + ow0;
        for (int j = 0; j < nc; j += 16) {
          const int nv = PT2N_MIN(16, nc - j);
          const uint8_t *cl = full_list;
          int nl = C;
          uint8_t lst[PT2N_UPARG_MAXC];
          if (band_dom) {
            /* all 16 columns decided: copy their classes */
            uint64_t q0, q1;
            memcpy(&q0, cls + j, 8), memcpy(&q1, cls + j + 8, 8);
            const uint64_t hi7 = 0x8080808080808080ull; /* class bytes < 128, 255 marks "undecided" */
            const uint64_t und = (q0 & hi7) | (nv > 8 ? (q1 & hi7) : 0);
            if (!und) {
              memcpy(ya + j, cls + j, (size_t)nv);
              if (two) memcpy(yo + j, cls + j, (size_t)nv);
              continue;
            }
            /* candidates: union over the cells of the 16 columns */
            uint32_t msk = 0;
            for (int l = 0; l < nv; l++) msk |= cm[u->tw.i0[ow0 + j + l] - iwlo];
            nl = 0;
            while (msk) {
              lst[nl++] = (uint8_t)__builtin_ctz(msk);
              msk &= msk - 1;
            }
            cl = lst;
          }
          __m256i ia[2], ib[2];
          pt2n_uparg_px16(T0, T1, cw, cl, nl, j, a0, a1, b0, b1, ia, ib);
          pt2n_uparg_store8(ya + j, ia[0], nv);
          if (nv > 8) pt2n_uparg_store8(ya + j + 8, ia[1], nv - 8);
          if (two) {
            pt2n_uparg_store8(yo + j, ib[0], nv);
            if (nv > 8) pt2n_uparg_store8(yo + j + 8, ib[1], nv - 8);
          }
        }
      }
      oh = oe;
    }
  }
}
static void pt2n_upargmax_task(void *ctx, long task) { pt2n_upargmax_body((const pt2n_upargmax_t *)ctx, task); }

/* plan + run; returns 0, or -1 without running when unsupported: C outside [1, PT2N_UPARG_MAXC], or a width table so
 * strongly downscaling that 16 output columns need more input columns than the stack buffers hold (never for
 * OW >= IW; use pt2n_bilinear + pt2n_argmax_u8 then). Width tables where 8 output columns read more than 8
 * neighbouring input columns (ratios just above 1, downscaling) take the lane-by-lane path: same values, slower. */
static int pt2n_upargmax(pt2n_upargmax_t *u) {
  const int C = u->C;
  if (C < 1 || C > PT2N_UPARG_MAXC) return -1;
  /* columns per chunk: two horizontal rows (C x cw) in TBUF, two planar input rows (C x xs) in XBUF */
  int cw = (int)PT2N_MIN((long)((u->OW + 15) & ~15), (long)(PT2N_DENSE_TBUF / (2 * C)) & ~15L);
  for (;;) {
    int ncol_max = 0;
    for (long ow0 = 0; ow0 < u->OW; ow0 += cw) {
      const int ncv = ((int)PT2N_MIN((long)cw, u->OW - ow0) + 7) & ~7;
      ncol_max = PT2N_MAX(ncol_max, u->tw.i1[ow0 + ncv - 1] - u->tw.i0[ow0] + 1);
    }
    const int xs = (ncol_max + 8 + 7) & ~7;
    if ((long)2 * C * xs <= PT2N_DENSE_XBUF && xs - 8 <= PT2N_DENSE_TBUF / 16 && cw <= PT2N_DENSE_TBUF / 2) {
      u->cw = cw, u->xs = xs;
      break;
    }
    if (cw <= 16) return -1;
    cw = PT2N_MAX(16, (cw / 2) & ~15);
  }
  u->wide = 0;
  for (long ow = 0; ow < u->OW; ow += 8)
    if (u->tw.i1[ow + 7] - u->tw.i0[ow] > 7) u->wide = 1;
  const long rows_per_band = PT2N_CDIV((long)u->OH, (long)u->IH);
  const long nt = pt2n_ntasks(u->OH, PT2N_MAX(2 * rows_per_band, 65536L / PT2N_MAX(1L, (long)u->OW * C)), 4);
  u->rpt = PT2N_CDIV((long)u->OH, nt);
  u->ntr = PT2N_CDIV((long)u->OH, u->rpt);
  pt2n_parallel(pt2n_upargmax_task, u, (long)u->N * u->ntr);
  return 0;
}

/* ============================================================================ depth export tail
 * y[n, 0, oh, ow] = bilinear_G(exp(a * clamp(x, lo, hi) + b))[oh, ow]: the Depth head's
 *   out.clamp(-4, 5) -> torch.exp(cal_a * out + cal_b) -> F.interpolate(scale_factor=4, bilinear, align_corners=True)
 * fused; x: the head's last conv output (1 channel; element strides xh, xw), y: the [N, 1, OH, OW] map (row stride
 * yh, pixel stride 1). clamp is NaN-propagating like torch's; a * x and + b are two roundings like torch's two ops;
 * exp is pt2n_exp_cr_ps (double evaluation, one rounding: equal to round_f32(exp_f64) on every float of the depth
 * models' reachable range [-4.32, 6.72], checked exhaustively), while torch's exp is MKL vmsExp (VML_HA), within
 * 1 ulp but not correctly rounded (it differs from the correctly rounded value on ~4% of inputs): this is the only
 * step that is not bit-identical; dense_check.py measures the effect (max 4 ulp, rel. error < 2.7e-7 in the map).
 * The interpolation is torch's G order (torch takes G for C = 1 and OH + OW > 128). Each task keeps two horizontal
 * rows in a ring and computes the exp row of an input row only when that row's horizontal row is computed, so
 * every exp is evaluated once per task and column chunk. */
typedef struct {
  const float *x;
  long xn, xh, xw;
  int N, IH, IW;
  float *y;
  long yn, yh;
  int OH, OW;
  float lo, hi, a, b;
  pt2n_axis_t th, tw;
  /* derived */
  long rpt, ntr;
  int cw, wide;
} pt2n_dtail_t;

/* exp of 4 doubles: n = rne(x log2 e) (1.5 * 2^52 magic add), r = x - n ln2 (two-constant Cody-Waite, fma),
 * exp(r) by its degree-12 Taylor polynomial (|r| <= 0.3466: truncation < 2^-52), times 2^n in the exponent field.
 * Relative error ~2^-51. x is clamped to [-104, 89] (NaN-propagating): 2^n stays a normal double. */
PT2N_INLINE __m256d pt2n_exp4d(__m256d x) {
  const __m256d magic = _mm256_set1_pd(6755399441055744.0);
  x = _mm256_min_pd(_mm256_set1_pd(89.0), _mm256_max_pd(_mm256_set1_pd(-104.0), x));
  const __m256d t = _mm256_fmadd_pd(x, _mm256_set1_pd(1.4426950408889634074), magic);
  const __m256d n = _mm256_sub_pd(t, magic);
  __m256d r = _mm256_fnmadd_pd(n, _mm256_set1_pd(6.93147180369123816490e-01), x);
  r = _mm256_fnmadd_pd(n, _mm256_set1_pd(1.90821492927058770002e-10), r);
  __m256d p = _mm256_set1_pd(1.0 / 479001600.0);
  p = _mm256_fmadd_pd(p, r, _mm256_set1_pd(1.0 / 39916800.0));
  p = _mm256_fmadd_pd(p, r, _mm256_set1_pd(1.0 / 3628800.0));
  p = _mm256_fmadd_pd(p, r, _mm256_set1_pd(1.0 / 362880.0));
  p = _mm256_fmadd_pd(p, r, _mm256_set1_pd(1.0 / 40320.0));
  p = _mm256_fmadd_pd(p, r, _mm256_set1_pd(1.0 / 5040.0));
  p = _mm256_fmadd_pd(p, r, _mm256_set1_pd(1.0 / 720.0));
  p = _mm256_fmadd_pd(p, r, _mm256_set1_pd(1.0 / 120.0));
  p = _mm256_fmadd_pd(p, r, _mm256_set1_pd(1.0 / 24.0));
  p = _mm256_fmadd_pd(p, r, _mm256_set1_pd(1.0 / 6.0));
  p = _mm256_fmadd_pd(p, r, _mm256_set1_pd(0.5));
  p = _mm256_fmadd_pd(p, r, _mm256_set1_pd(1.0));
  p = _mm256_fmadd_pd(p, r, _mm256_set1_pd(1.0));
  const __m256i e = _mm256_slli_epi64(_mm256_add_epi64(_mm256_castpd_si256(t), _mm256_set1_epi64x(1023)), 52);
  return _mm256_mul_pd(p, _mm256_castsi256_pd(e));
}
/* fp32 exp evaluated in double and rounded once (vcvtpd2ps): the correctly rounded expf except when exp(x) lies
 * within ~2^-51 relative of a float midpoint; +inf above 88.72, 0 below -103.97 (FTZ), NaN for NaN */
PT2N_INLINE __m256 pt2n_exp_cr_ps(__m256 v) {
  const __m128 lo = _mm256_cvtpd_ps(pt2n_exp4d(_mm256_cvtps_pd(_mm256_castps256_ps128(v))));
  const __m128 hi = _mm256_cvtpd_ps(pt2n_exp4d(_mm256_cvtps_pd(_mm256_extractf128_ps(v, 1))));
  return _mm256_insertf128_ps(_mm256_castps128_ps256(lo), hi, 1);
}

/* exp row: E[j] = exp(a * clamp(x[iwlo + j]) + b), j < ncol (+ 8 padding) */
PT2N_INLINE void pt2n_dtail_erow(const pt2n_dtail_t *u, const float *xr, int iwlo, int ncol, float *E) {
  const __m256 vlo = _mm256_set1_ps(u->lo), vhi = _mm256_set1_ps(u->hi), va = _mm256_set1_ps(u->a), vb = _mm256_set1_ps(u->b);
  for (int j = 0; j < ncol + 8; j += 8) {
    _Alignas(32) float t[8];
    __m256 v;
    if (u->xw == 1 && j + 8 <= ncol) {
      v = _mm256_loadu_ps(xr + iwlo + j);
    } else {
      for (int k = 0; k < 8; k++) t[k] = j + k < ncol ? xr[(long)(iwlo + j + k) * u->xw] : 0.0f;
      v = _mm256_load_ps(t);
    }
    v = _mm256_min_ps(vhi, _mm256_max_ps(vlo, v)); /* torch's clamp, NaN-propagating */
    v = _mm256_add_ps(_mm256_mul_ps(va, v), vb);  /* cal_a * out, then + cal_b: two roundings */
    _mm256_store_ps(E + j, pt2n_exp_cr_ps(v));
  }
}
/* horizontal row: T[j] for output columns ow0 + j, j < ncv (multiple of 8), from the exp row E (input col iwlo + j) */
PT2N_INLINE void pt2n_dtail_hrow(const pt2n_dtail_t *u, const float *E, long ow0, int ncv, int iwlo, float *T) {
  for (int j = 0; j < ncv; j += 8) {
    const long ow = ow0 + j;
    const __m256 w0 = _mm256_loadu_ps(u->tw.l0 + ow), w1 = _mm256_loadu_ps(u->tw.l1 + ow);
    if (!u->wide) {
      const int base = u->tw.i0[ow];
      const __m256i b = _mm256_set1_epi32(base);
      const __m256 v = _mm256_loadu_ps(E + (base - iwlo));
      const __m256i k0 = _mm256_sub_epi32(_mm256_loadu_si256((const __m256i *)(u->tw.i0 + ow)), b);
      const __m256i k1 = _mm256_sub_epi32(_mm256_loadu_si256((const __m256i *)(u->tw.i1 + ow)), b);
      _mm256_store_ps(T + j, pt2n_lerp2(_mm256_permutevar8x32_ps(v, k0), w0, _mm256_permutevar8x32_ps(v, k1), w1));
    } else {
      _Alignas(32) float a[8], bb[8];
      for (int l = 0; l < 8; l++) a[l] = E[u->tw.i0[ow + l] - iwlo], bb[l] = E[u->tw.i1[ow + l] - iwlo];
      _mm256_store_ps(T + j, pt2n_lerp2(_mm256_load_ps(a), w0, _mm256_load_ps(bb), w1));
    }
  }
}

PT2N_INLINE void pt2n_dtail_body(const pt2n_dtail_t *u, long task) {
  const long n = task / u->ntr, rt = task % u->ntr;
  const long oh0 = rt * u->rpt, oh1 = PT2N_MIN((long)u->OH, oh0 + u->rpt);
  const int cw = u->cw;
  const float *xb = u->x + n * u->xn;
  float *yb = u->y + n * u->yn;
  _Alignas(32) float tb[PT2N_DENSE_TBUF];
  _Alignas(32) float eb[PT2N_DENSE_XBUF]; /* the exp row of the horizontal row being computed */
  float *tslot[2] = {tb, tb + cw};
  for (long ow0 = 0; ow0 < u->OW; ow0 += cw) {
    const int nc = (int)PT2N_MIN((long)cw, u->OW - ow0), ncv = (nc + 7) & ~7;
    const int iwlo = u->tw.i0[ow0], ncol = u->tw.i1[ow0 + ncv - 1] - iwlo + 1;
    long rid[2] = {-1, -1};
    for (long oh = oh0; oh < oh1; oh++) {
      const long h0 = u->th.i0[oh], h1 = u->th.i1[oh];
      int s0, s1;
      PT2N_RING_GET(rid, h0, (rid[0] == h1 ? 0 : (rid[1] == h1 ? 1 : -1)), s0,
                    (pt2n_dtail_erow(u, xb + h0 * u->xh, iwlo, ncol, eb), pt2n_dtail_hrow(u, eb, ow0, ncv, iwlo, tslot[s_])));
      PT2N_RING_GET(rid, h1, s0, s1,
                    (pt2n_dtail_erow(u, xb + h1 * u->xh, iwlo, ncol, eb), pt2n_dtail_hrow(u, eb, ow0, ncv, iwlo, tslot[s_])));
      const __m256 a0 = _mm256_set1_ps(u->th.l0[oh]), a1 = _mm256_set1_ps(u->th.l1[oh]);
      const float *T0 = tslot[s0], *T1 = tslot[s1];
      float *yr = yb + oh * u->yh + ow0;
      int j = 0;
      for (; j + 8 <= nc; j += 8) _mm256_storeu_ps(yr + j, pt2n_lerp2(_mm256_load_ps(T0 + j), a0, _mm256_load_ps(T1 + j), a1));
      if (j < nc) _mm256_maskstore_ps(yr + j, pt2n_mask(nc - j), pt2n_lerp2(_mm256_load_ps(T0 + j), a0, _mm256_load_ps(T1 + j), a1));
    }
  }
}
static void pt2n_dtail_task(void *ctx, long task) { pt2n_dtail_body((const pt2n_dtail_t *)ctx, task); }

/* plan + run; returns 0, or -1 without running when 8 output columns need more input columns than XBUF holds
 * (downscaling by > ~1000x; never for OW >= IW) */
static int pt2n_depth_tail(pt2n_dtail_t *u) {
  int cw = (int)PT2N_MIN((long)((u->OW + 7) & ~7), (long)(PT2N_DENSE_TBUF / 2) & ~7L);
  for (;;) { /* the exp row of a chunk (ncol + 8 padding, written in 8s) must fit XBUF */
    int ncol_max = 0;
    for (long ow0 = 0; ow0 < u->OW; ow0 += cw) {
      const int ncv = ((int)PT2N_MIN((long)cw, u->OW - ow0) + 7) & ~7;
      ncol_max = PT2N_MAX(ncol_max, u->tw.i1[ow0 + ncv - 1] - u->tw.i0[ow0] + 1);
    }
    if (ncol_max + 16 <= PT2N_DENSE_XBUF) break;
    if (cw <= 8) return -1;
    cw = (cw / 2 + 7) & ~7;
  }
  u->cw = cw;
  u->wide = 0;
  for (long ow = 0; ow < u->OW; ow += 8)
    if (u->tw.i1[ow + 7] - u->tw.i0[ow] > 7) u->wide = 1;
  const long rows_per_band = PT2N_CDIV((long)u->OH, (long)u->IH);
  const long nt = pt2n_ntasks(u->OH, PT2N_MAX(2 * rows_per_band, 32768L / PT2N_MAX(1L, (long)u->OW)), 4);
  u->rpt = PT2N_CDIV((long)u->OH, nt);
  u->ntr = PT2N_CDIV((long)u->OH, u->rpt);
  pt2n_parallel(pt2n_dtail_task, u, (long)u->N * u->ntr);
  return 0;
}

/* ============================================================================ ConvTranspose2d(k = s, stride = s)
 * ConvTranspose2d(Cin, Cout, kernel_size = s, stride = s, padding = 0, output_padding = 0, groups = 1, dilation = 1)
 * writes y[co, s i + a, s j + b] = bias[co] + sum_ci x[ci, i, j] W[ci, co, a, b] (W: [Cin, Cout, s, s]): every output
 * pixel gets exactly one input pixel's contribution. So it is a 1x1 conv to s*s*Cout channels followed by
 * depth-to-space:
 *   z[(a s + b) Cout + co, i, j] = sum_ci W1[(a s + b) Cout + co, ci] x[ci, i, j] + b1[(a s + b) Cout + co]
 *   W1[(a s + b) Cout + co, ci] = W[ci, co, a, b]    (numpy: W.transpose(2, 3, 1, 0).reshape(s*s*Cout, Cin))
 *   b1[(a s + b) Cout + co]     = bias[co]           (numpy: np.tile(bias, s*s))
 *   y[n, s i + a, s j + b, co]  = z[n, i, j, (a s + b) Cout + co]          (NHWC)
 * The channel order (a, b, co) (not pixel_shuffle's (co, a, b)) makes the copy contiguous in NHWC: for fixed (i, j, a)
 * the s*Cout channels (b, co) of z are the s output pixels s j .. s j + s - 1 of row s i + a, back to back when y's
 * pixel stride is Cout. Hence the zero-copy producer pattern: s convs, conv a with the weight rows
 * [a s Cout, (a + 1) s Cout) of W1, writing its output (OC = s*Cout, OH = IH, OW = IW) straight into y with
 *   .y = y + a * yh,  .yh = s * yh,  .yw = s * Cout  (= s * yw),  channel stride 1,
 * which the conv kernels (pt2n_conv_t, q8_conv_t: y, yn, yh, yw) already accept. pt2n_d2s does the copy for a z that
 * was written contiguously (one conv with OC = s*s*Cout). Both give identical values. */
typedef struct {
  const float *x; /* z: [N, IH, IW, s*s*Cout] NHWC, channel order (a, b, co) */
  long xn, xh, xw;
  int N, IH, IW;
  float *y; /* [N, s IH, s IW, Cout] NHWC */
  long yn, yh, yw;
  int Cout, s;
  long rpt, ntr;
} pt2n_d2s_t;

static void pt2n_d2s_task(void *ctx, long task) {
  const pt2n_d2s_t *d = (const pt2n_d2s_t *)ctx;
  const long n = task / d->ntr, rt = task % d->ntr;
  const long i0 = rt * d->rpt, i1 = PT2N_MIN((long)d->IH, i0 + d->rpt);
  const int s = d->s, Co = d->Cout;
  const size_t run = sizeof(float) * (size_t)s * Co;
  for (long i = i0; i < i1; i++)
    for (int a = 0; a < s; a++) {
      float *yr = d->y + n * d->yn + (s * i + a) * d->yh;
      for (long j = 0; j < d->IW; j++) {
        const float *src = d->x + n * d->xn + i * d->xh + j * d->xw + (long)a * s * Co;
        float *dst = yr + s * j * d->yw;
        if (d->yw == Co) {
          memcpy(dst, src, run);
        } else {
          for (int b = 0; b < s; b++) memcpy(dst + b * d->yw, src + (long)b * Co, sizeof(float) * (size_t)Co);
        }
      }
    }
}
static void pt2n_d2s(pt2n_d2s_t *d) {
  const long nt = pt2n_ntasks(d->IH, PT2N_MAX(1L, 32768L / PT2N_MAX(1L, (long)d->IW * d->s * d->s * d->Cout)), 4);
  d->rpt = PT2N_CDIV((long)d->IH, nt);
  d->ntr = PT2N_CDIV((long)d->IH, d->rpt);
  pt2n_parallel(pt2n_d2s_task, d, (long)d->N * d->ntr);
}

#endif /* Q8_DENSE_H */
