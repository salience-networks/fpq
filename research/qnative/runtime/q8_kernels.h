/* qnative int8 convolution: u8 activations x s8 weights on AVX-VNNI with exact int32 accumulation.
 *
 * Activations stay fp32 in the arena (so every non-conv op is unchanged). Each conv quantizes its input on the
 * fly with DYNAMIC grids:
 *   - 1x1 stride-1 convs: one (scale, zero point) per input pixel (= per GEMM row), and
 *   - KxK convs: one (scale, zero point) per output tile of <= 6 horizontally adjacent pixels of one output row,
 *     taken over the tile's receptive field (padding counts as 0).
 * Inside a tile every product therefore shares one activation scale, the integer dot product is exact
 * (Lean: proofs/Proofs/Wrap.lean, dot_fits_i32 + accum_exact_i32) and
 *   z[o] = S * sw[o] * (sum_k q_k Wq[o,k] - zp * colsum[o]) + b[o]
 * holds exactly in real arithmetic for the dequantized operands (Lean: proofs/Proofs/Q8.lean).
 * Weights: s8 codes Wq with per-output-channel scale sw, packed [npanels][K/4][16][4] (K = KH*KW*ICp, ICp = IC
 * rounded up to 4, kernel order kh, kw, ic).
 */
#ifndef Q8_KERNELS_H
#define Q8_KERNELS_H

#define Q8_TW 6         /* output pixels per tile (GEMM rows) */
#define Q8_MAXPATCH (1 << 16)
/* Task granularity of multi-thread runs (round 14; one thread is unaffected). With about 4 tasks per thread the last
 * task of a layer finished well after the others (at 16 threads, 0.29 ms of 1.79 ms on YOLO26n went to that tail);
 * 16 per thread, 4 image tasks per thread and 30k-MAC depthwise tasks cut it, bit-identically: YOLO26n 8/16 threads
 * -4% / -6 to -8%, s -5% / -6%, m -1% / -5%. Round-13 behaviour: Q8_TPT_MULT=4 Q8_IMG_TPT=1 Q8_DW_MIN_WORK=120000
 * PT2N_NTASKS_SCALE=1. */
#ifndef Q8_TPT_MULT /* tasks per thread that the int8 planners aim for (multi-thread runs) */
#define Q8_TPT_MULT 16
#endif
#ifndef Q8_IMG_TPT /* image-quantize tasks per thread */
#define Q8_IMG_TPT 4
#endif
#ifndef Q8_DW_MIN_WORK /* minimum multiply-adds per task of the depthwise 3x3 kernel (multi-thread runs) */
#define Q8_DW_MIN_WORK 30000
#endif

typedef struct {
  const float *x;
  long xn, xh, xw; /* NHWC, channel stride 1 */
  int N, IH, IW, IC;
  float *y;
  long yn, yh, yw;
  int OH, OW, OC;
  const float *r;
  long rn, rh, rw;
  int rup; /* residual at half resolution: read at (oh >> rup, ow >> rup) (graph rewrite commute_upsample_conv) */
  const int8_t *w;  /* [npanels][K4][16][4] */
  const float *sw;  /* [npanels*16] weight scales */
  const float *b;   /* [npanels*16] bias */
  const float *cs;  /* [npanels*16] sw[o] * colsum[o] (colsum over all K, padded taps included) */
  int KH, KW, SH, SW, PH, PW;
  int act, res_pre;
  /* image stem (img = 1): x is the NCHW network input with values in [0, 1] (channel stride xc); it is
   * quantized ONCE on the fixed grid S = 1/255, zp = 0 (exact for uint8/255 pixels) into ximg, a zero-padded
   * NHWC4 u8 image [N][IH + 2 PH][IW + 2 PW][4], and the GEMM reads its patches in place. */
  int img;
  int dbg; /* benchmarking only: 1 = skip input quantization, 2 = skip GEMM, 4 = skip epilogue */
  /* code generator: 255 * max(sum of positive, -sum of negative weights) < 2^22 for every output channel, so every
   * int32 accumulator (u8 codes in [0, 255] times these weights, any K sub-range) converts to fp32 exactly by the
   * magic-number add q8_i2f22, which stays off the FMA/VNNI ports. 0 = vcvtdq2ps. */
  int acc22;
  /* quantize-once (q8plan.py). Floor-pinned per-pixel grid: x = L + D * U, U in {0..255}.
   * Output shadow (producer): codes qo[pix * qo_pix + c], step qo_step[pix * qo_spix]; y_store = 0 skips fp32. */
  uint8_t *qo;
  long qo_pix, qo_spix;
  float *qo_step;
  float qo_floor;
  int y_store;
  /* Input shadow (consumer): codes qi[pix * qi_pix + k] (k = consumer input channel), steps
   * qi_step[pix * qi_spix + slot]; segments [seg_k0, seg_k1) of input channels with their step slot.
   * The floors are folded into the bias b by the code generator. */
  const uint8_t *qi;
  long qi_pix, qi_spix;
  const float *qi_step;
  float qi_floor;
  int qi_nseg;
  int seg_k0[4], seg_k1[4], seg_slot[4];
  /* taps = 1: K x K consumer evaluated per tap (split-K over the receptive field, each tap scaled by its own
   * pixel's step, no re-grid). cst[t][o] = L * sw[o] * colsum_t[o] is removed for taps that fall in padding. */
  int taps;
  const float *cst;
  long xc;
  uint8_t *ximg;
  /* receptive-field row windows (RFW, round 13, opt-in BuildOptions.q8_rfw; see "RFW" below). rfw_out = s: this
   * layer's output shadow is stored as windows for 3 x 3 pad-1 readers of stride s, rfw_wtpr windows per row;
   * rfw_in: the input shadow is windows (read in place, no fill), rfw_bias[mask] the bias with the floor terms of
   * the kernel rows that are not in the padding (mask = kernel rows in the padding). rfw_tag: node name (dumps). */
  int rfw_in, rfw_out, rfw_wtpr;
  const float *rfw_bias;
  const char *rfw_tag;
  /* derived */
  int ICp, pointwise;
  int kfast; /* interior K x K tiles of a single-segment quantize-once input take q8_kxk_interior */
  int qinreg; /* single-panel codes-only output (OC 8 or 16): grid + codes from registers per tile */
  int kxk2;   /* derived: quantize-once K x K SiLU layer with a codes output, run by the two-phase body */
  int pwx2;   /* derived: pointwise SiLU layer on an fp32 input, run by the two-phase body */
  int stem3;  /* image stem 3 x 3 stride 2, 16 channels: constant-offset microkernel for full tiles */
  int stemfast; /* stem3 with a codes-only quantize-once output and no residual: q8_stem_body */
  int pwfast;   /* pointwise quantize-once consumer, 1 or 2 segments, OC % 16 == 0, no residual: q8_pw_body */
  int x2;       /* SiLU codes-only quantize-once producer without residual: outputs carried as 2y (Q8_X2) */
  int flat;     /* derived (-DQ8_FLAT_KXK): kxk2 layer with row-crossing tiles (6 consecutive pixels, row-major) */
  pt2n_task_fn task; /* code generator: this layer's own task (Q8_SPEC_TASK), or NULL for the shared ones */
  long K4, npanels, tpr, ntiles, tpt, ntasks;
#ifdef Q8_BAND
  /* letterbox band reuse (round 13b, q8_band.h): band = 1: compute output rows [band_r0, band_r1) only (code
   * generator, from the run's plan). Derived by q8_conv: the bodies' range [t_lo, t_hi) (tiles; rows for the window
   * producers' pointwise bodies) and the image pre-pass rows [img_lo, img_hi) */
  int band, band_r0, band_r1;
  long img_lo, img_hi;
#endif
#if defined(Q8_BAND) || defined(Q8_SPARSE)
  long t_lo, t_hi;
#endif
#ifdef Q8_SPARSE
  /* sparse box branch (round 18, q8_sparse.h): NULL, or the layer's run list for this run, written by q8sp_build:
   * runs[0] runs, runs[1] tiles in them, then the runs [a, b) of tiles; the layer computes only those tiles */
  const int32_t *runs;
#endif
} q8_conv_t;
#ifdef Q8_SPARSE
#define Q8_RUNS(c) ((c)->runs)
#else
#define Q8_RUNS(c) ((const int32_t *)0)
#endif
/* the first unit (tile or row) of a task's range and the end of the layer's range */
#if defined(Q8_BAND) || defined(Q8_SPARSE)
#define Q8_TLO(c) ((c)->t_lo)
#define Q8_THI(c, full) ((c)->t_hi)
#else
#define Q8_TLO(c) 0L
#define Q8_THI(c, full) (full)
#endif
/* a task's range of units (tiles or rows). Equal shares (round 14, Q8_TBAL = 1 by default), when the run's threads
 * fit on the fastest cores (q8_tbal_on): task k of n gets [L + kS/n, L + (k+1)S/n) of the span S = H - L, so the
 * shares differ by at most one unit, and the planners raise n to the next multiple of the thread count when the layer
 * has that many units; every thread's band then holds the same work. The planner marks it with tpt = 0. Otherwise
 * (tpt > 0) tpt units per task, the last task short. Either way every unit is computed once, by the same code: the
 * outputs do not depend on the split. YOLO26n on 8 P + 16 E cores, both orders interleaved: -0.75% at 8 threads;
 * applied at 16 and 24 threads too it was even and +1.2%, and rounding n down instead of up grew the 16-thread
 * tails from 0.204 to 0.262 ms. */
#ifndef Q8_TBAL
#define Q8_TBAL 1
#endif
PT2N_INLINE int q8_tbal_on(long T) { return Q8_TBAL && T > 1 && T <= pt2n_pool.nfast; }
PT2N_INLINE void q8_share(long L, long H, long task, long n, long *lo, long *hi) {
  const long long S = (long long)H - L;
  *lo = L + (long)((long long)task * S / n), *hi = L + (long)(((long long)task + 1) * S / n);
}
#define Q8_TASK_SPAN(c, task, full, lo, hi)                                                                          \
  do {                                                                                                               \
    if ((c)->tpt) (lo) = Q8_TLO(c) + (task) * (c)->tpt, (hi) = PT2N_MIN(Q8_THI(c, full), (lo) + (c)->tpt);          \
    else q8_share(Q8_TLO(c), Q8_THI(c, full), (task), (c)->ntasks, &(lo), &(hi));                                    \
  } while (0)
/* window producers (K x K and stem): whole rows of tpr tiles */
#define Q8_TASK_ROWSPAN(c, task, full, lo, hi)                                                                       \
  do {                                                                                                               \
    if ((c)->tpt) (lo) = Q8_TLO(c) + (task) * (c)->tpt, (hi) = PT2N_MIN(Q8_THI(c, full), (lo) + (c)->tpt);          \
    else {                                                                                                           \
      long r0_, r1_;                                                                                                 \
      q8_share(Q8_TLO(c) / (c)->tpr, Q8_THI(c, full) / (c)->tpr, (task), (c)->ntasks, &r0_, &r1_);                   \
      (lo) = r0_ * (c)->tpr, (hi) = r1_ * (c)->tpr;                                                                  \
    }                                                                                                                \
  } while (0)
/* the equal-share task count: `want`, raised to the next multiple of T when the layer has that many units */
PT2N_INLINE long q8_bal_count(long want, long T, long units) {
  if (want > T && want % T) {
    const long up = want + T - want % T;
    if (up <= units) want = up;
  }
  return want < 1 ? 1 : want;
}

/* ------------------------------------------------------------------------------------------ quantization */
/* min/max of n floats (n multiple of 8 not required) */
PT2N_INLINE void q8_minmax(const float *p, int n, __m256 *vmin, __m256 *vmax) {
  int c = 0;
  for (; c + 8 <= n; c += 8) {
    const __m256 v = _mm256_loadu_ps(p + c);
    *vmin = _mm256_min_ps(*vmin, v);
    *vmax = _mm256_max_ps(*vmax, v);
  }
  if (c < n) {
    const __m256 v = _mm256_maskload_ps(p + c, pt2n_mask(n - c)); /* masked lanes read 0: range includes 0 */
    *vmin = _mm256_min_ps(*vmin, v);
    *vmax = _mm256_max_ps(*vmax, v);
  }
}

PT2N_INLINE float q8_hmin(__m256 v) {
  __m128 a = _mm_min_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
  a = _mm_min_ps(a, _mm_movehl_ps(a, a));
  a = _mm_min_ss(a, _mm_movehdup_ps(a));
  return _mm_cvtss_f32(a);
}
PT2N_INLINE float q8_hmax(__m256 v) {
  __m128 a = _mm_max_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
  a = _mm_max_ps(a, _mm_movehl_ps(a, a));
  a = _mm_max_ss(a, _mm_movehdup_ps(a));
  return _mm_cvtss_f32(a);
}

/* grid for [lo, hi] (lo <= 0 <= hi): scale s, integer zero point zp so that code zp is exactly 0 */
PT2N_INLINE void q8_grid(float lo, float hi, float *s, int *zp) {
  float sc = (hi - lo) * (1.0f / 255.0f);
  if (!(sc > 1e-30f)) sc = 1e-30f;
  int z = (int)lrintf(-lo / sc);
  z = z < 0 ? 0 : (z > 255 ? 255 : z);
  *s = sc;
  *zp = z;
}

/* transpose-reduce: lane i of the result = min (max) over the 8 lanes of v[i] */
#define Q8_HRED8(NAME, OP)                                                                                           \
  PT2N_INLINE __m256 NAME(const __m256 v[8]) {                                                                       \
    const __m256 a0 = OP(_mm256_unpacklo_ps(v[0], v[1]), _mm256_unpackhi_ps(v[0], v[1]));                           \
    const __m256 a1 = OP(_mm256_unpacklo_ps(v[2], v[3]), _mm256_unpackhi_ps(v[2], v[3]));                           \
    const __m256 a2 = OP(_mm256_unpacklo_ps(v[4], v[5]), _mm256_unpackhi_ps(v[4], v[5]));                           \
    const __m256 a3 = OP(_mm256_unpacklo_ps(v[6], v[7]), _mm256_unpackhi_ps(v[6], v[7]));                           \
    const __m256 b0 = OP(_mm256_shuffle_ps(a0, a1, 0x44), _mm256_shuffle_ps(a0, a1, 0xEE));                         \
    const __m256 b1 = OP(_mm256_shuffle_ps(a2, a3, 0x44), _mm256_shuffle_ps(a2, a3, 0xEE));                         \
    return OP(_mm256_permute2f128_ps(b0, b1, 0x20), _mm256_permute2f128_ps(b0, b1, 0x31));                          \
  }
Q8_HRED8(q8_hmin8, _mm256_min_ps)
Q8_HRED8(q8_hmax8, _mm256_max_ps)
#undef Q8_HRED8

/* the maxima of one tile's nt <= 8 pixels in one transpose-reduce: qm[i] = max over the lanes of mxs[i] (round 12,
 * used by the stem (-2.1%) and the fp32-input 1x1 body (-3.1% on 80->80); neutral or slower in the other bodies,
 * +1.8% on the 16->8 3x3). Lanes nt..7 get 0; they land in the slack after
 * the batch or are overwritten by the next tile. The maxima hold no NaN and no -0 (they start at +0 and take finite
 * activations), so the order of the max operations cannot change them: the same bits as q8_hmax. */
PT2N_INLINE void q8_tile_hmax(__m256 mxs[8], const int nt, float *qm) {
  for (int i = nt; i < 8; i++) mxs[i] = _mm256_setzero_ps();
  _mm256_storeu_ps(qm, q8_hmax8(mxs));
}

/* 8 grids at once (same rule as q8_grid): s = max((hi - lo)/255, 1e-30), zp = clamp(rne(-lo/s), 0, 255) */
PT2N_INLINE void q8_grid8(__m256 lo, __m256 hi, float S[8], float INV[8], int ZP[8]) {
  const __m256 sc = _mm256_max_ps(_mm256_mul_ps(_mm256_sub_ps(hi, lo), _mm256_set1_ps(1.0f / 255.0f)),
                                  _mm256_set1_ps(1e-30f));
  const __m256 iv = _mm256_div_ps(_mm256_set1_ps(1.0f), sc);
  __m256i z = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_sub_ps(_mm256_setzero_ps(), lo), iv));
  z = _mm256_min_epi32(_mm256_max_epi32(z, _mm256_setzero_si256()), _mm256_set1_epi32(255));
  _mm256_storeu_ps(S, sc);
  _mm256_storeu_ps(INV, iv);
  _mm256_storeu_si256((__m256i *)ZP, z);
}

/* codes = clamp(rne(x / s) + zp, 0, 255) for IC floats -> ICp bytes (pad channels get zp) */
PT2N_INLINE void q8_quant_row(const float *x, int IC, int ICp, float inv_s, int zp, uint8_t *q) {
  const __m256 is = _mm256_set1_ps(inv_s);
  const __m256i z = _mm256_set1_epi32(zp);
  int c = 0;
  for (; c + 32 <= IC; c += 32) {
    __m256i i0 = _mm256_add_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(x + c), is)), z);
    __m256i i1 = _mm256_add_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(x + c + 8), is)), z);
    __m256i i2 = _mm256_add_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(x + c + 16), is)), z);
    __m256i i3 = _mm256_add_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(x + c + 24), is)), z);
    __m256i w01 = _mm256_packs_epi32(i0, i1), w23 = _mm256_packs_epi32(i2, i3); /* s16, lane-interleaved */
    __m256i bb = _mm256_packus_epi16(w01, w23);                                  /* u8 saturate */
    bb = _mm256_permutevar8x32_epi32(bb, _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7));
    _mm256_storeu_si256((__m256i *)(q + c), bb);
  }
  for (; c + 8 <= IC; c += 8) {
    const __m256i i0 = _mm256_add_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(x + c), is)), z);
    const __m128i h = _mm_packs_epi32(_mm256_castsi256_si128(i0), _mm256_extracti128_si256(i0, 1));
    _mm_storel_epi64((__m128i *)(q + c), _mm_packus_epi16(h, h));
  }
  for (; c < IC; c++) {
    int v = (int)lrintf(x[c] * inv_s) + zp;
    q[c] = (uint8_t)(v < 0 ? 0 : (v > 255 ? 255 : v));
  }
  for (; c < ICp; c++) q[c] = (uint8_t)zp;
}

/* re-grid n u8 codes (n % 8 == 0) to a coarser step: dst = (src * M + 2^14) >> 15 (vpmulhrsw),
 * M = min(2^15 - 1, round(2^15 D / D_T)); M = 2^15 - 1 is the identity on u8 codes (Lean: regrid_identity). */
PT2N_INLINE void q8_regrid(const uint8_t *src, uint8_t *dst, int n, int M) {
  int c = 0;
  if (M >= 32767) {
    for (; c + 32 <= n; c += 32) _mm256_storeu_si256((__m256i *)(dst + c), _mm256_loadu_si256((const __m256i *)(src + c)));
    for (; c + 16 <= n; c += 16) _mm_storeu_si128((__m128i *)(dst + c), _mm_loadu_si128((const __m128i *)(src + c)));
    for (; c + 8 <= n; c += 8) _mm_storel_epi64((__m128i *)(dst + c), _mm_loadl_epi64((const __m128i *)(src + c)));
    return;
  }
  const __m256i m = _mm256_set1_epi16((short)M);
  for (; c + 16 <= n; c += 16) {
    const __m256i a = _mm256_mulhrs_epi16(_mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *)(src + c))), m);
    _mm_storeu_si128((__m128i *)(dst + c), _mm_packus_epi16(_mm256_castsi256_si128(a), _mm256_extracti128_si256(a, 1)));
  }
  if (c + 8 <= n) {
    const __m128i a = _mm_mulhrs_epi16(_mm_cvtepu8_epi16(_mm_loadl_epi64((const __m128i *)(src + c))),
                                       _mm256_castsi256_si128(m));
    _mm_storel_epi64((__m128i *)(dst + c), _mm_packus_epi16(a, a));
  }
}

/* re-grid n u8 codes with multiplier M (any n), branch-free: dst = (src * M + 2^14) >> 15. M = 2^15 - 1 is the
 * identity on u8 codes (Lean: regrid_identity), so the pixel that sets the tile step needs no special case. */
PT2N_INLINE void q8_regrid_m(const uint8_t *src, uint8_t *dst, int n, int M) {
  const __m256i m = _mm256_set1_epi16((short)M);
  int c = 0;
  for (; c + 16 <= n; c += 16) {
    const __m256i a = _mm256_mulhrs_epi16(_mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *)(src + c))), m);
    _mm_storeu_si128((__m128i *)(dst + c), _mm_packus_epi16(_mm256_castsi256_si128(a), _mm256_extracti128_si256(a, 1)));
  }
  if (c + 8 <= n) {
    const __m128i a = _mm_mulhrs_epi16(_mm_cvtepu8_epi16(_mm_loadl_epi64((const __m128i *)(src + c))),
                                       _mm256_castsi256_si128(m));
    _mm_storel_epi64((__m128i *)(dst + c), _mm_packus_epi16(a, a));
    c += 8;
  }
  for (; c < n; c++) dst[c] = (uint8_t)(((int)src[c] * M + 16384) >> 15);
}

/* exact int32 <-> fp32 conversions off the FMA/VNNI ports (see "port-aware epilogue" below) */
#define Q8_A22 256 /* flag in a q8 body's compile-time act: accumulators convert by q8_i2f22 (c->acc22) */
#define Q8_MAGIC_F 12582912.0f /* 1.5 * 2^23 */
#define Q8_MAGIC_I 0x4B400000  /* its bit pattern */
PT2N_INLINE __m256 q8_i2f22(__m256i a) { /* (float)a for |a| < 2^22 */
  return _mm256_sub_ps(_mm256_castsi256_ps(_mm256_add_epi32(a, _mm256_set1_epi32(Q8_MAGIC_I))),
                       _mm256_set1_ps(Q8_MAGIC_F));
}
PT2N_INLINE __m256i q8_f2i22(__m256 v) { /* vcvtps2dq(v) for |v| < 2^22; same saturated codes for v > -1.5 * 2^23 */
  return _mm256_sub_epi32(_mm256_castps_si256(_mm256_add_ps(v, _mm256_set1_ps(Q8_MAGIC_F))),
                          _mm256_set1_epi32(Q8_MAGIC_I));
}
#ifdef Q8_PORTS /* opt-in: measured slower in the real layers (see "port-aware epilogue") */
#define Q8_F2I(v) q8_f2i22(v)
#else
#define Q8_F2I(v) _mm256_cvtps_epi32(v)
#endif

/* quantize one row of fp32 values onto the floor-pinned grid: U = clamp(rne(y * inv + off), 0, 255) with
 * inv = 1 / D and off = -L / D (rne by q8_f2i22: y >= L keeps y * inv + off far above -1.5 * 2^23) */
PT2N_INLINE void q8_floor_quant_row(const float *y, int n, float inv, float off, uint8_t *q) {
  const __m256 is = _mm256_set1_ps(inv), of = _mm256_set1_ps(off);
  int c = 0;
  for (; c + 32 <= n; c += 32) {
    const __m256i i0 = Q8_F2I(_mm256_fmadd_ps(_mm256_loadu_ps(y + c), is, of));
    const __m256i i1 = Q8_F2I(_mm256_fmadd_ps(_mm256_loadu_ps(y + c + 8), is, of));
    const __m256i i2 = Q8_F2I(_mm256_fmadd_ps(_mm256_loadu_ps(y + c + 16), is, of));
    const __m256i i3 = Q8_F2I(_mm256_fmadd_ps(_mm256_loadu_ps(y + c + 24), is, of));
    const __m256i bb = _mm256_packus_epi16(_mm256_packs_epi32(i0, i1), _mm256_packs_epi32(i2, i3));
    _mm256_storeu_si256((__m256i *)(q + c), _mm256_permutevar8x32_epi32(bb, _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7)));
  }
  for (; c + 16 <= n; c += 16) {
    const __m256i i0 = Q8_F2I(_mm256_fmadd_ps(_mm256_loadu_ps(y + c), is, of));
    const __m256i i1 = Q8_F2I(_mm256_fmadd_ps(_mm256_loadu_ps(y + c + 8), is, of));
    const __m256i w = _mm256_permute4x64_epi64(_mm256_packs_epi32(i0, i1), 0xD8);
    _mm_storeu_si128((__m128i *)(q + c), _mm_packus_epi16(_mm256_castsi256_si128(w), _mm256_extracti128_si256(w, 1)));
  }
  for (; c + 8 <= n; c += 8) {
    const __m256i i0 = Q8_F2I(_mm256_fmadd_ps(_mm256_loadu_ps(y + c), is, of));
    const __m128i h = _mm_packs_epi32(_mm256_castsi256_si128(i0), _mm256_extracti128_si256(i0, 1));
    _mm_storel_epi64((__m128i *)(q + c), _mm_packus_epi16(h, h));
  }
  for (; c < n; c++) {
    const int v = (int)lrintf(y[c] * inv + off);
    q[c] = (uint8_t)(v < 0 ? 0 : (v > 255 ? 255 : v));
  }
}

/* ------------------------------------------------------------------------------------------ activation */
#include "gce_coeffs.h"
/* GCE SiLU (grid-certified epilogue). silu(z) = max(z, 0) - phi(|z|) exactly, phi(t) = t / (1 + e^t) in
 * [0, 0.28] (Lean: QOnce.silu_split, QOnce.phi_bounds). phi is a polynomial of degree GCE_DEG (gce_coeffs.h,
 * written by research/kernels/gce_fit.py) on each of the 8 half-binades of t' = min(|z|, 15) + 1; the segment
 * index is (bits(t') >> 22) & 7, i.e. vpermps reads the exponent and top mantissa bit directly, and every
 * coefficient row is one 8-lane table. Default degree 3: 5 of the 14 uops are vpermps (port 5), so the activation
 * mostly leaves the FMA/VNNI ports free (6.25 vs 9.7 core cycles per 8 outputs for the exp SiLU, including the
 * dequantisation and store). Exhaustive over all 2^32 inputs (research/kernels/gce_check.c,
 * research/results/gce_check_d3.txt): absolute error <= 6.79e-5, i.e. <= 0.062 code steps on every floor-pinned
 * grid (Lean: QOnce.surrogate_licence), output >= -0.2785, no non-finite outputs. Degree 4: 1.80e-5 (0.017 steps). */
PT2N_INLINE __m256 q8_silu_gce_ps(__m256 z) {
  const __m256 t = _mm256_min_ps(_mm256_andnot_ps(_mm256_set1_ps(-0.0f), z), _mm256_set1_ps(GCE_TMAX));
  const __m256 tp = _mm256_add_ps(t, _mm256_set1_ps(GCE_SHIFT));
  const __m256i k = _mm256_srli_epi32(_mm256_castps_si256(tp), 22);
  const __m256 d = _mm256_sub_ps(tp, _mm256_permutevar8x32_ps(_mm256_load_ps(GCE_CTR), k));
#if GCE_DEG == 4
  __m256 p = _mm256_permutevar8x32_ps(_mm256_load_ps(GCE_C[4]), k);
  p = _mm256_fmadd_ps(p, d, _mm256_permutevar8x32_ps(_mm256_load_ps(GCE_C[3]), k));
#elif GCE_DEG == 3
  __m256 p = _mm256_permutevar8x32_ps(_mm256_load_ps(GCE_C[3]), k);
#else
#error "GCE_DEG must be 3 or 4"
#endif
  p = _mm256_fmadd_ps(p, d, _mm256_permutevar8x32_ps(_mm256_load_ps(GCE_C[2]), k));
  p = _mm256_fmadd_ps(p, d, _mm256_permutevar8x32_ps(_mm256_load_ps(GCE_C[1]), k));
  p = _mm256_fmadd_ps(p, d, _mm256_permutevar8x32_ps(_mm256_load_ps(GCE_C[0]), k));
  return _mm256_sub_ps(_mm256_max_ps(z, _mm256_setzero_ps()), p);
}

/* GCE-2 SiLU (-DQ8_SILU_GCE2). silu(z) = z/2 + psi(|z|) exactly, psi(t) = t/2 - phi(t) (Lean: QOnce.silu_psi_split).
 * With a = |z|: k = min(bits(fma(a, ALPHA, SHIFT)) >> 22, HTOP) picks one of 8 segments (half-binades of the
 * stretched argument, vpermps reads bits 0..2), P = ((C3 a + C2) a + C1) a + C0 is evaluated in a itself, and
 * y = fma(z, 1/2, P). Against GCE-1 this drops the clamp (vminps), the centring subtraction and the relu
 * (vmaxps + subtraction): 7 FP-port uops instead of 9, and a shorter dependency chain (a feeds Horner directly).
 * a is never clamped because the top segment is the exact line a/2 - c (Lean: QOnce.psi_tail), so it
 * extrapolates to every finite input. Coefficients: research/kernels/gce2_fit.py. Exhaustive over all 2^32
 * inputs (research/kernels/gce2_check.c, research/results/gce2_check.txt): grid-relative error
 * 255 |y - silu| / (max(y, 0) + 0.28) <= 0.059 code steps (Lean: QOnce.surrogate_licence_grid), output >= -0.2785,
 * finite for every finite input. Measured in round 4: 15% less dequant + SiLU time in isolation, but with each
 * tile's epilogue right after its microkernel the network was within noise (16.65-16.71 vs 16.73-16.89 ms at 1
 * thread; COCO mAP 0.4019 vs 0.4021). Round 11 runs the epilogues in their own phase; there it is 1.3% faster on
 * YOLO26n, but mAP moves by -0.002 / -0.076 / +0.012 points on n / s / m, so GCE-1 stays the default. */
#include "gce2_coeffs.h"
PT2N_INLINE __m256 q8_silu_gce2_ps(__m256 z) {
  const __m256 a = _mm256_andnot_ps(_mm256_set1_ps(-0.0f), z);
  const __m256 tp = _mm256_fmadd_ps(a, _mm256_set1_ps(GCE2_ALPHA), _mm256_set1_ps(GCE2_SHIFT));
  const __m256i k = _mm256_min_epu32(_mm256_srli_epi32(_mm256_castps_si256(tp), 22), _mm256_set1_epi32(GCE2_HTOP));
  __m256 p = _mm256_permutevar8x32_ps(_mm256_load_ps(GCE2_C[3]), k);
  p = _mm256_fmadd_ps(p, a, _mm256_permutevar8x32_ps(_mm256_load_ps(GCE2_C[2]), k));
  p = _mm256_fmadd_ps(p, a, _mm256_permutevar8x32_ps(_mm256_load_ps(GCE2_C[1]), k));
  p = _mm256_fmadd_ps(p, a, _mm256_permutevar8x32_ps(_mm256_load_ps(GCE2_C[0]), k));
  return _mm256_fmadd_ps(z, _mm256_set1_ps(0.5f), p);
}

/* exp-based SiLU (previous default, -DQ8_SILU_EXP), 15 uops: e^{-x} = 2^n 2^f with n = rne(-x log2 e) by
 * magic-number rounding (n + 127 lands in the low mantissa bits, 2^n by one shift), f in [-1/2, 1/2], 2^f by a
 * degree-4 minimax polynomial (rel. err 2.6e-6), then x / (1 + e^{-x}) with rcpps + one Newton step. x is
 * clamped to [-60, 60] inside the exponential only. Max rel. error 3.5e-6. */
PT2N_INLINE __m256 q8_silu_exp_ps(__m256 x) {
  const __m256 magic = _mm256_set1_ps(12583039.0f); /* 1.5 * 2^23 + 127 */
  const __m256 l2e = _mm256_set1_ps(1.44269504088896341f);
  /* xl = max(x, -60) also feeds the final product: for x < -60 the true SiLU lies in (-6e-25, 0), and using x
   * itself there would return x e^-60 (down to -3e12 at -FLT_MAX), breaking the certified floor -0.28 */
  const __m256 xl = _mm256_max_ps(x, _mm256_set1_ps(-60.0f));
  const __m256 xc = _mm256_min_ps(xl, _mm256_set1_ps(60.0f));
  const __m256 t = _mm256_fnmadd_ps(xc, l2e, magic);
  const __m256 n = _mm256_sub_ps(t, magic);
  const __m256 f = _mm256_fnmsub_ps(xc, l2e, n); /* -x log2e - n */
  __m256 p = _mm256_fmadd_ps(_mm256_set1_ps(0.009570068876576965f), f, _mm256_set1_ps(0.055917808475351355f));
  p = _mm256_fmadd_ps(p, f, _mm256_set1_ps(0.24024745057297753f));
  p = _mm256_fmadd_ps(p, f, _mm256_set1_ps(0.6931218212643249f));
  p = _mm256_fmadd_ps(p, f, _mm256_set1_ps(0.9999992615692159f));
  const __m256 s = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_castps_si256(t), 23));
  const __m256 one = _mm256_set1_ps(1.0f);
  const __m256 d = _mm256_fmadd_ps(p, s, one); /* 1 + e^{-x} */
  const __m256 r = _mm256_rcp_ps(d);
  return _mm256_mul_ps(xl, _mm256_fmadd_ps(_mm256_fnmadd_ps(d, r, one), r, r));
}
#ifdef Q8_SILU_EXP
#define q8_silu_ps q8_silu_exp_ps
#elif defined(Q8_SILU_RELU_TEST) /* measurement only: a 1-op stand-in to time the SiLU's share (wrong outputs) */
#define q8_silu_ps(z) _mm256_max_ps((z), _mm256_setzero_ps())
#elif defined(Q8_SILU_GCE2) /* clamp-free surrogate: z/2 + P(|z|) */
#define q8_silu_ps q8_silu_gce2_ps
#else /* GCE-1, the default: max(z, 0) - P(clamped |z|). Its absolute error (<= 6.79e-5) is a few thousandths of
       * a code step on typical grids, while GCE-2's bound is 0.059 steps of every grid. Round 11 measured GCE-2
       * 1.3% faster on YOLO26n at 1 thread, with COCO mAP -0.002 / -0.076 / +0.012 points on n / s / m, so it
       * stays opt-in and the default build keeps the bits of rounds 7-10. */
#define q8_silu_ps q8_silu_gce_ps
#endif
/* ---------------------------------------------------------------------------- port-aware epilogue (Lion Cove)
 * Measured on this core (research/extra/cpu/mixasm2.c: 6 accumulating VNNI chains plus 6 independent ops): vcvtdq2ps,
 * vcvtps2dq, vmulps, vfmadd, vmaxps/vminps, vcmpps, vpmaxsd and vpsrld share the two ports that run vpdpbusd;
 * vaddps/vsubps, vpermps and vpack* run on two other ports, vpaddd/vpand on any. The hypothesis was that in the
 * small-K layers the epilogue competes with the GEMM for the VNNI ports; these exact rewrites move work to the
 * other ports. Measured (layer bench, one P-core, interleaved): each made the real layers slower, not faster
 * (32->32 1x1: 298 -> 305 us with the magic conversions, 300-303 with the 2y carry; 48->64 3-segment: 923 -> 957;
 * 3x3: +0-1.3%): adding uops costs time even on idle ports, so these kernels are bound by the uops in flight,
 * not by the VNNI ports. Hence opt-in (-DQ8_PORTS); the default build is unchanged:
 *   q8_i2f22: (float)a = bits(a + 0x4B400000) - 1.5 * 2^23 for |a| < 2^22 (vpaddd + vsubps instead of vcvtdq2ps);
 *   q8_f2i22: vcvtps2dq(v) = bits(v + 1.5 * 2^23) - 0x4B400000 for |v| < 2^22 (vaddps + vpsubd): v + 1.5 * 2^23
 *             lies in [2^23, 2^24) where the spacing is 1, and rounding to nearest even there is rne(v) since
 *             1.5 * 2^23 is even. Codes saturate identically through vpackssdw / vpackuswb for every
 *             v > -1.5 * 2^23 (floor-pinned producers have v >= 0 up to rounding: y >= L);
 *   Q8_X2:    a codes-only SiLU producer carries 2y = (z + |z|) - 2 phi (q8_silu2x_gce_ps, no vmaxps), its grid
 *             from max(2y) / 2 and its codes from inv / 2: scaling by 2 is exact, so codes and steps are
 *             unchanged.
 * research/kernels/x2_check.c checks q8_silu2x_gce_ps == 2 q8_silu_gce_ps on all 2^32 inputs and both
 * conversions on their whole ranges. Flags travel in the compile-time act of each q8 body. */
#define Q8_X2 512 /* outputs carried as 2 * silu (c->x2) */
PT2N_INLINE __m256 q8_i2f(__m256i a, const int act) { return (act & Q8_A22) ? q8_i2f22(a) : _mm256_cvtepi32_ps(a); }
#if defined(Q8_PORTS) && !defined(Q8_SILU_EXP) && !defined(Q8_SILU_RELU_TEST) && !defined(Q8_SILU_GCE2) && \
    !defined(Q8_EXACT_SILU) && !defined(Q8_NO_X2) /* the 2y carry exists for GCE-1 only */
#define Q8_HAVE_X2 1
#else
#define Q8_HAVE_X2 0
#endif
/* 2 * q8_silu_gce_ps(z) bit for bit: 2 relu(z) = z + |z| (exact), 2 phi by Horner with the doubled coefficients */
PT2N_INLINE __m256 q8_silu2x_gce_ps(__m256 z) {
  const __m256 a = _mm256_andnot_ps(_mm256_set1_ps(-0.0f), z);
  const __m256 tp = _mm256_add_ps(_mm256_min_ps(a, _mm256_set1_ps(GCE_TMAX)), _mm256_set1_ps(GCE_SHIFT));
  const __m256i k = _mm256_srli_epi32(_mm256_castps_si256(tp), 22);
  const __m256 d = _mm256_sub_ps(tp, _mm256_permutevar8x32_ps(_mm256_load_ps(GCE_CTR), k));
#if GCE_DEG == 4
  __m256 p = _mm256_permutevar8x32_ps(_mm256_load_ps(GCE_C2X[4]), k);
  p = _mm256_fmadd_ps(p, d, _mm256_permutevar8x32_ps(_mm256_load_ps(GCE_C2X[3]), k));
#else
  __m256 p = _mm256_permutevar8x32_ps(_mm256_load_ps(GCE_C2X[3]), k);
#endif
  p = _mm256_fmadd_ps(p, d, _mm256_permutevar8x32_ps(_mm256_load_ps(GCE_C2X[2]), k));
  p = _mm256_fmadd_ps(p, d, _mm256_permutevar8x32_ps(_mm256_load_ps(GCE_C2X[1]), k));
  p = _mm256_fmadd_ps(p, d, _mm256_permutevar8x32_ps(_mm256_load_ps(GCE_C2X[0]), k));
  return _mm256_sub_ps(_mm256_add_ps(z, a), p);
}
#ifdef Q8_EXACT_SILU
PT2N_INLINE __m256 q8_act_ps(__m256 v, int act) { return pt2n_act_ps(v, act & 255); }
#else
PT2N_INLINE __m256 q8_act_ps(__m256 v, int act) {
#if Q8_HAVE_X2
  if (act & Q8_X2) return q8_silu2x_gce_ps(v);
#endif
  act &= 255;
  return act == PT2N_ACT_SILU ? q8_silu_ps(v) : pt2n_act_ps(v, act);
}
#endif

/* ------------------------------------------------------------------------------------------ microkernel */
/* acc[6][16] += sum over ks steps of A_s[i][0..kc) . W ; a[s*6+i] = row pointers (kc bytes, kc % 4 == 0) */
PT2N_INLINE int32_t q8_ld32(const uint8_t *p) {
  int32_t v;
  memcpy(&v, p, 4);
  return v;
}
PT2N_INLINE long long q8_ld64(const uint8_t *p) {
  long long v;
  memcpy(&v, p, 8);
  return v;
}
#define Q8_ROW(i)                                                                                                    \
  a = _mm256_set1_epi32(q8_ld32(a##i + k));                                                                        \
  c##i##0 = _mm256_dpbusd_avx_epi32(c##i##0, a, b0);                                                               \
  c##i##1 = _mm256_dpbusd_avx_epi32(c##i##1, a, b1);

/* the microkernel loops keep their runtime shape when a per-layer task makes ks and kc constants (round 12) */
#ifndef Q8_NOUNROLL
#define Q8_NOUNROLL _Pragma("clang loop unroll(disable)")
#endif
PT2N_INLINE void q8_ukr_6x16(long ks, long kc, const uint8_t *const *ind, const int8_t *w, __m256i acc[12]) {
  __m256i c00 = _mm256_setzero_si256(), c01 = _mm256_setzero_si256();
  __m256i c10 = _mm256_setzero_si256(), c11 = _mm256_setzero_si256();
  __m256i c20 = _mm256_setzero_si256(), c21 = _mm256_setzero_si256();
  __m256i c30 = _mm256_setzero_si256(), c31 = _mm256_setzero_si256();
  __m256i c40 = _mm256_setzero_si256(), c41 = _mm256_setzero_si256();
  __m256i c50 = _mm256_setzero_si256(), c51 = _mm256_setzero_si256();
  Q8_NOUNROLL
  for (long s = 0; s < ks; s++, ind += 6) {
    const uint8_t *a0 = ind[0], *a1 = ind[1], *a2 = ind[2], *a3 = ind[3], *a4 = ind[4], *a5 = ind[5];
    Q8_NOUNROLL
    for (long k = 0; k < kc; k += 4) {
      const __m256i b0 = _mm256_load_si256((const __m256i *)w), b1 = _mm256_load_si256((const __m256i *)(w + 32));
      w += 64;
      __m256i a;
      Q8_ROW(0) Q8_ROW(1) Q8_ROW(2) Q8_ROW(3) Q8_ROW(4) Q8_ROW(5)
    }
  }
  acc[0] = c00, acc[1] = c01, acc[2] = c10, acc[3] = c11, acc[4] = c20, acc[5] = c21;
  acc[6] = c30, acc[7] = c31, acc[8] = c40, acc[9] = c41, acc[10] = c50, acc[11] = c51;
}
#undef Q8_ROW

/* half panel: only output channels 0..7 of the 16-wide panel (the rest are zero padding); acc[2i + 1] = 0 */
#define Q8_ROW8(i, C, B, K)                                                                                          \
  a = _mm256_set1_epi32(q8_ld32(a##i + (K)));                                                                      \
  C##i = _mm256_dpbusd_avx_epi32(C##i, a, B);
PT2N_INLINE void q8_ukr_6x8(long ks, long kc, const uint8_t *const *ind, const int8_t *w, __m256i acc[12]) {
  /* 12 chains: c* take the even K4 steps, d* the odd ones (summed at the end; exact in int32) */
  __m256i c0 = _mm256_setzero_si256(), c1 = c0, c2 = c0, c3 = c0, c4 = c0, c5 = c0;
  __m256i d0 = c0, d1 = c0, d2 = c0, d3 = c0, d4 = c0, d5 = c0;
  Q8_NOUNROLL
  for (long s = 0; s < ks; s++, ind += 6) {
    const uint8_t *a0 = ind[0], *a1 = ind[1], *a2 = ind[2], *a3 = ind[3], *a4 = ind[4], *a5 = ind[5];
    long k = 0;
    Q8_NOUNROLL
    for (; k + 8 <= kc; k += 8) {
      const __m256i b0 = _mm256_load_si256((const __m256i *)w), b1 = _mm256_load_si256((const __m256i *)(w + 64));
      w += 128;
      __m256i a;
      Q8_ROW8(0, c, b0, k) Q8_ROW8(1, c, b0, k) Q8_ROW8(2, c, b0, k)
      Q8_ROW8(3, c, b0, k) Q8_ROW8(4, c, b0, k) Q8_ROW8(5, c, b0, k)
      Q8_ROW8(0, d, b1, k + 4) Q8_ROW8(1, d, b1, k + 4) Q8_ROW8(2, d, b1, k + 4)
      Q8_ROW8(3, d, b1, k + 4) Q8_ROW8(4, d, b1, k + 4) Q8_ROW8(5, d, b1, k + 4)
    }
    if (k < kc) {
      const __m256i b0 = _mm256_load_si256((const __m256i *)w);
      w += 64;
      __m256i a;
      Q8_ROW8(0, c, b0, k) Q8_ROW8(1, c, b0, k) Q8_ROW8(2, c, b0, k)
      Q8_ROW8(3, c, b0, k) Q8_ROW8(4, c, b0, k) Q8_ROW8(5, c, b0, k)
    }
  }
  const __m256i z = _mm256_setzero_si256();
  acc[0] = _mm256_add_epi32(c0, d0), acc[1] = z, acc[2] = _mm256_add_epi32(c1, d1), acc[3] = z;
  acc[4] = _mm256_add_epi32(c2, d2), acc[5] = z, acc[6] = _mm256_add_epi32(c3, d3), acc[7] = z;
  acc[8] = _mm256_add_epi32(c4, d4), acc[9] = z, acc[10] = _mm256_add_epi32(c5, d5), acc[11] = z;
}
#undef Q8_ROW8
/* image stem, 3 x 3 stride 2 over the u8 NHWC4 image: 6 consecutive output pixels of kernel row s start at
 * r[s] + 8 i (stride 2 x 4 bytes); K per row = 3 x 4 bytes. Fully unrolled, constant offsets, 16 channels. */
#define Q8_STEM_ROW(i, R, K)                                                                                         \
  a = _mm256_set1_epi32(q8_ld32((R) + 8 * (i) + (K)));                                                             \
  c##i##0 = _mm256_dpbusd_avx_epi32(c##i##0, a, b0);                                                               \
  c##i##1 = _mm256_dpbusd_avx_epi32(c##i##1, a, b1);
#define Q8_STEM_K(R, K)                                                                                              \
  {                                                                                                                  \
    const __m256i b0 = _mm256_load_si256((const __m256i *)w), b1 = _mm256_load_si256((const __m256i *)(w + 32));  \
    w += 64;                                                                                                         \
    __m256i a;                                                                                                       \
    Q8_STEM_ROW(0, R, K) Q8_STEM_ROW(1, R, K) Q8_STEM_ROW(2, R, K)                                                   \
    Q8_STEM_ROW(3, R, K) Q8_STEM_ROW(4, R, K) Q8_STEM_ROW(5, R, K)                                                   \
  }
PT2N_INLINE void q8_ukr_stem(const uint8_t *r0, const uint8_t *r1, const uint8_t *r2, const int8_t *w, __m256i acc[12]) {
  __m256i c00 = _mm256_setzero_si256(), c01 = c00, c10 = c00, c11 = c00, c20 = c00, c21 = c00;
  __m256i c30 = c00, c31 = c00, c40 = c00, c41 = c00, c50 = c00, c51 = c00;
  Q8_STEM_K(r0, 0) Q8_STEM_K(r0, 4) Q8_STEM_K(r0, 8)
  Q8_STEM_K(r1, 0) Q8_STEM_K(r1, 4) Q8_STEM_K(r1, 8)
  Q8_STEM_K(r2, 0) Q8_STEM_K(r2, 4) Q8_STEM_K(r2, 8)
  acc[0] = c00, acc[1] = c01, acc[2] = c10, acc[3] = c11, acc[4] = c20, acc[5] = c21;
  acc[6] = c30, acc[7] = c31, acc[8] = c40, acc[9] = c41, acc[10] = c50, acc[11] = c51;
}
#undef Q8_STEM_K
#undef Q8_STEM_ROW

/* 6 x (8 or 16) */
PT2N_INLINE void q8_ukr(int half, long ks, long kc, const uint8_t *const *ind, const int8_t *w, __m256i acc[12]) {
  if (half)
    q8_ukr_6x8(ks, kc, ind, w, acc);
  else
    q8_ukr_6x16(ks, kc, ind, w, acc);
}

/* ------------------------------------------------------------------------------------------ conv body */
#define Q8_MAXOC 1024
#define Q8_QCAP 48 /* pixels per deferred-quantization batch */

/* quantize-once output for a batch of pixels: floor-pinned grid x = L + D U per pixel, D = (max(y, 0) - L)/255,
 * with the per-pixel maxima qmx (>= 0) recorded by the tiles; then the codes of every pixel. twice: the rows and
 * maxima hold 2y (Q8_X2): max / 2 and inv / 2 are exact, so the steps and codes are those of y. */
/* inline (round 12): a per-layer task (Q8_SPEC_TASK) must not let its constant layer struct escape, or every field
 * is reloaded after the first flush; measured neutral in the shared bodies (-0.1% to -0.3%) */
PT2N_INLINE void q8_qo_flush(const q8_conv_t *c, const float *qmx, const long *qpix, float *const *qrow, int qn,
                             const int twice) {
  const __m256 L = _mm256_set1_ps(c->qo_floor), nL = _mm256_set1_ps(-c->qo_floor);
  const __m256 hs = _mm256_set1_ps(twice ? 0.5f : 1.0f);
  _Alignas(32) float dd[Q8_QCAP + 8], ii[Q8_QCAP + 8], oo[Q8_QCAP + 8];
  for (int p = 0; p < qn; p += 8) {
    const __m256 rng = _mm256_sub_ps(_mm256_mul_ps(_mm256_loadu_ps(qmx + p), hs), L); /* >= -L > 0 */
    const __m256 inv = _mm256_div_ps(_mm256_set1_ps(255.0f), rng);
    _mm256_store_ps(dd + p, _mm256_mul_ps(rng, _mm256_set1_ps(1.0f / 255.0f)));
    _mm256_store_ps(ii + p, _mm256_mul_ps(inv, hs));
    _mm256_store_ps(oo + p, _mm256_mul_ps(nL, inv));
  }
  for (int p = 0; p < qn; p++) c->qo_step[qpix[p] * c->qo_spix] = dd[p];
  if (c->dbg & 32) return;
  int p = 0;
  const __m256i perm = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
  if (c->OC == 8) { /* four pixels per 32-byte store */
    for (; p + 4 <= qn; p += 4) {
      __m256i v[4];
      for (int k = 0; k < 4; k++)
        v[k] = Q8_F2I(_mm256_fmadd_ps(_mm256_loadu_ps(qrow[p + k]), _mm256_set1_ps(ii[p + k]), _mm256_set1_ps(oo[p + k])));
      const __m256i bb = _mm256_permutevar8x32_epi32(
          _mm256_packus_epi16(_mm256_packs_epi32(v[0], v[1]), _mm256_packs_epi32(v[2], v[3])), perm);
      if (c->qo_pix == 8 && qpix[p + 3] == qpix[p] + 3) {
        _mm256_storeu_si256((__m256i *)(c->qo + qpix[p] * 8), bb);
      } else {
        _Alignas(32) uint8_t t[32];
        _mm256_store_si256((__m256i *)t, bb);
        for (int k = 0; k < 4; k++) memcpy(c->qo + qpix[p + k] * c->qo_pix, t + 8 * k, 8);
      }
    }
  } else if (c->OC == 16) { /* two pixels per 32-byte store */
    for (; p + 2 <= qn; p += 2) {
      __m256i v[4];
      for (int k = 0; k < 2; k++) {
        const __m256 is = _mm256_set1_ps(ii[p + k]), of = _mm256_set1_ps(oo[p + k]);
        v[2 * k] = Q8_F2I(_mm256_fmadd_ps(_mm256_loadu_ps(qrow[p + k]), is, of));
        v[2 * k + 1] = Q8_F2I(_mm256_fmadd_ps(_mm256_loadu_ps(qrow[p + k] + 8), is, of));
      }
      const __m256i bb = _mm256_permutevar8x32_epi32(
          _mm256_packus_epi16(_mm256_packs_epi32(v[0], v[1]), _mm256_packs_epi32(v[2], v[3])), perm);
      if (c->qo_pix == 16 && qpix[p + 1] == qpix[p] + 1) {
        _mm256_storeu_si256((__m256i *)(c->qo + qpix[p] * 16), bb);
      } else {
        _mm_storeu_si128((__m128i *)(c->qo + qpix[p] * c->qo_pix), _mm256_castsi256_si128(bb));
        _mm_storeu_si128((__m128i *)(c->qo + qpix[p + 1] * c->qo_pix), _mm256_extracti128_si256(bb, 1));
      }
    }
  }
  for (; p < qn; p++) q8_floor_quant_row(qrow[p], c->OC, ii[p], oo[p], c->qo + qpix[p] * c->qo_pix);
}

/* quantize-once output of one tile straight from the registers: yv[2i], yv[2i + 1] = channels 0..7, 8..15 of
 * tile row i, vmx[i] its running max (>= 0). Same operations as q8_qo_flush, so the same codes and steps. */
PT2N_INLINE void q8_qo_tile(const q8_conv_t *c, const __m256 vmx[8], const __m256 yv[12], long n, const long *oh,
                            const long *ow, int nt, const int twice) {
  const __m256 L = _mm256_set1_ps(c->qo_floor), nL = _mm256_set1_ps(-c->qo_floor);
  const __m256 hs = _mm256_set1_ps(twice ? 0.5f : 1.0f);
  const __m256 rng = _mm256_sub_ps(_mm256_mul_ps(q8_hmax8(vmx), hs), L); /* >= -L > 0 */
  const __m256 inv = _mm256_div_ps(_mm256_set1_ps(255.0f), rng);
  _Alignas(32) float dd[8], ii[8], oo[8];
  _mm256_store_ps(dd, _mm256_mul_ps(rng, _mm256_set1_ps(1.0f / 255.0f)));
  _mm256_store_ps(ii, _mm256_mul_ps(inv, hs));
  _mm256_store_ps(oo, _mm256_mul_ps(nL, inv));
  const __m256i perm = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
  for (int i = 0; i < nt; i++) {
    const long pix = (n * c->OH + oh[i]) * c->OW + ow[i];
    c->qo_step[pix * c->qo_spix] = dd[i];
    const __m256 is = _mm256_set1_ps(ii[i]), of = _mm256_set1_ps(oo[i]);
    const __m256i q0 = Q8_F2I(_mm256_fmadd_ps(yv[2 * i], is, of));
    uint8_t *dst = c->qo + pix * c->qo_pix;
    if (c->OC == 8) {
      const __m128i w = _mm_packs_epi32(_mm256_castsi256_si128(q0), _mm256_extracti128_si256(q0, 1));
      _mm_storel_epi64((__m128i *)dst, _mm_packus_epi16(w, w));
    } else {
      const __m256i q1 = Q8_F2I(_mm256_fmadd_ps(yv[2 * i + 1], is, of));
      const __m256i b = _mm256_packus_epi16(_mm256_packs_epi32(q0, q1), _mm256_setzero_si256());
      _mm_storeu_si128((__m128i *)dst, _mm256_castsi256_si128(_mm256_permutevar8x32_epi32(b, perm)));
    }
  }
}

/* interior K x K tile (all KH input rows and the pw patch columns inside the image): tile step DT = max of the
 * producer steps over the patch, multipliers M = min(rne(step * 2^15 / DT), 2^15 - 1), codes re-gridded into the
 * patch [KH][pw][IC]. Same arithmetic as the generic path; returns DT. */
PT2N_INLINE float q8_kxk_interior(const q8_conv_t *c, long n, long ih0, long iw0, int pw, uint8_t *patch) {
  const int KH = c->KH, IC = c->IC;
  const long qp = c->qi_pix, sp = c->qi_spix, pix0 = (n * (long)c->IH + ih0) * c->IW + iw0;
  const uint8_t *qb = c->qi + pix0 * qp;
  const float *sb = c->qi_step + c->seg_slot[0] + pix0 * sp;
  const __m256i lane = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
  __m256 st[8][2];
  __m256 vdt = _mm256_setzero_ps();
  if (sp == 1) {
    const __m256i m0 = _mm256_cmpgt_epi32(_mm256_set1_epi32(pw), lane);
    const __m256i m1 = _mm256_cmpgt_epi32(_mm256_set1_epi32(pw - 8), lane);
    for (int kh = 0; kh < KH; kh++) {
      const float *r = sb + (long)kh * c->IW;
      st[kh][0] = _mm256_maskload_ps(r, m0);
      st[kh][1] = pw > 8 ? _mm256_maskload_ps(r + 8, m1) : _mm256_setzero_ps();
      vdt = _mm256_max_ps(vdt, _mm256_max_ps(st[kh][0], st[kh][1]));
    }
  } else { /* two step slots per pixel: even elements of 16 (32) floats */
    const __m256i even = _mm256_cmpeq_epi32(_mm256_and_si256(lane, _mm256_set1_epi32(1)), _mm256_setzero_si256());
    __m256i mk[4];
    for (int q = 0; q < 4; q++)
      mk[q] = _mm256_and_si256(even, _mm256_cmpgt_epi32(_mm256_set1_epi32(2 * pw - 8 * q), lane));
    for (int kh = 0; kh < KH; kh++) {
      const float *r = sb + (long)kh * c->IW * 2;
      for (int h = 0; h < 2; h++) {
        if (h == 1 && pw <= 8) {
          st[kh][1] = _mm256_setzero_ps();
          continue;
        }
        const __m256 a = _mm256_maskload_ps(r + 16 * h, mk[2 * h]), b = _mm256_maskload_ps(r + 16 * h + 8, mk[2 * h + 1]);
        st[kh][h] = _mm256_castpd_ps(_mm256_permute4x64_pd(_mm256_castps_pd(_mm256_shuffle_ps(a, b, 0x88)), 0xD8));
      }
      vdt = _mm256_max_ps(vdt, _mm256_max_ps(st[kh][0], st[kh][1]));
    }
  }
  float DT = q8_hmax(vdt);
  if (!(DT > 0.0f)) DT = 1.0f;
  const __m256 k15 = _mm256_set1_ps((1.0f / DT) * 32768.0f);
  const __m256i lim = _mm256_set1_epi32(32767), pairsel = _mm256_setr_epi32(0, 0, 0, 0, 1, 1, 1, 1);
  const __m256i z = _mm256_setzero_si256();
  for (int kh = 0; kh < KH; kh++) {
    const uint8_t *src = qb + (long)kh * c->IW * qp;
    uint8_t *dst = patch + (long)kh * pw * IC;
    for (int h = 0; h * 8 < pw; h++) {
      const __m256i M = _mm256_min_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(st[kh][h], k15)), lim);
      const __m256i MM = _mm256_or_si256(M, _mm256_slli_epi32(M, 16)); /* M in both 16-bit halves */
      const int j1 = PT2N_MIN(pw, 8 * h + 8);
      int j = 8 * h;
      if (IC == 16) {
        __m256i sel = pairsel; /* j & 7 = 0 at the start of each 8-pixel half */
        for (; j + 2 <= j1; j += 2, sel = _mm256_add_epi32(sel, _mm256_set1_epi32(2))) {
          const __m256i v = qp == 16 ? _mm256_loadu_si256((const __m256i *)(src + j * 16))
                                     : _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_loadu_si128((const __m128i *)(src + j * qp))),
                                                               _mm_loadu_si128((const __m128i *)(src + (j + 1) * qp)), 1);
          const __m256i m = _mm256_permutevar8x32_epi32(MM, sel);
          const __m256i lo = _mm256_mulhrs_epi16(_mm256_unpacklo_epi8(v, z), m);
          const __m256i hi = _mm256_mulhrs_epi16(_mm256_unpackhi_epi8(v, z), m);
          _mm256_storeu_si256((__m256i *)(dst + j * 16), _mm256_packus_epi16(lo, hi));
        }
      } else if (IC == 8) {
        __m256i q0 = _mm256_setr_epi32(0, 0, 0, 0, 2, 2, 2, 2), q1 = _mm256_setr_epi32(1, 1, 1, 1, 3, 3, 3, 3);
        for (; j + 4 <= j1; j += 4, q0 = _mm256_add_epi32(q0, _mm256_set1_epi32(4)), q1 = _mm256_add_epi32(q1, _mm256_set1_epi32(4))) {
          const __m256i v = qp == 8 ? _mm256_loadu_si256((const __m256i *)(src + j * 8))
                                    : _mm256_setr_epi64x(q8_ld64(src + j * qp), q8_ld64(src + (j + 1) * qp),
                                                         q8_ld64(src + (j + 2) * qp), q8_ld64(src + (j + 3) * qp));
          const __m256i lo = _mm256_mulhrs_epi16(_mm256_unpacklo_epi8(v, z), _mm256_permutevar8x32_epi32(MM, q0));
          const __m256i hi = _mm256_mulhrs_epi16(_mm256_unpackhi_epi8(v, z), _mm256_permutevar8x32_epi32(MM, q1));
          _mm256_storeu_si256((__m256i *)(dst + j * 8), _mm256_packus_epi16(lo, hi));
        }
      } else { /* IC % 16 == 0, >= 32: one pixel at a time, 32-byte chunks */
        __m256i sj = _mm256_setzero_si256();
        for (; j < j1; j++, sj = _mm256_add_epi32(sj, _mm256_set1_epi32(1))) {
          const __m256i m = _mm256_permutevar8x32_epi32(MM, sj);
          const uint8_t *sp8 = src + j * qp;
          uint8_t *dp8 = dst + (long)j * IC;
          int ch = 0;
          for (; ch + 32 <= IC; ch += 32) {
            const __m256i v = _mm256_loadu_si256((const __m256i *)(sp8 + ch));
            const __m256i lo = _mm256_mulhrs_epi16(_mm256_unpacklo_epi8(v, z), m);
            const __m256i hi = _mm256_mulhrs_epi16(_mm256_unpackhi_epi8(v, z), m);
            _mm256_storeu_si256((__m256i *)(dp8 + ch), _mm256_packus_epi16(lo, hi));
          }
          if (ch < IC) {
            const __m128i v = _mm_loadu_si128((const __m128i *)(sp8 + ch)), z1 = _mm_setzero_si128();
            const __m128i m1 = _mm256_castsi256_si128(m);
            _mm_storeu_si128((__m128i *)(dp8 + ch), _mm_packus_epi16(_mm_mulhrs_epi16(_mm_unpacklo_epi8(v, z1), m1),
                                                                      _mm_mulhrs_epi16(_mm_unpackhi_epi8(v, z1), m1)));
          }
        }
      }
      for (; j < j1; j++) /* leftover pixels (IC = 8 or 16): generic row re-grid */
        q8_regrid_m(src + j * qp, dst + (long)j * IC, IC, _mm256_extract_epi32(_mm256_permutevar8x32_epi32(M, _mm256_set1_epi32(j & 7)), 0));
    }
  }
  return DT;
}

/* re-grid helpers: (u * M + 2^14) >> 15 per byte, in-lane unpack / vpmulhrsw / packus */
PT2N_INLINE __m256i q8_rg32(__m256i v, __m256i mlo, __m256i mhi) {
  const __m256i z = _mm256_setzero_si256();
  return _mm256_packus_epi16(_mm256_mulhrs_epi16(_mm256_unpacklo_epi8(v, z), mlo), _mm256_mulhrs_epi16(_mm256_unpackhi_epi8(v, z), mhi));
}
PT2N_INLINE __m128i q8_rg16(__m128i v, __m128i m) {
  const __m128i z = _mm_setzero_si128();
  return _mm_packus_epi16(_mm_mulhrs_epi16(_mm_unpacklo_epi8(v, z), m), _mm_mulhrs_epi16(_mm_unpackhi_epi8(v, z), m));
}
PT2N_INLINE __m256i q8_sel(__m256i MM, int a, int b) { /* lanes 0-3 <- MM[a], lanes 4-7 <- MM[b] */
  return _mm256_permutevar8x32_epi32(MM, _mm256_setr_epi32(a, a, a, a, b, b, b, b));
}
/* one patch row of PW pixels (IC codes each) re-gridded with the multipliers MM0 (pixels 0-7) / MM1 (8-15) */
PT2N_INLINE void q8_rg1(const uint8_t *src, uint8_t *dst, const int IC, __m256i MM, int l) { /* one pixel, IC = 8/16 */
  const __m128i m = _mm256_castsi256_si128(q8_sel(MM, l, l));
  if (IC == 16)
    _mm_storeu_si128((__m128i *)dst, q8_rg16(_mm_loadu_si128((const __m128i *)src), m));
  else
    _mm_storel_epi64((__m128i *)dst, q8_rg16(_mm_loadl_epi64((const __m128i *)src), m));
}
PT2N_INLINE void q8_rg_row(const uint8_t *src, long qp, uint8_t *dst, const int PW, const int IC, __m256i MM0, __m256i MM1) {
  if (IC == 16) { /* pixel pairs (j, j + 1), j even: never straddle the 8-pixel halves */
    for (int j = 0; j + 2 <= PW; j += 2) {
      const __m256i v = qp == 16 ? _mm256_loadu_si256((const __m256i *)(src + j * 16))
                                 : _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_loadu_si128((const __m128i *)(src + j * qp))),
                                                           _mm_loadu_si128((const __m128i *)(src + (j + 1) * qp)), 1);
      const __m256i m = q8_sel(j < 8 ? MM0 : MM1, j & 7, (j & 7) + 1);
      _mm256_storeu_si256((__m256i *)(dst + j * 16), q8_rg32(v, m, m));
    }
    if (PW & 1) q8_rg1(src + (PW - 1) * qp, dst + (PW - 1) * 16, 16, PW - 1 < 8 ? MM0 : MM1, (PW - 1) & 7);
  } else if (IC == 8) { /* pixel quads (j .. j + 3), j % 4 == 0 */
    for (int j = 0; j + 4 <= PW; j += 4) {
      const __m256i v = qp == 8 ? _mm256_loadu_si256((const __m256i *)(src + j * 8))
                                : _mm256_setr_epi64x(q8_ld64(src + j * qp), q8_ld64(src + (j + 1) * qp), q8_ld64(src + (j + 2) * qp),
                                                     q8_ld64(src + (j + 3) * qp));
      const __m256i MM = j < 8 ? MM0 : MM1;
      const int l = j & 7;
      _mm256_storeu_si256((__m256i *)(dst + j * 8), q8_rg32(v, q8_sel(MM, l, l + 2), q8_sel(MM, l + 1, l + 3)));
    }
    for (int j = PW & ~3; j < PW; j++) q8_rg1(src + j * qp, dst + j * 8, 8, j < 8 ? MM0 : MM1, j & 7);
  } else { /* IC % 32 == 0: 32-byte chunks */
    for (int j = 0; j < PW; j++) {
      const __m256i m = q8_sel(j < 8 ? MM0 : MM1, j & 7, j & 7);
      for (int ch = 0; ch < IC; ch += 32)
        _mm256_storeu_si256((__m256i *)(dst + (long)j * IC + ch), q8_rg32(_mm256_loadu_si256((const __m256i *)(src + j * qp + ch)), m, m));
    }
  }
}
/* full interior 3 x 3 tile (6 output pixels, stride SW, patch width PW = 5 SW + 3); returns DT */
PT2N_INLINE float q8_fill3(const q8_conv_t *c, long n, long ih0, long iw0, uint8_t *patch, const int SW, const int IC) {
  const int PW = 5 * SW + 3;
  const long qp = c->qi_pix, IW = c->IW, pix0 = (n * (long)c->IH + ih0) * IW + iw0;
  const uint8_t *qb = c->qi + pix0 * qp;
  const __m256i lane = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
  __m256 s0[3], s1[3];
  if (c->qi_spix == 1) {
    const float *sb = c->qi_step + c->seg_slot[0] + pix0;
    const __m256i mh = _mm256_cmpgt_epi32(_mm256_set1_epi32(PW - 8), lane);
    for (int kh = 0; kh < 3; kh++) {
      s0[kh] = _mm256_loadu_ps(sb + kh * IW);
      s1[kh] = PW > 8 ? _mm256_maskload_ps(sb + kh * IW + 8, mh) : _mm256_setzero_ps();
    }
  } else { /* two slots per pixel (qi_spix == 2): even elements */
    const float *sb = c->qi_step + c->seg_slot[0] + pix0 * 2;
    const __m256i even = _mm256_cmpeq_epi32(_mm256_and_si256(lane, _mm256_set1_epi32(1)), _mm256_setzero_si256());
    const __m256i mb = _mm256_and_si256(even, _mm256_cmpgt_epi32(_mm256_set1_epi32(2 * PW - 8), lane));
    const __m256i mc = _mm256_and_si256(even, _mm256_cmpgt_epi32(_mm256_set1_epi32(2 * PW - 16), lane));
    const __m256i md = _mm256_and_si256(even, _mm256_cmpgt_epi32(_mm256_set1_epi32(2 * PW - 24), lane));
    for (int kh = 0; kh < 3; kh++) {
      const float *r = sb + kh * IW * 2;
      const __m256 a = _mm256_loadu_ps(r), b = _mm256_maskload_ps(r + 8, mb);
      s0[kh] = _mm256_castpd_ps(_mm256_permute4x64_pd(_mm256_castps_pd(_mm256_shuffle_ps(a, b, 0x88)), 0xD8));
      if (PW > 8) {
        const __m256 e = _mm256_maskload_ps(r + 16, mc), f = _mm256_maskload_ps(r + 24, md);
        s1[kh] = _mm256_castpd_ps(_mm256_permute4x64_pd(_mm256_castps_pd(_mm256_shuffle_ps(e, f, 0x88)), 0xD8));
      } else {
        s1[kh] = _mm256_setzero_ps();
      }
    }
  }
  const __m256 vdt = _mm256_max_ps(_mm256_max_ps(_mm256_max_ps(s0[0], s1[0]), _mm256_max_ps(s0[1], s1[1])),
                                   _mm256_max_ps(s0[2], s1[2]));
  float DT = q8_hmax(vdt);
  if (!(DT > 0.0f)) DT = 1.0f;
  const __m256 k15 = _mm256_set1_ps((1.0f / DT) * 32768.0f);
  const __m256i lim = _mm256_set1_epi32(32767);
  for (int kh = 0; kh < 3; kh++) {
    const __m256i M0 = _mm256_min_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(s0[kh], k15)), lim);
    const __m256i M1 = _mm256_min_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(s1[kh], k15)), lim);
    q8_rg_row(qb + kh * IW * qp, qp, patch + kh * PW * IC, PW, IC, _mm256_or_si256(M0, _mm256_slli_epi32(M0, 16)),
              _mm256_or_si256(M1, _mm256_slli_epi32(M1, 16)));
  }
  return DT;
}

/* image stem tiles (c->stemfast): the generic body's img path specialised. Full tiles use q8_ukr_stem; the grid is
 * the fixed image grid (S = 1/255, ZP = 0) for every pixel, so the dequantisation is hoisted; outputs go through the
 * same deferred quantize-once record and flush. */
PT2N_INLINE void q8_stem_body(const q8_conv_t *c, long t0, long t1, const int act) {
  const long per_img = c->ntiles, tpr = c->tpr, OW = c->OW, OH = c->OH;
  const long IWp = c->IW + 2 * c->PW, IHp = c->IH + 2 * c->PH, rs = IWp * 4;
  const __m256 si = _mm256_set1_ps(1.0f / 255.0f), szi = _mm256_set1_ps((1.0f / 255.0f) * 0.0f);
  const __m256 sw0 = _mm256_loadu_ps(c->sw), sw1 = _mm256_loadu_ps(c->sw + 8);
  const __m256 us0 = _mm256_mul_ps(si, sw0), us1 = _mm256_mul_ps(si, sw1);
  const __m256 ub0 = _mm256_fnmadd_ps(szi, _mm256_loadu_ps(c->cs), _mm256_loadu_ps(c->b));
  const __m256 ub1 = _mm256_fnmadd_ps(szi, _mm256_loadu_ps(c->cs + 8), _mm256_loadu_ps(c->b + 8));
  _Alignas(32) float ybuf[Q8_QCAP * 16];
  _Alignas(32) float qmx[Q8_QCAP + 8];
  long qpix[Q8_QCAP];
  float *qrow[Q8_QCAP];
  int qn = 0;
  long n = t0 / per_img, tt = t0 % per_img, row = tt / tpr, col = tt % tpr;
  for (long t = t0; t < t1; t++) {
    const long ow0 = col * Q8_TW;
    const int nt = (int)PT2N_MIN(Q8_TW, OW - ow0);
    const uint8_t *base = c->ximg + ((n * IHp + row * 2) * IWp) * 4;
    __m256i acc[12];
    if (nt == Q8_TW) {
      const uint8_t *r0 = base + ow0 * 8;
      q8_ukr_stem(r0, r0 + rs, r0 + 2 * rs, c->w, acc);
    } else {
      const uint8_t *ind[3 * Q8_TW];
      for (int kh = 0; kh < 3; kh++)
        for (int i = 0; i < Q8_TW; i++) ind[kh * Q8_TW + i] = base + ((long)kh * IWp + (ow0 + (i < nt ? i : 0)) * 2) * 4;
      q8_ukr(0, 3, 12, ind, c->w, acc);
    }
    __m256 vmx[8];
    for (int i = 0; i < 8; i++) vmx[i] = _mm256_setzero_ps();
    const long pix0 = (n * OH + row) * OW + ow0;
    for (int i = 0; i < nt; i++) {
      __m256 v0 = _mm256_fmadd_ps(q8_i2f(acc[2 * i], act), us0, ub0);
      __m256 v1 = _mm256_fmadd_ps(q8_i2f(acc[2 * i + 1], act), us1, ub1);
      v0 = q8_act_ps(v0, act);
      v1 = q8_act_ps(v1, act);
      vmx[i] = _mm256_max_ps(vmx[i], _mm256_max_ps(v0, v1));
      float *yr = ybuf + (long)(qn + i) * 16;
      _mm256_store_ps(yr, v0);
      _mm256_store_ps(yr + 8, v1);
      qpix[qn + i] = pix0 + i;
      qrow[qn + i] = yr;
    }
    _mm256_storeu_ps(qmx + qn, q8_hmax8(vmx));
    qn += nt;
    if (qn + Q8_TW > Q8_QCAP) {
      q8_qo_flush(c, qmx, qpix, qrow, qn, (act & Q8_X2) != 0);
      qn = 0;
    }
    if (++col == tpr) {
      col = 0;
      if (++row == OH) row = 0, n++;
    }
  }
  if (qn) q8_qo_flush(c, qmx, qpix, qrow, qn, (act & Q8_X2) != 0);
}

/* the stem in two phases (round 11): the microkernels of a batch of 8 tiles into an L1 int32 buffer, then their
 * epilogues, then the flush; the same operations per output as q8_stem_body. Q8_STEM_ONEPHASE restores it. */
PT2N_INLINE void q8_stem_body2(const q8_conv_t *c, long t0, long t1, const int act) {
  const long per_img = c->ntiles, tpr = c->tpr, OW = c->OW, OH = c->OH;
  const long IWp = c->IW + 2 * c->PW, IHp = c->IH + 2 * c->PH, rs = IWp * 4;
  const __m256 si = _mm256_set1_ps(1.0f / 255.0f), szi = _mm256_set1_ps((1.0f / 255.0f) * 0.0f);
  const __m256 sw0 = _mm256_loadu_ps(c->sw), sw1 = _mm256_loadu_ps(c->sw + 8);
  const __m256 us0 = _mm256_mul_ps(si, sw0), us1 = _mm256_mul_ps(si, sw1);
  const __m256 ub0 = _mm256_fnmadd_ps(szi, _mm256_loadu_ps(c->cs), _mm256_loadu_ps(c->b));
  const __m256 ub1 = _mm256_fnmadd_ps(szi, _mm256_loadu_ps(c->cs + 8), _mm256_loadu_ps(c->b + 8));
  enum { NB = Q8_QCAP / Q8_TW };
  _Alignas(32) float ybuf[Q8_QCAP * 16];
  _Alignas(64) int32_t abuf[NB * 96];
  _Alignas(32) float qmx[Q8_QCAP + 8];
  long qpix[Q8_QCAP];
  float *qrow[Q8_QCAP];
  long pix0s[NB];
  int nts[NB];
  for (int i = 0; i < Q8_QCAP + 8; i += 8) _mm256_store_ps(qmx + i, _mm256_setzero_ps());
  long n = t0 / per_img, tt = t0 % per_img, row = tt / tpr, col = tt % tpr;
  for (long t = t0; t < t1;) {
    const int nb = (int)PT2N_MIN(NB, t1 - t);
    for (int bi = 0; bi < nb; bi++) { /* phase 1: microkernels */
      const long ow0 = col * Q8_TW;
      const int nt = (int)PT2N_MIN(Q8_TW, OW - ow0);
      const uint8_t *base = c->ximg + ((n * IHp + row * 2) * IWp) * 4;
      __m256i acc[12];
      if (nt == Q8_TW) {
        const uint8_t *r0 = base + ow0 * 8;
        q8_ukr_stem(r0, r0 + rs, r0 + 2 * rs, c->w, acc);
      } else {
        const uint8_t *ind[3 * Q8_TW];
        for (int kh = 0; kh < 3; kh++)
          for (int i = 0; i < Q8_TW; i++)
            ind[kh * Q8_TW + i] = base + ((long)kh * IWp + (ow0 + (i < nt ? i : 0)) * 2) * 4;
        q8_ukr(0, 3, 12, ind, c->w, acc);
      }
      __m256i *dst = (__m256i *)(abuf + bi * 96);
      for (int j = 0; j < 12; j++) _mm256_store_si256(dst + j, acc[j]);
      pix0s[bi] = (n * OH + row) * OW + ow0;
      nts[bi] = nt;
      if (++col == tpr) {
        col = 0;
        if (++row == OH) row = 0, n++;
      }
    }
    int qn = 0;
    for (int bi = 0; bi < nb; bi++) { /* phase 2: epilogues */
      const __m256i *acc = (const __m256i *)(abuf + bi * 96);
      __m256 mxs[8];
      for (int i = 0; i < nts[bi]; i++) {
        __m256 v0 = _mm256_fmadd_ps(q8_i2f(_mm256_load_si256(acc + 2 * i), act), us0, ub0);
        __m256 v1 = _mm256_fmadd_ps(q8_i2f(_mm256_load_si256(acc + 2 * i + 1), act), us1, ub1);
        v0 = q8_act_ps(v0, act);
        v1 = q8_act_ps(v1, act);
        float *yr = ybuf + (long)(qn + i) * 16;
        _mm256_store_ps(yr, v0);
        _mm256_store_ps(yr + 8, v1);
        mxs[i] = _mm256_max_ps(_mm256_setzero_ps(), _mm256_max_ps(v0, v1));
        qpix[qn + i] = pix0s[bi] + i;
        qrow[qn + i] = yr;
      }
      q8_tile_hmax(mxs, nts[bi], qmx + qn);
      qn += nts[bi];
    }
    q8_qo_flush(c, qmx, qpix, qrow, qn, (act & Q8_X2) != 0);
    t += nb;
  }
}
#ifdef Q8_STEM_ONEPHASE
#define Q8_STEM_BODY q8_stem_body
#else
#define Q8_STEM_BODY q8_stem_body2
#endif

/* rows of one panel of a pointwise tile: dequantise (one segment: D sw acc + b; split-K: sw f + b), activation,
 * running max for the deferred quantisation, fp32 row store. nr is a literal 6 for full tiles. */
PT2N_INLINE void q8_pw_rows(const __m256i *acc, const __m256 *f, const float *D0, const int split, const int nr,
                            const __m256 sw0, const __m256 sw1, const __m256 b0, const __m256 b1, float *const *yrow,
                            const long off, __m256 *vmx, const int track, const int act) {
  for (int i = 0; i < nr; i++) {
    __m256 v0, v1;
    if (!split) {
      const __m256 d = _mm256_set1_ps(D0[i]);
      v0 = _mm256_fmadd_ps(q8_i2f(acc[2 * i], act), _mm256_mul_ps(d, sw0), b0);
      v1 = _mm256_fmadd_ps(q8_i2f(acc[2 * i + 1], act), _mm256_mul_ps(d, sw1), b1);
    } else {
      v0 = _mm256_fmadd_ps(f[2 * i], sw0, b0);
      v1 = _mm256_fmadd_ps(f[2 * i + 1], sw1, b1);
    }
    v0 = q8_act_ps(v0, act);
    v1 = q8_act_ps(v1, act);
    if (track) vmx[i] = _mm256_max_ps(vmx[i], _mm256_max_ps(v0, v1));
    _mm256_storeu_ps(yrow[i] + off, v0);
    _mm256_storeu_ps(yrow[i] + off + 8, v1);
  }
}

/* the patch of a row-aligned K x K tile from the producer's codes (quantize-once input), on one grid for the
 * tile: fills patch (KH rows of pw pixels x ICp codes) and returns the tile step DT. Shared by q8_conv_body and
 * the two-phase K x K body (round 11), so both fill the same bits. */
PT2N_INLINE float q8_kxk_fill(const q8_conv_t *c, long n, long ih0, long iw0, int nt, int pw, uint8_t *patch) {
  const int KH = c->KH, KW = c->KW, ICp = c->ICp, IC = c->IC, qin = 1;
  (void)KW;
  if (c->kfast && ih0 >= 0 && ih0 + KH <= c->IH && iw0 >= 0 && iw0 + pw <= c->IW) { /* no padding */
    float DT;
    const int full3 = nt == Q8_TW && KH == 3 && KW == 3 && (c->kfast & 0x7F0);
    switch ((c->dbg & 1) ? -1 : full3 ? c->kfast : 0) { /* specialised 3 x 3 fills: (IC << 4) | SW */
    case -1: DT = 1.0f; break; /* benchmarking only: no fill */
    case (8 << 4) | 1: DT = q8_fill3(c, n, ih0, iw0, patch, 1, 8); break;
    case (16 << 4) | 1: DT = q8_fill3(c, n, ih0, iw0, patch, 1, 16); break;
    case (32 << 4) | 1: DT = q8_fill3(c, n, ih0, iw0, patch, 1, 32); break;
    case (64 << 4) | 1: DT = q8_fill3(c, n, ih0, iw0, patch, 1, 64); break;
    case (128 << 4) | 1: DT = q8_fill3(c, n, ih0, iw0, patch, 1, 128); break;
    case (16 << 4) | 2: DT = q8_fill3(c, n, ih0, iw0, patch, 2, 16); break;
    case (32 << 4) | 2: DT = q8_fill3(c, n, ih0, iw0, patch, 2, 32); break;
    case (64 << 4) | 2: DT = q8_fill3(c, n, ih0, iw0, patch, 2, 64); break;
    case (128 << 4) | 2: DT = q8_fill3(c, n, ih0, iw0, patch, 2, 128); break;
    default: DT = q8_kxk_interior(c, n, ih0, iw0, pw, patch);
    }
    return DT;
  } else if (qin && KH <= 8 && pw <= 16) { /* quantize-once, vectorized: steps -> tile step -> multipliers -> codes */
    const uint8_t *qb = c->qi + n * (long)c->IH * c->IW * c->qi_pix;
    const float *sb = c->qi_step + c->seg_slot[0] + n * (long)c->IH * c->IW * c->qi_spix;
    const int ja = iw0 < 0 ? (int)-iw0 : 0;                      /* valid patch columns [ja, jb) */
    const int jb = (int)PT2N_MIN((long)pw, (long)c->IW - iw0);
    _Alignas(32) float stp[8][16];                                /* producer steps, 0 in padding */
    _Alignas(32) int32_t mul[8][16];                              /* re-grid multipliers */
    const __m256i lane = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
    const __m256i va = _mm256_set1_epi32(ja - 1), vb = _mm256_set1_epi32(jb);
    __m256 vdt = _mm256_setzero_ps();
    for (int kh = 0; kh < KH; kh++) {
      const long ih = ih0 + kh;
      for (int jj = 0; jj < 16; jj += 8) {
        __m256 s = _mm256_setzero_ps();
        if (ih >= 0 && ih < c->IH && jj < pw) {
          const __m256i idx = _mm256_add_epi32(lane, _mm256_set1_epi32(jj));
          const __m256i m = _mm256_and_si256(_mm256_cmpgt_epi32(idx, va), _mm256_cmpgt_epi32(vb, idx));
          if (c->qi_spix == 1) {
            s = _mm256_maskload_ps(sb + ih * c->IW + iw0 + jj, m);
          } else {
            _Alignas(32) float tmp[8];
            for (int l = 0; l < 8; l++) {
              const int j = jj + l;
              tmp[l] = (j >= ja && j < jb) ? sb[(ih * c->IW + iw0 + j) * c->qi_spix] : 0.0f;
            }
            s = _mm256_load_ps(tmp);
          }
        }
        _mm256_store_ps(stp[kh] + jj, s);
        vdt = _mm256_max_ps(vdt, s);
      }
    }
    float DT = q8_hmax(vdt);
    if (!(DT > 0.0f)) DT = 1.0f;
    const float inv = 1.0f / DT;
    int upad = (int)lrintf(-c->qi_floor * inv); /* code of the value 0 on the tile grid */
    upad = upad < 0 ? 0 : (upad > 255 ? 255 : upad);
    /* M = min(2^15 - 1, rne(2^15 s / DT)); same rounding as lrintf(s * inv * 32768) (2^15 scaling is exact) */
    const __m256 k15 = _mm256_set1_ps(inv * 32768.0f);
    for (int kh = 0; kh < KH; kh++)
      for (int jj = 0; jj < 16; jj += 8)
        _mm256_store_si256((__m256i *)(mul[kh] + jj),
                           _mm256_min_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(_mm256_load_ps(stp[kh] + jj), k15)),
                                            _mm256_set1_epi32(32767)));
    for (int kh = 0; kh < KH; kh++) {
      const long ih = ih0 + kh;
      const int rv = ih >= 0 && ih < c->IH;
      uint8_t *drow = patch + (long)kh * pw * ICp;
      const uint8_t *srow = qb + (ih * c->IW + iw0) * c->qi_pix;
      for (int j = 0; j < pw; j++) {
        uint8_t *dst = drow + (long)j * ICp;
        if (!rv || j < ja || j >= jb)
          memset(dst, upad, (size_t)ICp);
        else if (!(c->dbg & 1))
          q8_regrid_m(srow + (long)j * c->qi_pix, dst, IC, mul[kh][j]);
      }
    }
    return DT;
  } else if (qin) { /* quantize-once, generic: tile step = max producer step over the patch */
    const float *st = c->qi_step + c->seg_slot[0];
    const uint8_t *qb = c->qi + n * (long)c->IH * c->IW * c->qi_pix;
    const float *sb = st + n * (long)c->IH * c->IW * c->qi_spix;
    float DT = 0.0f;
    for (int kh = 0; kh < KH; kh++) {
      const long ih = ih0 + kh;
      if (ih < 0 || ih >= c->IH) continue;
      for (int j = 0; j < pw; j++) {
        const long iw = iw0 + j;
        if (iw < 0 || iw >= c->IW) continue;
        const float d = sb[(ih * c->IW + iw) * c->qi_spix];
        DT = d > DT ? d : DT;
      }
    }
    if (!(DT > 0.0f)) DT = 1.0f;
    const float inv = 1.0f / DT;
    int upad = (int)lrintf(-c->qi_floor * inv); /* code of the value 0 on the tile grid */
    upad = upad < 0 ? 0 : (upad > 255 ? 255 : upad);
    for (int kh = 0; kh < KH; kh++) {
      const long ih = ih0 + kh;
      for (int j = 0; j < pw; j++) {
        const long iw = iw0 + j;
        uint8_t *dst = patch + ((long)kh * pw + j) * ICp;
        if (ih < 0 || ih >= c->IH || iw < 0 || iw >= c->IW) {
          memset(dst, upad, (size_t)ICp);
        } else if (!(c->dbg & 1)) {
          const long pix = ih * c->IW + iw;
          int M = (int)lrintf(sb[pix * c->qi_spix] * inv * 32768.0f);
          q8_regrid(qb + pix * c->qi_pix, dst, IC, M > 32767 ? 32767 : M);
        }
      }
    }
    return DT;
  }
  return 1.0f; /* not reached: qin */
}

/* quantize-once pointwise tiles (c->pwfast): 6 consecutive pixels, codes read in place, steps loaded directly.
 * Two phases per batch of tiles (round 11): first the microkernels of all the batch's tiles, their int32
 * accumulators (or, with two segments, the fp32 split-K sums, computed as before) parked in an L1 buffer; then
 * the epilogue of every tile, then the flush. Run back to back per tile, the two halves cost more together than
 * apart (twophase_bench, 32->32 1x1 @160: 298 us per tile, 77 us GEMM-only + 195 us epilogue-only); split into
 * phases the layer takes 268 us. Our reading: the epilogue's ~30 uops per 8 outputs and long dependency chains
 * kept the next tile's VNNI work out of the out-of-order window. Same operations per output, so the same bits
 * (bitexact.py: the network's outputs are identical). Q8_PW_ONEPHASE restores the per-tile order. */
#ifndef Q8_PW_ABUF
#define Q8_PW_ABUF 32 /* tile-panels of accumulators per batch (384 bytes each) */
#endif
#ifndef Q8_PW_AOFF
#define Q8_PW_AOFF 0
#endif
/* phase 2 of one tile, pixel by pixel across the panels (split, track and act are compile-time constants):
 * z = D sw acc + (b + L sw colsum), or sw f + b for the split-K sums f; activation; running max; fp32 row */
PT2N_INLINE void q8_pw_epi(const q8_conv_t *c, const int32_t *ab, const float *D0, float *const *yrow, const int nt,
                           const long np, float *qmx, const int split, const int track, const int act) {
  const float *const swp = c->sw, *const bp = c->b; /* locals: the stores below cannot move them */
  for (int i = 0; i < nt; i++) {
    const __m256 d = _mm256_set1_ps(D0[i]);
    float *yr = yrow[i];
    const int32_t *a = ab + 16 * i;
    __m256 mx = _mm256_setzero_ps();
    for (long pn = 0; pn < np; pn++, a += 96) {
      const __m256 sw0 = _mm256_loadu_ps(swp + pn * 16), sw1 = _mm256_loadu_ps(swp + pn * 16 + 8);
      const __m256 b0 = _mm256_loadu_ps(bp + pn * 16), b1 = _mm256_loadu_ps(bp + pn * 16 + 8);
      __m256 v0, v1;
      if (!split) {
        v0 = _mm256_fmadd_ps(q8_i2f(_mm256_load_si256((const __m256i *)a), act), _mm256_mul_ps(d, sw0), b0);
        v1 = _mm256_fmadd_ps(q8_i2f(_mm256_load_si256((const __m256i *)(a + 8)), act), _mm256_mul_ps(d, sw1), b1);
      } else {
        v0 = _mm256_fmadd_ps(_mm256_load_ps((const float *)a), sw0, b0);
        v1 = _mm256_fmadd_ps(_mm256_load_ps((const float *)(a + 8)), sw1, b1);
      }
      v0 = q8_act_ps(v0, act);
      v1 = q8_act_ps(v1, act);
      if (track) mx = _mm256_max_ps(mx, _mm256_max_ps(v0, v1));
      _mm256_storeu_ps(yr + pn * 16, v0);
      _mm256_storeu_ps(yr + pn * 16 + 8, v1);
    }
    if (track) qmx[i] = q8_hmax(mx); /* the grid and the codes are set at the flush (q8_tile_hmax: no gain here) */
  }
}
PT2N_INLINE void q8_pw_body2s(const q8_conv_t *c, long t0, long t1, const int act, const int split) {
  const long P = (long)c->OH * c->OW, per_img = c->ntiles, ocp = c->npanels * 16, np = c->npanels;
  const int track = c->qo != NULL, nseg = c->qi_nseg;
  const long qpx = c->qi_pix, spx = c->qi_spix, sl0 = c->seg_slot[0];
  _Alignas(32) float ybuf[Q8_TW * Q8_MAXOC];
  _Alignas(32) float qmx[Q8_QCAP + 8];
  _Alignas(64) int32_t abufm[Q8_PW_ABUF * 96 + Q8_PW_AOFF]; /* [tile][panel][12 x 8] */
  int32_t *const abuf = abufm + Q8_PW_AOFF; /* offset from ybuf modulo 4 KB (no 4K aliasing) */
  long qpix[Q8_QCAP];
  float *qrow[Q8_QCAP];
  const long cap = c->y_store ? Q8_QCAP : PT2N_MIN(Q8_QCAP, (long)(Q8_TW * Q8_MAXOC) / ocp);
  const int qcap = (int)PT2N_MAX(Q8_TW, cap / Q8_TW * Q8_TW);
  const int bt = (int)PT2N_MAX(1, PT2N_MIN(qcap / Q8_TW, Q8_PW_ABUF / np)); /* tiles per batch */
  float D0[Q8_QCAP / Q8_TW][Q8_TW], *yrow[Q8_QCAP / Q8_TW][Q8_TW];
  long pix0s[Q8_QCAP / Q8_TW];
  int nts[Q8_QCAP / Q8_TW];
  int qn = 0;
  for (int i = 0; i < Q8_QCAP + 8; i += 8) _mm256_store_ps(qmx + i, _mm256_setzero_ps());
  long n = t0 / per_img, tt = t0 % per_img;
  for (long t = t0; t < t1;) {
    const int nb = (int)PT2N_MIN(bt, t1 - t);
    int qb = qn; /* pixel slot of the next tile in ybuf / qmx */
    for (int bi = 0; bi < nb; bi++) { /* phase 1: microkernels */
      const long p0 = tt * Q8_TW, pix0 = n * P + p0;
      const int nt = (int)PT2N_MIN(Q8_TW, P - p0);
      const uint8_t *rows[Q8_TW];
      float Ds[4][Q8_TW]; /* split: step of every segment for every tile row */
      for (int i = 0; i < Q8_TW; i++) {
        const long pix = pix0 + (i < nt ? i : 0);
        rows[i] = c->qi + pix * qpx;
        D0[bi][i] = c->qi_step[pix * spx + sl0];
        if (split)
          for (int s = 0; s < nseg; s++) Ds[s][i] = c->qi_step[pix * spx + c->seg_slot[s]];
        yrow[bi][i] = c->y_store ? c->y + n * c->yn + (p0 + i) * c->yw : ybuf + (long)(qb + i) * ocp;
      }
      for (long pn = 0; pn < np; pn++) {
        const int8_t *wp = c->w + pn * c->K4 * 64;
        __m256i acc[12];
        __m256i *dst = (__m256i *)(abuf + ((long)bi * np + pn) * 96);
        if (!split) {
          q8_ukr_6x16(1, c->ICp, rows, wp, acc);
          for (int j = 0; j < 12; j++) _mm256_store_si256(dst + j, acc[j]);
        } else { /* split-K over the 2-4 producer segments, each exact in int32 with its own step */
          __m256 f[12];
          for (int j = 0; j < 12; j++) f[j] = _mm256_setzero_ps();
          for (int s = 0; s < nseg; s++) {
            const long k0 = c->seg_k0[s];
            const uint8_t *srows[Q8_TW];
            for (int i = 0; i < Q8_TW; i++) srows[i] = rows[i] + k0;
            q8_ukr_6x16(1, c->seg_k1[s] - k0, srows, wp + (k0 / 4) * 64, acc);
            for (int i = 0; i < Q8_TW; i++) {
              const __m256 d = _mm256_set1_ps(Ds[s][i]);
              f[2 * i] = _mm256_fmadd_ps(q8_i2f(acc[2 * i], act), d, f[2 * i]);
              f[2 * i + 1] = _mm256_fmadd_ps(q8_i2f(acc[2 * i + 1], act), d, f[2 * i + 1]);
            }
          }
          for (int j = 0; j < 12; j++) _mm256_store_ps((float *)(dst + j), f[j]);
        }
      }
      pix0s[bi] = pix0;
      nts[bi] = nt;
      qb += nt;
      if (++tt == per_img) tt = 0, n++;
    }
    for (int bi = 0; bi < nb; bi++) { /* phase 2: epilogues, pixel by pixel across the panels */
      const int nt = nts[bi];
      const int32_t *ab = abuf + (long)bi * np * 96;
      if (split) {
        if (track) q8_pw_epi(c, ab, D0[bi], yrow[bi], nt, np, qmx + qn, 1, 1, act);
        else q8_pw_epi(c, ab, D0[bi], yrow[bi], nt, np, qmx + qn, 1, 0, act);
      } else {
        if (track) q8_pw_epi(c, ab, D0[bi], yrow[bi], nt, np, qmx + qn, 0, 1, act);
        else q8_pw_epi(c, ab, D0[bi], yrow[bi], nt, np, qmx + qn, 0, 0, act);
      }
      if (track) {
        for (int i = 0; i < nt; i++) {
          qpix[qn + i] = pix0s[bi] + i;
          qrow[qn + i] = yrow[bi][i];
        }
        qn += nt;
      }
    }
    if (track) {
      q8_qo_flush(c, qmx, qpix, qrow, qn, (act & Q8_X2) != 0);
      qn = 0;
    }
    t += nb;
  }
}

/* the per-tile order (before round 11), kept for comparison (-DQ8_PW_ONEPHASE) */
PT2N_INLINE void q8_pw_body1(const q8_conv_t *c, long t0, long t1, const int act) {
  const long P = (long)c->OH * c->OW, per_img = c->ntiles, ocp = c->npanels * 16, np = c->npanels;
  const int split = c->qi_nseg > 1, track = c->qo != NULL;
  const long qpx = c->qi_pix, spx = c->qi_spix, sl0 = c->seg_slot[0], sl1 = c->seg_slot[1];
  const long ka = c->seg_k0[0], kb = c->seg_k1[0], kc0 = c->seg_k0[1], kd = c->seg_k1[1];
  _Alignas(32) float ybuf[Q8_TW * Q8_MAXOC];
  _Alignas(32) float qmx[Q8_QCAP + 8];
  long qpix[Q8_QCAP];
  float *qrow[Q8_QCAP];
  const long cap = c->y_store ? Q8_QCAP : PT2N_MIN(Q8_QCAP, (long)(Q8_TW * Q8_MAXOC) / ocp);
  const int qcap = (int)PT2N_MAX(Q8_TW, cap / Q8_TW * Q8_TW);
  int qn = 0;
  for (int i = 0; i < Q8_QCAP + 8; i += 8) _mm256_store_ps(qmx + i, _mm256_setzero_ps());
  long n = t0 / per_img, tt = t0 % per_img;
  for (long t = t0; t < t1; t++) {
    const long p0 = tt * Q8_TW, pix0 = n * P + p0;
    const int nt = (int)PT2N_MIN(Q8_TW, P - p0);
    const uint8_t *rows[Q8_TW], *rows1[Q8_TW];
    float D0[Q8_TW], D1[Q8_TW], *yrow[Q8_TW];
    for (int i = 0; i < Q8_TW; i++) {
      const long pix = pix0 + (i < nt ? i : 0);
      rows[i] = c->qi + pix * qpx + (split ? ka : 0);
      rows1[i] = c->qi + pix * qpx + kc0;
      D0[i] = c->qi_step[pix * spx + sl0];
      D1[i] = split ? c->qi_step[pix * spx + sl1] : 0.0f;
      yrow[i] = c->y_store ? c->y + n * c->yn + (p0 + i) * c->yw : ybuf + (long)(qn + i) * ocp;
    }
    __m256 vmx[8];
    for (int i = 0; i < 8; i++) vmx[i] = _mm256_setzero_ps();
    for (long pn = 0; pn < np; pn++) {
      const int8_t *wp = c->w + pn * c->K4 * 64;
      const __m256 sw0 = _mm256_loadu_ps(c->sw + pn * 16), sw1 = _mm256_loadu_ps(c->sw + pn * 16 + 8);
      const __m256 b0 = _mm256_loadu_ps(c->b + pn * 16), b1 = _mm256_loadu_ps(c->b + pn * 16 + 8);
      __m256i acc[12];
      __m256 f[12];
      if (!split) {
        q8_ukr_6x16(1, c->ICp, rows, wp, acc);
      } else { /* split-K over the two producer segments, each exact in int32 with its own step */
        q8_ukr_6x16(1, kb - ka, rows, wp + (ka / 4) * 64, acc);
        for (int i = 0; i < Q8_TW; i++) {
          const __m256 d = _mm256_set1_ps(D0[i]);
          f[2 * i] = _mm256_fmadd_ps(q8_i2f(acc[2 * i], act), d, _mm256_setzero_ps());
          f[2 * i + 1] = _mm256_fmadd_ps(q8_i2f(acc[2 * i + 1], act), d, _mm256_setzero_ps());
        }
        q8_ukr_6x16(1, kd - kc0, rows1, wp + (kc0 / 4) * 64, acc);
        for (int i = 0; i < Q8_TW; i++) {
          const __m256 d = _mm256_set1_ps(D1[i]);
          f[2 * i] = _mm256_fmadd_ps(q8_i2f(acc[2 * i], act), d, f[2 * i]);
          f[2 * i + 1] = _mm256_fmadd_ps(q8_i2f(acc[2 * i + 1], act), d, f[2 * i + 1]);
        }
      }
      if (nt == Q8_TW)
        q8_pw_rows(acc, f, D0, split, Q8_TW, sw0, sw1, b0, b1, yrow, pn * 16, vmx, track, act);
      else
        q8_pw_rows(acc, f, D0, split, nt, sw0, sw1, b0, b1, yrow, pn * 16, vmx, track, act);
    }
    if (track) { /* record each row's max; the grid and the codes are set at the flush */
      _mm256_storeu_ps(qmx + qn, q8_hmax8(vmx));
      for (int i = 0; i < nt; i++) {
        qpix[qn + i] = pix0 + i;
        qrow[qn + i] = yrow[i];
      }
      qn += nt;
      if (qn + Q8_TW > qcap) {
        q8_qo_flush(c, qmx, qpix, qrow, qn, (act & Q8_X2) != 0);
        qn = 0;
      }
    }
    if (++tt == per_img) tt = 0, n++;
  }
  if (qn) q8_qo_flush(c, qmx, qpix, qrow, qn, (act & Q8_X2) != 0);
}
#ifdef Q8_PW_ONEPHASE
#define Q8_PW_BODY q8_pw_body1
#define Q8_PW_NSEG4 0
#else
#ifndef Q8_PW_NSEG4
#define Q8_PW_NSEG4 1
#endif
/* the split flag must be a compile-time constant: as a runtime flag the 32->32 layer took 286 us, not 268 */
__attribute__((noinline)) static void q8_pw_body2_silu(const q8_conv_t *c, long t0, long t1) {
  if (c->qi_nseg > 1) q8_pw_body2s(c, t0, t1, PT2N_ACT_SILU, 1);
  else q8_pw_body2s(c, t0, t1, PT2N_ACT_SILU, 0);
}
/* no activation: the epilogue is too short to gain from the split, and the int32 round trip cost 0.4-4.8% */
#define Q8_PW_BODY(c, t0, t1, act)                                                                                   \
  do {                                                                                                               \
    if ((act) == PT2N_ACT_NONE)                                                                                      \
      q8_pw_body1(c, t0, t1, act);                                                                                   \
    else if ((act) == PT2N_ACT_SILU)                                                                                 \
      q8_pw_body2_silu(c, t0, t1);                                                                                   \
    else                                                                                                             \
      q8_pw_body2s(c, t0, t1, act, (c)->qi_nseg > 1);                                                                \
  } while (0)
#endif

/* two-phase K x K tiles (round 11), for the quantize-once K x K layers (codes in and out, one input segment, one
 * grid per tile): phase 1 fills each tile's patch (q8_kxk_fill) and runs its microkernels into an L1 buffer of
 * int32 accumulators; phase 2 runs every tile's epilogue (dequantize on the tile grid, residual, activation,
 * running max, fp32 row), then the flush. The same operations per output as q8_conv_body's uni + qin path, so the
 * same bits. Q8_KXK_ONEPHASE restores the per-tile order. */
PT2N_INLINE void q8_kxk_body2s(const q8_conv_t *c, long t0, long t1, const int act, const int res) {
  const long per_img = c->ntiles, np = c->npanels, ocp = np * 16;
  const int KH = c->KH, ICp = c->ICp, res_pre = c->res_pre;
  const long ks = KH, kc = (long)c->KW * ICp;
  const float *const swp = c->sw, *const bp = c->b;
  _Alignas(64) uint8_t patch[Q8_MAXPATCH];
  _Alignas(32) float ybuf[Q8_TW * Q8_MAXOC];
  _Alignas(64) int32_t abuf[Q8_PW_ABUF * 96]; /* [tile][panel][12 x 8] */
  _Alignas(32) float qmx[Q8_QCAP + 8];
  long qpix[Q8_QCAP];
  float *qrow[Q8_QCAP];
  const long cap = c->y_store ? Q8_QCAP : PT2N_MIN(Q8_QCAP, (long)(Q8_TW * Q8_MAXOC) / ocp);
  const int qcap = (int)PT2N_MAX(Q8_TW, cap / Q8_TW * Q8_TW);
  const int bt = (int)PT2N_MAX(1, PT2N_MIN(qcap / Q8_TW, Q8_PW_ABUF / np)); /* tiles per batch */
  float DTp[Q8_QCAP / Q8_TW][Q8_TW]; /* tile step per pixel: one per tile, two for a row-crossing (flat) tile */
  float *yrow[Q8_QCAP / Q8_TW][Q8_TW];
  const float *rrow[Q8_QCAP / Q8_TW][Q8_TW];
  long pix0s[Q8_QCAP / Q8_TW];
  int nts[Q8_QCAP / Q8_TW];
  int qn = 0;
  for (int i = 0; i < Q8_QCAP + 8; i += 8) _mm256_store_ps(qmx + i, _mm256_setzero_ps());
  long n = t0 / per_img, tt = t0 % per_img;
  long cur_row = c->tpr ? tt / c->tpr : 0, cur_col = c->tpr ? tt % c->tpr : 0;
  for (long t = t0; t < t1;) {
    const int nb = (int)PT2N_MIN(bt, t1 - t);
    int qb = qn; /* pixel slot of the next tile in ybuf / qmx */
    for (int bi = 0; bi < nb; bi++) { /* phase 1: patch fill and microkernels */
      const uint8_t *ind[Q8_TW * 16];
      float *yb = c->y + n * c->yn;
      const float *rb = res ? c->r + n * c->rn : NULL;
      int nt;
#ifdef Q8_FLAT_KXK
      if (c->flat) { /* 6 consecutive pixels in row-major order; the part in the next row is its own sub-patch */
        const long p0 = tt * Q8_TW, row = p0 / c->OW, col = p0 % c->OW;
        nt = (int)PT2N_MIN((long)Q8_TW, (long)c->OH * c->OW - p0);
        const int nA = (int)PT2N_MIN((long)nt, (long)c->OW - col), nB = nt - nA;
        const int pwA = (nA - 1) * c->SW + c->KW;
        const float DA = q8_kxk_fill(c, n, row * c->SH - c->PH, col * c->SW - c->PW, nA, pwA, patch);
        uint8_t *const patchB = patch + (((long)KH * pwA * ICp + 63) & ~63L);
        const int pwB = nB > 0 ? (nB - 1) * c->SW + c->KW : 0;
        const float DB = nB > 0 ? q8_kxk_fill(c, n, (row + 1) * c->SH - c->PH, -(long)c->PW, nB, pwB, patchB) : DA;
        for (int i = 0; i < Q8_TW; i++) {
          const int ii = i < nt ? i : 0, inA = ii < nA;
          for (int kh = 0; kh < KH; kh++)
            ind[kh * Q8_TW + i] = inA ? patch + ((long)kh * pwA + (long)ii * c->SW) * ICp
                                      : patchB + ((long)kh * pwB + (long)(ii - nA) * c->SW) * ICp;
          DTp[bi][i] = inA ? DA : DB;
          const long ri = inA ? row : row + 1, ci = inA ? col + ii : ii - nA;
          yrow[bi][i] = i >= nt ? NULL : (c->y_store ? yb + ri * c->yh + ci * c->yw : ybuf + (long)(qb + i) * ocp);
          rrow[bi][i] = (res && i < nt) ? rb + (ri >> c->rup) * c->rh + (ci >> c->rup) * c->rw : NULL;
        }
        pix0s[bi] = n * (long)c->OH * c->OW + p0;
        if (++tt == per_img) tt = 0, n++;
      } else
#endif
      {
        const long row = cur_row, ow0 = cur_col * Q8_TW;
        nt = (int)PT2N_MIN(Q8_TW, c->OW - ow0);
        const long ih0 = row * c->SH - c->PH, iw0 = ow0 * c->SW - c->PW;
        const int pw = (nt - 1) * c->SW + c->KW; /* patch width in pixels */
        const float DT = q8_kxk_fill(c, n, ih0, iw0, nt, pw, patch);
        for (int kh = 0; kh < KH; kh++)
          for (int i = 0; i < Q8_TW; i++)
            ind[kh * Q8_TW + i] = patch + ((long)kh * pw + (i < nt ? i : 0) * c->SW) * ICp;
        for (int i = 0; i < Q8_TW; i++) {
          const long owi = ow0 + (i < nt ? i : 0);
          DTp[bi][i] = DT;
          yrow[bi][i] = i >= nt ? NULL : (c->y_store ? yb + row * c->yh + owi * c->yw : ybuf + (long)(qb + i) * ocp);
          rrow[bi][i] = (res && i < nt) ? rb + (row >> c->rup) * c->rh + (owi >> c->rup) * c->rw : NULL;
        }
        pix0s[bi] = (n * c->OH + row) * c->OW + ow0;
        if (++tt == per_img) tt = 0, n++, cur_row = cur_col = 0;
        else if (++cur_col == c->tpr) cur_col = 0, cur_row++;
      }
      for (long pn = 0; pn < np; pn++) {
        __m256i acc[12];
        q8_ukr(c->OC - pn * 16 <= 8, ks, kc, ind, c->w + pn * c->K4 * 64, acc);
        __m256i *dst = (__m256i *)(abuf + ((long)bi * np + pn) * 96);
        for (int j = 0; j < 12; j++) _mm256_store_si256(dst + j, acc[j]);
      }
      nts[bi] = nt;
      qb += nt;
    }
    for (int bi = 0; bi < nb; bi++) { /* phase 2: epilogues, pixel by pixel across the panels */
      const int nt = nts[bi];
      for (int i = 0; i < nt; i++) {
        const __m256 d = _mm256_set1_ps(DTp[bi][i]);
        const int32_t *a = abuf + (long)bi * np * 96 + 16 * i;
        float *yr = yrow[bi][i];
        __m256 mx = _mm256_setzero_ps();
        for (long pn = 0; pn < np; pn++, a += 96) {
          const int half = c->OC - pn * 16 <= 8, nr = (int)PT2N_MIN(16, c->OC - pn * 16);
          const __m256 us0 = _mm256_mul_ps(d, _mm256_loadu_ps(swp + pn * 16));
          const __m256 us1 = _mm256_mul_ps(d, _mm256_loadu_ps(swp + pn * 16 + 8));
          __m256 v0 = _mm256_fmadd_ps(q8_i2f(_mm256_load_si256((const __m256i *)a), act), us0,
                                      _mm256_loadu_ps(bp + pn * 16));
          __m256 v1 = _mm256_fmadd_ps(q8_i2f(_mm256_load_si256((const __m256i *)(a + 8)), act), us1,
                                      _mm256_loadu_ps(bp + pn * 16 + 8));
          __m256 r0 = _mm256_setzero_ps(), r1 = _mm256_setzero_ps();
          if (res) {
            pt2n_load16(rrow[bi][i] + pn * 16, &r0, &r1, nr);
            if (res_pre) {
              v0 = _mm256_add_ps(v0, r0);
              v1 = _mm256_add_ps(v1, r1);
            }
          }
          v0 = q8_act_ps(v0, act);
          if (res && !res_pre) v0 = _mm256_add_ps(v0, r0);
          if (half) { /* lanes 8..15 are padding: skip them (they would be act(b) = 0 exactly) */
            v1 = _mm256_setzero_ps();
            mx = _mm256_max_ps(mx, v0);
          } else {
            v1 = q8_act_ps(v1, act);
            if (res && !res_pre) v1 = _mm256_add_ps(v1, r1);
            mx = _mm256_max_ps(mx, _mm256_max_ps(v0, v1)); /* padded lanes are exactly 0 */
          }
          pt2n_store16(yr + pn * 16, v0, v1, nr);
        }
        qmx[qn + i] = q8_hmax(mx); /* the grid and the codes are set at the flush (q8_tile_hmax: +1.8% on 16->8) */
        qpix[qn + i] = pix0s[bi] + i;
        qrow[qn + i] = yr;
      }
      qn += nt;
    }
    q8_qo_flush(c, qmx, qpix, qrow, qn, (act & Q8_X2) != 0);
    qn = 0;
    t += nb;
  }
}
__attribute__((noinline)) static void q8_kxk_body2_silu(const q8_conv_t *c, long t0, long t1) {
  if (c->r) q8_kxk_body2s(c, t0, t1, PT2N_ACT_SILU, 1);
  else q8_kxk_body2s(c, t0, t1, PT2N_ACT_SILU, 0);
}

/* two-phase pointwise tiles on an fp32 input (round 11): each pixel quantized on its own min/max grid as in
 * q8_conv_body (q8_minmax, q8_grid8, q8_quant_row), the microkernels of a batch of tiles into the int32 buffer, then
 * the epilogues (z = S sw acc + (b - S zp sw colsum), residual, activation, running max, row), then the flush when
 * the output has a codes shadow (track). Same operations per output as q8_conv_body, so the same bits. */
PT2N_INLINE void q8_pwx_body2s(const q8_conv_t *c, long t0, long t1, const int act, const int res, const int track) {
  const long per_img = c->ntiles, np = c->npanels, ocp = np * 16, P = (long)c->OH * c->OW;
  const int IC = c->IC, ICp = c->ICp, res_pre = c->res_pre;
  const float *const swp = c->sw, *const bp = c->b, *const csp = c->cs;
  _Alignas(64) uint8_t patch[Q8_MAXPATCH];
  _Alignas(32) float ybuf[Q8_TW * Q8_MAXOC];
  _Alignas(64) int32_t abuf[Q8_PW_ABUF * 96]; /* [tile][panel][12 x 8] */
  _Alignas(32) float qmx[Q8_QCAP + 8];
  long qpix[Q8_QCAP];
  float *qrow[Q8_QCAP];
  int qcap = Q8_QCAP;
  if (track) {
    const long cap = c->y_store ? Q8_QCAP : PT2N_MIN(Q8_QCAP, (long)(Q8_TW * Q8_MAXOC) / ocp);
    qcap = (int)PT2N_MAX(Q8_TW, cap / Q8_TW * Q8_TW);
  }
  const int bt = (int)PT2N_MAX(1, PT2N_MIN(qcap / Q8_TW, Q8_PW_ABUF / np)); /* tiles per batch */
  float Sb[Q8_QCAP / Q8_TW][Q8_TW];
  int Zb[Q8_QCAP / Q8_TW][Q8_TW];
  float *yrow[Q8_QCAP / Q8_TW][Q8_TW];
  const float *rrow[Q8_QCAP / Q8_TW][Q8_TW];
  long qp[Q8_QCAP / Q8_TW][Q8_TW];
  int nts[Q8_QCAP / Q8_TW];
  int qn = 0;
  for (int i = 0; i < Q8_QCAP + 8; i += 8) _mm256_store_ps(qmx + i, _mm256_setzero_ps());
  long n = t0 / per_img, tt = t0 % per_img;
  long cur_oh = tt * Q8_TW / c->OW, cur_ow = tt * Q8_TW % c->OW;
  for (long t = t0; t < t1;) {
    const int nb = (int)PT2N_MIN(bt, t1 - t);
    int qb = qn; /* pixel slot of the next tile in ybuf / qmx */
    for (int bi = 0; bi < nb; bi++) { /* phase 1: per-pixel grids, codes and microkernels */
      const float *xb = c->x + n * c->xn;
      float *yb = c->y + n * c->yn;
      const float *rb = res ? c->r + n * c->rn : NULL;
      const long p0 = tt * Q8_TW;
      const int nt = (int)PT2N_MIN(Q8_TW, P - p0);
      long oh[Q8_TW], ow[Q8_TW];
      long ohh = cur_oh, oww = cur_ow;
      for (int i = 0; i < Q8_TW; i++) {
        if (i < nt) {
          oh[i] = ohh;
          ow[i] = oww;
          if (++oww == c->OW) oww = 0, ohh++;
        } else {
          oh[i] = oh[0];
          ow[i] = ow[0];
        }
      }
      __m256 vmn[8], vmx[8];
      const float *xp[Q8_TW];
      const uint8_t *ind[Q8_TW];
      for (int i = 0; i < 8; i++) vmn[i] = vmx[i] = _mm256_setzero_ps();
      for (int i = 0; i < nt; i++) {
        xp[i] = xb + oh[i] * c->xh + ow[i] * c->xw;
        q8_minmax(xp[i], IC, &vmn[i], &vmx[i]);
      }
      float S8[8], I8[8];
      int Z8[8];
      q8_grid8(q8_hmin8(vmn), q8_hmax8(vmx), S8, I8, Z8);
      for (int i = 0; i < nt; i++) {
        Sb[bi][i] = S8[i];
        Zb[bi][i] = Z8[i];
        q8_quant_row(xp[i], IC, ICp, I8[i], Z8[i], patch + i * ICp);
        ind[i] = patch + i * ICp;
      }
      for (int i = nt; i < Q8_TW; i++) ind[i] = patch;
      for (long pn = 0; pn < np; pn++) {
        __m256i acc[12];
        q8_ukr(c->OC - pn * 16 <= 8, 1, ICp, ind, c->w + pn * c->K4 * 64, acc);
        __m256i *dst = (__m256i *)(abuf + ((long)bi * np + pn) * 96);
        for (int j = 0; j < 12; j++) _mm256_store_si256(dst + j, acc[j]);
      }
      for (int i = 0; i < nt; i++) {
        yrow[bi][i] = c->y_store ? yb + oh[i] * c->yh + ow[i] * c->yw : ybuf + (long)(qb + i) * ocp;
        rrow[bi][i] = res ? rb + (oh[i] >> c->rup) * c->rh + (ow[i] >> c->rup) * c->rw : NULL;
        qp[bi][i] = (n * c->OH + oh[i]) * c->OW + ow[i];
      }
      nts[bi] = nt;
      qb += nt;
      if (++tt == per_img) {
        tt = 0, n++, cur_oh = cur_ow = 0;
      } else {
        cur_ow += Q8_TW;
        while (cur_ow >= c->OW) cur_ow -= c->OW, cur_oh++;
      }
    }
    for (int bi = 0; bi < nb; bi++) { /* phase 2: epilogues, pixel by pixel across the panels */
      const int nt = nts[bi];
      __m256 mxs[8];
      for (int i = 0; i < nt; i++) {
        const int32_t *a = abuf + (long)bi * np * 96 + 16 * i;
        float *yr = yrow[bi][i];
        const __m256 si = _mm256_set1_ps(Sb[bi][i]), szi = _mm256_set1_ps(Sb[bi][i] * (float)Zb[bi][i]);
        __m256 mx = _mm256_setzero_ps();
        for (long pn = 0; pn < np; pn++, a += 96) {
          const int half = c->OC - pn * 16 <= 8, nr = (int)PT2N_MIN(16, c->OC - pn * 16);
          const __m256 sw0 = _mm256_loadu_ps(swp + pn * 16), sw1 = _mm256_loadu_ps(swp + pn * 16 + 8);
          const __m256 b0 = _mm256_loadu_ps(bp + pn * 16), b1 = _mm256_loadu_ps(bp + pn * 16 + 8);
          const __m256 cs0 = _mm256_loadu_ps(csp + pn * 16), cs1 = _mm256_loadu_ps(csp + pn * 16 + 8);
          __m256 v0 = _mm256_fmadd_ps(q8_i2f(_mm256_load_si256((const __m256i *)a), act), _mm256_mul_ps(si, sw0),
                                      _mm256_fnmadd_ps(szi, cs0, b0));
          __m256 v1 = _mm256_fmadd_ps(q8_i2f(_mm256_load_si256((const __m256i *)(a + 8)), act),
                                      _mm256_mul_ps(si, sw1), _mm256_fnmadd_ps(szi, cs1, b1));
          __m256 r0 = _mm256_setzero_ps(), r1 = _mm256_setzero_ps();
          if (res) {
            pt2n_load16(rrow[bi][i] + pn * 16, &r0, &r1, nr);
            if (res_pre) {
              v0 = _mm256_add_ps(v0, r0);
              v1 = _mm256_add_ps(v1, r1);
            }
          }
          v0 = q8_act_ps(v0, act);
          if (res && !res_pre) v0 = _mm256_add_ps(v0, r0);
          if (half) {
            v1 = _mm256_setzero_ps();
            if (track) mx = _mm256_max_ps(mx, v0);
          } else {
            v1 = q8_act_ps(v1, act);
            if (res && !res_pre) v1 = _mm256_add_ps(v1, r1);
            if (track) mx = _mm256_max_ps(mx, _mm256_max_ps(v0, v1));
          }
          pt2n_store16(yr + pn * 16, v0, v1, nr);
        }
        if (track) {
          mxs[i] = mx;
          qpix[qn + i] = qp[bi][i];
          qrow[qn + i] = yr;
        }
      }
      if (track) {
        q8_tile_hmax(mxs, nt, qmx + qn);
        qn += nt;
      }
    }
    if (track) {
      q8_qo_flush(c, qmx, qpix, qrow, qn, (act & Q8_X2) != 0);
      qn = 0;
    }
    t += nb;
  }
}
__attribute__((noinline)) static void q8_pwx_body2_silu(const q8_conv_t *c, long t0, long t1) {
  const int res = c->r != NULL, track = c->qo != NULL;
  if (res && track) q8_pwx_body2s(c, t0, t1, PT2N_ACT_SILU, 1, 1);
  else if (res) q8_pwx_body2s(c, t0, t1, PT2N_ACT_SILU, 1, 0);
  else if (track) q8_pwx_body2s(c, t0, t1, PT2N_ACT_SILU, 0, 1);
  else q8_pwx_body2s(c, t0, t1, PT2N_ACT_SILU, 0, 0);
}

/* ------------------------------------------------------------------------------------------ RFW (round 13)
 * Receptive-field row windows (opt-in, BuildOptions.q8_rfw; q8plan.plan_rfw picks the shadows): a shadow whose code
 * readers are all 3 x 3 pad-1 convs of one stride s (one input segment) is stored as windows instead of per-pixel
 * codes. Window (r, t), for output row r of the producer = input row r of the readers and reader tile t, holds the
 * WPX = 5 s + 3 pixels of columns 6 s t - 1 .. 6 s t + 5 s + 1 (halo duplicated, 1.33x at s = 1, 1.08x at s = 2;
 * columns outside the image hold the value 0), qo_pix = OC codes each, on the window's own floor-pinned grid
 *   x = L + D_w U,  D_w = (max(0, max over the window's pixels and channels) - L) / 255,
 * with q8_qo_flush's operations (so a window of one pixel gets that pixel's per-pixel codes). Codes at
 * ((n OH + r) rfw_wtpr + t) WPX qo_pix, steps at (n OH + r) rfw_wtpr + t; only the slots the reader tile reads are
 * written (the last tile of a row reads fewer).
 * Producer (rfw_out = s): its fp32 outputs go to a ring of Q8_RFW_RP pixels (or the fp32 output when y_store), the
 * pixel maxima to a ring of rows; after each batch the windows whose pixels are all done are flushed
 * (q8_rfw_progress). A window's pixels are one row, so tasks are split on whole rows (q8_conv): the results do not
 * depend on the thread count.
 * Reader (rfw_in): no fill, no re-grid. Kernel row kh of tile t reads window (r s - 1 + kh, t) in place (q8_ukr on the
 * window pointers, one call per kernel row: int32 partial A_kh), and the epilogue is
 *   z = fma(A2, D2 sw, fma(A1, D1 sw, fma(A0, D0 sw, rfw_bias[mask])))
 * where a kernel row in the padding is skipped (A = 0, D = 0) and rfw_bias[mask] holds the floor terms of the other
 * rows only. Every input value is rounded once onto its window grid: |x_hat - x| <= D_w / 2 (the re-grid adds up to
 * D_T / 2 more on the coarser tile step). Measured on model.16.m.0.m.0.cv1 -> cv2 (research/kernels/rfw_bench.c):
 * consumer 91.4 -> 75.3 us, producer +0.4 us, consumer pre-activation error 0.75x the re-grid's. */
/* fp32 ring of a codes-only window producer: pixel p = g OW + col (g = n OH + oh) at slot p mod Q8_RFW_RP, 16 npanels
 * floats each. When a batch starts, every window whose last column is done has been flushed, so the oldest pixel still
 * needed is at most WPX - 2 <= 11 before the last done one; a batch adds <= Q8_QCAP = 48 pixels: 60 <= 64 live
 * pixels. (Round 13 first used a ring of whole rows: 40-80 KB for the 320 x 320 stem and the 64-channel 160 x 160
 * producer, streamed through L1, +50 us each.) */
#define Q8_RFW_RP 64
#ifndef Q8_RFW_RING
#define Q8_RFW_RING 16384 /* floats: Q8_RFW_RP x 16 npanels (q8plan) */
#endif
#define Q8_RFW_PMR 2048 /* floats: pixel-maxima ring, R x (OW + 16) (q8plan) */
_Static_assert(Q8_QCAP + (5 * 2 + 3) - 2 < Q8_RFW_RP, "RFW pixel ring too small");

/* rows the maxima ring holds: the oldest row with windows still to flush, plus the rows one batch (<= Q8_QCAP pixels)
 * can reach from there */
PT2N_INLINE int q8_rfw_rows(const q8_conv_t *c) { return 2 + (Q8_QCAP - 1) / c->OW; }
/* the ring slot of pixel (global row g, column col) */
PT2N_INLINE float *q8_rfw_px(const q8_conv_t *c, float *ring, const long g, const long col) {
  return ring + ((g * c->OW + col) & (Q8_RFW_RP - 1)) * c->npanels * 16;
}

typedef struct {
  long rlo;  /* global output row (n OH + oh) of the oldest windows not yet flushed */
  int wnext; /* next window of row rlo */
} q8_rfw_st;

/* where the fp32 outputs of global output row g are: column col at base + ((off + col) & mask) * rs (the pixel ring
 * of a codes-only producer, or the fp32 output when y_store) */
typedef struct {
  const float *base;
  long off, mask, rs;
} q8_rfw_src;
PT2N_INLINE q8_rfw_src q8_rfw_rowsrc(const q8_conv_t *c, const float *ring, const long g) {
  q8_rfw_src r;
  if (c->y_store) {
    r.base = c->y + (g / c->OH) * c->yn + (g % c->OH) * c->yh, r.off = 0, r.mask = -1, r.rs = c->yw;
  } else {
    r.base = ring, r.off = g * c->OW, r.mask = Q8_RFW_RP - 1, r.rs = c->npanels * 16;
  }
  return r;
}

/* windows [w0, w1) of global output row g: grids from the pixel maxima pm (column + 1 indexing, 0 outside the image
 * and beyond it), then the codes of the slots the reader tile reads, from the fp32 outputs at src. */
PT2N_INLINE void q8_rfw_flush(const q8_conv_t *c, const q8_rfw_src src, const float *pm, const long g, const int w0,
                              const int w1, const int twice) {
  const long rs = src.rs;
#define Q8_RFW_SRC(col) (src.base + ((src.off + (col)) & src.mask) * rs)
  const int s = c->rfw_out, wpx = 5 * s + 3, OC = c->OC;
  const long OW = c->OW, OWc = (OW - 1) / s + 1, qp = c->qo_pix, wb = (long)wpx * qp;
  const __m256 L = _mm256_set1_ps(c->qo_floor), nL = _mm256_set1_ps(-c->qo_floor);
  const __m256 hs = _mm256_set1_ps(twice ? 0.5f : 1.0f);
  _Alignas(32) float mw[8], dd[8], ii[8], oo[8];
  for (int t0 = w0; t0 < w1; t0 += 8) {
    const int nw = (int)PT2N_MIN(8, w1 - t0);
    for (int k = 0; k < 8; k++) {
      float m = 0.0f;
      if (k < nw) { /* the window's columns: 8 maxima at s = 1, 13 (two overlapping loads) at s = 2 */
        const float *p = pm + 6L * s * (t0 + k);
        __m256 v = _mm256_loadu_ps(p);
        if (s == 2) v = _mm256_max_ps(v, _mm256_loadu_ps(p + 5));
        m = q8_hmax(v);
      }
      mw[k] = m;
    }
    const __m256 rng = _mm256_sub_ps(_mm256_mul_ps(_mm256_load_ps(mw), hs), L); /* >= -L > 0 */
    const __m256 inv = _mm256_div_ps(_mm256_set1_ps(255.0f), rng);
    _mm256_store_ps(dd, _mm256_mul_ps(rng, _mm256_set1_ps(1.0f / 255.0f)));
    _mm256_store_ps(ii, _mm256_mul_ps(inv, hs));
    _mm256_store_ps(oo, _mm256_mul_ps(nL, inv));
    for (int k = 0; k < nw; k++) {
      const long t = t0 + k, wi = g * c->rfw_wtpr + t, col0 = 6L * s * t - 1;
      const long jn = s * (PT2N_MIN(Q8_TW, OWc - 6 * t) - 1) + 3; /* slots the reader tile reads */
      c->qo_step[wi] = dd[k];
      uint8_t *dst = c->qo + wi * wb;
      if (col0 >= 0 && col0 + jn <= OW) {
        /* every slot in the image (no per-slot test); OC 16 or 8 with adjacent slots: 32-byte stores of 2 or 4 slots,
         * as q8_qo_flush */
        const __m256 is = _mm256_set1_ps(ii[k]), of = _mm256_set1_ps(oo[k]);
        const __m256i perm = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
        long j = 0;
        if (qp != OC || (OC != 8 && OC != 16)) {
        } else if (OC == 16) {
          for (; j + 2 <= jn; j += 2) {
            const float *p0 = Q8_RFW_SRC(col0 + j), *p1 = Q8_RFW_SRC(col0 + j + 1);
            const __m256i v0 = Q8_F2I(_mm256_fmadd_ps(_mm256_loadu_ps(p0), is, of));
            const __m256i v1 = Q8_F2I(_mm256_fmadd_ps(_mm256_loadu_ps(p0 + 8), is, of));
            const __m256i v2 = Q8_F2I(_mm256_fmadd_ps(_mm256_loadu_ps(p1), is, of));
            const __m256i v3 = Q8_F2I(_mm256_fmadd_ps(_mm256_loadu_ps(p1 + 8), is, of));
            _mm256_storeu_si256((__m256i *)(dst + j * 16),
                                _mm256_permutevar8x32_epi32(
                                    _mm256_packus_epi16(_mm256_packs_epi32(v0, v1), _mm256_packs_epi32(v2, v3)), perm));
          }
        } else {
          for (; j + 4 <= jn; j += 4) {
            const __m256i v0 = Q8_F2I(_mm256_fmadd_ps(_mm256_loadu_ps(Q8_RFW_SRC(col0 + j)), is, of));
            const __m256i v1 = Q8_F2I(_mm256_fmadd_ps(_mm256_loadu_ps(Q8_RFW_SRC(col0 + j + 1)), is, of));
            const __m256i v2 = Q8_F2I(_mm256_fmadd_ps(_mm256_loadu_ps(Q8_RFW_SRC(col0 + j + 2)), is, of));
            const __m256i v3 = Q8_F2I(_mm256_fmadd_ps(_mm256_loadu_ps(Q8_RFW_SRC(col0 + j + 3)), is, of));
            _mm256_storeu_si256((__m256i *)(dst + j * 8),
                                _mm256_permutevar8x32_epi32(
                                    _mm256_packus_epi16(_mm256_packs_epi32(v0, v1), _mm256_packs_epi32(v2, v3)), perm));
          }
        }
        for (; j < jn; j++) q8_floor_quant_row(Q8_RFW_SRC(col0 + j), OC, ii[k], oo[k], dst + j * qp);
        continue;
      }
      int up = -1;
      for (long j = 0; j < jn; j++) {
        const long col = col0 + j;
        if (col >= 0 && col < OW) {
          q8_floor_quant_row(Q8_RFW_SRC(col), OC, ii[k], oo[k], dst + j * qp);
        } else { /* outside the image: the value 0 on the window grid, code rne(-L / D_w) */
          if (up < 0) {
            const long u = lrintf(oo[k]);
            up = (int)(u < 0 ? 0 : (u > 255 ? 255 : u));
          }
          memset(dst + j * qp, up, (size_t)OC);
        }
      }
    }
  }
#undef Q8_RFW_SRC
}

/* all pixels up to (global row rd, column cd) are done: flush every window of the rows before rd and the windows of
 * row rd whose last column is <= cd (all of them when the row is done) */
PT2N_INLINE void q8_rfw_progress(const q8_conv_t *c, q8_rfw_st *st, const float *ring, const float *pmr,
                                 const long rd, const long cd, const int twice) {
  const int s = c->rfw_out, R = q8_rfw_rows(c);
  const long OW = c->OW, pmw = OW + 16;
  while (st->rlo <= rd) {
    const long g = st->rlo;
    int wend = c->rfw_wtpr;
    if (g == rd && cd < OW - 1) { /* window t ends at column 6 s t + 5 s + 1 */
      const long q = cd - (5 * s + 1);
      wend = q < 0 ? 0 : (int)PT2N_MIN((long)c->rfw_wtpr, q / (6 * s) + 1);
    }
    if (st->wnext < wend) {
      q8_rfw_flush(c, q8_rfw_rowsrc(c, ring, g), pmr + (g % R) * pmw, g, st->wnext, wend, twice);
      st->wnext = wend;
    }
    if (wend < c->rfw_wtpr) break;
    st->rlo++;
    st->wnext = 0;
  }
}

/* two-phase K x K tiles (q8_kxk_body2s) with window input (rfw_in) and / or window output (rfw_out). Without rfw_in
 * the tiles are filled and computed as q8_kxk_body2s does (same bits before the output quantization). */
PT2N_INLINE void q8_kxk_body2r(const q8_conv_t *c, long t0, long t1, const int act, const int res) {
  const long per_img = c->ntiles, np = c->npanels, ocp = np * 16, OW = c->OW, pmw = OW + 16;
  const int KH = c->KH, ICp = c->ICp, res_pre = c->res_pre, rin = c->rfw_in, rout = c->rfw_out;
  const int twice = (act & Q8_X2) != 0, R = q8_rfw_rows(c), wpx = 5 * c->SW + 3, track = c->qo != NULL;
  const long ks = KH, kc = (long)c->KW * ICp, ab3 = rin ? 3 : 1, kw4 = (long)c->KW * ICp / 4 * 64;
  const float *const swp = c->sw;
  _Alignas(64) uint8_t patch[Q8_MAXPATCH];
  _Alignas(32) float ybuf[Q8_TW * Q8_MAXOC];
  _Alignas(64) int32_t abuf[3 * Q8_PW_ABUF * 96]; /* [tile][panel][kernel row (rfw_in)][12 x 8] */
  _Alignas(32) float ring[Q8_RFW_RING];
  _Alignas(32) float pmr[Q8_RFW_PMR];
  _Alignas(32) float qmx[Q8_QCAP + 8];
  long qpix[Q8_QCAP];
  float *qrow[Q8_QCAP];
  const long cap = (c->y_store || rout) ? Q8_QCAP : PT2N_MIN(Q8_QCAP, (long)(Q8_TW * Q8_MAXOC) / ocp);
  const int qcap = (int)PT2N_MAX(Q8_TW, cap / Q8_TW * Q8_TW);
  const int bt = (int)PT2N_MAX(1, PT2N_MIN(qcap / Q8_TW, Q8_PW_ABUF / np)); /* tiles per batch */
  float Db[Q8_QCAP / Q8_TW][3];
  int maskb[Q8_QCAP / Q8_TW];
  float *yrow[Q8_QCAP / Q8_TW][Q8_TW];
  const float *rrow[Q8_QCAP / Q8_TW][Q8_TW];
  long pix0s[Q8_QCAP / Q8_TW], gb[Q8_QCAP / Q8_TW], owb[Q8_QCAP / Q8_TW];
  int nts[Q8_QCAP / Q8_TW];
  int qn = 0;
  for (int i = 0; i < Q8_QCAP + 8; i += 8) _mm256_store_ps(qmx + i, _mm256_setzero_ps());
  long n = t0 / per_img, tt = t0 % per_img, cur_row = tt / c->tpr, cur_col = tt % c->tpr;
  /* a window producer's range starts at a row (whole rows per task), or, for a run of the sparse box branch
   * (q8_sparse.h), at tile cur_col of a row: the first window flushed is then the first whose columns
   * 6 s w - 1 .. are all computed in this range, w = cur_col / s + 1 (windows before it read tiles outside the run; the
   * runs are maximal, so the masks never need them) */
#if defined(Q8SP_POISON) && Q8SP_POISON == 2 /* checks only (research/sparse_check.py): every run flushes from w = 0 */
  q8_rfw_st st = {n * c->OH + cur_row, 0};
#else
  q8_rfw_st st = {n * c->OH + cur_row, (rout && cur_col) ? (int)(cur_col / c->rfw_out + 1) : 0};
#endif
  if (rout) memset(pmr, 0, sizeof(float) * (size_t)(R * pmw));
  for (long t = t0; t < t1;) {
    const int nb = (int)PT2N_MIN(bt, t1 - t);
    int qb = qn; /* pixel slot of the next tile in ybuf / qmx */
    for (int bi = 0; bi < nb; bi++) { /* phase 1: patch fill or window pointers, microkernels */
      const long row = cur_row, tc = cur_col, ow0 = tc * Q8_TW;
      const int nt = (int)PT2N_MIN(Q8_TW, OW - ow0);
      const long ih0 = row * c->SH - c->PH, iw0 = ow0 * c->SW - c->PW;
      int32_t *ab = abuf + (long)bi * np * ab3 * 96;
      maskb[bi] = 0;
      if (!rin) {
        const int pw = (nt - 1) * c->SW + c->KW; /* patch width in pixels */
        Db[bi][0] = q8_kxk_fill(c, n, ih0, iw0, nt, pw, patch);
        const uint8_t *ind[Q8_TW * 16];
        for (int kh = 0; kh < KH; kh++)
          for (int i = 0; i < Q8_TW; i++)
            ind[kh * Q8_TW + i] = patch + ((long)kh * pw + (i < nt ? i : 0) * c->SW) * ICp;
        for (long pn = 0; pn < np; pn++) {
          __m256i acc[12];
          q8_ukr(c->OC - pn * 16 <= 8, ks, kc, ind, c->w + pn * c->K4 * 64, acc);
          __m256i *dst = (__m256i *)(ab + pn * 96);
          for (int j = 0; j < 12; j++) _mm256_store_si256(dst + j, acc[j]);
        }
      } else {
        int mask = 0;
        Q8_NOUNROLL
        for (int kh = 0; kh < 3; kh++) {
          const long ih = ih0 + kh;
          if (ih < 0 || ih >= c->IH) { /* kernel row in the padding: skipped (its floor terms are not in the bias) */
            mask |= 1 << kh;
            Db[bi][kh] = 0.0f;
            for (long pn = 0; pn < np; pn++) {
              __m256i *dst = (__m256i *)(ab + (pn * 3 + kh) * 96);
              for (int j = 0; j < 12; j++) _mm256_store_si256(dst + j, _mm256_setzero_si256());
            }
            continue;
          }
          const long wi = (n * c->IH + ih) * c->tpr + tc;
          const uint8_t *wb = c->qi + wi * wpx * c->qi_pix;
          Db[bi][kh] = c->qi_step[wi];
          const uint8_t *ind[3 * Q8_TW];
          const int contig = c->qi_pix == ICp; /* the 3 taps of a kernel row are one run of 3 ICp codes */
          for (int i = 0; i < Q8_TW; i++) {
            const long j0 = (long)(i < nt ? i : 0) * c->SW;
            if (contig) {
              ind[i] = wb + j0 * ICp;
            } else {
              for (int kw = 0; kw < 3; kw++) ind[kw * Q8_TW + i] = wb + (j0 + kw) * c->qi_pix;
            }
          }
          for (long pn = 0; pn < np; pn++) {
            __m256i acc[12];
            const int8_t *wp = c->w + pn * c->K4 * 64 + kh * kw4;
            if (contig) q8_ukr(c->OC - pn * 16 <= 8, 1, 3L * ICp, ind, wp, acc);
            else q8_ukr(c->OC - pn * 16 <= 8, 3, ICp, ind, wp, acc);
            __m256i *dst = (__m256i *)(ab + (pn * 3 + kh) * 96);
            for (int j = 0; j < 12; j++) _mm256_store_si256(dst + j, acc[j]);
          }
        }
        maskb[bi] = mask;
      }
      const long g = n * c->OH + row;
      float *yb = c->y + n * c->yn;
      const float *rb = res ? c->r + n * c->rn : NULL;
      for (int i = 0; i < Q8_TW; i++) {
        const long owi = ow0 + (i < nt ? i : 0);
        yrow[bi][i] = i >= nt ? NULL
                      : c->y_store ? yb + row * c->yh + owi * c->yw
                      : rout       ? q8_rfw_px(c, ring, g, owi)
                                   : ybuf + (long)(qb + i) * ocp;
        rrow[bi][i] = (res && i < nt) ? rb + (row >> c->rup) * c->rh + (owi >> c->rup) * c->rw : NULL;
      }
      pix0s[bi] = (n * c->OH + row) * OW + ow0;
      gb[bi] = g, owb[bi] = ow0;
      nts[bi] = nt;
      qb += nt;
      if (++tt == per_img) tt = 0, n++, cur_row = cur_col = 0;
      else if (++cur_col == c->tpr) cur_col = 0, cur_row++;
    }
    for (int bi = 0; bi < nb; bi++) { /* phase 2: epilogues, pixel by pixel across the panels */
      const int nt = nts[bi];
      const float *bsel = rin ? c->rfw_bias + (long)maskb[bi] * ocp : c->b;
      const __m256 d0 = _mm256_set1_ps(Db[bi][0]), d1 = _mm256_set1_ps(Db[bi][1]), d2 = _mm256_set1_ps(Db[bi][2]);
      float *pm = pmr + (gb[bi] % R) * pmw + owb[bi] + 1;
      for (int i = 0; i < nt; i++) {
        const int32_t *a = abuf + (long)bi * np * ab3 * 96 + 16 * i;
        float *yr = yrow[bi][i];
        __m256 mx = _mm256_setzero_ps();
        for (long pn = 0; pn < np; pn++, a += ab3 * 96) {
          const int half = c->OC - pn * 16 <= 8, nr = (int)PT2N_MIN(16, c->OC - pn * 16);
          const __m256 sw0 = _mm256_loadu_ps(swp + pn * 16), sw1 = _mm256_loadu_ps(swp + pn * 16 + 8);
          __m256 v0 = _mm256_fmadd_ps(q8_i2f(_mm256_load_si256((const __m256i *)a), act), _mm256_mul_ps(d0, sw0),
                                      _mm256_loadu_ps(bsel + pn * 16));
          __m256 v1 = _mm256_fmadd_ps(q8_i2f(_mm256_load_si256((const __m256i *)(a + 8)), act), _mm256_mul_ps(d0, sw1),
                                      _mm256_loadu_ps(bsel + pn * 16 + 8));
          if (rin) {
            v0 = _mm256_fmadd_ps(q8_i2f(_mm256_load_si256((const __m256i *)(a + 96)), act), _mm256_mul_ps(d1, sw0), v0);
            v1 = _mm256_fmadd_ps(q8_i2f(_mm256_load_si256((const __m256i *)(a + 104)), act), _mm256_mul_ps(d1, sw1), v1);
            v0 = _mm256_fmadd_ps(q8_i2f(_mm256_load_si256((const __m256i *)(a + 192)), act), _mm256_mul_ps(d2, sw0), v0);
            v1 = _mm256_fmadd_ps(q8_i2f(_mm256_load_si256((const __m256i *)(a + 200)), act), _mm256_mul_ps(d2, sw1), v1);
          }
          __m256 r0 = _mm256_setzero_ps(), r1 = _mm256_setzero_ps();
          if (res) {
            pt2n_load16(rrow[bi][i] + pn * 16, &r0, &r1, nr);
            if (res_pre) {
              v0 = _mm256_add_ps(v0, r0);
              v1 = _mm256_add_ps(v1, r1);
            }
          }
          v0 = q8_act_ps(v0, act);
          if (res && !res_pre) v0 = _mm256_add_ps(v0, r0);
          if (half) { /* lanes 8..15 are padding: skip them (they would be act(b) = 0 exactly) */
            v1 = _mm256_setzero_ps();
            mx = _mm256_max_ps(mx, v0);
          } else {
            v1 = q8_act_ps(v1, act);
            if (res && !res_pre) v1 = _mm256_add_ps(v1, r1);
            mx = _mm256_max_ps(mx, _mm256_max_ps(v0, v1)); /* padded lanes are exactly 0 */
          }
          pt2n_store16(yr + pn * 16, v0, v1, nr);
        }
        if (rout) {
          pm[i] = q8_hmax(mx);
        } else if (track) {
          qmx[qn + i] = q8_hmax(mx);
          qpix[qn + i] = pix0s[bi] + i;
          qrow[qn + i] = yr;
        }
      }
      if (!rout && track) qn += nt;
    }
    if (rout) {
      q8_rfw_progress(c, &st, ring, pmr, gb[nb - 1], owb[nb - 1] + nts[nb - 1] - 1, twice);
    } else if (track) {
      q8_qo_flush(c, qmx, qpix, qrow, qn, twice);
      qn = 0;
    }
    t += nb;
  }
}

/* the image stem (q8_stem_body2) writing windows: same microkernels and epilogues, rows to the ring */
PT2N_INLINE void q8_stem_body2r(const q8_conv_t *c, long t0, long t1, const int act) {
  const long per_img = c->ntiles, tpr = c->tpr, OW = c->OW, OH = c->OH, pmw = OW + 16;
  const long IWp = c->IW + 2 * c->PW, IHp = c->IH + 2 * c->PH, rs = IWp * 4;
  const int twice = (act & Q8_X2) != 0, R = q8_rfw_rows(c);
  const __m256 si = _mm256_set1_ps(1.0f / 255.0f), szi = _mm256_set1_ps((1.0f / 255.0f) * 0.0f);
  const __m256 sw0 = _mm256_loadu_ps(c->sw), sw1 = _mm256_loadu_ps(c->sw + 8);
  const __m256 us0 = _mm256_mul_ps(si, sw0), us1 = _mm256_mul_ps(si, sw1);
  const __m256 ub0 = _mm256_fnmadd_ps(szi, _mm256_loadu_ps(c->cs), _mm256_loadu_ps(c->b));
  const __m256 ub1 = _mm256_fnmadd_ps(szi, _mm256_loadu_ps(c->cs + 8), _mm256_loadu_ps(c->b + 8));
  enum { NB = Q8_QCAP / Q8_TW };
  _Alignas(64) int32_t abuf[NB * 96];
  _Alignas(32) float ring[Q8_RFW_RING];
  _Alignas(32) float pmr[Q8_RFW_PMR];
  long gb[NB], owb[NB];
  int nts[NB];
  long n = t0 / per_img, tt = t0 % per_img, row = tt / tpr, col = tt % tpr;
  q8_rfw_st st = {n * OH + row, 0};
  memset(pmr, 0, sizeof(float) * (size_t)(R * pmw));
  for (long t = t0; t < t1;) {
    const int nb = (int)PT2N_MIN(NB, t1 - t);
    for (int bi = 0; bi < nb; bi++) { /* phase 1: microkernels */
      const long ow0 = col * Q8_TW;
      const int nt = (int)PT2N_MIN(Q8_TW, OW - ow0);
      const uint8_t *base = c->ximg + ((n * IHp + row * 2) * IWp) * 4;
      __m256i acc[12];
      if (nt == Q8_TW) {
        const uint8_t *r0 = base + ow0 * 8;
        q8_ukr_stem(r0, r0 + rs, r0 + 2 * rs, c->w, acc);
      } else {
        const uint8_t *ind[3 * Q8_TW];
        for (int kh = 0; kh < 3; kh++)
          for (int i = 0; i < Q8_TW; i++)
            ind[kh * Q8_TW + i] = base + ((long)kh * IWp + (ow0 + (i < nt ? i : 0)) * 2) * 4;
        q8_ukr(0, 3, 12, ind, c->w, acc);
      }
      __m256i *dst = (__m256i *)(abuf + bi * 96);
      for (int j = 0; j < 12; j++) _mm256_store_si256(dst + j, acc[j]);
      gb[bi] = n * OH + row, owb[bi] = ow0;
      nts[bi] = nt;
      if (++col == tpr) {
        col = 0;
        if (++row == OH) row = 0, n++;
      }
    }
    for (int bi = 0; bi < nb; bi++) { /* phase 2: epilogues, rows to the ring, maxima to the maxima ring */
      const __m256i *acc = (const __m256i *)(abuf + bi * 96);
      __m256 mxs[8];
      for (int i = 0; i < nts[bi]; i++) {
        float *yb = q8_rfw_px(c, ring, gb[bi], owb[bi] + i);
        __m256 v0 = _mm256_fmadd_ps(q8_i2f(_mm256_load_si256(acc + 2 * i), act), us0, ub0);
        __m256 v1 = _mm256_fmadd_ps(q8_i2f(_mm256_load_si256(acc + 2 * i + 1), act), us1, ub1);
        v0 = q8_act_ps(v0, act);
        v1 = q8_act_ps(v1, act);
        _mm256_store_ps(yb, v0);
        _mm256_store_ps(yb + 8, v1);
        mxs[i] = _mm256_max_ps(_mm256_setzero_ps(), _mm256_max_ps(v0, v1));
      }
      /* the tile's maxima at once, as q8_stem_body2; the 8 - nt past the tile are 0 (the next tile, not yet flushed,
       * rewrites them; past the row they stay the padding's 0) */
      q8_tile_hmax(mxs, nts[bi], pmr + (gb[bi] % R) * pmw + owb[bi] + 1);
    }
    q8_rfw_progress(c, &st, ring, pmr, gb[nb - 1], owb[nb - 1] + nts[nb - 1] - 1, twice);
    t += nb;
  }
}

/* pointwise quantize-once tiles (q8_pw_body2s) writing windows: output rows [r0, r1) of image 0 (N = 1), tiles of 6
 * consecutive pixels from pixel r0 OW (a tile may straddle two rows, the task's last tile may be short) */
PT2N_INLINE void q8_pw_body2r(const q8_conv_t *c, long r0, long r1, const int act, const int split) {
  const long OW = c->OW, ocp = c->npanels * 16, np = c->npanels, pmw = OW + 16;
  const int nseg = c->qi_nseg, twice = (act & Q8_X2) != 0, R = q8_rfw_rows(c);
  const long qpx = c->qi_pix, spx = c->qi_spix, sl0 = c->seg_slot[0];
  _Alignas(32) float ring[Q8_RFW_RING];
  _Alignas(32) float pmr[Q8_RFW_PMR];
  _Alignas(32) float qmx[Q8_QCAP + 8];
  _Alignas(64) int32_t abuf[Q8_PW_ABUF * 96]; /* [tile][panel][12 x 8] */
  const int bt = (int)PT2N_MAX(1, PT2N_MIN(Q8_QCAP / Q8_TW, Q8_PW_ABUF / np)); /* tiles per batch */
  float D0[Q8_QCAP / Q8_TW][Q8_TW], *yrow[Q8_QCAP / Q8_TW][Q8_TW];
  long pix0s[Q8_QCAP / Q8_TW];
  int nts[Q8_QCAP / Q8_TW];
  q8_rfw_st st = {r0, 0};
  memset(pmr, 0, sizeof(float) * (size_t)(R * pmw));
  const long pend = r1 * OW;
  for (long p = r0 * OW; p < pend;) {
    int nb = 0;
    for (; nb < bt && p < pend; nb++) { /* phase 1: microkernels */
      const int bi = nb;
      const long pix0 = p;
      const int nt = (int)PT2N_MIN(Q8_TW, pend - p);
      const uint8_t *rows[Q8_TW];
      float Ds[4][Q8_TW]; /* split: step of every segment for every tile row */
      for (int i = 0; i < Q8_TW; i++) {
        const long pix = pix0 + (i < nt ? i : 0);
        rows[i] = c->qi + pix * qpx;
        D0[bi][i] = c->qi_step[pix * spx + sl0];
        if (split)
          for (int s = 0; s < nseg; s++) Ds[s][i] = c->qi_step[pix * spx + c->seg_slot[s]];
        yrow[bi][i] = c->y_store ? c->y + pix * c->yw : ring + (pix & (Q8_RFW_RP - 1)) * ocp; /* q8_rfw_px, N = 1 */
      }
      for (long pn = 0; pn < np; pn++) {
        const int8_t *wp = c->w + pn * c->K4 * 64;
        __m256i acc[12];
        __m256i *dst = (__m256i *)(abuf + ((long)bi * np + pn) * 96);
        if (!split) {
          q8_ukr_6x16(1, c->ICp, rows, wp, acc);
          for (int j = 0; j < 12; j++) _mm256_store_si256(dst + j, acc[j]);
        } else { /* split-K over the 2-4 producer segments, each exact in int32 with its own step */
          __m256 f[12];
          for (int j = 0; j < 12; j++) f[j] = _mm256_setzero_ps();
          for (int s = 0; s < nseg; s++) {
            const long k0 = c->seg_k0[s];
            const uint8_t *srows[Q8_TW];
            for (int i = 0; i < Q8_TW; i++) srows[i] = rows[i] + k0;
            q8_ukr_6x16(1, c->seg_k1[s] - k0, srows, wp + (k0 / 4) * 64, acc);
            for (int i = 0; i < Q8_TW; i++) {
              const __m256 d = _mm256_set1_ps(Ds[s][i]);
              f[2 * i] = _mm256_fmadd_ps(q8_i2f(acc[2 * i], act), d, f[2 * i]);
              f[2 * i + 1] = _mm256_fmadd_ps(q8_i2f(acc[2 * i + 1], act), d, f[2 * i + 1]);
            }
          }
          for (int j = 0; j < 12; j++) _mm256_store_ps((float *)(dst + j), f[j]);
        }
      }
      pix0s[bi] = pix0;
      nts[bi] = nt;
      p += nt;
    }
    for (int bi = 0; bi < nb; bi++) { /* phase 2: epilogues; maxima to the maxima ring */
      const int nt = nts[bi];
      const int32_t *ab = abuf + (long)bi * np * 96;
      q8_pw_epi(c, ab, D0[bi], yrow[bi], nt, np, qmx, split, 1, act);
      long g = pix0s[bi] / OW, col = pix0s[bi] - g * OW; /* one division per tile (a tile may straddle two rows) */
      float *pmrow = pmr + (g % R) * pmw + 1;
      for (int i = 0; i < nt; i++, col++) {
        if (col == OW) col = 0, g++, pmrow = pmr + (g % R) * pmw + 1;
        pmrow[col] = qmx[i];
      }
    }
    q8_rfw_progress(c, &st, ring, pmr, (p - 1) / OW, (p - 1) % OW, twice);
  }
}

/* pointwise tiles on an fp32 input (q8_pwx_body2s) writing windows: output rows [r0, r1) of image 0 (N = 1) */
PT2N_INLINE void q8_pwx_body2r(const q8_conv_t *c, long r0, long r1, const int act, const int res) {
  const long np = c->npanels, OW = c->OW, pmw = OW + 16;
  const int IC = c->IC, ICp = c->ICp, res_pre = c->res_pre, twice = (act & Q8_X2) != 0, R = q8_rfw_rows(c);
  const float *const swp = c->sw, *const bp = c->b, *const csp = c->cs;
  _Alignas(64) uint8_t patch[Q8_MAXPATCH];
  _Alignas(64) int32_t abuf[Q8_PW_ABUF * 96]; /* [tile][panel][12 x 8] */
  _Alignas(32) float ring[Q8_RFW_RING];
  _Alignas(32) float pmr[Q8_RFW_PMR];
  const int bt = (int)PT2N_MAX(1, PT2N_MIN(Q8_QCAP / Q8_TW, Q8_PW_ABUF / np)); /* tiles per batch */
  float Sb[Q8_QCAP / Q8_TW][Q8_TW];
  int Zb[Q8_QCAP / Q8_TW][Q8_TW];
  float *yrow[Q8_QCAP / Q8_TW][Q8_TW];
  const float *rrow[Q8_QCAP / Q8_TW][Q8_TW];
  long pmi[Q8_QCAP / Q8_TW][Q8_TW]; /* each pixel's slot in the maxima ring */
  int nts[Q8_QCAP / Q8_TW];
  q8_rfw_st st = {r0, 0};
  memset(pmr, 0, sizeof(float) * (size_t)(R * pmw));
  const long pend = r1 * OW;
  for (long p = r0 * OW; p < pend;) {
    int nb = 0;
    for (; nb < bt && p < pend; nb++) { /* phase 1: per-pixel grids, codes and microkernels */
      const int bi = nb;
      const int nt = (int)PT2N_MIN(Q8_TW, pend - p);
      long oh[Q8_TW], ow[Q8_TW];
      for (int i = 0; i < Q8_TW; i++) {
        const long pix = p + (i < nt ? i : 0);
        oh[i] = pix / OW;
        ow[i] = pix % OW;
      }
      __m256 vmn[8], vmx[8];
      const float *xp[Q8_TW];
      const uint8_t *ind[Q8_TW];
      for (int i = 0; i < 8; i++) vmn[i] = vmx[i] = _mm256_setzero_ps();
      for (int i = 0; i < nt; i++) {
        xp[i] = c->x + oh[i] * c->xh + ow[i] * c->xw;
        q8_minmax(xp[i], IC, &vmn[i], &vmx[i]);
      }
      float S8[8], I8[8];
      int Z8[8];
      q8_grid8(q8_hmin8(vmn), q8_hmax8(vmx), S8, I8, Z8);
      for (int i = 0; i < nt; i++) {
        Sb[bi][i] = S8[i];
        Zb[bi][i] = Z8[i];
        q8_quant_row(xp[i], IC, ICp, I8[i], Z8[i], patch + i * ICp);
        ind[i] = patch + i * ICp;
      }
      for (int i = nt; i < Q8_TW; i++) ind[i] = patch;
      for (long pn = 0; pn < np; pn++) {
        __m256i acc[12];
        q8_ukr(c->OC - pn * 16 <= 8, 1, ICp, ind, c->w + pn * c->K4 * 64, acc);
        __m256i *dst = (__m256i *)(abuf + ((long)bi * np + pn) * 96);
        for (int j = 0; j < 12; j++) _mm256_store_si256(dst + j, acc[j]);
      }
      for (int i = 0; i < nt; i++) {
        yrow[bi][i] = c->y_store ? c->y + oh[i] * c->yh + ow[i] * c->yw : q8_rfw_px(c, ring, oh[i], ow[i]);
        rrow[bi][i] = res ? c->r + (oh[i] >> c->rup) * c->rh + (ow[i] >> c->rup) * c->rw : NULL;
        pmi[bi][i] = (oh[i] % R) * pmw + ow[i] + 1;
      }
      nts[bi] = nt;
      p += nt;
    }
    for (int bi = 0; bi < nb; bi++) { /* phase 2: epilogues, pixel by pixel across the panels */
      const int nt = nts[bi];
      for (int i = 0; i < nt; i++) {
        const int32_t *a = abuf + (long)bi * np * 96 + 16 * i;
        float *yr = yrow[bi][i];
        const __m256 si = _mm256_set1_ps(Sb[bi][i]), szi = _mm256_set1_ps(Sb[bi][i] * (float)Zb[bi][i]);
        __m256 mx = _mm256_setzero_ps();
        for (long pn = 0; pn < np; pn++, a += 96) {
          const int half = c->OC - pn * 16 <= 8, nr = (int)PT2N_MIN(16, c->OC - pn * 16);
          const __m256 sw0 = _mm256_loadu_ps(swp + pn * 16), sw1 = _mm256_loadu_ps(swp + pn * 16 + 8);
          const __m256 b0 = _mm256_loadu_ps(bp + pn * 16), b1 = _mm256_loadu_ps(bp + pn * 16 + 8);
          const __m256 cs0 = _mm256_loadu_ps(csp + pn * 16), cs1 = _mm256_loadu_ps(csp + pn * 16 + 8);
          __m256 v0 = _mm256_fmadd_ps(q8_i2f(_mm256_load_si256((const __m256i *)a), act), _mm256_mul_ps(si, sw0),
                                      _mm256_fnmadd_ps(szi, cs0, b0));
          __m256 v1 = _mm256_fmadd_ps(q8_i2f(_mm256_load_si256((const __m256i *)(a + 8)), act),
                                      _mm256_mul_ps(si, sw1), _mm256_fnmadd_ps(szi, cs1, b1));
          __m256 r0v = _mm256_setzero_ps(), r1v = _mm256_setzero_ps();
          if (res) {
            pt2n_load16(rrow[bi][i] + pn * 16, &r0v, &r1v, nr);
            if (res_pre) {
              v0 = _mm256_add_ps(v0, r0v);
              v1 = _mm256_add_ps(v1, r1v);
            }
          }
          v0 = q8_act_ps(v0, act);
          if (res && !res_pre) v0 = _mm256_add_ps(v0, r0v);
          if (half) {
            v1 = _mm256_setzero_ps();
            mx = _mm256_max_ps(mx, v0);
          } else {
            v1 = q8_act_ps(v1, act);
            if (res && !res_pre) v1 = _mm256_add_ps(v1, r1v);
            mx = _mm256_max_ps(mx, _mm256_max_ps(v0, v1));
          }
          pt2n_store16(yr + pn * 16, v0, v1, nr);
        }
        pmr[pmi[bi][i]] = q8_hmax(mx);
      }
    }
    q8_rfw_progress(c, &st, ring, pmr, (p - 1) / OW, (p - 1) % OW, twice);
  }
}

/* the RFW layers: K x K two-phase on codes (window input and / or output), and the window producers stem, pointwise
 * on codes, pointwise on fp32 (q8plan._rfw_body mirrors these conditions; any other layer is a planning error and
 * traps). Window producers run whole output rows per task (q8_conv): tpt is rows for the pointwise bodies, tiles of
 * whole rows otherwise. */
PT2N_INLINE void q8_rfw_task_stem(const q8_conv_t *c, long task, const int act) {
  if (!c->img || !c->stemfast || !c->rfw_out) __builtin_trap();
  long t0, t1;
  Q8_TASK_ROWSPAN(c, task, c->ntiles * c->N, t0, t1);
  q8_stem_body2r(c, t0, t1, act);
}
PT2N_INLINE void q8_rfw_task_kxk(const q8_conv_t *c, long task, const int act) {
  if (c->img || c->pointwise || !c->qi || c->qi_nseg != 1 || c->taps || c->N != 1) __builtin_trap();
  long t0, t1;
  /* window producer: whole rows (a run of the sparse box branch: its own tiles, Q8_RUNS_DO) */
  if (c->rfw_out && !Q8_RUNS(c)) Q8_TASK_ROWSPAN(c, task, c->ntiles * c->N, t0, t1);
  else Q8_TASK_SPAN(c, task, c->ntiles * c->N, t0, t1);
  q8_kxk_body2r(c, t0, t1, act, c->r != NULL);
}
PT2N_INLINE void q8_rfw_task_pw(const q8_conv_t *c, long task, const int act) {
  if (c->img || !c->pointwise || !c->qi || !c->pwfast || !c->rfw_out || c->N != 1) __builtin_trap();
  long r0, r1;
  Q8_TASK_SPAN(c, task, (long)c->N * c->OH, r0, r1);
  q8_pw_body2r(c, r0, r1, act, c->qi_nseg > 1);
}
PT2N_INLINE void q8_rfw_task_pwx(const q8_conv_t *c, long task, const int act) {
  if (c->img || !c->pointwise || c->qi || !c->pwx2 || !c->rfw_out || c->N != 1) __builtin_trap();
  long r0, r1;
  Q8_TASK_SPAN(c, task, (long)c->N * c->OH, r0, r1);
  q8_pwx_body2r(c, r0, r1, act, c->r != NULL);
}
/* the shared tasks' dispatch; a per-layer task calls its own body directly (Q8_RFW_TASK) */
PT2N_INLINE void q8_rfw_body(const q8_conv_t *c, long task, const int act) {
  if (c->img) q8_rfw_task_stem(c, task, act);
  else if (!c->pointwise) q8_rfw_task_kxk(c, task, act);
  else if (c->qi) q8_rfw_task_pw(c, task, act);
  else q8_rfw_task_pwx(c, task, act);
}

/* spec = 1 (round 12): called from a per-layer task (Q8_SPEC_TASK) whose layer struct holds compile-time constants,
 * so the bodies are inlined here (not reached through the shared noinline wrappers) and every shape test, loop bound
 * and segment branch folds. The same operations per output, so the same bits. spec = 0: the shared tasks. */
PT2N_INLINE void q8_conv_body_x(const q8_conv_t *c, long task, const int act, const int spec) {
  if (c->dbg & (1 << 20)) return; /* benchmarking only: time the image pre-pass alone */
  if (c->rfw_in || c->rfw_out) { /* receptive-field row windows (round 13, opt-in) */
    q8_rfw_body(c, task, act);
    return;
  }
#ifndef Q8_KXK_ONEPHASE
  if (c->kxk2) {
    long t0, t1;
    Q8_TASK_SPAN(c, task, c->ntiles * c->N, t0, t1);
    if (act == PT2N_ACT_SILU && !spec) q8_kxk_body2_silu(c, t0, t1);
    else q8_kxk_body2s(c, t0, t1, act, c->r != NULL);
    return;
  }
#endif
#ifndef Q8_PWX_ONEPHASE
  if (c->pwx2) {
    long t0, t1;
    Q8_TASK_SPAN(c, task, c->ntiles * c->N, t0, t1);
    if (act == PT2N_ACT_SILU && !spec) q8_pwx_body2_silu(c, t0, t1);
    else q8_pwx_body2s(c, t0, t1, act, c->r != NULL, c->qo != NULL);
    return;
  }
#endif
  if (c->stemfast) {
    long t0, t1;
    Q8_TASK_SPAN(c, task, c->ntiles * c->N, t0, t1);
    Q8_STEM_BODY(c, t0, t1, act);
    return;
  }
  if (c->pwfast) {
    long t0, t1;
    Q8_TASK_SPAN(c, task, c->ntiles * c->N, t0, t1);
#ifndef Q8_PW_ONEPHASE
    if (spec && act != PT2N_ACT_NONE) q8_pw_body2s(c, t0, t1, act, c->qi_nseg > 1);
    else
#endif
      Q8_PW_BODY(c, t0, t1, act);
    return;
  }
  const long per_img = c->ntiles;
  long t0, t1;
  Q8_TASK_SPAN(c, task, per_img * c->N, t0, t1);
  const int ICp = c->ICp, IC = c->IC, KH = c->KH, KW = c->KW;
  const int qin = c->qi != NULL, nseg = c->qi_nseg;
  _Alignas(64) uint8_t patch[Q8_MAXPATCH];
  _Alignas(32) float ybuf[Q8_TW * Q8_MAXOC];
  const uint8_t *ind[Q8_TW * 16];
  float S[Q8_TW];
  int ZP[Q8_TW];
  float D[4][Q8_TW]; /* quantize-once input: step of each segment for each tile row */
  const uint8_t *tind[25 * Q8_TW]; /* per-tap mode: row pointer of every (tap, tile row) */
  float TD[25][Q8_TW];               /* per-tap mode: step of every (tap, tile row); 0 in padding */
  unsigned padm[Q8_TW];              /* per-tap mode: taps of each tile row that fall in padding */
  /* deferred producer quantization: maxima, pixel indices and fp32 rows of the pending pixels */
  _Alignas(32) float qmx[Q8_QCAP + 8];
  long qpix[Q8_QCAP];
  float *qrow[Q8_QCAP];
  int qn = 0, qcap = Q8_TW;
  if (c->qo) {
    const long cap = c->y_store ? Q8_QCAP : PT2N_MIN(Q8_QCAP, (long)(Q8_TW * Q8_MAXOC) / (c->npanels * 16));
    qcap = (int)PT2N_MAX(Q8_TW, cap / Q8_TW * Q8_TW);
    for (int i = 0; i < Q8_QCAP + 8; i += 8) _mm256_store_ps(qmx + i, _mm256_setzero_ps());
  }
  /* running tile coordinates (no integer divisions inside the loop) */
  long n = t0 / per_img, tt = t0 % per_img, cur_oh = 0, cur_ow = 0, cur_row = 0, cur_col = 0;
  if (c->pointwise) {
    cur_oh = tt * Q8_TW / c->OW;
    cur_ow = tt * Q8_TW % c->OW;
  } else if (c->tpr) {
    cur_row = tt / c->tpr;
    cur_col = tt % c->tpr;
  }
  for (long t = t0; t < t1; t++) {
    const float *xb = c->x + n * c->xn;
    float *yb = c->y + n * c->yn;
    const float *rb = c->r ? c->r + n * c->rn : NULL;
    long oh[Q8_TW], ow[Q8_TW];
    int nt;
    long ks, kc;
    const uint8_t *stem_r = NULL; /* stem fast path: start of kernel row 0 of the tile; rows stem_rs bytes apart */
    long stem_rs = 0;
    if (c->img) { /* fixed image grid: read the pre-quantized padded image in place */
      const long row = cur_row, ow0 = cur_col * Q8_TW;
      const long IWp = c->IW + 2 * c->PW, IHp = c->IH + 2 * c->PH;
      nt = (int)PT2N_MIN(Q8_TW, c->OW - ow0);
      for (int i = 0; i < Q8_TW; i++) {
        oh[i] = row;
        ow[i] = ow0 + (i < nt ? i : 0);
        S[i] = 1.0f / 255.0f;
        ZP[i] = 0;
      }
      const uint8_t *base = c->ximg + ((n * IHp + row * c->SH) * IWp) * 4;
      if (c->stem3 && nt == Q8_TW) { /* constant-offset microkernel: only the three row starts */
        stem_r = base + ow0 * 8;
        stem_rs = IWp * 4;
      } else {
        stem_r = NULL;
        for (int kh = 0; kh < KH; kh++)
          for (int i = 0; i < Q8_TW; i++) ind[kh * Q8_TW + i] = base + ((long)kh * IWp + ow[i] * c->SW) * 4;
      }
      ks = KH;
      kc = (long)KW * 4;
    } else if (c->pointwise) { /* flattened pixel tiles */
      const long P = (long)c->OH * c->OW, p0 = tt * Q8_TW;
      nt = (int)PT2N_MIN(Q8_TW, P - p0);
      long ohh = cur_oh, oww = cur_ow;
      for (int i = 0; i < Q8_TW; i++) {
        if (i < nt) {
          oh[i] = ohh;
          ow[i] = oww;
          if (++oww == c->OW) oww = 0, ohh++;
        } else {
          oh[i] = oh[0];
          ow[i] = ow[0];
        }
      }
      if (qin) { /* quantize-once: the producer's codes are the GEMM rows, zero copy */
        for (int i = 0; i < Q8_TW; i++) {
          const long pix = (n * c->IH + oh[i]) * c->IW + ow[i];
          ind[i] = c->qi + pix * c->qi_pix;
          for (int s = 0; s < nseg; s++) D[s][i] = c->qi_step[pix * c->qi_spix + c->seg_slot[s]];
        }
      } else { /* per-pixel dynamic grids */
        __m256 vmn[8], vmx[8];
        const float *xp[Q8_TW];
        for (int i = 0; i < 8; i++) vmn[i] = vmx[i] = _mm256_setzero_ps();
        for (int i = 0; i < nt; i++) {
          xp[i] = xb + oh[i] * c->xh + ow[i] * c->xw;
          q8_minmax(xp[i], IC, &vmn[i], &vmx[i]);
        }
        float S8[8], I8[8];
        int Z8[8];
        q8_grid8(q8_hmin8(vmn), q8_hmax8(vmx), S8, I8, Z8);
        for (int i = 0; i < nt; i++) {
          S[i] = S8[i];
          ZP[i] = Z8[i];
          if (!(c->dbg & 1)) q8_quant_row(xp[i], IC, ICp, I8[i], Z8[i], patch + i * ICp);
          ind[i] = patch + i * ICp;
        }
        for (int i = nt; i < Q8_TW; i++) {
          ind[i] = patch;
          S[i] = S[0];
          ZP[i] = ZP[0];
        }
      }
      ks = 1;
      kc = ICp;
    } else if (qin && c->taps) { /* per-tap exact: every tap keeps its pixel's own codes and step */
      const long row = cur_row, ow0 = cur_col * Q8_TW;
      nt = (int)PT2N_MIN(Q8_TW, c->OW - ow0);
      for (int i = 0; i < Q8_TW; i++) {
        oh[i] = row;
        ow[i] = ow0 + (i < nt ? i : 0);
        padm[i] = 0;
      }
      const long ih0 = row * c->SH - c->PH, iw0 = ow0 * c->SW - c->PW;
      const uint8_t *qb = c->qi + n * (long)c->IH * c->IW * c->qi_pix;
      const float *sb = c->qi_step + c->seg_slot[0] + n * (long)c->IH * c->IW * c->qi_spix;
      for (int kh = 0; kh < KH; kh++) {
        const long ih = ih0 + kh;
        for (int kw = 0; kw < KW; kw++) {
          const int t = kh * KW + kw;
          for (int i = 0; i < Q8_TW; i++) {
            const long iw = iw0 + (long)(i < nt ? i : 0) * c->SW + kw;
            if (ih >= 0 && ih < c->IH && iw >= 0 && iw < c->IW) {
              const long pix = ih * c->IW + iw;
              tind[t * Q8_TW + i] = qb + pix * c->qi_pix;
              TD[t][i] = sb[pix * c->qi_spix];
            } else {
              tind[t * Q8_TW + i] = qb;
              TD[t][i] = 0.0f;
              padm[i] |= 1u << t;
            }
          }
        }
      }
      ks = 0;
      kc = 0;
    } else if (qin && nseg > 1) {
      /* segmented input of a strided 1 x 1 conv (model-family study, 2026-12-13: ResNet-50's stride-2 downsample
       * convs read the 1024 channels that two 512-channel producers wrote, one step slot each). The re-grid fill
       * below reads segment 0's steps only and sets D[0] only, while the split-K epilogue reads D[1..nseg): a wrong
       * result that varied with the stack contents (run to run on several threads). Each output pixel reads one input
       * pixel here, so its codes are the GEMM rows in place, with every segment's own step, as in the pointwise path.
       * q8plan admits multi-segment inputs for 1 x 1 kernels only; anything else stops here. */
      if (KH != 1 || KW != 1 || c->PH != 0 || c->PW != 0) __builtin_trap();
      const long row = cur_row, ow0 = cur_col * Q8_TW;
      nt = (int)PT2N_MIN(Q8_TW, c->OW - ow0);
      for (int i = 0; i < Q8_TW; i++) {
        oh[i] = row;
        ow[i] = ow0 + (i < nt ? i : 0);
        const long pix = (n * c->IH + oh[i] * c->SH) * c->IW + ow[i] * c->SW;
        ind[i] = c->qi + pix * c->qi_pix;
        for (int s = 0; s < nseg; s++) D[s][i] = c->qi_step[pix * c->qi_spix + c->seg_slot[s]];
      }
      ks = 1;
      kc = ICp;
    } else { /* row-aligned tiles, one grid per tile over its receptive field */
      const long row = cur_row, ow0 = cur_col * Q8_TW;
      nt = (int)PT2N_MIN(Q8_TW, c->OW - ow0);
      for (int i = 0; i < Q8_TW; i++) {
        oh[i] = row;
        ow[i] = ow0 + (i < nt ? i : 0);
      }
      const long ih0 = row * c->SH - c->PH, iw0 = ow0 * c->SW - c->PW;
      const int pw = (nt - 1) * c->SW + KW; /* patch width in pixels */
      if (qin) { /* quantize-once input: the patch on the tile's own grid */
        const float DT = q8_kxk_fill(c, n, ih0, iw0, nt, pw, patch);
        for (int i = 0; i < Q8_TW; i++) D[0][i] = DT;
      } else {
        __m256 vmin = _mm256_setzero_ps(), vmax = _mm256_setzero_ps();
        for (int kh = 0; kh < KH; kh++) {
          const long ih = ih0 + kh;
          if (ih < 0 || ih >= c->IH) continue;
          for (int j = 0; j < pw; j++) {
            const long iw = iw0 + j;
            if (iw < 0 || iw >= c->IW) continue;
            q8_minmax(xb + ih * c->xh + iw * c->xw, IC, &vmin, &vmax);
          }
        }
        q8_grid(q8_hmin(vmin), q8_hmax(vmax), &S[0], &ZP[0]);
        const float inv = 1.0f / S[0];
        for (int kh = 0; kh < KH; kh++) {
          const long ih = ih0 + kh;
          for (int j = 0; j < pw; j++) {
            const long iw = iw0 + j;
            uint8_t *dst = patch + ((long)kh * pw + j) * ICp;
            if (ih < 0 || ih >= c->IH || iw < 0 || iw >= c->IW)
              memset(dst, ZP[0], (size_t)ICp);
            else if (!(c->dbg & 1))
              q8_quant_row(xb + ih * c->xh + iw * c->xw, IC, ICp, inv, ZP[0], dst);
          }
        }
        for (int i = 1; i < Q8_TW; i++) {
          S[i] = S[0];
          ZP[i] = ZP[0];
        }
      }
      for (int kh = 0; kh < KH; kh++)
        for (int i = 0; i < Q8_TW; i++)
          ind[kh * Q8_TW + i] = patch + ((long)kh * pw + (i < nt ? i : 0) * c->SW) * ICp;
      ks = KH;
      kc = (long)KW * ICp;
    }
    float *yrow[Q8_TW];
    const float *rrow[Q8_TW];
    const long ocp = c->npanels * 16;
    for (int i = 0; i < Q8_TW; i++) {
      yrow[i] = i >= nt ? NULL : (c->y_store ? yb + oh[i] * c->yh + ow[i] * c->yw : ybuf + (long)(qn + i) * ocp);
      rrow[i] = (rb && i < nt) ? rb + (oh[i] >> c->rup) * c->rh + (ow[i] >> c->rup) * c->rw : NULL;
    }
    __m256 vmx[8]; /* running max of each tile row's outputs; starts at 0 so the grid range always contains 0 */
    for (int i = 0; i < 8; i++) vmx[i] = _mm256_setzero_ps();
    __m256 yv[12]; /* qinreg: the tile's outputs stay in registers */
    for (long pn = 0; pn < c->npanels; pn++) {
      __m256i acc[12];
      __m256 f[12];
      const int8_t *wp = c->w + pn * c->K4 * 64;
      const int half = c->OC - pn * 16 <= 8; /* panel holds <= 8 real output channels */
      if (qin && c->taps) { /* split-K over taps: each tap exact in int32, scaled by its pixel's step */
        const int ntap = KH * KW;
        const long tw = (long)(ICp / 4) * 64;
        for (int j = 0; j < 12; j++) f[j] = _mm256_setzero_ps();
        for (int t = 0; t < ntap; t++) {
          q8_ukr(half, 1, IC, tind + t * Q8_TW, wp + t * tw, acc);
          for (int i = 0; i < nt; i++) {
            const __m256 d = _mm256_set1_ps(TD[t][i]);
            f[2 * i] = _mm256_fmadd_ps(q8_i2f(acc[2 * i], act), d, f[2 * i]);
            f[2 * i + 1] = _mm256_fmadd_ps(q8_i2f(acc[2 * i + 1], act), d, f[2 * i + 1]);
          }
        }
      } else if (qin && nseg > 1) { /* split-K over producer segments: each segment exact in int32, own step */
        for (int j = 0; j < 12; j++) f[j] = _mm256_setzero_ps();
        for (int s = 0; s < nseg; s++) {
          const uint8_t *sind[Q8_TW];
          for (int i = 0; i < Q8_TW; i++) sind[i] = ind[i] + c->seg_k0[s];
          q8_ukr(half, 1, c->seg_k1[s] - c->seg_k0[s], sind, wp + (long)(c->seg_k0[s] / 4) * 64, acc);
          for (int i = 0; i < nt; i++) {
            const __m256 d = _mm256_set1_ps(D[s][i]);
            f[2 * i] = _mm256_fmadd_ps(q8_i2f(acc[2 * i], act), d, f[2 * i]);
            f[2 * i + 1] = _mm256_fmadd_ps(q8_i2f(acc[2 * i + 1], act), d, f[2 * i + 1]);
          }
        }
      } else {
        if (c->dbg & 2) { for (int j = 0; j < 12; j++) acc[j] = _mm256_setzero_si256(); } else
        if (stem_r)
          q8_ukr_stem(stem_r, stem_r + stem_rs, stem_r + 2 * stem_rs, wp, acc);
        else
          q8_ukr(half, ks, kc, ind, wp, acc);
        if (c->dbg & 4) { _mm256_storeu_si256((__m256i *)(yrow[0] + pn * 16), acc[pn & 7]); continue; }
      }
      const int nr = (int)PT2N_MIN(16, c->OC - pn * 16);
      const __m256 sw0 = _mm256_loadu_ps(c->sw + pn * 16), sw1 = _mm256_loadu_ps(c->sw + pn * 16 + 8);
      const __m256 b0 = _mm256_loadu_ps(c->b + pn * 16), b1 = _mm256_loadu_ps(c->b + pn * 16 + 8);
      const __m256 cs0 = _mm256_loadu_ps(c->cs + pn * 16), cs1 = _mm256_loadu_ps(c->cs + pn * 16 + 8);
      /* tiles with one grid for all rows (K x K, image stem): the scale (and zero-point term) once per panel */
      const int uni = !c->pointwise && !(qin && (nseg > 1 || c->taps));
      __m256 us0 = sw0, us1 = sw1, ub0 = b0, ub1 = b1;
      if (uni) {
        if (qin) {
          const __m256 d = _mm256_set1_ps(D[0][0]);
          us0 = _mm256_mul_ps(d, sw0), us1 = _mm256_mul_ps(d, sw1);
        } else {
          const __m256 si = _mm256_set1_ps(S[0]), szi = _mm256_set1_ps(S[0] * (float)ZP[0]);
          us0 = _mm256_mul_ps(si, sw0), us1 = _mm256_mul_ps(si, sw1);
          ub0 = _mm256_fnmadd_ps(szi, cs0, b0), ub1 = _mm256_fnmadd_ps(szi, cs1, b1);
        }
      }
      for (int i = 0; i < nt; i++) {
        __m256 v0, v1;
        if (uni) {
          v0 = _mm256_fmadd_ps(q8_i2f(acc[2 * i], act), us0, ub0);
          v1 = _mm256_fmadd_ps(q8_i2f(acc[2 * i + 1], act), us1, ub1);
        } else if (qin && (nseg > 1 || c->taps)) { /* z = sw * sum_s D_s acc_s + (b + sum_s L_s sw colsum_s) */
          v0 = _mm256_fmadd_ps(f[2 * i], sw0, b0);
          v1 = _mm256_fmadd_ps(f[2 * i + 1], sw1, b1);
          if (c->taps && padm[i]) { /* padding taps hold 0, not the floor: remove their floor terms */
            for (unsigned m = padm[i]; m; m &= m - 1) {
              const float *ct = c->cst + (long)__builtin_ctz(m) * c->npanels * 16 + pn * 16;
              v0 = _mm256_sub_ps(v0, _mm256_loadu_ps(ct));
              v1 = _mm256_sub_ps(v1, _mm256_loadu_ps(ct + 8));
            }
          }
        } else if (qin) { /* z = D sw acc + (b + L sw colsum) */
          const __m256 d = _mm256_set1_ps(D[0][i]);
          v0 = _mm256_fmadd_ps(q8_i2f(acc[2 * i], act), _mm256_mul_ps(d, sw0), b0);
          v1 = _mm256_fmadd_ps(q8_i2f(acc[2 * i + 1], act), _mm256_mul_ps(d, sw1), b1);
        } else { /* z = S*sw*acc + (b - S*zp*sw*colsum) */
          const __m256 si = _mm256_set1_ps(S[i]), szi = _mm256_set1_ps(S[i] * (float)ZP[i]);
          v0 = _mm256_fmadd_ps(q8_i2f(acc[2 * i], act), _mm256_mul_ps(si, sw0), _mm256_fnmadd_ps(szi, cs0, b0));
          v1 = _mm256_fmadd_ps(q8_i2f(acc[2 * i + 1], act), _mm256_mul_ps(si, sw1), _mm256_fnmadd_ps(szi, cs1, b1));
        }
        __m256 r0 = _mm256_setzero_ps(), r1 = _mm256_setzero_ps();
        if (rrow[i]) pt2n_load16(rrow[i] + pn * 16, &r0, &r1, nr);
        if (rrow[i] && c->res_pre) {
          v0 = _mm256_add_ps(v0, r0);
          v1 = _mm256_add_ps(v1, r1);
        }
        v0 = q8_act_ps(v0, act);
        if (rrow[i] && !c->res_pre) v0 = _mm256_add_ps(v0, r0);
        if (half) { /* lanes 8..15 are padding: skip them (they would be act(b) = 0 exactly) */
          v1 = _mm256_setzero_ps();
          if (c->qo) vmx[i] = _mm256_max_ps(vmx[i], v0);
        } else {
          v1 = q8_act_ps(v1, act);
          if (rrow[i] && !c->res_pre) v1 = _mm256_add_ps(v1, r1);
          if (c->qo) vmx[i] = _mm256_max_ps(vmx[i], _mm256_max_ps(v0, v1)); /* padded lanes are exactly 0 */
        }
        if (c->qinreg) {
          yv[2 * i] = v0, yv[2 * i + 1] = v1;
        } else {
          pt2n_store16(yrow[i] + pn * 16, v0, v1, nr);
        }
      }
    }
    if (c->qinreg) {
      if (!(c->dbg & 8)) q8_qo_tile(c, vmx, yv, n, oh, ow, nt, (act & Q8_X2) != 0);
    } else if (c->qo && !(c->dbg & 8)) { /* record each row's max; the grid and the codes are set at the flush */
      _mm256_storeu_ps(qmx + qn, q8_hmax8(vmx));
      for (int i = 0; i < nt; i++) {
        qpix[qn + i] = (n * c->OH + oh[i]) * c->OW + ow[i];
        qrow[qn + i] = yrow[i];
      }
      qn += nt;
      if (qn + Q8_TW > qcap) {
        q8_qo_flush(c, qmx, qpix, qrow, qn, (act & Q8_X2) != 0);
        qn = 0;
      }
    }
    if (++tt == per_img) {
      tt = 0, n++, cur_oh = cur_ow = cur_row = cur_col = 0;
    } else if (c->pointwise) {
      cur_ow += Q8_TW;
      while (cur_ow >= c->OW) cur_ow -= c->OW, cur_oh++;
    } else if (++cur_col == c->tpr) {
      cur_col = 0, cur_row++;
    }
  }
  if (qn) q8_qo_flush(c, qmx, qpix, qrow, qn, (act & Q8_X2) != 0);
}

PT2N_INLINE void q8_conv_body(const q8_conv_t *c, long task, const int act) { q8_conv_body_x(c, task, act, 0); }

PT2N_ACT_TASKS(q8_conv_task, q8_conv_body, q8_conv_t)
/* port-aware variants (Q8_A22: magic accumulator conversion, Q8_X2: SiLU outputs carried as 2y) */
static void q8_conv_task_silu_a(void *ctx, long t) { q8_conv_body((const q8_conv_t *)ctx, t, PT2N_ACT_SILU | Q8_A22); }
static void q8_conv_task_none_a(void *ctx, long t) { q8_conv_body((const q8_conv_t *)ctx, t, PT2N_ACT_NONE | Q8_A22); }
#if Q8_HAVE_X2
static void q8_conv_task_silu_x(void *ctx, long t) { q8_conv_body((const q8_conv_t *)ctx, t, PT2N_ACT_SILU | Q8_X2); }
static void q8_conv_task_silu_ax(void *ctx, long t) {
  q8_conv_body((const q8_conv_t *)ctx, t, PT2N_ACT_SILU | Q8_A22 | Q8_X2);
}
#endif
PT2N_INLINE pt2n_task_fn q8_conv_task_for(const q8_conv_t *c) {
#if defined(Q8_PORTS) && !defined(Q8_NO_MAGIC)
  const int a22 = c->acc22 != 0;
#else
  const int a22 = 0;
#endif
#if Q8_HAVE_X2
  if (c->x2) return a22 ? q8_conv_task_silu_ax : q8_conv_task_silu_x;
#endif
  if (a22 && c->act == PT2N_ACT_SILU) return q8_conv_task_silu_a;
  if (a22 && c->act == PT2N_ACT_NONE) return q8_conv_task_none_a;
  return q8_conv_task_by_act[c->act];
}

/* image stem pre-pass: one padded row of the u8 NHWC4 image per iteration; codes = clamp(rne(255 x), 0, 255) */
static void q8_img_task(void *ctx, long task) {
  const q8_conv_t *c = (const q8_conv_t *)ctx;
  const long IHp = c->IH + 2 * c->PH, IWp = c->IW + 2 * c->PW, rows = c->N * IHp;
#ifdef Q8_BAND /* band reuse: the padded rows the stem's computed rows read */
  const long plo = c->band ? c->img_lo : 0, phi = c->band ? c->img_hi : rows;
#else
  const long plo = 0, phi = rows;
#endif
  long r0, r1;
  if (q8_tbal_on(pt2n_pool.nthreads)) q8_share(plo, phi, task, c->ntasks, &r0, &r1);
  else {
    const long per = PT2N_CDIV(phi - plo, c->ntasks);
    r0 = plo + task * per, r1 = PT2N_MIN(phi, r0 + per);
  }
  const __m256 k255 = _mm256_set1_ps(255.0f);
  const __m256i zero = _mm256_setzero_si256(), hi = _mm256_set1_epi32(255);
  for (long r = r0; r < r1; r++) {
    const long n = r / IHp, ih = r % IHp - c->PH;
    uint32_t *dst = (uint32_t *)(c->ximg + r * IWp * 4);
    if (ih < 0 || ih >= c->IH) {
      memset(dst, 0, (size_t)IWp * 4);
      continue;
    }
    for (long j = 0; j < c->PW; j++) dst[j] = 0, dst[IWp - 1 - j] = 0;
    dst += c->PW;
    const float *p[4];
    for (int ch = 0; ch < 4; ch++) p[ch] = ch < c->IC ? c->x + n * c->xn + ch * c->xc + ih * c->xh : NULL;
    long w = 0;
    if (c->IC == 3 && c->xw == 1) { /* 8 pixels: R, G, B planes -> 8 x RGB0 */
      const __m256i ilv = _mm256_setr_epi8(0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15,
                                           0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15);
      for (; w + 8 <= c->IW; w += 8) {
        const __m256i r = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(p[0] + w), k255));
        const __m256i g = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(p[1] + w), k255));
        const __m256i b = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(p[2] + w), k255));
        /* lane l: bytes R(4) G(4) B(4) 0(4) of pixels 4l..4l+3, then interleave to R G B 0 per pixel */
        const __m256i v = _mm256_packus_epi16(_mm256_packs_epi32(r, g), _mm256_packs_epi32(b, zero));
        _mm256_storeu_si256((__m256i *)(dst + w), _mm256_shuffle_epi8(v, ilv));
      }
    }
    for (; w + 8 <= c->IW; w += 8) {
      __m256i v = zero;
      for (int ch = 0; ch < c->IC; ch++) {
        __m256i q = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(p[ch] + w * c->xw), k255));
        q = _mm256_min_epi32(_mm256_max_epi32(q, zero), hi);
        v = _mm256_or_si256(v, _mm256_slli_epi32(q, 8 * ch));
      }
      _mm256_storeu_si256((__m256i *)(dst + w), v);
    }
    for (; w < c->IW; w++) {
      uint32_t v = 0;
      for (int ch = 0; ch < c->IC; ch++) {
        long q = lrintf(p[ch][w * c->xw] * 255.0f);
        v |= (uint32_t)(q < 0 ? 0 : (q > 255 ? 255 : q)) << (8 * ch);
      }
      dst[w] = v;
    }
  }
}

/* the derived fields: a function of the code generator's fields alone (the image pre-pass, which reads the original
 * IC, runs before), so a per-layer task folds it at compile time */
/* activations the two-phase bodies (q8_kxk_body2s, q8_pwx_body2s) take: SiLU (the default, as before). The
 * model-family study (2026-12-13) opened them to ReLU, ReLU6, hardswish, GELU and no activation
 * (-DQ8_2PHASE_ALL_ACTS, or one body: _ALL_KXK, _ALL_PWX). Bit-identical on ResNet-18, MobileNetV3-L, EfficientNet-B0,
 * ConvNeXt-T and YOLOv8n (both bodies) and ResNet-50 (K x K body; an earlier mismatch there was the library's own
 * run-to-run variation, the unset segment steps fixed in the generic body below), but no faster: interleaved A/B
 * on those five models at 1 and 8 threads gave paired ratios 0.996 to 1.010 (docs/reports/2026-12-13-model-
 * families.md, Part 5). Hence opt-in. Their only activation assumption is act(0) = 0 for the padded lanes of a
 * last panel. */
#define Q8_ACT_2PHASE_WIDE(a)                                                                                        \
  ((a) == PT2N_ACT_SILU || (a) == PT2N_ACT_RELU || (a) == PT2N_ACT_RELU6 || (a) == PT2N_ACT_HARDSWISH ||            \
   (a) == PT2N_ACT_GELU || (a) == PT2N_ACT_NONE)
#if defined(Q8_2PHASE_ALL_ACTS) || defined(Q8_2PHASE_ALL_KXK) /* K x K body only */
#define Q8_ACT_2PHASE_KXK(a) Q8_ACT_2PHASE_WIDE(a)
#else
#define Q8_ACT_2PHASE_KXK(a) ((a) == PT2N_ACT_SILU)
#endif
#if defined(Q8_2PHASE_ALL_ACTS) || defined(Q8_2PHASE_ALL_PWX) /* fp32-input 1 x 1 body only */
#define Q8_ACT_2PHASE_PWX(a) Q8_ACT_2PHASE_WIDE(a)
#else
#define Q8_ACT_2PHASE_PWX(a) ((a) == PT2N_ACT_SILU)
#endif
PT2N_INLINE void q8_conv_derive(q8_conv_t *c) {
  if (c->img) c->IC = 4;
  c->ICp = (c->IC + 3) & ~3;
  c->pointwise = !c->img && c->KH == 1 && c->KW == 1 && c->SH == 1 && c->SW == 1 && c->PH == 0 && c->PW == 0;
  c->kfast = c->qi && !c->taps && c->qi_nseg == 1 && !c->pointwise && !c->img && c->IC == ((c->IC + 3) & ~3) &&
             (c->IC == 8 || c->IC % 16 == 0) && (c->qi_spix == 1 || c->qi_spix == 2) && c->KH <= 8 &&
             (Q8_TW - 1) * c->SW + c->KW <= 16 && !(c->dbg & 4096);
  if (c->kfast) { /* specialised 3 x 3 fills: kfast = (IC << 4) | SW, else 1 (generic interior fill) */
    const int ic = c->IC, ok = c->KH == 3 && c->KW == 3 && (c->SW == 1 || c->SW == 2) &&
                               (ic == 8 || ic == 16 || ic == 32 || ic == 64 || ic == 128) && !(ic == 8 && c->SW == 2) &&
                               !(c->dbg & 16384);
    c->kfast = ok ? (ic << 4) | c->SW : 1;
  }
  c->K4 = (long)c->KH * c->KW * c->ICp / 4;
  c->npanels = PT2N_CDIV(c->OC, 16);
  c->stem3 = c->img && c->KH == 3 && c->KW == 3 && c->SH == 2 && c->SW == 2 && c->npanels == 1 && c->OC > 8 &&
             !(c->dbg & 262144);
  c->stemfast = c->stem3 && c->OC == 16 && c->qo && !c->y_store && !c->r && (c->dbg & ~(1 << 21)) == 0;
  /* 3-4 segments only in the two-phase body (q8_pw_body1, used without an activation, handles 1-2) */
  c->pwfast = c->pointwise && c->qi && !c->taps &&
              (c->qi_nseg == 1 || c->qi_nseg == 2 || (Q8_PW_NSEG4 && c->qi_nseg <= 4 && c->act != PT2N_ACT_NONE)) &&
              c->OC % 16 == 0 &&
              !c->r && (c->qo || c->y_store) && (!c->y_store || c->yh == (long)c->OW * c->yw) &&
              c->dbg == 0; /* any benchmarking bit (e.g. 1 << 22) selects the generic body */
  /* off by default: it lengthens each tile's dependency chain (div + reductions) and measured slower (stem +18%) */
  c->qinreg = (c->dbg & 131072) && c->qo && !c->y_store && c->npanels == 1 && (c->OC == 8 || c->OC == 16);
  c->kxk2 = c->qi && c->qo && !c->taps && c->qi_nseg == 1 && !c->pointwise && !c->img && !c->qinreg &&
            Q8_ACT_2PHASE_KXK(c->act) && c->dbg == 0;
  c->pwx2 = c->pointwise && !c->qi && !c->img && !c->taps && (c->qo || c->y_store) && !c->qinreg &&
            Q8_ACT_2PHASE_PWX(c->act) && c->dbg == 0;
  /* 2y carry: the fp32 rows are private (codes-only output) and nothing is added after the activation */
  c->x2 = Q8_HAVE_X2 && c->act == PT2N_ACT_SILU && c->qo && !c->y_store && !c->r && !(c->dbg & (1 << 23));
#ifdef Q8_FLAT_KXK
  /* row-crossing K x K tiles (model-family study, opt-in): a row tile of a map whose width is not a multiple of 6
   * leaves microkernel rows idle (7 wide: 42% of the slots, 14 wide: 22%). A flat tile takes 6 consecutive pixels in
   * row-major order; the part in the next row is filled as its own sub-patch on its own tile step, so the two parts
   * keep their own grids (per-pixel step in the epilogue). Only the plain two-phase body (no windows, band, runs). */
  c->flat = c->kxk2 && !c->rfw_in && !c->rfw_out && c->OW >= Q8_TW && c->OW % Q8_TW != 0 &&
            (long)c->KH * ((Q8_TW - 2) * c->SW + 2 * c->KW) * c->ICp + 64 <= Q8_MAXPATCH;
#ifdef Q8_BAND
  if (c->band) c->flat = 0;
#endif
#ifdef Q8_SPARSE
  if (c->runs) c->flat = 0;
#endif
#else
  c->flat = 0;
#endif
  if (c->pointwise || c->flat) {
    c->tpr = 0;
    c->ntiles = PT2N_CDIV((long)c->OH * c->OW, Q8_TW);
  } else {
    c->tpr = PT2N_CDIV(c->OW, Q8_TW);
    c->ntiles = c->tpr * c->OH;
  }
}
/* the activation flags of the shared task q8_conv_task_for picks */
PT2N_INLINE int q8_conv_actflags(const q8_conv_t *c) {
#if defined(Q8_PORTS) && !defined(Q8_NO_MAGIC)
  const int a22 = c->acc22 != 0;
#else
  const int a22 = 0;
#endif
#if Q8_HAVE_X2
  if (c->x2) return PT2N_ACT_SILU | Q8_X2 | (a22 ? Q8_A22 : 0);
#endif
  if (a22 && (c->act == PT2N_ACT_SILU || c->act == PT2N_ACT_NONE)) return c->act | Q8_A22;
  return c->act;
}
/* per-layer task (round 12), emitted by the code generator with the layer's own initializer: every field but the
 * thread split is a compile-time constant (pointers are addresses in the static arena or weights, or the run's
 * input / output pointers), so the derivation and the body fold to this one layer. */
#if defined(Q8_BAND) || defined(Q8_SPARSE) /* band reuse: the run's range of the layer, like the thread split */
#define Q8_BAND_COPY(s, ctx) ((s).t_lo = (ctx)->t_lo, (s).t_hi = (ctx)->t_hi)
#else
#define Q8_BAND_COPY(s, ctx) ((void)0)
#endif
#ifdef Q8_SPARSE
/* sparse box branch (round 18, q8_sparse.h): task `task` computes the runs whose first tile, counted over the run
 * list's tiles, lies in its equal share of them; each run is one range [a, b) of the body (one task of one, so
 * Q8_TASK_SPAN gives [a, b)). Runs are never split: a window producer's run flushes the windows inside it. */
#define Q8_RUNS_DO(s, task, call)                                                                                    \
  if ((s).runs) {                                                                                                    \
    const int32_t *rl_ = (s).runs;                                                                                   \
    long lo_, hi_, acc_ = 0;                                                                                         \
    q8_share(0, rl_[1], (task), (s).ntasks, &lo_, &hi_);                                                             \
    (s).ntasks = 1, (s).tpt = 0;                                                                                     \
    for (long k_ = 0; k_ < rl_[0] && acc_ < hi_; k_++) {                                                             \
      const long a_ = rl_[2 + 2 * k_], b_ = rl_[3 + 2 * k_];                                                         \
      if (acc_ >= lo_) {                                                                                             \
        (s).t_lo = a_, (s).t_hi = b_;                                                                                \
        call;                                                                                                        \
      }                                                                                                              \
      acc_ += b_ - a_;                                                                                               \
    }                                                                                                                \
    return;                                                                                                          \
  }
#else
#define Q8_RUNS_DO(s, task, call)
#endif
#define Q8_SPEC_TASK(name, ...)                                                                                      \
  static void name(void *ctx, long task) {                                                                           \
    q8_conv_t s = {__VA_ARGS__};                                                                                     \
    q8_conv_derive(&s);                                                                                              \
    s.tpt = ((const q8_conv_t *)ctx)->tpt;                                                                           \
    s.ntasks = ((const q8_conv_t *)ctx)->ntasks;                                                                     \
    Q8_BAND_COPY(s, (const q8_conv_t *)ctx);                                                                         \
    Q8_RUNS_DO(s, task, q8_conv_body_x(&s, 0, q8_conv_actflags(&s), 1))                                              \
    q8_conv_body_x(&s, task, q8_conv_actflags(&s), 1);                                                               \
  }
/* per-layer task of an RFW layer (round 13), as Q8_SPEC_TASK but calling the layer's own body (q8_rfw_task_stem,
 * _kxk, _pw or _pwx) instead of the q8_conv_body_x dispatch: with every body inlined into the task before the
 * constant fields folded the others away, clang left the window flush's quantization loops generic, and a 16 -> 16
 * @80 window producer took 104.2 us instead of 91.9 us (baseline 91.0; research/kernels/rfw_bench3.c). */
#define Q8_RFW_TASK(name, body, ...)                                                                                 \
  static void name(void *ctx, long task) {                                                                           \
    q8_conv_t s = {__VA_ARGS__};                                                                                     \
    q8_conv_derive(&s);                                                                                              \
    s.tpt = ((const q8_conv_t *)ctx)->tpt;                                                                           \
    s.ntasks = ((const q8_conv_t *)ctx)->ntasks;                                                                     \
    Q8_BAND_COPY(s, (const q8_conv_t *)ctx);                                                                         \
    if (s.dbg & (1 << 20)) return; /* benchmarking only, as q8_conv_body_x */                                       \
    Q8_RUNS_DO(s, task, body(&s, 0, q8_conv_actflags(&s)))                                                           \
    body(&s, task, q8_conv_actflags(&s));                                                                            \
  }

#ifdef Q8_RFW_DUMP
#include <stdio.h>
/* debugging (-DQ8_RFW_DUMP): after a layer whose rfw_tag is listed in $Q8_RFW_DUMP_NODES (comma separated, or
 * "all"), write its header, weights, inputs, residual and outputs to $Q8_RFW_DUMP_DIR/<tag>.bin
 * (research/kernels/rfw_edges.py reads them) */
static void q8_rfw_dump_dense(FILE *f, const float *base, long N, long H, long W, long C, long sn, long sh, long sw) {
  for (long n = 0; n < N; n++)
    for (long h = 0; h < H; h++)
      for (long w = 0; w < W; w++) fwrite(base + n * sn + h * sh + w * sw, sizeof(float), (size_t)C, f);
}
static void q8_rfw_dump(const q8_conv_t *c) {
  const char *dir = getenv("Q8_RFW_DUMP_DIR"), *list = getenv("Q8_RFW_DUMP_NODES");
  if (!dir || !list || !c->rfw_tag) return;
  if (strcmp(list, "all")) {
    const size_t k = strlen(c->rfw_tag);
    const char *p = strstr(list, c->rfw_tag);
    while (p && !((p == list || p[-1] == ',') && (p[k] == ',' || p[k] == 0))) p = strstr(p + 1, c->rfw_tag);
    if (!p) return;
  }
  char path[1024];
  snprintf(path, sizeof path, "%s/%s.bin", dir, c->rfw_tag);
  FILE *f = fopen(path, "wb");
  if (!f) return;
  long long h[64] = {0};
  uint32_t fl;
  h[0] = 0x31574652, h[1] = c->img, h[2] = c->pointwise, h[3] = c->rfw_in, h[4] = c->rfw_out, h[5] = c->rfw_wtpr;
  h[6] = c->N, h[7] = c->IH, h[8] = c->IW, h[9] = c->IC, h[10] = c->OH, h[11] = c->OW, h[12] = c->OC;
  h[13] = c->KH, h[14] = c->KW, h[15] = c->SH, h[16] = c->SW, h[17] = c->PH, h[18] = c->PW, h[19] = c->act;
  h[20] = c->res_pre, h[21] = c->r != NULL, h[22] = c->rup, h[23] = c->y_store, h[24] = c->qo != NULL;
  h[25] = c->qi_pix, h[26] = c->qi_spix, h[27] = c->qi_nseg;
  for (int s = 0; s < 4; s++) h[28 + s] = c->seg_k0[s], h[32 + s] = c->seg_k1[s], h[36 + s] = c->seg_slot[s];
  h[40] = c->qo_pix, h[41] = c->qo_spix, h[42] = c->npanels, h[43] = c->K4, h[44] = c->ICp, h[45] = c->tpr;
  h[46] = c->acc22;
  memcpy(&fl, &c->qi_floor, 4), h[47] = fl;
  memcpy(&fl, &c->qo_floor, 4), h[48] = fl;
  h[49] = c->qi != NULL, h[50] = c->kxk2, h[51] = c->stemfast, h[52] = c->pwfast, h[53] = c->pwx2, h[54] = c->x2;
  fwrite(h, sizeof h, 1, f);
  const long np = c->npanels, N = c->N;
  fwrite(c->w, 1, (size_t)(np * c->K4 * 64), f);
  fwrite(c->sw, sizeof(float), (size_t)(np * 16), f);
  fwrite(c->b, sizeof(float), (size_t)(np * 16), f);
  fwrite(c->cs, sizeof(float), (size_t)(np * 16), f);
  if (c->rfw_in) fwrite(c->rfw_bias, sizeof(float), (size_t)(8 * np * 16), f);
  if (c->img) {
    fwrite(c->ximg, 1, (size_t)(N * (c->IH + 2 * c->PH) * (c->IW + 2 * c->PW) * 4), f);
  } else if (c->qi) {
    if (c->rfw_in) {
      const long nwin = N * c->IH * c->tpr, wpx = 5 * c->SW + 3;
      fwrite(c->qi, 1, (size_t)((nwin * wpx - 1) * c->qi_pix + c->IC), f);
      fwrite(c->qi_step, sizeof(float), (size_t)nwin, f);
    } else {
      const long P = N * c->IH * c->IW;
      fwrite(c->qi, 1, (size_t)((P - 1) * c->qi_pix + c->IC), f);
      fwrite(c->qi_step, sizeof(float), (size_t)(P * c->qi_spix), f);
    }
  } else {
    q8_rfw_dump_dense(f, c->x, N, c->IH, c->IW, c->IC, c->xn, c->xh, c->xw);
  }
  if (c->r) q8_rfw_dump_dense(f, c->r, N, c->OH >> c->rup, c->OW >> c->rup, c->OC, c->rn, c->rh, c->rw);
  if (c->rfw_out) {
    const long nwo = N * c->OH * c->rfw_wtpr, wpx = 5 * c->rfw_out + 3;
    fwrite(c->qo, 1, (size_t)(nwo * wpx * c->qo_pix), f);
    fwrite(c->qo_step, sizeof(float), (size_t)nwo, f);
  } else if (c->qo) {
    const long P = N * c->OH * c->OW;
    for (long p = 0; p < P; p++) fwrite(c->qo + p * c->qo_pix, 1, (size_t)c->OC, f);
    for (long p = 0; p < P; p++) fwrite(c->qo_step + p * c->qo_spix, sizeof(float), 1, f);
  }
  if (c->y_store) q8_rfw_dump_dense(f, c->y, N, c->OH, c->OW, c->OC, c->yn, c->yh, c->yw);
  fclose(f);
}
#endif

static void q8_conv(q8_conv_t *c) {
#ifdef Q8_BAND
  if (c->band && c->band_r1 <= c->band_r0) return; /* every output row is the reference's (q8_band.h) */
#endif
  if (c->img) {
    const long rows = (long)c->N * (c->IH + 2 * c->PH);
    long nt = pt2n_pool.nthreads > 1 ? PT2N_MIN(pt2n_pool.nthreads * Q8_IMG_TPT, rows / 16) : 1;
    c->ntasks = q8_tbal_on(pt2n_pool.nthreads) ? q8_bal_count(nt, pt2n_pool.nthreads, rows / 16) : nt < 1 ? 1 : nt;
#ifdef Q8_BAND /* the padded image rows that the computed output rows read */
    if (c->band) {
      c->img_lo = (long)c->SH * c->band_r0;
      c->img_hi = PT2N_MIN(rows, (long)c->SH * (c->band_r1 - 1) + c->KH);
    }
#endif
    if (!(c->dbg & (1 << 21))) pt2n_parallel(q8_img_task, c, c->ntasks); /* bit 21: benchmarking, skip it */
  }
  q8_conv_derive(c);
#ifdef Q8_SPARSE
  if (c->runs) { /* sparse box branch (q8_sparse.h): the run list's tiles only, whole runs per task (Q8_RUNS_DO) */
    if (!c->task) __builtin_trap(); /* the code generator gives every sparse layer its own task */
    const long nr = c->runs[0], mt = c->runs[1], T = pt2n_pool.nthreads;
    if (nr <= 0) return;
    const long long mpt = (long long)Q8_TW * c->K4 * 4 * c->npanels * 16;
    long want = T > 1 ? T * Q8_TPT_MULT : 1;
    const long long mbw = PT2N_MAX(1LL, (long long)mt * mpt / 100000);
    if (want > mbw) want = (long)mbw;
    if (want > nr) want = nr;
    c->ntasks = want, c->tpt = 0;
    pt2n_parallel(c->task, c, c->ntasks);
    return;
  }
#endif
#if !defined(Q8_BAND) && !defined(Q8_SPARSE)
  const long tiles = c->ntiles * c->N;
#else
  long tiles = c->ntiles * c->N;
  { /* the bodies' range [t_lo, t_hi): tiles, or rows for the window producers' pointwise bodies (q8_rfw_task_pw/x).
       Band reuse (N = 1): the tiles of rows [band_r0, band_r1); flattened pointwise tiles (6 consecutive pixels) may
       straddle rows, and their pixels in rows band_r0 - 1 and band_r1 are pure rows of the output, which q8b_after
       overwrites with the reference where a later layer reads them */
    const int rowb = c->rfw_out && c->pointwise;
    const long full = rowb ? (long)c->N * c->OH : tiles;
    c->t_lo = 0, c->t_hi = full;
#ifdef Q8_BAND
    if (c->band) {
      const long r0 = c->band_r0, r1 = c->band_r1;
      if (rowb) c->t_lo = r0, c->t_hi = r1;
      else if (c->pointwise) c->t_lo = r0 * c->OW / Q8_TW, c->t_hi = PT2N_MIN(full, PT2N_CDIV(r1 * c->OW, Q8_TW));
      else c->t_lo = r0 * c->tpr, c->t_hi = r1 * c->tpr;
      tiles = c->t_hi - c->t_lo;
    }
#endif
  }
#endif
  const long T = pt2n_pool.nthreads;
  /* ~4 tasks per thread, >= ~100k MACs per task */
  /* 64-bit: `long` is 32-bit on Windows, and tiles * macs_per_tile exceeds 2^31 on large layers (YOLO26m's
     3x3 s2 256->256 and 512->512), where the wrapped product made the whole layer one serial task */
  const long long macs_per_tile = (long long)Q8_TW * c->K4 * 4 * c->npanels * 16;
  long want = T > 1 ? T * Q8_TPT_MULT : 1;
  const long long max_by_work = PT2N_MAX(1LL, (long long)tiles * macs_per_tile / 100000);
  if (want > max_by_work) want = (long)max_by_work;
  if (want > tiles) want = tiles;
  const int bal = q8_tbal_on(T);
  if (bal) c->ntasks = q8_bal_count(want, T, tiles), c->tpt = 0; /* equal shares (Q8_TASK_SPAN) */
  else c->tpt = PT2N_CDIV(tiles, want), c->ntasks = PT2N_CDIV(tiles, c->tpt);
  if (c->rfw_out) { /* window producer (RFW): whole output rows per task, the same rule otherwise */
#ifdef Q8_BAND
    const long rows = c->band ? (long)c->band_r1 - c->band_r0 : (long)c->N * c->OH;
#else
    const long rows = (long)c->N * c->OH;
#endif
    const long long macs_row = (long long)c->OW * c->K4 * 4 * c->npanels * 16;
    long wr = T > 1 ? T * Q8_TPT_MULT : 1;
    const long long mbw = PT2N_MAX(1LL, (long long)rows * macs_row / 100000);
    if (wr > mbw) wr = (long)mbw;
    if (wr > rows) wr = rows;
    if (bal) c->ntasks = q8_bal_count(wr, T, rows), c->tpt = 0; /* equal shares of rows (Q8_TASK_ROWSPAN) */
    else {
      const long rpt = PT2N_CDIV(rows, wr);
      c->tpt = c->pointwise ? rpt : rpt * c->tpr; /* rows (pointwise bodies) or the tiles of rpt rows */
      c->ntasks = PT2N_CDIV(rows, rpt);
    }
  }
  c->ntiles = c->ntiles; /* per image */
  pt2n_parallel(c->task ? c->task : q8_conv_task_for(c), c, c->ntasks);
#ifdef Q8_RFW_DUMP
  q8_rfw_dump(c);
#endif
}

/* ------------------------------------------------------------------------------------------ depthwise 3x3 */
/* fp32 depthwise 3x3 stride-1 conv for the int8 build (its output is re-quantized by the next int8 conv, so the
 * epilogue uses the certified GCE SiLU). Blocks of 8 output pixels x 8 channels: each input vector of a kernel row
 * is loaded once and feeds its 3 taps; 8 independent FMA chains cover the FMA latency. Per output the FMAs run in
 * the same (kh, kw) order as pt2n_dwconv. */
PT2N_INLINE __m256 q8_dw_epi(const pt2n_dw_t *d, __m256 a, const float *rp, __m256i m, int full, const int act) {
  if (rp) {
    const __m256 r = pt2n_ldm(rp, m, full);
    if (d->res_pre) return q8_act_ps(_mm256_add_ps(a, r), act);
    return _mm256_add_ps(q8_act_ps(a, act), r);
  }
  return q8_act_ps(a, act);
}
#define Q8_DW_TAP(J)                                                                                                 \
  {                                                                                                                   \
    const __m256 xv = pt2n_ldm(xr + (J) * xw, m, full);                                                               \
    if ((J) < 8) a[(J)] = _mm256_fmadd_ps(xv, w0, a[(J)]);                                                            \
    if ((J) >= 1 && (J) <= 8) a[(J) - 1] = _mm256_fmadd_ps(xv, w1, a[(J) - 1]);                                       \
    if ((J) >= 2) a[(J) - 2] = _mm256_fmadd_ps(xv, w2, a[(J) - 2]);                                                   \
  }
PT2N_INLINE void q8_dw3_body(const pt2n_dw_t *d, long task, const int act) {
  const long n = task / d->ntr, rt = task % d->ntr;
  const long oh0 = rt * d->rows_per_task, oh1 = PT2N_MIN(d->OH, oh0 + d->rows_per_task);
  const float *xb = d->x + n * d->xn;
  float *yb = d->y + n * d->yn;
  const float *rb = d->r ? d->r + n * d->rn : NULL;
  const long xw = d->xw, PW = d->PW;
  /* interior output columns (all 3 taps in bounds): [lo, hi) */
  const long lo = PT2N_MIN((long)d->OW, PW), hi = PT2N_MAX(lo, PT2N_MIN((long)d->OW, (long)d->IW - 2 + PW));
#ifndef Q8_DW_CHANNEL_MAJOR /* round 12: each block of 8 pixels runs all its channel groups (its 3 input rows stay in L1)
                              before the next block; -5% to -23% on the head's depthwise layers. Same FMAs per output. */
  /* generic (bounds-checked) pixel, same FMA order as Q8_DW_PIXEL below */
#define Q8_DW_PIXEL1(OW_)                                                                                            \
  {                                                                                                                   \
    const long ow_ = (OW_);                                                                                           \
    __m256 acc = bias;                                                                                                \
    for (int kh = 0; kh < 3; kh++) {                                                                                  \
      const long ih = oh - d->PH + kh;                                                                                \
      if (ih < 0 || ih >= d->IH) continue;                                                                            \
      for (int kw = 0; kw < 3; kw++) {                                                                                \
        const long iw = ow_ - PW + kw;                                                                                \
        if (iw < 0 || iw >= d->IW) continue;                                                                          \
        acc = _mm256_fmadd_ps(pt2n_ldm(xb + ih * d->xh + iw * xw + c0, m, full),                                      \
                              _mm256_load_ps(d->w + (long)(kh * 3 + kw) * d->Cp + c0), acc);                          \
      }                                                                                                               \
    }                                                                                                                 \
    pt2n_stm(yr + ow_ * d->yw + c0, q8_dw_epi(d, acc, rr ? rr + ow_ * d->rw + c0 : NULL, m, full, act), m, full);    \
  }
  for (long oh = oh0; oh < oh1; oh++) {
    float *yr = yb + oh * d->yh;
    const float *rr = rb ? rb + oh * d->rh : NULL;
    const int whole = hi - lo >= 8;
    for (int c0 = 0; c0 < d->C; c0 += 8) {
      const int nr = PT2N_MIN(8, d->C - c0), full = nr == 8;
      const __m256i m = pt2n_mask(nr);
      const __m256 bias = _mm256_load_ps(d->b + c0);
      for (long ow = 0; ow < lo; ow++) Q8_DW_PIXEL1(ow)
      for (long ow = hi; ow < d->OW; ow++) Q8_DW_PIXEL1(ow)
      if (!whole)
        for (long ow = lo; ow < hi; ow++) Q8_DW_PIXEL1(ow)
    }
    if (!whole) continue;
    for (long ow0 = lo; ow0 < hi; ow0 += 8) {
      const long ow = PT2N_MIN(ow0, hi - 8);
      Q8_NOUNROLL
      for (int c0 = 0; c0 < d->C; c0 += 8) {
        const int nr = PT2N_MIN(8, d->C - c0), full = nr == 8;
        const __m256i m = pt2n_mask(nr);
        const __m256 bias = _mm256_load_ps(d->b + c0);
        __m256 a[8];
        for (int i = 0; i < 8; i++) a[i] = bias;
        for (int kh = 0; kh < 3; kh++) {
          const long ih = oh - d->PH + kh;
          if (ih < 0 || ih >= d->IH) continue;
          const float *xr = xb + ih * d->xh + (ow - PW) * xw + c0;
          const __m256 w0 = _mm256_load_ps(d->w + (long)(kh * 3) * d->Cp + c0);
          const __m256 w1 = _mm256_load_ps(d->w + (long)(kh * 3 + 1) * d->Cp + c0);
          const __m256 w2 = _mm256_load_ps(d->w + (long)(kh * 3 + 2) * d->Cp + c0);
          Q8_DW_TAP(0) Q8_DW_TAP(1) Q8_DW_TAP(2) Q8_DW_TAP(3) Q8_DW_TAP(4)
          Q8_DW_TAP(5) Q8_DW_TAP(6) Q8_DW_TAP(7) Q8_DW_TAP(8) Q8_DW_TAP(9)
        }
        float *yp = yr + ow * d->yw + c0;
        const float *rp = rr ? rr + ow * d->rw + c0 : NULL;
        for (int i = 0; i < 8; i++)
          pt2n_stm(yp + i * d->yw, q8_dw_epi(d, a[i], rp ? rp + i * d->rw : NULL, m, full, act), m, full);
      }
    }
  }
  return;
#undef Q8_DW_PIXEL1
#endif
  for (long oh = oh0; oh < oh1; oh++) {
    float *yr = yb + oh * d->yh;
    const float *rr = rb ? rb + oh * d->rh : NULL;
    for (int c0 = 0; c0 < d->C; c0 += 8) {
      const int nr = PT2N_MIN(8, d->C - c0), full = nr == 8;
      const __m256i m = pt2n_mask(nr);
      const __m256 bias = _mm256_load_ps(d->b + c0);
      /* generic (bounds-checked) pixel, same FMA order */
#define Q8_DW_PIXEL(OW_)                                                                                             \
  {                                                                                                                   \
    const long ow_ = (OW_);                                                                                           \
    __m256 acc = bias;                                                                                                \
    for (int kh = 0; kh < 3; kh++) {                                                                                  \
      const long ih = oh - d->PH + kh;                                                                                \
      if (ih < 0 || ih >= d->IH) continue;                                                                            \
      for (int kw = 0; kw < 3; kw++) {                                                                                \
        const long iw = ow_ - PW + kw;                                                                                \
        if (iw < 0 || iw >= d->IW) continue;                                                                          \
        acc = _mm256_fmadd_ps(pt2n_ldm(xb + ih * d->xh + iw * xw + c0, m, full),                                      \
                              _mm256_load_ps(d->w + (long)(kh * 3 + kw) * d->Cp + c0), acc);                          \
      }                                                                                                               \
    }                                                                                                                 \
    pt2n_stm(yr + ow_ * d->yw + c0, q8_dw_epi(d, acc, rr ? rr + ow_ * d->rw + c0 : NULL, m, full, act), m, full);    \
  }
      for (long ow = 0; ow < lo; ow++) Q8_DW_PIXEL(ow)
      for (long ow = hi; ow < d->OW; ow++) Q8_DW_PIXEL(ow)
      if (hi - lo < 8) {
        for (long ow = lo; ow < hi; ow++) Q8_DW_PIXEL(ow)
        continue;
      }
      for (long ow0 = lo; ow0 < hi; ow0 += 8) {
        const long ow = PT2N_MIN(ow0, hi - 8); /* the last block may overlap the previous one (same values) */
        __m256 a[8];
        for (int i = 0; i < 8; i++) a[i] = bias;
        for (int kh = 0; kh < 3; kh++) {
          const long ih = oh - d->PH + kh;
          if (ih < 0 || ih >= d->IH) continue;
          const float *xr = xb + ih * d->xh + (ow - PW) * xw + c0;
          const __m256 w0 = _mm256_load_ps(d->w + (long)(kh * 3) * d->Cp + c0);
          const __m256 w1 = _mm256_load_ps(d->w + (long)(kh * 3 + 1) * d->Cp + c0);
          const __m256 w2 = _mm256_load_ps(d->w + (long)(kh * 3 + 2) * d->Cp + c0);
          Q8_DW_TAP(0) Q8_DW_TAP(1) Q8_DW_TAP(2) Q8_DW_TAP(3) Q8_DW_TAP(4)
          Q8_DW_TAP(5) Q8_DW_TAP(6) Q8_DW_TAP(7) Q8_DW_TAP(8) Q8_DW_TAP(9)
        }
        float *yp = yr + ow * d->yw + c0;
        const float *rp = rr ? rr + ow * d->rw + c0 : NULL;
        for (int i = 0; i < 8; i++)
          pt2n_stm(yp + i * d->yw, q8_dw_epi(d, a[i], rp ? rp + i * d->rw : NULL, m, full, act), m, full);
      }
#undef Q8_DW_PIXEL
    }
  }
}
#undef Q8_DW_TAP
PT2N_ACT_TASKS(q8_dw3_task, q8_dw3_body, pt2n_dw_t)

/* the layers q8_dw3_body runs */
#define Q8_DW3_OK(d) ((d)->KH == 3 && (d)->KW == 3 && (d)->SH == 1 && (d)->SW == 1 && (d)->DH == 1 && (d)->DW == 1 && \
                      (d)->IW >= 10)
/* per-layer depthwise task (round 12), as Q8_SPEC_TASK: the layer's own initializer, so the channel groups, masks,
 * bounds and activation fold; only the row split (thread count) is read at run time */
#define Q8_DW_SPEC_TASK(name, ...)                                                                                   \
  static void name(void *ctx, long task) {                                                                           \
    pt2n_dw_t s = {__VA_ARGS__};                                                                                     \
    s.rows_per_task = ((const pt2n_dw_t *)ctx)->rows_per_task, s.ntr = ((const pt2n_dw_t *)ctx)->ntr;               \
    q8_dw3_body(&s, task, s.act);                                                                                    \
  }

/* int8-build depthwise conv: the register-blocked 3x3/s1 kernel when it applies (spec: the layer's own task, or
 * NULL), else the fp32 runtime's */
static void q8_dwconv_with(pt2n_dw_t *d, pt2n_task_fn spec) {
  if (!Q8_DW3_OK(d)) {
    pt2n_dwconv(d);
    return;
  }
  const long work_row = (long)d->OW * d->C * 9;
  const long min_work = pt2n_pool.nthreads > 1 ? Q8_DW_MIN_WORK : 120000; /* one thread: the old split */
  const long min_rows = PT2N_MAX(1, min_work / PT2N_MAX(1, work_row));
  const long nt = pt2n_ntasks((long)d->OH, min_rows, 4);
  d->rows_per_task = PT2N_CDIV(d->OH, nt);
  d->ntr = PT2N_CDIV(d->OH, d->rows_per_task);
  pt2n_parallel(spec ? spec : q8_dw3_task_by_act[d->act], d, (long)d->N * d->ntr);
}
static void q8_dwconv(pt2n_dw_t *d) { q8_dwconv_with(d, NULL); }

/* ------------------------------------------------------------------ fused softmax -> u8 row codes (attention) */
/* For softmax rows consumed only as the u8 row operand of q8_dgemm (P in P V^T): no fp32 P is written.
 * Row r (n contiguous logits x): e = exp(x - max x), s = sum e, P = e / s. The grid of P's row is
 *   L = alpha e_min / s,  D = alpha (e_max - e_min) / (255 s),  U = rne((e - e_min) 255 / (e_max - e_min)),
 * so L + D U = alpha (e_min + (e_max - e_min) U / 255) / s: the same floor-pinned grid q8_dgemm_row would build
 * from P (min P = e_min / s, max P = e_max / s), with the 1 / s and alpha folded into L and D (the codes do not
 * depend on s). Output layout (what q8_dgemm reads through rq_ext): codes [rows][Kp] (zero past n), then at
 * q8_smq_grid_off floats L[rows], D[rows]. */
PT2N_INLINE size_t q8_smq_grid_off(long rows, long Kp) { return ((size_t)rows * (size_t)Kp + 63) & ~(size_t)63; }

/* exp(d) for d <= 0 as 2^t, t = d log2(e): t = n + f with n = rne(t) by the 1.5 * 2^23 magic add, f in
 * [-0.5, 0.5], p(f) ~ 2^f a degree-4 relative-minimax polynomial, and 2^n added into the exponent field.
 * t is clamped to -125 so the result stays normal. Exhaustive check over every fp32 d in [-86, 0]
 * (research/kernels/exp2_cert.c, 1.12e9 inputs): relative error <= 6.43e-6; below -86 the result is < 4.5e-38. The softmax
 * codes only need |e - exp(d)| << 1/510 (one half code step against e_max ~ 1). */
PT2N_INLINE __m256 q8_exp_p4(__m256 d) {
  __m256 t = _mm256_max_ps(_mm256_mul_ps(d, _mm256_set1_ps(1.44269504088896341f)), _mm256_set1_ps(-125.0f));
  const __m256 magic = _mm256_set1_ps(12582912.0f);
  const __m256 r = _mm256_add_ps(t, magic);
  const __m256 f = _mm256_sub_ps(t, _mm256_sub_ps(r, magic));
  __m256 p = _mm256_fmadd_ps(_mm256_set1_ps(0.009570086f), f, _mm256_set1_ps(0.05591782f));
  p = _mm256_fmadd_ps(p, f, _mm256_set1_ps(0.24024744f));
  p = _mm256_fmadd_ps(p, f, _mm256_set1_ps(0.6931218f));
  p = _mm256_fmadd_ps(p, f, _mm256_set1_ps(0.9999993f));
  return _mm256_castsi256_ps(
      _mm256_add_epi32(_mm256_castps_si256(p), _mm256_slli_epi32(_mm256_castps_si256(r), 23)));
}
#ifndef Q8_SMQ_EXP
#define Q8_SMQ_EXP q8_exp_p4
#endif

#define Q8_SMQ_MAXN 4096
typedef struct {
  const float *x; /* rows x n, contiguous */
  uint8_t *out;
  long rows, n, Kp;
  float alpha;
  long rpt; /* derived: rows per task */
} q8_smq_t;

PT2N_INLINE float q8_smq_hmax(__m256 v) {
  __m128 a = _mm_max_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
  a = _mm_max_ps(a, _mm_movehl_ps(a, a));
  a = _mm_max_ss(a, _mm_movehdup_ps(a));
  return _mm_cvtss_f32(a);
}
PT2N_INLINE float q8_smq_hmin(__m256 v) {
  __m128 a = _mm_min_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
  a = _mm_min_ps(a, _mm_movehl_ps(a, a));
  a = _mm_min_ss(a, _mm_movehdup_ps(a));
  return _mm_cvtss_f32(a);
}
PT2N_INLINE float q8_smq_hsum(__m256 v) {
  __m128 a = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
  a = _mm_add_ps(a, _mm_movehl_ps(a, a));
  a = _mm_add_ss(a, _mm_movehdup_ps(a));
  return _mm_cvtss_f32(a);
}

/* 32 fp32 lanes -> 32 u8 codes rne((v - o) * sc), saturated, in order */
PT2N_INLINE void q8_store_u8x32(uint8_t *u, __m256 v0, __m256 v1, __m256 v2, __m256 v3, __m256 o, __m256 sc) {
  const __m256i q0 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_sub_ps(v0, o), sc));
  const __m256i q1 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_sub_ps(v1, o), sc));
  const __m256i q2 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_sub_ps(v2, o), sc));
  const __m256i q3 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_sub_ps(v3, o), sc));
  const __m256i b = _mm256_packus_epi16(_mm256_packs_epi32(q0, q1), _mm256_packs_epi32(q2, q3));
  _mm256_storeu_si256((__m256i *)u, _mm256_permutevar8x32_epi32(b, _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7)));
}
/* 8 lanes -> 8 u8 codes */
PT2N_INLINE __m128i q8_u8x8(__m256 v, __m256 o, __m256 sc) {
  const __m256i q = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_sub_ps(v, o), sc));
  const __m128i w = _mm_packs_epi32(_mm256_castsi256_si128(q), _mm256_extracti128_si256(q, 1));
  return _mm_packus_epi16(w, w);
}

static void q8_smq_row(const q8_smq_t *s, long r, float *eb, float *Lo, float *Do) {
  const float *x = s->x + r * s->n;
  uint8_t *u = s->out + r * s->Kp;
  const long n = s->n;
  const __m256 ninf = _mm256_set1_ps(-INFINITY), pinf = _mm256_set1_ps(INFINITY);
  __m256 m0 = ninf, m1 = ninf, m2 = ninf, m3 = ninf;
  long i = 0;
  for (; i + 32 <= n; i += 32) {
    m0 = _mm256_max_ps(m0, _mm256_loadu_ps(x + i)), m1 = _mm256_max_ps(m1, _mm256_loadu_ps(x + i + 8));
    m2 = _mm256_max_ps(m2, _mm256_loadu_ps(x + i + 16)), m3 = _mm256_max_ps(m3, _mm256_loadu_ps(x + i + 24));
  }
  for (; i + 8 <= n; i += 8) m0 = _mm256_max_ps(m0, _mm256_loadu_ps(x + i));
  if (i < n) {
    const __m256i mk = pt2n_mask((int)(n - i));
    m1 = _mm256_max_ps(m1, _mm256_blendv_ps(ninf, _mm256_maskload_ps(x + i, mk), _mm256_castsi256_ps(mk)));
  }
  const __m256 vm = _mm256_set1_ps(q8_smq_hmax(_mm256_max_ps(_mm256_max_ps(m0, m1), _mm256_max_ps(m2, m3))));
  /* e = exp(x - max) into eb (lanes past n: e = e_min stand-in +inf for the min, 0 for the sum and max) */
  __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps(), lo0 = pinf, lo1 = pinf, hi0 = _mm256_setzero_ps();
  i = 0;
  for (; i + 16 <= n; i += 16) {
    const __m256 e0 = Q8_SMQ_EXP(_mm256_sub_ps(_mm256_loadu_ps(x + i), vm));
    const __m256 e1 = Q8_SMQ_EXP(_mm256_sub_ps(_mm256_loadu_ps(x + i + 8), vm));
    _mm256_store_ps(eb + i, e0), _mm256_store_ps(eb + i + 8, e1);
    s0 = _mm256_add_ps(s0, e0), s1 = _mm256_add_ps(s1, e1);
    lo0 = _mm256_min_ps(lo0, e0), lo1 = _mm256_min_ps(lo1, e1);
    hi0 = _mm256_max_ps(hi0, _mm256_max_ps(e0, e1));
  }
  for (; i < n; i += 8) {
    const __m256i mk = pt2n_mask((int)PT2N_MIN(8, n - i));
    const __m256 e = Q8_SMQ_EXP(_mm256_sub_ps(_mm256_maskload_ps(x + i, mk), vm));
    const __m256 on = _mm256_castsi256_ps(mk);
    _mm256_store_ps(eb + i, _mm256_and_ps(e, on));
    s0 = _mm256_add_ps(s0, _mm256_and_ps(e, on));
    lo0 = _mm256_min_ps(lo0, _mm256_blendv_ps(pinf, e, on));
    hi0 = _mm256_max_ps(hi0, _mm256_and_ps(e, on));
  }
  const float sum = q8_smq_hsum(_mm256_add_ps(s0, s1)), emin = q8_smq_hmin(_mm256_min_ps(lo0, lo1)), emax = q8_smq_hmax(hi0);
  const float rng = emax - emin;
  if (!(rng > 0.0f) || !(sum > 0.0f)) { /* constant row (or degenerate input): codes 0, value L */
    memset(u, 0, (size_t)s->Kp);
    Lo[r] = s->alpha * (sum > 0.0f ? emin / sum : 0.0f);
    Do[r] = 1.0f;
    return;
  }
  const __m256 vo = _mm256_set1_ps(emin), vsc = _mm256_set1_ps(255.0f / rng);
  i = 0;
  for (; i + 32 <= n; i += 32)
    q8_store_u8x32(u + i, _mm256_load_ps(eb + i), _mm256_load_ps(eb + i + 8), _mm256_load_ps(eb + i + 16),
                   _mm256_load_ps(eb + i + 24), vo, vsc);
  for (; i + 8 <= n; i += 8) _mm_storel_epi64((__m128i *)(u + i), q8_u8x8(_mm256_load_ps(eb + i), vo, vsc));
  for (; i < n; i++) {
    const long q = lrintf((eb[i] - emin) * (255.0f / rng));
    u[i] = (uint8_t)(q < 0 ? 0 : (q > 255 ? 255 : q));
  }
  for (; i < s->Kp; i++) u[i] = 0;
  const float inv = 1.0f / sum;
  Lo[r] = s->alpha * emin * inv;
  Do[r] = s->alpha * rng * inv * (1.0f / 255.0f);
}

static void q8_smq_task(void *ctx, long task) {
  const q8_smq_t *s = (const q8_smq_t *)ctx;
  _Alignas(32) float eb[Q8_SMQ_MAXN + 8];
  float *L = (float *)(s->out + q8_smq_grid_off(s->rows, s->Kp)), *D = L + s->rows;
  const long r0 = task * s->rpt, r1 = PT2N_MIN(s->rows, r0 + s->rpt);
  for (long r = r0; r < r1; r++) q8_smq_row(s, r, eb, L, D);
}

static void q8_smq(q8_smq_t *s) {
  const long nt = pt2n_ntasks(s->rows, PT2N_MAX(1, 60000 / PT2N_MAX(1, s->n * 4)), 4);
  s->rpt = PT2N_CDIV(s->rows, nt);
  pt2n_parallel(q8_smq_task, s, PT2N_CDIV(s->rows, s->rpt));
}

/* ------------------------------------------------------------------------- dynamic int8 GEMM (attention) */
/* C[b][m][n] = alpha sum_k R[b][m][k] W[b][k][n] for two fp32 activation operands (the attention matmuls), on
 * the u8 x s8 VNNI microkernel.
 * Row operand: a per-row floor-pinned u8 grid R ~ L_m + D_m U with L_m = min_k R, D_m = (max_k R - L_m) / 255,
 * U = rne((R - L_m) / D_m) in [0, 255]. Column operand: a per-column symmetric s8 grid W ~ E_n V with
 * E_n = max_k |W| / 127, V = rne(W / E_n) in [-127, 127]. Exactly
 *   sum_k (L_m + D_m U_k)(E_n V_k) = E_n (L_m colsum_n + D_m sum_k U_k V_k),
 * so C = alpha E_n (D_m acc + L_m colsum_n) with acc = sum_k U_k V_k from vpdpbusd: the only errors are the two
 * roundings to the grids (|R - L - D U| <= D/2, |W - E V| <= E/2) and the fp32 epilogue.
 * The code generator picks the orientation (which operand is R): nonnegative softmax rows get the u8 grid.
 * Q8_DGEMM_RENORM: rescale each row by sum_k R / sum_k (L + D U) (exact sums known at quantization time).
 * Scratch: panels [batch][npn][K4][16][4] s8 (64-byte aligned), column scales and scale * colsum
 * [batch][npn * 16] x 2, row codes [batch][M][Kp] u8, row floor and step (alpha folded in) [batch][M] x 2. */
typedef struct {
  long M, N, K, batch;
  float alpha;
  const float *R;
  long r_bs, r_ms, r_ks;
  const float *W;
  long w_bs, w_ks, w_ns;
  float *C;
  long c_bs, c_ms, c_ns; /* c_ns == 1 (row-major tile store) or c_ms == 1 (transposed store) */
  uint8_t *scratch;
  const uint8_t *rq_ext; /* non-NULL: row codes and grids already written by q8_smq (layout there) */
  /* derived */
  long Kp, K4, npn, mt, ntq, ntg, tpt, rblk;
  int8_t *wq;
  float *we, *wc;
  uint8_t *rq;
  float *rl, *rd;
} q8_dgemm_t;

/* store grid (alpha and the optional renorm folded in) for row (b, m) given its min, max and code sum */
PT2N_INLINE void q8_dgemm_rowgrid(const q8_dgemm_t *g, long b, long m, float mn, float D, long sumu) {
  float s = 1.0f;
#ifdef Q8_DGEMM_RENORM
  {
    const float *r = g->R + b * g->r_bs + m * g->r_ms;
    double tr = 0.0;
    for (long j = 0; j < g->K; j++) tr += r[j * g->r_ks];
    const double tq = (double)mn * (double)g->K + (double)D * (double)sumu;
    if (tq > 0.0 && tr > 0.0) s = (float)(tr / tq);
  }
#else
  (void)sumu;
#endif
  g->rl[b * g->M + m] = g->alpha * s * mn;
  g->rd[b * g->M + m] = g->alpha * s * D;
}

PT2N_INLINE float q8_dgemm_step(float mn, float mx) {
  const float D = (mx - mn) * (1.0f / 255.0f);
  return D > 0.0f ? D : 1.0f; /* constant row: every code 0, value L exactly */
}

/* one row with unit k stride */
static void q8_dgemm_row(const q8_dgemm_t *g, long b, long m) {
  const float *r = g->R + b * g->r_bs + m * g->r_ms;
  uint8_t *u = g->rq + (b * g->M + m) * g->Kp;
  const long K = g->K;
  __m256 vmn = _mm256_set1_ps(INFINITY), vmx = _mm256_set1_ps(-INFINITY);
  __m256 vmn1 = vmn, vmx1 = vmx;
  long k = 0;
  for (; k + 16 <= K; k += 16) { /* two chains: min/max latency, not throughput, bounds this loop */
    const __m256 v = _mm256_loadu_ps(r + k), w = _mm256_loadu_ps(r + k + 8);
    vmn = _mm256_min_ps(vmn, v), vmx = _mm256_max_ps(vmx, v);
    vmn1 = _mm256_min_ps(vmn1, w), vmx1 = _mm256_max_ps(vmx1, w);
  }
  vmn = _mm256_min_ps(vmn, vmn1), vmx = _mm256_max_ps(vmx, vmx1);
  for (; k + 8 <= K; k += 8) {
    const __m256 v = _mm256_loadu_ps(r + k);
    vmn = _mm256_min_ps(vmn, v), vmx = _mm256_max_ps(vmx, v);
  }
  if (k < K) {
    const __m256i mk = pt2n_mask((int)(K - k));
    const __m256 v = _mm256_maskload_ps(r + k, mk);
    vmn = _mm256_min_ps(vmn, _mm256_blendv_ps(_mm256_set1_ps(INFINITY), v, _mm256_castsi256_ps(mk)));
    vmx = _mm256_max_ps(vmx, _mm256_blendv_ps(_mm256_set1_ps(-INFINITY), v, _mm256_castsi256_ps(mk)));
  }
  _Alignas(32) float t0[8], t1[8];
  _mm256_store_ps(t0, vmn), _mm256_store_ps(t1, vmx);
  float mn = t0[0], mx = t1[0];
  for (int i = 1; i < 8; i++) mn = fminf(mn, t0[i]), mx = fmaxf(mx, t1[i]);
  const float D = q8_dgemm_step(mn, mx);
  const __m256 vi = _mm256_set1_ps(1.0f / D), vm = _mm256_set1_ps(mn);
  __m256i su = _mm256_setzero_si256();
  for (k = 0; k < g->Kp; k += 8) {
    __m256 v;
    if (k + 8 <= K)
      v = _mm256_loadu_ps(r + k);
    else /* tail: lanes past K load the floor, i.e. code 0 */
      v = _mm256_blendv_ps(vm, _mm256_maskload_ps(r + k, pt2n_mask((int)PT2N_MAX(0, K - k))),
                           _mm256_castsi256_ps(pt2n_mask((int)PT2N_MAX(0, K - k))));
    const __m256i q = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_sub_ps(v, vm), vi));
    su = _mm256_add_epi32(su, q);
    const __m128i w = _mm_packs_epi32(_mm256_castsi256_si128(q), _mm256_extracti128_si256(q, 1));
    const __m128i bb = _mm_packus_epi16(w, w);
    if (k + 8 <= g->Kp)
      _mm_storel_epi64((__m128i *)(u + k), bb);
    else
      memcpy(u + k, &bb, 4); /* Kp % 8 == 4 */
  }
  _Alignas(32) int32_t ts[8];
  _mm256_store_si256((__m256i *)ts, su);
  long sumu = 0;
  for (int i = 0; i < 8; i++) sumu += ts[i];
  q8_dgemm_rowgrid(g, b, m, mn, D, sumu);
}

/* 8 rows with unit row stride (k strided): vectorized across rows */
static void q8_dgemm_rows8(const q8_dgemm_t *g, long b, long m0) {
  const float *r = g->R + b * g->r_bs + m0;
  const long K = g->K, ks = g->r_ks;
  __m256 vmn = _mm256_set1_ps(INFINITY), vmx = _mm256_set1_ps(-INFINITY);
  for (long k = 0; k < K; k++) {
    const __m256 v = _mm256_loadu_ps(r + k * ks);
    vmn = _mm256_min_ps(vmn, v), vmx = _mm256_max_ps(vmx, v);
  }
  _Alignas(32) float mn[8], mx[8], D[8];
  _mm256_store_ps(mn, vmn), _mm256_store_ps(mx, vmx);
  for (int i = 0; i < 8; i++) D[i] = q8_dgemm_step(mn[i], mx[i]);
  const __m256 vi = _mm256_div_ps(_mm256_set1_ps(1.0f), _mm256_load_ps(D));
  __m256i su = _mm256_setzero_si256();
  uint8_t *u = g->rq + (b * g->M + m0) * g->Kp;
  for (long k = 0; k < K; k++) {
    const __m256i q = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(r + k * ks), vmn), vi));
    su = _mm256_add_epi32(su, q);
    _Alignas(32) int32_t t[8];
    _mm256_store_si256((__m256i *)t, q);
    for (int i = 0; i < 8; i++) u[i * g->Kp + k] = (uint8_t)(t[i] < 0 ? 0 : (t[i] > 255 ? 255 : t[i]));
  }
  for (int i = 0; i < 8; i++)
    for (long k = K; k < g->Kp; k++) u[i * g->Kp + k] = 0;
  _Alignas(32) int32_t ts[8];
  _mm256_store_si256((__m256i *)ts, su);
  for (int i = 0; i < 8; i++) q8_dgemm_rowgrid(g, b, m0 + i, mn[i], D[i], ts[i]);
}

/* one row, any strides (scalar) */
static void q8_dgemm_row_any(const q8_dgemm_t *g, long b, long m) {
  const float *r = g->R + b * g->r_bs + m * g->r_ms;
  uint8_t *u = g->rq + (b * g->M + m) * g->Kp;
  const long K = g->K, ks = g->r_ks;
  float mn = INFINITY, mx = -INFINITY;
  for (long k = 0; k < K; k++) mn = fminf(mn, r[k * ks]), mx = fmaxf(mx, r[k * ks]);
  const float D = q8_dgemm_step(mn, mx), inv = 1.0f / D;
  long sumu = 0;
  for (long k = 0; k < K; k++) {
    long q = lrintf((r[k * ks] - mn) * inv);
    q = q < 0 ? 0 : (q > 255 ? 255 : q);
    u[k] = (uint8_t)q, sumu += q;
  }
  for (long k = K; k < g->Kp; k++) u[k] = 0;
  q8_dgemm_rowgrid(g, b, m, mn, D, sumu);
}

/* per-column scales of one 16-column panel (e[j] = max |W| / 127, 1 for an all-zero or missing column) */
static void q8_dgemm_colscale(const q8_dgemm_t *g, const float *w, long nc, float *e) {
  const long K = g->K;
  for (int j = 0; j < 16; j++) e[j] = 0.0f;
  const __m256 sm = _mm256_set1_ps(-0.0f);
  if (g->w_ns == 1) {
    const __m256i m0 = pt2n_mask((int)PT2N_MIN(8, nc)), m1 = pt2n_mask((int)PT2N_MAX(0, nc - 8));
    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
    for (long k = 0; k < K; k++) {
      a0 = _mm256_max_ps(a0, _mm256_andnot_ps(sm, _mm256_maskload_ps(w + k * g->w_ks, m0)));
      a1 = _mm256_max_ps(a1, _mm256_andnot_ps(sm, _mm256_maskload_ps(w + k * g->w_ks + 8, m1)));
    }
    _mm256_storeu_ps(e, a0), _mm256_storeu_ps(e + 8, a1);
  } else if (g->w_ks == 1) {
    for (long j = 0; j < nc; j++) {
      const float *c = w + j * g->w_ns;
      __m256 a = _mm256_setzero_ps();
      long k = 0;
      for (; k + 8 <= K; k += 8) a = _mm256_max_ps(a, _mm256_andnot_ps(sm, _mm256_loadu_ps(c + k)));
      _Alignas(32) float t[8];
      _mm256_store_ps(t, a);
      float x = 0.0f;
      for (int i = 0; i < 8; i++) x = fmaxf(x, t[i]);
      for (; k < K; k++) x = fmaxf(x, fabsf(c[k]));
      e[j] = x;
    }
  } else {
    for (long j = 0; j < nc; j++)
      for (long k = 0; k < K; k++) e[j] = fmaxf(e[j], fabsf(w[k * g->w_ks + j * g->w_ns]));
  }
  for (int j = 0; j < 16; j++) e[j] = e[j] > 0.0f ? e[j] * (1.0f / 127.0f) : 1.0f;
}

/* 4 rows of 16 s8 codes (k = 4 k4 + t, columns j) -> the [16][4] interleave of one k4 step */
PT2N_INLINE void q8_dgemm_il4(int8_t *dst, __m128i r0, __m128i r1, __m128i r2, __m128i r3) {
  const __m128i t0 = _mm_unpacklo_epi8(r0, r1), t1 = _mm_unpackhi_epi8(r0, r1);
  const __m128i t2 = _mm_unpacklo_epi8(r2, r3), t3 = _mm_unpackhi_epi8(r2, r3);
  _mm_store_si128((__m128i *)dst, _mm_unpacklo_epi16(t0, t2));
  _mm_store_si128((__m128i *)(dst + 16), _mm_unpackhi_epi16(t0, t2));
  _mm_store_si128((__m128i *)(dst + 32), _mm_unpacklo_epi16(t1, t3));
  _mm_store_si128((__m128i *)(dst + 48), _mm_unpackhi_epi16(t1, t3));
}

/* 16 lanes of fp32 -> 16 s8 codes (saturated to [-128, 127]; |x| <= 127.5 by construction) */
PT2N_INLINE __m128i q8_dgemm_s8x16(__m256 x0, __m256 x1, __m256 i0, __m256 i1) {
  const __m256i q0 = _mm256_cvtps_epi32(_mm256_mul_ps(x0, i0)), q1 = _mm256_cvtps_epi32(_mm256_mul_ps(x1, i1));
  const __m256i w = _mm256_packs_epi32(q0, q1); /* lanes: q0[0..3] q1[0..3] | q0[4..7] q1[4..7] */
  const __m128i lo = _mm256_castsi256_si128(w), hi = _mm256_extracti128_si256(w, 1);
  const __m128i b = _mm_packs_epi16(lo, hi); /* q0[0..3] q1[0..3] q0[4..7] q1[4..7] */
  return _mm_shuffle_epi32(b, _MM_SHUFFLE(3, 1, 2, 0));
}

/* one 16-column panel: codes in [K4][16][4] order, per-column scales and scale * column sums */
static void q8_dgemm_panel(const q8_dgemm_t *g, long b, long p) {
  const long K = g->K, Kp = g->Kp, n0 = p * 16, nc = PT2N_MIN(16, g->N - n0);
  const float *w = g->W + b * g->w_bs + n0 * g->w_ns;
  _Alignas(32) float e[16], inv[16];
  q8_dgemm_colscale(g, w, nc, e);
  for (int j = 0; j < 16; j++) inv[j] = 1.0f / e[j];
  int8_t *dst = g->wq + (b * g->npn + p) * Kp * 16;
  __m256i cs0 = _mm256_setzero_si256(), cs1 = _mm256_setzero_si256();
  if (g->w_ns == 1) {
    const __m256 i0 = _mm256_load_ps(inv), i1 = _mm256_load_ps(inv + 8);
    const __m256i m0 = pt2n_mask((int)PT2N_MIN(8, nc)), m1 = pt2n_mask((int)PT2N_MAX(0, nc - 8));
    for (long k4 = 0; k4 < Kp / 4; k4++) {
      __m128i r[4];
      for (int t = 0; t < 4; t++) {
        const long k = k4 * 4 + t;
        if (k < K) {
          const float *wr = w + k * g->w_ks;
          r[t] = q8_dgemm_s8x16(_mm256_maskload_ps(wr, m0), _mm256_maskload_ps(wr + 8, m1), i0, i1);
        } else {
          r[t] = _mm_setzero_si128();
        }
        cs0 = _mm256_add_epi32(cs0, _mm256_cvtepi8_epi32(r[t]));
        cs1 = _mm256_add_epi32(cs1, _mm256_cvtepi8_epi32(_mm_srli_si128(r[t], 8)));
      }
      q8_dgemm_il4(dst + k4 * 64, r[0], r[1], r[2], r[3]);
    }
  } else if (g->w_ks == 1 && Kp <= 1024) {
    /* columns contiguous over k: quantize each column 8 k at a time into a [16][Kp] buffer, then transpose
     * 4-byte groups (dst[k4][j] = col[j][4 k4 .. 4 k4 + 3]) with 4 x 4 word transposes */
    _Alignas(64) int8_t col[16 * 1024];
    int32_t csj[16];
    for (int j = 0; j < 16; j++) {
      int8_t *cj = col + j * Kp;
      if (j >= nc) {
        memset(cj, 0, (size_t)Kp);
        csj[j] = 0;
        continue;
      }
      const float *c = w + j * g->w_ns;
      const __m256 vi = _mm256_set1_ps(inv[j]);
      __m256i s = _mm256_setzero_si256();
      for (long k = 0; k < Kp; k += 8) {
        __m256 v;
        if (k + 8 <= K)
          v = _mm256_loadu_ps(c + k);
        else /* lanes past K are zero: code 0 */
          v = _mm256_maskload_ps(c + k, pt2n_mask((int)PT2N_MAX(0, PT2N_MIN(8, K - k))));
        const __m256i q = _mm256_cvtps_epi32(_mm256_mul_ps(v, vi));
        s = _mm256_add_epi32(s, q);
        const __m128i h = _mm_packs_epi32(_mm256_castsi256_si128(q), _mm256_extracti128_si256(q, 1));
        const __m128i b8 = _mm_packs_epi16(h, h);
        if (k + 8 <= Kp)
          _mm_storel_epi64((__m128i *)(cj + k), b8);
        else
          memcpy(cj + k, &b8, 4); /* Kp % 8 == 4 */
      }
      __m128i s4 = _mm_add_epi32(_mm256_castsi256_si128(s), _mm256_extracti128_si256(s, 1));
      s4 = _mm_add_epi32(s4, _mm_shuffle_epi32(s4, _MM_SHUFFLE(1, 0, 3, 2)));
      s4 = _mm_add_epi32(s4, _mm_shuffle_epi32(s4, _MM_SHUFFLE(2, 3, 0, 1)));
      csj[j] = _mm_cvtsi128_si32(s4);
    }
    long k4 = 0;
    for (; k4 + 4 <= Kp / 4; k4 += 4)
      for (int q = 0; q < 4; q++) {
        const __m128i r0 = _mm_loadu_si128((const __m128i *)(col + (4 * q + 0) * Kp + 4 * k4));
        const __m128i r1 = _mm_loadu_si128((const __m128i *)(col + (4 * q + 1) * Kp + 4 * k4));
        const __m128i r2 = _mm_loadu_si128((const __m128i *)(col + (4 * q + 2) * Kp + 4 * k4));
        const __m128i r3 = _mm_loadu_si128((const __m128i *)(col + (4 * q + 3) * Kp + 4 * k4));
        const __m128i t0 = _mm_unpacklo_epi32(r0, r1), t1 = _mm_unpacklo_epi32(r2, r3);
        const __m128i t2 = _mm_unpackhi_epi32(r0, r1), t3 = _mm_unpackhi_epi32(r2, r3);
        _mm_store_si128((__m128i *)(dst + (k4 + 0) * 64 + 16 * q), _mm_unpacklo_epi64(t0, t1));
        _mm_store_si128((__m128i *)(dst + (k4 + 1) * 64 + 16 * q), _mm_unpackhi_epi64(t0, t1));
        _mm_store_si128((__m128i *)(dst + (k4 + 2) * 64 + 16 * q), _mm_unpacklo_epi64(t2, t3));
        _mm_store_si128((__m128i *)(dst + (k4 + 3) * 64 + 16 * q), _mm_unpackhi_epi64(t2, t3));
      }
    for (; k4 < Kp / 4; k4++)
      for (int j = 0; j < 16; j++) memcpy(dst + k4 * 64 + j * 4, col + j * Kp + k4 * 4, 4);
    cs0 = _mm256_loadu_si256((const __m256i *)csj), cs1 = _mm256_loadu_si256((const __m256i *)(csj + 8));
  } else {
    /* generic strides: quantize column by column into a [16][Kp] buffer, then
     * interleave 4-byte groups: dst[k4][j] = col[j][4 k4 .. 4 k4 + 3] */
    int8_t col[16 * 1024];
    int8_t *cb = Kp <= 1024 ? col : NULL;
    int32_t csj[16] = {0};
    for (int j = 0; j < 16; j++) {
      for (long k = 0; k < Kp; k++) {
        int v = 0;
        if (j < nc && k < K) {
          const long r = lrintf(w[k * g->w_ks + j * g->w_ns] * inv[j]);
          v = (int)(r < -127 ? -127 : (r > 127 ? 127 : r));
        }
        csj[j] += v;
        if (cb)
          cb[j * Kp + k] = (int8_t)v;
        else
          dst[(k / 4) * 64 + j * 4 + (k & 3)] = (int8_t)v;
      }
    }
    if (cb)
      for (long k4 = 0; k4 < Kp / 4; k4++)
        for (int j = 0; j < 16; j++) memcpy(dst + k4 * 64 + j * 4, cb + j * Kp + k4 * 4, 4);
    cs0 = _mm256_loadu_si256((const __m256i *)csj), cs1 = _mm256_loadu_si256((const __m256i *)(csj + 8));
  }
  float *we = g->we + (b * g->npn + p) * 16, *wc = g->wc + (b * g->npn + p) * 16;
  const __m256 e0 = _mm256_load_ps(e), e1 = _mm256_load_ps(e + 8);
  _mm256_storeu_ps(we, e0), _mm256_storeu_ps(we + 8, e1);
  _mm256_storeu_ps(wc, _mm256_mul_ps(e0, _mm256_cvtepi32_ps(cs0)));
  _mm256_storeu_ps(wc + 8, _mm256_mul_ps(e1, _mm256_cvtepi32_ps(cs1)));
}

static void q8_dgemm_qtask(void *ctx, long task) {
  const q8_dgemm_t *g = (const q8_dgemm_t *)ctx;
  const long blocks = g->rq_ext ? 0 : g->batch * g->rblk, pans = g->batch * g->npn;
  const long r0 = task * blocks / g->ntq, r1 = (task + 1) * blocks / g->ntq;
  for (long i = r0; i < r1; i++) {
    const long b = i / g->rblk, blk = i % g->rblk;
    if (g->r_ks == 1) {
      q8_dgemm_row(g, b, blk);
    } else if (g->r_ms == 1) {
      if (blk * 8 + 8 <= g->M)
        q8_dgemm_rows8(g, b, blk * 8);
      else
        for (long m = blk * 8; m < g->M; m++) q8_dgemm_row_any(g, b, m);
    } else {
      q8_dgemm_row_any(g, b, blk);
    }
  }
  for (long i = task; i < pans; i += g->ntq) q8_dgemm_panel(g, i / g->npn, i % g->npn);
}

static void q8_dgemm_gtask(void *ctx, long task) {
  const q8_dgemm_t *g = (const q8_dgemm_t *)ctx;
  const long tiles = g->batch * g->npn * g->mt;
  long t0, t1;
  if (g->tpt) t0 = task * g->tpt, t1 = PT2N_MIN(tiles, t0 + g->tpt);
  else q8_share(0, tiles, task, g->ntg, &t0, &t1); /* equal shares (tpt = 0, q8_tbal_on) */
  for (long t = t0; t < t1; t++) {
    const long mtile = t % g->mt, bp = t / g->mt, p = bp % g->npn, b = bp / g->npn;
    const long m0 = mtile * 6, nr = PT2N_MIN(6, g->M - m0), n0 = p * 16, nc = PT2N_MIN(16, g->N - n0);
    const uint8_t *ind[6];
    for (int i = 0; i < 6; i++) ind[i] = g->rq + (b * g->M + m0 + (i < nr ? i : 0)) * g->Kp;
    __m256i acc[12];
    q8_ukr_6x16(1, g->Kp, ind, g->wq + (b * g->npn + p) * g->Kp * 16, acc);
    const float *we = g->we + (b * g->npn + p) * 16, *wc = g->wc + (b * g->npn + p) * 16;
    const __m256 e0 = _mm256_loadu_ps(we), e1 = _mm256_loadu_ps(we + 8);
    const __m256 c0 = _mm256_loadu_ps(wc), c1 = _mm256_loadu_ps(wc + 8);
    float *cb = g->C + b * g->c_bs;
    _Alignas(32) float tile[6][16];
    for (int i = 0; i < nr; i++) {
      const float d = g->rd[b * g->M + m0 + i], l = g->rl[b * g->M + m0 + i];
      const __m256 vd = _mm256_set1_ps(d), vl = _mm256_set1_ps(l);
      const __m256 y0 = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(acc[2 * i]), e0), vd, _mm256_mul_ps(vl, c0));
      const __m256 y1 =
          _mm256_fmadd_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(acc[2 * i + 1]), e1), vd, _mm256_mul_ps(vl, c1));
      if (g->c_ns == 1) {
        pt2n_store16(cb + (m0 + i) * g->c_ms + n0, y0, y1, (int)nc);
      } else {
        _mm256_store_ps(tile[i], y0), _mm256_store_ps(tile[i] + 8, y1);
      }
    }
    if (g->c_ns != 1) /* transposed store: column j of the tile is nr contiguous floats at C[n0 + j][m0] */
      for (long j = 0; j < nc; j++)
        for (long i = 0; i < nr; i++) cb[(n0 + j) * g->c_ns + (m0 + i) * g->c_ms] = tile[i][j];
  }
}

static void q8_dgemm(q8_dgemm_t *g) {
  g->Kp = (g->K + 3) & ~3L, g->K4 = g->Kp / 4, g->npn = PT2N_CDIV(g->N, 16), g->mt = PT2N_CDIV(g->M, 6);
  g->rblk = (g->r_ks != 1 && g->r_ms == 1) ? PT2N_CDIV(g->M, 8) : g->M;
  uint8_t *s = (uint8_t *)(((uintptr_t)g->scratch + 63) & ~(uintptr_t)63);
  g->wq = (int8_t *)s, s += (size_t)g->batch * g->npn * g->Kp * 16;
  g->we = (float *)s, s += (size_t)g->batch * g->npn * 16 * 4;
  g->wc = (float *)s, s += (size_t)g->batch * g->npn * 16 * 4;
  g->rq = s, s += (size_t)g->batch * g->M * g->Kp;
  s = (uint8_t *)(((uintptr_t)s + 3) & ~(uintptr_t)3);
  g->rl = (float *)s, s += (size_t)g->batch * g->M * 4;
  g->rd = (float *)s;
  if (g->rq_ext) {
    g->rq = (uint8_t *)g->rq_ext;
    g->rl = (float *)(g->rq_ext + q8_smq_grid_off(g->batch * g->M, g->Kp));
    g->rd = g->rl + g->batch * g->M;
  }
  const long T = pt2n_pool.nthreads;
  const long qwork = PT2N_MAX(g->rq_ext ? 0 : g->batch * g->rblk, g->batch * g->npn);
  g->ntq = T > 1 ? PT2N_MAX(1, PT2N_MIN(T * 2, qwork)) : 1;
  pt2n_parallel(q8_dgemm_qtask, g, g->ntq);
  const long tiles = g->batch * g->npn * g->mt;
  const long long macs_per_tile = 6LL * 16 * g->Kp;
  long want = T > 1 ? T * Q8_TPT_MULT : 1;
  const long long max_by_work = PT2N_MAX(1LL, (long long)tiles * macs_per_tile / 100000);
  if (want > max_by_work) want = (long)max_by_work;
  if (want > tiles) want = tiles;
  if (q8_tbal_on(T)) g->ntg = q8_bal_count(want, T, tiles), g->tpt = 0;
  else g->tpt = PT2N_CDIV(tiles, want), g->ntg = PT2N_CDIV(tiles, g->tpt);
  pt2n_parallel(q8_dgemm_gtask, g, g->ntg);
}

#endif /* Q8_KERNELS_H */
