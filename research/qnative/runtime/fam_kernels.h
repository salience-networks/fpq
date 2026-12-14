/* fp32 kernels added for the model-family study (2026-12-13): ops the YOLO26 networks never needed.
 * Included by the generated source only when a model uses one of them (codegen.CodeGen.fam_used), so the
 * YOLO26 builds are unchanged. Every kernel reproduces the PyTorch CPU kernel's arithmetic order where that
 * order is documented in the comment, so the fp32 engine can be checked against PyTorch closely. */
#ifndef FAM_KERNELS_H
#define FAM_KERNELS_H

/* ============================================================================ average pool 2d (NHWC)
 * PyTorch semantics (aten/src/ATen/native/cpu/AvgPoolKernel.cpp): window [hs, he) x [ws, we) clipped to the
 * padded input for the pool size, then to the input for the sum; divisor = divisor_override, else the padded
 * pool size (count_include_pad) or the number of input pixels; sum in fp32 over (ih, iw) in row-major order,
 * then one division. */
typedef struct {
  const float *x;
  long xn, xh, xw;
  int N, IH, IW, C;
  float *y;
  long yn, yh, yw;
  int OH, OW, KH, KW, SH, SW, PH, PW;
  int cip, divov;
  long rows_per_task, ntr;
} fam_avgpool_t;

static void fam_avgpool_task(void *ctx, long task) {
  const fam_avgpool_t *p = (const fam_avgpool_t *)ctx;
  const long n = task / p->ntr, rt = task % p->ntr;
  const long oh0 = rt * p->rows_per_task, oh1 = PT2N_MIN(p->OH, oh0 + p->rows_per_task);
  for (long oh = oh0; oh < oh1; oh++) {
    for (long ow = 0; ow < p->OW; ow++) {
      long hs = oh * p->SH - p->PH, ws = ow * p->SW - p->PW;
      long he = PT2N_MIN(hs + p->KH, (long)p->IH + p->PH), we = PT2N_MIN(ws + p->KW, (long)p->IW + p->PW);
      const long pool = (he - hs) * (we - ws);
      hs = PT2N_MAX(hs, 0), ws = PT2N_MAX(ws, 0), he = PT2N_MIN(he, (long)p->IH), we = PT2N_MIN(we, (long)p->IW);
      const long cnt = (he - hs) * (we - ws);
      const float div = (float)(p->divov ? p->divov : (p->cip ? pool : cnt));
      const __m256 vd = _mm256_set1_ps(div);
      float *yp = p->y + n * p->yn + oh * p->yh + ow * p->yw;
      for (int c0 = 0; c0 < p->C; c0 += 8) {
        const int nr = PT2N_MIN(8, p->C - c0), full = nr == 8;
        const __m256i m = pt2n_mask(nr);
        __m256 s = _mm256_setzero_ps();
        for (long ih = hs; ih < he; ih++)
          for (long iw = ws; iw < we; iw++)
            s = _mm256_add_ps(s, pt2n_ldm(p->x + n * p->xn + ih * p->xh + iw * p->xw + c0, m, full));
        pt2n_stm(yp + c0, _mm256_div_ps(s, vd), m, full);
      }
    }
  }
}

static void fam_avgpool(fam_avgpool_t *p) {
  const long work_row = (long)p->OW * p->C * p->KH * p->KW;
  const long nt = pt2n_ntasks((long)p->OH, PT2N_MAX(1, 16384 / PT2N_MAX(1, work_row)), 4);
  p->rows_per_task = PT2N_CDIV(p->OH, nt);
  p->ntr = PT2N_CDIV(p->OH, p->rows_per_task);
  pt2n_parallel(fam_avgpool_task, p, (long)p->N * p->ntr);
}

/* ============================================================================ LayerNorm over the last dim
 * rows of K contiguous floats (row r at x + offset(r), offsets from up to 3 coalesced leading dims). Mean and
 * variance (two passes, biased) accumulated in double; then PyTorch's CPU affine order (layer_norm_kernel.cpp):
 * rstd = 1 / sqrt(var + eps), y = (x * rstd + (-rstd * mean)) * w + b, with separate multiplies and adds. */
typedef struct {
  const float *x;
  float *y;
  const float *w, *b;
  long K;
  float eps;
  long rows;
  int nd;
  long sz[3], xs[3], ys[3];
  long rows_per_task;
} fam_ln_t;

PT2N_INLINE double fam_hsum_pd(__m256d v) {
  __m128d s = _mm_add_pd(_mm256_castpd256_pd128(v), _mm256_extractf128_pd(v, 1));
  return _mm_cvtsd_f64(_mm_add_sd(s, _mm_unpackhi_pd(s, s)));
}

static void fam_ln_row(const float *x, float *y, const float *w, const float *b, long K, float eps) {
  __m256d s0 = _mm256_setzero_pd(), s1 = _mm256_setzero_pd();
  long k = 0;
  for (; k + 8 <= K; k += 8) {
    const __m256 v = _mm256_loadu_ps(x + k);
    s0 = _mm256_add_pd(s0, _mm256_cvtps_pd(_mm256_castps256_ps128(v)));
    s1 = _mm256_add_pd(s1, _mm256_cvtps_pd(_mm256_extractf128_ps(v, 1)));
  }
  double s = fam_hsum_pd(_mm256_add_pd(s0, s1));
  for (; k < K; k++) s += x[k];
  const double mean = s / (double)K;
  const __m256d mv = _mm256_set1_pd(mean);
  s0 = s1 = _mm256_setzero_pd();
  for (k = 0; k + 8 <= K; k += 8) {
    const __m256 v = _mm256_loadu_ps(x + k);
    const __m256d d0 = _mm256_sub_pd(_mm256_cvtps_pd(_mm256_castps256_ps128(v)), mv);
    const __m256d d1 = _mm256_sub_pd(_mm256_cvtps_pd(_mm256_extractf128_ps(v, 1)), mv);
    s0 = _mm256_fmadd_pd(d0, d0, s0);
    s1 = _mm256_fmadd_pd(d1, d1, s1);
  }
  double q = fam_hsum_pd(_mm256_add_pd(s0, s1));
  for (; k < K; k++) q += (x[k] - mean) * (x[k] - mean);
  const float var = (float)(q / (double)K);
  const float rstd = 1.0f / sqrtf(var + eps);
  const float bias = -rstd * (float)mean;
  const __m256 vr = _mm256_set1_ps(rstd), vb = _mm256_set1_ps(bias);
  for (k = 0; k + 8 <= K; k += 8) {
    const __m256 t = _mm256_add_ps(_mm256_mul_ps(_mm256_loadu_ps(x + k), vr), vb);
    _mm256_storeu_ps(y + k, _mm256_add_ps(_mm256_mul_ps(t, _mm256_loadu_ps(w + k)), _mm256_loadu_ps(b + k)));
  }
  for (; k < K; k++) y[k] = (x[k] * rstd + bias) * w[k] + b[k];
}

static void fam_ln_task(void *ctx, long task) {
  const fam_ln_t *p = (const fam_ln_t *)ctx;
  const long r0 = task * p->rows_per_task, r1 = PT2N_MIN(p->rows, r0 + p->rows_per_task);
  for (long r = r0; r < r1; r++) {
    long rem = r, xo = 0, yo = 0;
    for (int d = p->nd - 1; d >= 0; d--) {
      const long i = rem % p->sz[d];
      rem /= p->sz[d];
      xo += i * p->xs[d], yo += i * p->ys[d];
    }
    fam_ln_row(p->x + xo, p->y + yo, p->w, p->b, p->K, p->eps);
  }
}

static void fam_layernorm(fam_ln_t *p) {
  const long nt = pt2n_ntasks(p->rows, PT2N_MAX(1, 16384 / PT2N_MAX(1, p->K)), 4);
  p->rows_per_task = PT2N_CDIV(p->rows, nt);
  pt2n_parallel(fam_ln_task, p, PT2N_CDIV(p->rows, p->rows_per_task));
}

#endif /* FAM_KERNELS_H */
