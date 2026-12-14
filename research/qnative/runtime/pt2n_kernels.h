/* pt2native compute kernels (AVX2 + FMA). Included by pt2n_runtime.h. */
#ifndef PT2N_KERNELS_H
#define PT2N_KERNELS_H

/* ============================================================================ GEMM microkernel
 * C[6 x 16] = sum_s sum_k A_s[i][k] * W[s][k][0..15]
 *   ind: [ks][6] row pointers (row i of step s points at kc contiguous floats)
 *   w:   packed panel [ks][kc][16] (64-byte aligned)
 *   y:   6 output row pointers (NULL = skip row), r: 6 residual row pointers (or NULL array)
 * epilogue: v = alpha*acc + bias; [v += res if res_pre]; v = act(v); [v += res if !res_pre]
 * Always inlined so that `act`/`alpha` specialise at compile time and Win64 callee-saved
 * xmm6-15 are spilled once per task rather than once per tile.
 */
PT2N_INLINE void pt2n_ukr_6x16(long ks, long kc, const float *const *ind, const float *w, const float *bias,
                               float *const *y, const float *const *r, int nr, const int act, int res_pre,
                               const float alpha) {
  __m256 c00 = _mm256_setzero_ps(), c01 = _mm256_setzero_ps();
  __m256 c10 = _mm256_setzero_ps(), c11 = _mm256_setzero_ps();
  __m256 c20 = _mm256_setzero_ps(), c21 = _mm256_setzero_ps();
  __m256 c30 = _mm256_setzero_ps(), c31 = _mm256_setzero_ps();
  __m256 c40 = _mm256_setzero_ps(), c41 = _mm256_setzero_ps();
  __m256 c50 = _mm256_setzero_ps(), c51 = _mm256_setzero_ps();
  for (long s = 0; s < ks; s++, ind += 6) {
    const float *a0 = ind[0], *a1 = ind[1], *a2 = ind[2], *a3 = ind[3], *a4 = ind[4], *a5 = ind[5];
    for (long k = 0; k < kc; k++) {
      const __m256 b0 = _mm256_load_ps(w), b1 = _mm256_load_ps(w + 8);
      w += 16;
      __m256 a;
      a = _mm256_broadcast_ss(a0 + k);
      c00 = _mm256_fmadd_ps(a, b0, c00);
      c01 = _mm256_fmadd_ps(a, b1, c01);
      a = _mm256_broadcast_ss(a1 + k);
      c10 = _mm256_fmadd_ps(a, b0, c10);
      c11 = _mm256_fmadd_ps(a, b1, c11);
      a = _mm256_broadcast_ss(a2 + k);
      c20 = _mm256_fmadd_ps(a, b0, c20);
      c21 = _mm256_fmadd_ps(a, b1, c21);
      a = _mm256_broadcast_ss(a3 + k);
      c30 = _mm256_fmadd_ps(a, b0, c30);
      c31 = _mm256_fmadd_ps(a, b1, c31);
      a = _mm256_broadcast_ss(a4 + k);
      c40 = _mm256_fmadd_ps(a, b0, c40);
      c41 = _mm256_fmadd_ps(a, b1, c41);
      a = _mm256_broadcast_ss(a5 + k);
      c50 = _mm256_fmadd_ps(a, b0, c50);
      c51 = _mm256_fmadd_ps(a, b1, c51);
    }
  }
  __m256 bv0 = _mm256_setzero_ps(), bv1 = _mm256_setzero_ps();
  if (bias) {
    bv0 = _mm256_loadu_ps(bias);
    bv1 = _mm256_loadu_ps(bias + 8);
  }
  const __m256 av = _mm256_set1_ps(alpha);
#define PT2N_EPI_ROW(i)                                                                                              \
  if (y[i]) {                                                                                                         \
    __m256 v0 = c##i##0, v1 = c##i##1;                                                                                \
    if (alpha != 1.0f) {                                                                                              \
      v0 = _mm256_mul_ps(v0, av);                                                                                     \
      v1 = _mm256_mul_ps(v1, av);                                                                                     \
    }                                                                                                                 \
    v0 = _mm256_add_ps(v0, bv0);                                                                                      \
    v1 = _mm256_add_ps(v1, bv1);                                                                                      \
    __m256 r0 = _mm256_setzero_ps(), r1 = _mm256_setzero_ps();                                                        \
    if (r) pt2n_load16(r[i], &r0, &r1, nr);                                                                           \
    if (r && res_pre) {                                                                                               \
      v0 = _mm256_add_ps(v0, r0);                                                                                     \
      v1 = _mm256_add_ps(v1, r1);                                                                                     \
    }                                                                                                                 \
    v0 = pt2n_act_ps(v0, act);                                                                                        \
    v1 = pt2n_act_ps(v1, act);                                                                                        \
    if (r && !res_pre) {                                                                                              \
      v0 = _mm256_add_ps(v0, r0);                                                                                     \
      v1 = _mm256_add_ps(v1, r1);                                                                                     \
    }                                                                                                                 \
    pt2n_store16(y[i], v0, v1, nr);                                                                                   \
  }
  PT2N_EPI_ROW(0)
  PT2N_EPI_ROW(1)
  PT2N_EPI_ROW(2)
  PT2N_EPI_ROW(3)
  PT2N_EPI_ROW(4)
  PT2N_EPI_ROW(5)
#undef PT2N_EPI_ROW
}

/* Single-row variant (GEMV-shaped work: fully-connected layers, 1-pixel tail tiles): two accumulator pairs
 * over alternating k keep the FMA pipes busy without computing 5 dead rows. Same epilogue as above. */
PT2N_INLINE void pt2n_ukr_1x16(long ks, long kc, const float *const *ind, const float *w, const float *bias,
                               float *y, const float *r, int nr, const int act, int res_pre) {
  __m256 c0 = _mm256_setzero_ps(), c1 = _mm256_setzero_ps(), d0 = _mm256_setzero_ps(), d1 = _mm256_setzero_ps();
  for (long s = 0; s < ks; s++, ind += 6) {
    const float *a0 = ind[0];
    long k = 0;
    for (; k + 2 <= kc; k += 2, w += 32) {
      const __m256 a = _mm256_broadcast_ss(a0 + k), b = _mm256_broadcast_ss(a0 + k + 1);
      c0 = _mm256_fmadd_ps(a, _mm256_load_ps(w), c0);
      c1 = _mm256_fmadd_ps(a, _mm256_load_ps(w + 8), c1);
      d0 = _mm256_fmadd_ps(b, _mm256_load_ps(w + 16), d0);
      d1 = _mm256_fmadd_ps(b, _mm256_load_ps(w + 24), d1);
    }
    for (; k < kc; k++, w += 16) {
      const __m256 a = _mm256_broadcast_ss(a0 + k);
      c0 = _mm256_fmadd_ps(a, _mm256_load_ps(w), c0);
      c1 = _mm256_fmadd_ps(a, _mm256_load_ps(w + 8), c1);
    }
  }
  __m256 v0 = _mm256_add_ps(c0, d0), v1 = _mm256_add_ps(c1, d1);
  if (bias) {
    v0 = _mm256_add_ps(v0, _mm256_loadu_ps(bias));
    v1 = _mm256_add_ps(v1, _mm256_loadu_ps(bias + 8));
  }
  __m256 r0 = _mm256_setzero_ps(), r1 = _mm256_setzero_ps();
  if (r) pt2n_load16(r, &r0, &r1, nr);
  if (r && res_pre) {
    v0 = _mm256_add_ps(v0, r0);
    v1 = _mm256_add_ps(v1, r1);
  }
  v0 = pt2n_act_ps(v0, act);
  v1 = pt2n_act_ps(v1, act);
  if (r && !res_pre) {
    v0 = _mm256_add_ps(v0, r0);
    v1 = _mm256_add_ps(v1, r1);
  }
  pt2n_store16(y, v0, v1, nr);
}

/* ============================================================================ convolution (NHWC, groups=1)
 * x: channels-last input (channel stride 1); w: packed [ceil(OC/16)][KH*KW*IC][16]; b: [ceil(OC/16)*16]
 * Indirect GEMM. When the input's W stride equals IC (dense row) and a 6-pixel tile lies horizontally
 * inside the image, the KW*IC values of each kernel row are contiguous: the tile then runs with
 * ks = KH steps of kc = KW*IC ("merged-kw"), otherwise with ks = KH*KW steps of kc = IC.
 */
typedef struct {
  const float *x;
  long xn, xc, xh, xw;
  int N, IH, IW, IC;
  float *y;
  long yn, yh, yw;
  int OH, OW, OC;
  const float *r;
  long rn, rh, rw;
  const float *w, *b;
  int KH, KW, SH, SW, PH, PW, DH, DW;
  int act, res_pre;
  int G;            /* groups (0 or 1 = dense); IC/OC above are per group */
  long xg, yg, rg;  /* channel offset between consecutive groups in x / y / r */
  /* derived */
  long P, ptiles, npanels, K, tpt, ppt, ntp, ntn, NG;
} pt2n_conv_t;

#define PT2N_MAX_TPT 32

PT2N_INLINE void pt2n_conv_body(const pt2n_conv_t *c, long task, const int act) {
  const long per_img = c->ntp * c->ntn;
  const long ng = task / per_img, rem = task % per_img;
  const long G = c->NG / c->N, n = ng / G, g = ng % G;
  const long tp = rem / c->ntn, tn = rem % c->ntn;
  const long tile0 = tp * c->tpt, tile1 = PT2N_MIN(c->ptiles, tile0 + c->tpt);
  const long pn0 = tn * c->ppt, pn1 = PT2N_MIN(c->npanels, pn0 + c->ppt);
  const long nt = tile1 - tile0;
  const float *xb = c->x + n * c->xn + g * c->xg;
  float *yb = c->y + n * c->yn + g * c->yg;
  const float *rb = c->r ? c->r + n * c->rn + g * c->rg : NULL;
  const float *wg = c->w + g * c->npanels * c->K * 16;
  const float *bg = c->b + g * c->npanels * 16;
  const int KH = c->KH, KW = c->KW, IC = c->IC;
  const int ksf = KH * KW;
  const int can_merge = KW > 1 && c->DW == 1 && c->xw == IC;
  float *yrow[PT2N_MAX_TPT * 6];
  const float *rrow[PT2N_MAX_TPT * 6];
  int ks_t[PT2N_MAX_TPT];
  const float **ind = (const float **)__builtin_alloca(sizeof(const float *) * (size_t)(nt * ksf * 6));
  /* pixel coordinates advance incrementally: one division per task instead of two per pixel */
  long pc = tile0 * 6, ohc = pc / c->OW, owc = pc % c->OW;
  const long last_oh = (c->P - 1) / c->OW, last_ow = (c->P - 1) % c->OW;
  const int pointwise = ksf == 1 && c->PH == 0 && c->PW == 0;
  for (long t = 0; t < nt; t++) {
    long oh[6], ow[6];
    int merged = can_merge;
    for (int i = 0; i < 6; i++) {
      const int valid = pc < c->P;
      oh[i] = valid ? ohc : last_oh;
      ow[i] = valid ? owc : last_ow;
      pc++;
      if (++owc == c->OW) {
        owc = 0;
        ohc++;
      }
      yrow[t * 6 + i] = valid ? yb + oh[i] * c->yh + ow[i] * c->yw : NULL;
      rrow[t * 6 + i] = rb ? rb + oh[i] * c->rh + ow[i] * c->rw : NULL;
      const long iw0 = ow[i] * c->SW - c->PW;
      if (iw0 < 0 || iw0 + KW > c->IW) merged = 0;
    }
    const float **it = ind + t * ksf * 6;
    ks_t[t] = merged ? KH : ksf;
    if (pointwise) {
      for (int i = 0; i < 6; i++) it[i] = xb + oh[i] * c->SH * c->xh + ow[i] * c->SW * c->xw;
      continue;
    }
    for (int i = 0; i < 6; i++) {
      const long iw0 = ow[i] * c->SW - c->PW;
      for (int kh = 0; kh < KH; kh++) {
        const long ih = oh[i] * c->SH - c->PH + (long)kh * c->DH;
        const int hin = ih >= 0 && ih < c->IH;
        if (merged) {
          it[kh * 6 + i] = hin ? xb + ih * c->xh + iw0 * c->xw : pt2n_zeros;
        } else {
          for (int kw = 0; kw < KW; kw++) {
            const long iw = iw0 + (long)kw * c->DW;
            const int in = hin && iw >= 0 && iw < c->IW;
            it[(kh * KW + kw) * 6 + i] = in ? xb + ih * c->xh + iw * c->xw : pt2n_zeros;
          }
        }
      }
    }
  }
  for (long pn = pn0; pn < pn1; pn++) {
    const float *wp = wg + pn * c->K * 16;
    const float *bp = bg + pn * 16;
    const int nr = (int)PT2N_MIN(16, c->OC - pn * 16);
    for (long t = 0; t < nt; t++) {
      float *yy[6];
      const float *rr[6];
      for (int i = 0; i < 6; i++) {
        yy[i] = yrow[t * 6 + i] ? yrow[t * 6 + i] + pn * 16 : NULL;
        rr[i] = rb ? rrow[t * 6 + i] + pn * 16 : NULL;
      }
      const long ks = ks_t[t];
      const long kc = (ks == KH && KW > 1) ? (long)KW * IC : IC;
      if (yy[1] == NULL) /* only one valid pixel in this tile (valid pixels are a prefix) */
        pt2n_ukr_1x16(ks, kc, ind + t * ksf * 6, wp, bp, yy[0], rb ? rr[0] : NULL, nr, act, c->res_pre);
      else
        pt2n_ukr_6x16(ks, kc, ind + t * ksf * 6, wp, bp, yy, rb ? rr : NULL, nr, act, c->res_pre, 1.0f);
    }
  }
}

PT2N_ACT_TASKS(pt2n_conv_task, pt2n_conv_body, pt2n_conv_t)

/* Task decomposition: pick (pixel tiles, weight panels) per task minimising memory traffic
 * (each task streams ppt weight panels of K*16 floats and tpt*6 input rows of K floats) while
 * producing enough tasks for dynamic load balancing across (possibly heterogeneous) cores. */
static void pt2n_conv_plan(pt2n_conv_t *c, long T) {
  c->P = (long)c->OH * c->OW;
  c->ptiles = PT2N_CDIV(c->P, 6);
  c->npanels = PT2N_CDIV(c->OC, 16);
  c->K = (long)c->KH * c->KW * c->IC;
  c->NG = (long)c->N * (c->G > 1 ? c->G : 1);
  const long units = c->NG * c->ptiles * c->npanels;
  const long min_unit_flops = 2L * 6 * 16 * c->K;
  /* at least ~50k FMAs per task, ~4 tasks per thread when there is enough work */
  long want = T > 1 ? T * 4 : 1;
  /* 64-bit: `long` is 32-bit on Windows and units * min_unit_flops can exceed 2^31 on large layers */
  const long long max_by_work = PT2N_MAX(1LL, (long long)units * min_unit_flops / 100000);
  if (want > max_by_work) want = (long)max_by_work;
  if (want > units) want = units;
  double best = 1e300;
  long best_ppt = c->npanels, best_tpt = PT2N_MIN(PT2N_MAX_TPT, c->ptiles);
  for (long ppt = 1; ppt <= c->npanels; ppt++) {
    if (ppt > 1 && ppt * c->K * 64 > (256L << 10)) break; /* weights of a task stay L2-resident */
    const long ntn = PT2N_CDIV(c->npanels, ppt);
    long ntp = PT2N_MAX(1, PT2N_CDIV(want, ntn * c->NG));
    long tpt = PT2N_CDIV(c->ptiles, ntp);
    if (tpt > PT2N_MAX_TPT) tpt = PT2N_MAX_TPT;
    if (tpt < 1) tpt = 1;
    ntp = PT2N_CDIV(c->ptiles, tpt);
    const long ntasks = c->NG * ntp * ntn;
    if (ntasks < want && ppt > 1) continue;
    const double traffic = (double)ntasks * ((double)ppt * c->K * 16 + (double)tpt * 6 * c->K);
    /* mild penalty for imbalance: tasks that do not divide evenly over threads */
    const double rounds = T > 1 ? (double)PT2N_CDIV(ntasks, T) * T / (double)ntasks : 1.0;
    const double cost = traffic * (0.75 + 0.25 * rounds);
    if (cost < best) {
      best = cost;
      best_ppt = ppt;
      best_tpt = tpt;
    }
  }
  c->ppt = best_ppt;
  c->tpt = best_tpt;
  c->ntn = PT2N_CDIV(c->npanels, best_ppt);
  c->ntp = PT2N_CDIV(c->ptiles, best_tpt);
}

static void pt2n_conv(pt2n_conv_t *c) {
  pt2n_conv_plan(c, pt2n_pool.nthreads);
  pt2n_parallel(pt2n_conv_task_by_act[c->act], c, c->NG * c->ntp * c->ntn);
}

/* ============================================================================ depthwise conv (NHWC)
 * w: [KH*KW][Cp] (Cp = round_up(C, 16)), b: [Cp]
 * Interior pixels are processed 4 at a time with the 8-channel weight vectors of all taps in registers.
 */
typedef struct {
  const float *x;
  long xn, xh, xw;
  int N, IH, IW, C;
  float *y;
  long yn, yh, yw;
  int OH, OW;
  const float *r;
  long rn, rh, rw;
  const float *w, *b;
  int Cp, KH, KW, SH, SW, PH, PW, DH, DW, act, res_pre;
  long rows_per_task, ntr;
} pt2n_dw_t;

PT2N_INLINE __m256 pt2n_ldm(const float *p, __m256i m, int full) {
  return full ? _mm256_loadu_ps(p) : _mm256_maskload_ps(p, m);
}
PT2N_INLINE void pt2n_stm(float *p, __m256 v, __m256i m, int full) {
  if (full) _mm256_storeu_ps(p, v);
  else _mm256_maskstore_ps(p, m, v);
}

PT2N_INLINE __m256 pt2n_dw_epi(const pt2n_dw_t *d, __m256 a, const float *rp, __m256i m, int full, const int act) {
  if (rp) {
    const __m256 r = pt2n_ldm(rp, m, full);
    if (d->res_pre) return pt2n_act_ps(_mm256_add_ps(a, r), act);
    return _mm256_add_ps(pt2n_act_ps(a, act), r);
  }
  return pt2n_act_ps(a, act);
}

PT2N_INLINE void pt2n_dw_body(const pt2n_dw_t *d, long task, const int act, const int KH, const int KW) {
  const long n = task / d->ntr, rt = task % d->ntr;
  const long oh0 = rt * d->rows_per_task, oh1 = PT2N_MIN(d->OH, oh0 + d->rows_per_task);
  const float *xb = d->x + n * d->xn;
  float *yb = d->y + n * d->yn;
  const float *rb = d->r ? d->r + n * d->rn : NULL;
  const long SW = d->SW, PW = d->PW, DW = d->DW, xw = d->xw;
  /* interior output columns: every kw tap in bounds */
  long ow_lo = PT2N_CDIV(PW, SW);
  long ow_hi = (d->IW - 1 - (long)(KW - 1) * DW + PW) >= 0 ? (d->IW - 1 - (long)(KW - 1) * DW + PW) / SW + 1 : 0;
  if (ow_hi > d->OW) ow_hi = d->OW;
  if (ow_lo > ow_hi) ow_lo = ow_hi;
  __m256 wv[KH * KW];
  for (long oh = oh0; oh < oh1; oh++) {
    float *yr = yb + oh * d->yh;
    const float *rr = rb ? rb + oh * d->rh : NULL;
    for (int c0 = 0; c0 < d->C; c0 += 8) {
      const int nr = PT2N_MIN(8, d->C - c0);
      const int full = nr == 8;
      const __m256i m = pt2n_mask(nr);
      for (int k = 0; k < KH * KW; k++) wv[k] = _mm256_load_ps(d->w + (long)k * d->Cp + c0);
      const __m256 bias = _mm256_load_ps(d->b + c0);
      /* generic (bounds-checked) pixel */
#define PT2N_DW_PIXEL(OW_)                                                                                           \
  {                                                                                                                   \
    const long ow_ = (OW_);                                                                                           \
    __m256 a = bias;                                                                                                  \
    for (int kh = 0; kh < KH; kh++) {                                                                                 \
      const long ih = oh * d->SH - d->PH + (long)kh * d->DH;                                                          \
      if (ih < 0 || ih >= d->IH) continue;                                                                            \
      for (int kw = 0; kw < KW; kw++) {                                                                               \
        const long iw = ow_ * SW - PW + (long)kw * DW;                                                                \
        if (iw < 0 || iw >= d->IW) continue;                                                                          \
        a = _mm256_fmadd_ps(pt2n_ldm(xb + ih * d->xh + iw * xw + c0, m, full), wv[kh * KW + kw], a);                  \
      }                                                                                                               \
    }                                                                                                                 \
    a = pt2n_dw_epi(d, a, rr ? rr + ow_ * d->rw + c0 : NULL, m, full, act);                                           \
    pt2n_stm(yr + ow_ * d->yw + c0, a, m, full);                                                                      \
  }
      long ow = 0;
      for (; ow < ow_lo; ow++) PT2N_DW_PIXEL(ow)
      for (; ow + 4 <= ow_hi; ow += 4) {
        __m256 a0 = bias, a1 = bias, a2 = bias, a3 = bias;
        for (int kh = 0; kh < KH; kh++) {
          const long ih = oh * d->SH - d->PH + (long)kh * d->DH;
          if (ih < 0 || ih >= d->IH) continue;
          const float *xr = xb + ih * d->xh + (ow * SW - PW) * xw + c0;
          for (int kw = 0; kw < KW; kw++) {
            const float *xp = xr + (long)kw * DW * xw;
            const __m256 wk = wv[kh * KW + kw];
            a0 = _mm256_fmadd_ps(pt2n_ldm(xp, m, full), wk, a0);
            a1 = _mm256_fmadd_ps(pt2n_ldm(xp + SW * xw, m, full), wk, a1);
            a2 = _mm256_fmadd_ps(pt2n_ldm(xp + 2 * SW * xw, m, full), wk, a2);
            a3 = _mm256_fmadd_ps(pt2n_ldm(xp + 3 * SW * xw, m, full), wk, a3);
          }
        }
        float *yp = yr + ow * d->yw + c0;
        const float *rp = rr ? rr + ow * d->rw + c0 : NULL;
        pt2n_stm(yp, pt2n_dw_epi(d, a0, rp, m, full, act), m, full);
        pt2n_stm(yp + d->yw, pt2n_dw_epi(d, a1, rp ? rp + d->rw : NULL, m, full, act), m, full);
        pt2n_stm(yp + 2 * d->yw, pt2n_dw_epi(d, a2, rp ? rp + 2 * d->rw : NULL, m, full, act), m, full);
        pt2n_stm(yp + 3 * d->yw, pt2n_dw_epi(d, a3, rp ? rp + 3 * d->rw : NULL, m, full, act), m, full);
      }
      for (; ow < d->OW; ow++) PT2N_DW_PIXEL(ow)
#undef PT2N_DW_PIXEL
    }
  }
}

PT2N_INLINE void pt2n_dw_dispatch(const pt2n_dw_t *d, long task, const int act) {
  if (d->KH == 3 && d->KW == 3) pt2n_dw_body(d, task, act, 3, 3);
  else if (d->KH == 5 && d->KW == 5) pt2n_dw_body(d, task, act, 5, 5);
  else pt2n_dw_body(d, task, act, d->KH, d->KW);
}
PT2N_ACT_TASKS(pt2n_dw_task, pt2n_dw_dispatch, pt2n_dw_t)

static void pt2n_dwconv(pt2n_dw_t *d) {
  long work_row = (long)d->OW * d->C * d->KH * d->KW;
  long min_rows = PT2N_MAX(1, 120000 / PT2N_MAX(1, work_row));
  long nt = pt2n_ntasks((long)d->OH, min_rows, 4);
  d->rows_per_task = PT2N_CDIV(d->OH, nt);
  d->ntr = PT2N_CDIV(d->OH, d->rows_per_task);
  pt2n_parallel(pt2n_dw_task_by_act[d->act], d, (long)d->N * d->ntr);
}

/* ============================================================================ Winograd F(4x4, 3x3) conv (NHWC)
 * Stride 1, dilation 1, groups 1. Output tiles of 4x4 read 6x6 input patches.
 *   phase 1: V[n][p][t][IC] = (B^T d_t B)[p]            (input transform, all tiles, parallel over tiles)
 *   phase 2: per task (tile block x panel range): M[p][t][16] = V[p][t][:] . U[pn][p][:][16] (36 GEMMs on the
 *            6x16 microkernel), then Y = A^T M A + bias -> act / residual -> y.
 * U: packed [npanels][36][IC][16]; b: [npanels*16]; V: arena scratch [N][36][ntiles][IC].
 */
typedef struct {
  const float *x;
  long xn, xh, xw;
  int N, IH, IW, IC;
  float *y;
  long yn, yh, yw;
  int OH, OW, OC;
  const float *r;
  long rn, rh, rw;
  const float *U, *b;
  float *V;
  int PH, PW, act, res_pre;
  /* derived */
  long TW, ntiles, npanels, tpi, nit, tb, ppt, ntb, ntn;
} pt2n_wino_t;

#define PT2N_WINO_TBMAX 30

/* 1-D B^T transform of 6 values (in place) */
#define PT2N_WINO_BT(d0, d1, d2, d3, d4, d5, v0, v1, v2, v3, v4, v5)                                                  \
  {                                                                                                                   \
    const __m256 t0_ = _mm256_fnmadd_ps(four, d2, d4), t1_ = _mm256_fnmadd_ps(four, d1, d3);                          \
    const __m256 t2_ = _mm256_sub_ps(d4, d2), t3_ = _mm256_mul_ps(two, _mm256_sub_ps(d3, d1));                        \
    v0 = _mm256_fmadd_ps(four, d0, _mm256_fnmadd_ps(five, d2, d4));                                                   \
    v1 = _mm256_add_ps(t0_, t1_);                                                                                     \
    v2 = _mm256_sub_ps(t0_, t1_);                                                                                     \
    v3 = _mm256_add_ps(t2_, t3_);                                                                                     \
    v4 = _mm256_sub_ps(t2_, t3_);                                                                                     \
    v5 = _mm256_fmadd_ps(four, d1, _mm256_fnmadd_ps(five, d3, d5));                                                   \
  }

static void pt2n_wino_in_task(void *ctx, long task) {
  const pt2n_wino_t *c = (const pt2n_wino_t *)ctx;
  const long n = task / c->nit, it = task % c->nit;
  const long t0 = it * c->tpi, t1 = PT2N_MIN(c->ntiles, t0 + c->tpi);
  const float *xb = c->x + n * c->xn;
  const long IC = c->IC, plane = c->ntiles * IC;
  float *Vb = c->V + n * 36 * plane;
  const __m256 two = _mm256_set1_ps(2.0f), four = _mm256_set1_ps(4.0f), five = _mm256_set1_ps(5.0f);
  const __m256 zero = _mm256_setzero_ps();
  for (long t = t0; t < t1; t++) {
    const long th = t / c->TW, tw = t % c->TW;
    const long ih0 = th * 4 - c->PH, iw0 = tw * 4 - c->PW;
    int ilo = 0, ihi = 6, jlo = 0, jhi = 6;
    if (ih0 < 0) ilo = (int)-ih0;
    if (ih0 + 6 > c->IH) ihi = (int)(c->IH - ih0);
    if (iw0 < 0) jlo = (int)-iw0;
    if (iw0 + 6 > c->IW) jhi = (int)(c->IW - iw0);
    const float *xt = xb + ih0 * c->xh + iw0 * c->xw;
    float *vt = Vb + t * IC;
    for (long c0 = 0; c0 < IC; c0 += 8) {
      const int nc = (int)PT2N_MIN(8, IC - c0);
      const int full = nc == 8;
      const __m256i m = pt2n_mask(nc);
      __m256 w[36];
      /* columns first: for each input column j, transform the 6 rows */
      for (int j = 0; j < 6; j++) {
        __m256 d[6];
        const int jin = j >= jlo && j < jhi;
        for (int i = 0; i < 6; i++)
          d[i] = (jin && i >= ilo && i < ihi) ? pt2n_ldm(xt + i * c->xh + j * c->xw + c0, m, full) : zero;
        PT2N_WINO_BT(d[0], d[1], d[2], d[3], d[4], d[5], w[0 * 6 + j], w[1 * 6 + j], w[2 * 6 + j], w[3 * 6 + j],
                     w[4 * 6 + j], w[5 * 6 + j]);
      }
      /* then rows: position p = xi*6 + nu */
      for (int xi = 0; xi < 6; xi++) {
        __m256 v[6];
        PT2N_WINO_BT(w[xi * 6 + 0], w[xi * 6 + 1], w[xi * 6 + 2], w[xi * 6 + 3], w[xi * 6 + 4], w[xi * 6 + 5], v[0],
                     v[1], v[2], v[3], v[4], v[5]);
        for (int nu = 0; nu < 6; nu++) pt2n_stm(vt + (xi * 6 + nu) * plane + c0, v[nu], m, full);
      }
    }
  }
}

/* 1-D A^T transform: 6 -> 4 */
#define PT2N_WINO_AT(m0, m1, m2, m3, m4, m5, y0, y1, y2, y3)                                                          \
  {                                                                                                                   \
    const __m256 a_ = _mm256_add_ps(m1, m2), b_ = _mm256_sub_ps(m1, m2);                                              \
    const __m256 c_ = _mm256_add_ps(m3, m4), d_ = _mm256_sub_ps(m3, m4);                                              \
    y0 = _mm256_add_ps(_mm256_add_ps(m0, a_), c_);                                                                    \
    y1 = _mm256_fmadd_ps(two, d_, b_);                                                                                \
    y2 = _mm256_fmadd_ps(four, c_, a_);                                                                               \
    y3 = _mm256_add_ps(_mm256_fmadd_ps(eight, d_, b_), m5);                                                           \
  }

PT2N_INLINE void pt2n_wino_body(const pt2n_wino_t *c, long task, const int act) {
  const long per_img = c->ntb * c->ntn;
  const long n = task / per_img, rem = task % per_img;
  const long tbi = rem / c->ntn, tn = rem % c->ntn;
  const long t0 = tbi * c->tb, nt = PT2N_MIN(c->ntiles, t0 + c->tb) - t0;
  const long pn0 = tn * c->ppt, pn1 = PT2N_MIN(c->npanels, pn0 + c->ppt);
  const long IC = c->IC, plane = c->ntiles * IC;
  const float *Vb = c->V + n * 36 * plane + t0 * IC;
  float *yb = c->y + n * c->yn;
  const float *rb = c->r ? c->r + n * c->rn : NULL;
  const long ntr = PT2N_CDIV(nt, 6) * 6;
  float M[36 * PT2N_WINO_TBMAX * 16] __attribute__((aligned(64)));
  const __m256 two = _mm256_set1_ps(2.0f), four = _mm256_set1_ps(4.0f), eight = _mm256_set1_ps(8.0f);
  for (long pn = pn0; pn < pn1; pn++) {
    const float *Up = c->U + pn * 36 * IC * 16;
    for (int p = 0; p < 36; p++) {
      const float *wp = Up + (long)p * IC * 16;
      const float *vp = Vb + (long)p * plane;
      for (long s = 0; s < nt; s += 6) {
        const float *ind[6];
        float *yy[6];
        for (int i = 0; i < 6; i++) {
          const long tt = s + i;
          ind[i] = vp + (tt < nt ? tt : nt - 1) * IC;
          yy[i] = tt < nt ? M + ((long)p * ntr + tt) * 16 : NULL;
        }
        pt2n_ukr_6x16(1, IC, ind, wp, NULL, yy, NULL, 16, PT2N_ACT_NONE, 0, 1.0f);
      }
    }
    /* output transform + epilogue */
    const int nr = (int)PT2N_MIN(16, c->OC - pn * 16);
    for (long tt = 0; tt < nt; tt++) {
      const long t = t0 + tt;
      const long oh0 = (t / c->TW) * 4, ow0 = (t % c->TW) * 4;
      const int nh = (int)PT2N_MIN(4, c->OH - oh0), nw = (int)PT2N_MIN(4, c->OW - ow0);
      for (int h = 0; h < 2 && h * 8 < nr; h++) {
        const int nc = PT2N_MIN(8, nr - h * 8);
        const int full = nc == 8;
        const __m256i m = pt2n_mask(nc);
        const float *mp = M + tt * 16 + h * 8;
        const long pst = ntr * 16;
        __m256 tmp[6][4];
        for (int i = 0; i < 6; i++) {
          const float *mr = mp + (long)i * 6 * pst;
          PT2N_WINO_AT(_mm256_load_ps(mr), _mm256_load_ps(mr + pst), _mm256_load_ps(mr + 2 * pst),
                       _mm256_load_ps(mr + 3 * pst), _mm256_load_ps(mr + 4 * pst), _mm256_load_ps(mr + 5 * pst),
                       tmp[i][0], tmp[i][1], tmp[i][2], tmp[i][3]);
        }
        const __m256 bias = _mm256_loadu_ps(c->b + pn * 16 + h * 8);
        const long cofs = pn * 16 + h * 8;
        for (int j = 0; j < nw; j++) {
          __m256 o[4];
          PT2N_WINO_AT(tmp[0][j], tmp[1][j], tmp[2][j], tmp[3][j], tmp[4][j], tmp[5][j], o[0], o[1], o[2], o[3]);
          for (int a = 0; a < nh; a++) {
            __m256 v = _mm256_add_ps(o[a], bias);
            const long oh = oh0 + a, ow = ow0 + j;
            if (rb) {
              const __m256 rv = pt2n_ldm(rb + oh * c->rh + ow * c->rw + cofs, m, full);
              if (c->res_pre) v = pt2n_act_ps(_mm256_add_ps(v, rv), act);
              else v = _mm256_add_ps(pt2n_act_ps(v, act), rv);
            } else {
              v = pt2n_act_ps(v, act);
            }
            pt2n_stm(yb + oh * c->yh + ow * c->yw + cofs, v, m, full);
          }
        }
      }
    }
  }
}

PT2N_ACT_TASKS(pt2n_wino_task, pt2n_wino_body, pt2n_wino_t)

static void pt2n_wino(pt2n_wino_t *c) {
  const long T = pt2n_pool.nthreads;
  const long TH = PT2N_CDIV(c->OH, 4);
  c->TW = PT2N_CDIV(c->OW, 4);
  c->ntiles = TH * c->TW;
  c->npanels = PT2N_CDIV(c->OC, 16);
  /* phase 1: input transform (~36*IC*12 flops per tile) */
  {
    long min_tiles = PT2N_MAX(1, 40000 / (36L * c->IC));
    long nt = pt2n_ntasks(c->ntiles, min_tiles, 4);
    c->tpi = PT2N_CDIV(c->ntiles, nt);
    c->nit = PT2N_CDIV(c->ntiles, c->tpi);
    pt2n_parallel(pt2n_wino_in_task, c, (long)c->N * c->nit);
  }
  /* phase 2: choose (tile block, panel range) per task like the direct conv planner */
  const long K = 36L * c->IC; /* per tile row of A across all positions */
  long tbmax = PT2N_WINO_TBMAX;
  while (tbmax > 6 && tbmax * K * 4 > (1L << 20)) tbmax -= 6; /* V block of a task stays L2-resident */
  const long units = (long)c->N * PT2N_CDIV(c->ntiles, 6) * c->npanels;
  long want = T > 1 ? T * 4 : 1;
  long max_by_work = PT2N_MAX(1, units * (2L * 6 * 16 * K) / 400000);
  if (want > max_by_work) want = max_by_work;
  if (want > units) want = units;
  double best = 1e300;
  long best_tb = tbmax, best_ppt = c->npanels;
  for (long tb = tbmax; tb >= 6; tb -= 6) {
    for (long ppt = 1; ppt <= c->npanels; ppt++) {
      const long ntb = PT2N_CDIV(c->ntiles, tb), ntn = PT2N_CDIV(c->npanels, ppt);
      const long ntasks = (long)c->N * ntb * ntn;
      if (ntasks < want && !(tb == 6 && ppt == 1)) continue;
      const double traffic = (double)ntasks * ((double)ppt * K * 16 + (double)tb * K);
      const double rounds = T > 1 ? (double)PT2N_CDIV(ntasks, T) * T / (double)ntasks : 1.0;
      const double cost = traffic * (0.75 + 0.25 * rounds);
      if (cost < best) {
        best = cost;
        best_tb = tb;
        best_ppt = ppt;
      }
    }
  }
  c->tb = best_tb;
  c->ppt = best_ppt;
  c->ntb = PT2N_CDIV(c->ntiles, best_tb);
  c->ntn = PT2N_CDIV(c->npanels, best_ppt);
  pt2n_parallel(pt2n_wino_task_by_act[c->act], c, (long)c->N * c->ntb * c->ntn);
}

/* ============================================================================ max pool (NHWC) */
typedef struct {
  const float *x;
  long xn, xh, xw;
  int N, IH, IW, C;
  float *y;
  long yn, yh, yw;
  int OH, OW, KH, KW, SH, SW, PH, PW, DH, DW;
  long rows_per_task, ntr;
} pt2n_pool2d_t;

static void pt2n_maxpool_task(void *ctx, long task) {
  const pt2n_pool2d_t *p = (const pt2n_pool2d_t *)ctx;
  const long n = task / p->ntr, rt = task % p->ntr;
  const long oh0 = rt * p->rows_per_task, oh1 = PT2N_MIN(p->OH, oh0 + p->rows_per_task);
  for (long oh = oh0; oh < oh1; oh++) {
    for (long ow = 0; ow < p->OW; ow++) {
      float *yp = p->y + n * p->yn + oh * p->yh + ow * p->yw;
      for (int c0 = 0; c0 < p->C; c0 += 16) {
        const int nr = PT2N_MIN(16, p->C - c0);
        __m256 m0 = _mm256_set1_ps(-INFINITY), m1 = _mm256_set1_ps(-INFINITY);
        for (int kh = 0; kh < p->KH; kh++) {
          const long ih = oh * p->SH - p->PH + (long)kh * p->DH;
          if (ih < 0 || ih >= p->IH) continue;
          for (int kw = 0; kw < p->KW; kw++) {
            const long iw = ow * p->SW - p->PW + (long)kw * p->DW;
            if (iw < 0 || iw >= p->IW) continue;
            __m256 v0, v1;
            pt2n_load16(p->x + n * p->xn + ih * p->xh + iw * p->xw + c0, &v0, &v1, nr);
            m0 = _mm256_max_ps(m0, v0);
            m1 = _mm256_max_ps(m1, v1);
          }
        }
        pt2n_store16(yp + c0, m0, m1, nr);
      }
    }
  }
}

/* stride-1 / dilation-1 max pool, separable: column max over the window rows for every input column, then the
 * row max over the window columns. Max over the same finite values in a different order: identical result. */
#define PT2N_POOL_ROWBUF 16384
static void pt2n_maxpool_s1_task(void *ctx, long task) {
  const pt2n_pool2d_t *p = (const pt2n_pool2d_t *)ctx;
  const long n = task / p->ntr, rt = task % p->ntr;
  const long oh0 = rt * p->rows_per_task, oh1 = PT2N_MIN(p->OH, oh0 + p->rows_per_task);
  const float *xb = p->x + n * p->xn;
  float *yb = p->y + n * p->yn;
  const int C = p->C;
  _Alignas(32) float cm[PT2N_POOL_ROWBUF];
  const __m256 ninf = _mm256_set1_ps(-INFINITY);
  for (long oh = oh0; oh < oh1; oh++) {
    const long ih0 = PT2N_MAX(0, oh - p->PH), ih1 = PT2N_MIN((long)p->IH, oh - p->PH + p->KH);
    for (long iw = 0; iw < p->IW; iw++) {
      for (int c0 = 0; c0 < C; c0 += 8) {
        const int nr = PT2N_MIN(8, C - c0), full = nr == 8;
        const __m256i m = pt2n_mask(nr);
        __m256 v = ninf;
        for (long ih = ih0; ih < ih1; ih++) v = _mm256_max_ps(v, pt2n_ldm(xb + ih * p->xh + iw * p->xw + c0, m, full));
        _mm256_store_ps(cm + iw * ((C + 7) & ~7) + c0, v);
      }
    }
    float *yr = yb + oh * p->yh;
    for (long ow = 0; ow < p->OW; ow++) {
      const long iw0 = PT2N_MAX(0, ow - p->PW), iw1 = PT2N_MIN((long)p->IW, ow - p->PW + p->KW);
      for (int c0 = 0; c0 < C; c0 += 8) {
        const int nr = PT2N_MIN(8, C - c0), full = nr == 8;
        __m256 v = ninf;
        for (long iw = iw0; iw < iw1; iw++) v = _mm256_max_ps(v, _mm256_load_ps(cm + iw * ((C + 7) & ~7) + c0));
        pt2n_stm(yr + ow * p->yw + c0, v, pt2n_mask(nr), full);
      }
    }
  }
}

static void pt2n_maxpool(pt2n_pool2d_t *p) {
  if (p->SH == 1 && p->SW == 1 && p->DH == 1 && p->DW == 1 && (long)p->IW * ((p->C + 7) & ~7) <= PT2N_POOL_ROWBUF) {
    long nt = pt2n_ntasks((long)p->OH, PT2N_MAX(1, 16384 / PT2N_MAX(1, (long)p->OW * p->C * (p->KH + p->KW))), 4);
    p->rows_per_task = PT2N_CDIV(p->OH, nt);
    p->ntr = PT2N_CDIV(p->OH, p->rows_per_task);
    pt2n_parallel(pt2n_maxpool_s1_task, p, (long)p->N * p->ntr);
    return;
  }
  long work_row = (long)p->OW * p->C * p->KH * p->KW;
  long nt = pt2n_ntasks((long)p->OH, PT2N_MAX(1, 16384 / PT2N_MAX(1, work_row)), 4);
  p->rows_per_task = PT2N_CDIV(p->OH, nt);
  p->ntr = PT2N_CDIV(p->OH, p->rows_per_task);
  pt2n_parallel(pt2n_maxpool_task, p, (long)p->N * p->ntr);
}

/* ============================================================================ nearest upsample (NHWC) */
typedef struct {
  const float *x;
  long xn, xh, xw;
  int N, IH, IW, C;
  float *y;
  long yn, yh, yw;
  int OH, OW;
  long rows_per_task, ntr;
} pt2n_resize_t;

static void pt2n_upsample_task(void *ctx, long task) {
  const pt2n_resize_t *u = (const pt2n_resize_t *)ctx;
  const long n = task / u->ntr, rt = task % u->ntr;
  const long oh0 = rt * u->rows_per_task, oh1 = PT2N_MIN(u->OH, oh0 + u->rows_per_task);
  for (long oh = oh0; oh < oh1; oh++) {
    const long ih = oh * u->IH / u->OH;
    for (long ow = 0; ow < u->OW; ow++) {
      const long iw = ow * u->IW / u->OW;
      memcpy(u->y + n * u->yn + oh * u->yh + ow * u->yw, u->x + n * u->xn + ih * u->xh + iw * u->xw,
             sizeof(float) * (size_t)u->C);
    }
  }
}

static void pt2n_upsample_nearest(pt2n_resize_t *u) {
  long nt = pt2n_ntasks((long)u->OH, PT2N_MAX(1, 32768 / PT2N_MAX(1, (long)u->OW * u->C)), 4);
  u->rows_per_task = PT2N_CDIV(u->OH, nt);
  u->ntr = PT2N_CDIV(u->OH, u->rows_per_task);
  pt2n_parallel(pt2n_upsample_task, u, (long)u->N * u->ntr);
}

/* ============================================================================ strided batched GEMM
 * C[b] (M x N, column stride 1) = alpha * A[b] (M x K) @ B[b] (K x N)
 * scratch: packed B [batch][npanels][K][16] followed (if A is not row-contiguous) by packed A [batch][M][K]
 */
typedef struct {
  long M, N, K, batch;
  float alpha;
  const float *A;
  long a_bs, a_rs, a_cs;
  const float *B;
  long b_bs, b_rs, b_cs;
  float *C;
  long c_bs, c_rs;
  float *scratch;
  /* derived */
  long npanels, mtiles, tpt, ntp;
  float *bp, *ap;
} pt2n_gemm_t;

static void pt2n_gemm_pack_task(void *ctx, long task) {
  pt2n_gemm_t *g = (pt2n_gemm_t *)ctx;
  const long b = task / g->npanels, pn = task % g->npanels;
  const float *B = g->B + b * g->b_bs;
  float *dst = g->bp + (b * g->npanels + pn) * g->K * 16;
  const long n0 = pn * 16, nr = PT2N_MIN(16, g->N - n0);
  for (long k = 0; k < g->K; k++) {
    const float *src = B + k * g->b_rs + n0 * g->b_cs;
    long j = 0;
    if (g->b_cs == 1)
      for (; j < nr; j++) dst[k * 16 + j] = src[j];
    else
      for (; j < nr; j++) dst[k * 16 + j] = src[j * g->b_cs];
    for (; j < 16; j++) dst[k * 16 + j] = 0.0f;
  }
  if (g->ap && pn == 0) {
    const float *A = g->A + b * g->a_bs;
    float *ad = g->ap + b * g->M * g->K;
    for (long m = 0; m < g->M; m++)
      for (long k = 0; k < g->K; k++) ad[m * g->K + k] = A[m * g->a_rs + k * g->a_cs];
  }
}

static void pt2n_gemm_task(void *ctx, long task) {
  const pt2n_gemm_t *g = (const pt2n_gemm_t *)ctx;
  const long per_b = g->ntp * g->npanels;
  const long b = task / per_b, rem = task % per_b;
  const long tp = rem / g->npanels, pn = rem % g->npanels;
  const long t0 = tp * g->tpt, t1 = PT2N_MIN(g->mtiles, t0 + g->tpt);
  const float *wp = g->bp + (b * g->npanels + pn) * g->K * 16;
  const int nr = (int)PT2N_MIN(16, g->N - pn * 16);
  const float *A = g->ap ? g->ap + b * g->M * g->K : g->A + b * g->a_bs;
  const long lda = g->ap ? g->K : g->a_rs;
  float *C = g->C + b * g->c_bs + pn * 16;
  for (long t = t0; t < t1; t++) {
    const float *ap[6];
    float *yp[6];
    for (int i = 0; i < 6; i++) {
      long m = t * 6 + i;
      const int valid = m < g->M;
      if (!valid) m = g->M - 1;
      ap[i] = A + m * lda;
      yp[i] = valid ? C + m * g->c_rs : NULL;
    }
    pt2n_ukr_6x16(1, g->K, ap, wp, NULL, yp, NULL, nr, PT2N_ACT_NONE, 0, g->alpha);
  }
}

static void pt2n_gemm(pt2n_gemm_t *g) {
  g->npanels = PT2N_CDIV(g->N, 16);
  g->mtiles = PT2N_CDIV(g->M, 6);
  g->bp = g->scratch;
  g->ap = (g->a_cs != 1) ? g->scratch + g->batch * g->npanels * g->K * 16 : NULL;
  pt2n_parallel(pt2n_gemm_pack_task, g, g->batch * g->npanels);
  const long T = pt2n_pool.nthreads;
  long target = T > 1 ? T * 4 : 1;
  long ntp = PT2N_MAX(1, PT2N_CDIV(target, g->batch * g->npanels));
  long tpt = PT2N_MAX(1, PT2N_CDIV(g->mtiles, ntp));
  long min_tiles = PT2N_MAX(1, 32768 / PT2N_MAX(1, 96 * g->K));
  if (tpt < min_tiles) tpt = min_tiles;
  g->tpt = tpt;
  g->ntp = PT2N_CDIV(g->mtiles, tpt);
  pt2n_parallel(pt2n_gemm_task, g, g->batch * g->ntp * g->npanels);
}

/* ============================================================================ softmax row */
static void pt2n_softmax_row(const float *x, long xs, float *y, long ys, long n) {
  if (xs == 1 && ys == 1) {
    long i = 0;
    __m256 vm = _mm256_set1_ps(-INFINITY);
    for (; i + 8 <= n; i += 8) vm = _mm256_max_ps(vm, _mm256_loadu_ps(x + i));
    float m = -INFINITY;
    float tmp[8];
    _mm256_storeu_ps(tmp, vm);
    for (int j = 0; j < 8; j++) m = fmaxf(m, tmp[j]);
    for (; i < n; i++) m = fmaxf(m, x[i]);
    const __m256 mv = _mm256_set1_ps(m);
    __m256 vs = _mm256_setzero_ps();
    i = 0;
    for (; i + 8 <= n; i += 8) {
      __m256 e = pt2n_exp_ps(_mm256_sub_ps(_mm256_loadu_ps(x + i), mv));
      _mm256_storeu_ps(y + i, e);
      vs = _mm256_add_ps(vs, e);
    }
    _mm256_storeu_ps(tmp, vs);
    float s = 0.0f;
    for (int j = 0; j < 8; j++) s += tmp[j];
    for (; i < n; i++) {
      float e = pt2n_expf1(x[i] - m);
      y[i] = e;
      s += e;
    }
    const float inv = 1.0f / s;
    const __m256 iv = _mm256_set1_ps(inv);
    i = 0;
    for (; i + 8 <= n; i += 8) _mm256_storeu_ps(y + i, _mm256_mul_ps(_mm256_loadu_ps(y + i), iv));
    for (; i < n; i++) y[i] *= inv;
    return;
  }
  float m = -INFINITY;
  for (long i = 0; i < n; i++) m = fmaxf(m, x[i * xs]);
  float s = 0.0f;
  for (long i = 0; i < n; i++) {
    float e = pt2n_expf1(x[i * xs] - m);
    y[i * ys] = e;
    s += e;
  }
  const float inv = 1.0f / s;
  for (long i = 0; i < n; i++) y[i * ys] *= inv;
}

/* ============================================================================ top-k row (radix select)
 * Floats map to order-preserving uint32 keys; three histogram passes (11/11/10 bits) find the exact
 * k-th key, then the selection is sorted by (value desc, index asc) with a stable LSD radix sort.
 * Ties at the threshold resolve to the lowest indices, so the result is deterministic.
 * scratch: 16 bytes per element.
 */
typedef struct {
  float v;
  int64_t i;
} pt2n_vi_t; /* kept for scratch sizing (16 bytes/element) */

PT2N_INLINE uint32_t pt2n_fkey(float f) {
  uint32_t u;
  memcpy(&u, &f, 4);
  return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

static void pt2n_topk_row_full(const float *x, long xs, long n, long k, int largest, float *v, long vs,
                               int64_t *idx, long is, pt2n_vi_t *scratch) {
  uint32_t *key = (uint32_t *)scratch;     /* n keys */
  uint32_t *cand = key + n;                 /* candidate indices (n) */
  uint32_t *sel = cand + n;                 /* selected indices (k <= n) */
  uint32_t *tmp = sel + n;                  /* radix sort buffer (k) */
  const uint32_t flip = largest ? 0u : 0xFFFFFFFFu;
  uint32_t hist[2048];
  /* pass 1: keys + histogram of the top 11 bits */
  memset(hist, 0, sizeof(hist));
  for (long i = 0; i < n; i++) {
    const uint32_t kk = pt2n_fkey(x[i * xs]) ^ flip;
    key[i] = kk;
    hist[kk >> 21]++;
  }
  long need = k, cum = 0;
  int b = 2047;
  for (; b > 0; b--) {
    if (cum + (long)hist[b] >= need) break;
    cum += hist[b];
  }
  need -= cum;
  uint32_t prefix = (uint32_t)b << 21;
  /* compact candidates of the threshold bin */
  long nc = 0;
  for (long i = 0; i < n; i++)
    if ((key[i] >> 21) == (uint32_t)b) cand[nc++] = (uint32_t)i;
  static const int shifts[2] = {10, 0}, bits[2] = {11, 10};
  for (int pass = 0; pass < 2; pass++) {
    const int sh = shifts[pass], nb = 1 << bits[pass];
    memset(hist, 0, sizeof(uint32_t) * (size_t)nb);
    for (long j = 0; j < nc; j++) hist[(key[cand[j]] >> sh) & (uint32_t)(nb - 1)]++;
    cum = 0;
    b = nb - 1;
    for (; b > 0; b--) {
      if (cum + (long)hist[b] >= need) break;
      cum += hist[b];
    }
    need -= cum;
    prefix |= (uint32_t)b << sh;
    long m = 0;
    for (long j = 0; j < nc; j++)
      if (((key[cand[j]] >> sh) & (uint32_t)(nb - 1)) == (uint32_t)b) cand[m++] = cand[j];
    nc = m;
  }
  /* threshold key = prefix: take every key > prefix, plus the `need` lowest-index keys == prefix */
  long ns = 0, eq = 0;
  for (long i = 0; i < n; i++) {
    const uint32_t kk = key[i];
    if (kk > prefix || (kk == prefix && eq++ < need)) sel[ns++] = (uint32_t)i;
  }
  /* stable LSD radix sort of the selection by descending key (index order preserved for ties) */
  uint32_t cnt[256];
  for (int sh = 0; sh < 32; sh += 8) {
    memset(cnt, 0, sizeof(cnt));
    for (long j = 0; j < ns; j++) cnt[255 - ((key[sel[j]] >> sh) & 255u)]++;
    uint32_t acc = 0;
    for (int q = 0; q < 256; q++) {
      const uint32_t c = cnt[q];
      cnt[q] = acc;
      acc += c;
    }
    for (long j = 0; j < ns; j++) tmp[cnt[255 - ((key[sel[j]] >> sh) & 255u)]++] = sel[j];
    uint32_t *t = sel;
    sel = tmp;
    tmp = t;
  }
  for (long i = 0; i < ns; i++) {
    const long src = sel[i];
    if (v) v[i * vs] = x[src * xs];
    if (idx) idx[i * is] = src;
  }
}

/* Exact fast path for k << n (YOLO26's 80000 -> 1000 class-score top-k and 8400 -> 1000 anchor top-k).
 * A sparse sample (stride 37, coprime with the 80-class layout) picks a key threshold tau that, with high
 * probability, has between k and n / 4 keys at or above it; one vectorized pass collects those candidates in index
 * order and the full algorithm runs on them. When at least k keys are >= tau, the k-th largest key is >= tau, so
 * every selected element and every tie at the cut-off is a candidate: values, indices and tie order are identical to
 * the full algorithm. Otherwise (unlucky sample, or too many candidates) it runs the full algorithm.
 * Scratch (16 bytes per element = 4n uint32): [0, 2c) int64 positions, [2c, 3c) candidates, [3c, 4c) their values,
 * [4c, 8c) the inner call's scratch, with c = n / 4 + 8 <= n / 2 for n >= 4096. */
static void pt2n_topk_row(const float *x, long xs, long n, long k, int largest, float *v, long vs, int64_t *idx,
                          long is, pt2n_vi_t *scratch) {
  if (xs != 1 || n < 4096 || k < 1 || k * 4 > n) {
    pt2n_topk_row_full(x, xs, n, k, largest, v, vs, idx, is, scratch);
    return;
  }
  const uint32_t flip = largest ? 0u : 0xFFFFFFFFu;
  const long SAMP = 37;
  long nsamp = 0;
  uint32_t hist[2048];
  memset(hist, 0, sizeof(hist));
  for (long i = 0; i < n; i += SAMP, nsamp++) hist[(pt2n_fkey(x[i]) ^ flip) >> 21]++;
  const long ks = (k * 5 / 4 + SAMP - 1) / SAMP + 4; /* sample rank: ~1.25 k / SAMP + margin */
  long cum = 0;
  int b = 2047;
  for (; b > 0; b--) {
    if (cum + (long)hist[b] >= ks) break;
    cum += hist[b];
  }
  if (b == 0 || ks > nsamp) {
    pt2n_topk_row_full(x, xs, n, k, largest, v, vs, idx, is, scratch);
    return;
  }
  /* refine inside bin b with the next 11 bits */
  const long need = ks - cum;
  memset(hist, 0, sizeof(hist));
  for (long i = 0; i < n; i += SAMP) {
    const uint32_t kk = pt2n_fkey(x[i]) ^ flip;
    if ((kk >> 21) == (uint32_t)b) hist[(kk >> 10) & 2047u]++;
  }
  long c2 = 0;
  int b2 = 2047;
  for (; b2 > 0; b2--) {
    if (c2 + (long)hist[b2] >= need) break;
    c2 += hist[b2];
  }
  const uint32_t tau = ((uint32_t)b << 21) | ((uint32_t)b2 << 10); /* >= 1 << 21 */
  const long cap = n / 4 + 8;
  int64_t *pos = (int64_t *)scratch;
  uint32_t *cand = (uint32_t *)scratch + 2 * cap;
  float *xc = (float *)((uint32_t *)scratch + 3 * cap);
  pt2n_vi_t *inner = (pt2n_vi_t *)((uint32_t *)scratch + 4 * cap);
  /* signed view of the key: skey = key ^ 0x80000000 = u ^ ((u >>s 31) >>u 1) ^ flip; key >= tau <=> skey > thr */
  const __m256i vflip = _mm256_set1_epi32((int)flip);
  const __m256i thr = _mm256_set1_epi32((int)((tau ^ 0x80000000u) - 1u));
  long m = 0, i = 0;
  int over = 0;
  for (; i + 8 <= n; i += 8) {
    const __m256i u = _mm256_loadu_si256((const __m256i *)(x + i));
    const __m256i sk = _mm256_xor_si256(_mm256_xor_si256(u, _mm256_srli_epi32(_mm256_srai_epi32(u, 31), 1)), vflip);
    unsigned msk = (unsigned)_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpgt_epi32(sk, thr)));
    if (msk) {
      if (m + 8 > cap) {
        over = 1;
        break;
      }
      while (msk) {
        cand[m++] = (uint32_t)(i + __builtin_ctz(msk));
        msk &= msk - 1;
      }
    }
  }
  for (; !over && i < n; i++)
    if ((pt2n_fkey(x[i]) ^ flip) >= tau) {
      if (m + 1 > cap) {
        over = 1;
        break;
      }
      cand[m++] = (uint32_t)i;
    }
  if (over || m < k) {
    pt2n_topk_row_full(x, xs, n, k, largest, v, vs, idx, is, scratch);
    return;
  }
  for (long j = 0; j < m; j++) xc[j] = x[cand[j]];
  pt2n_topk_row_full(xc, 1, m, k, largest, v, vs, pos, 1, inner);
  if (idx)
    for (long j = 0; j < k; j++) idx[j * is] = cand[pos[j]];
}

/* ---- fused YOLO end2end selection (codegen op head_topk, passes.fuse_head_topk) ----
 * values s[r * L + c] = pt2n_sigmoid_ps(X[idx[r]][c]) for the K1 rows chosen by the anchor top-k; the result is
 * topk(s, K2) (largest, sorted, ties by lower index). Every row's maximum is one of the anchor top-k values tv, so at
 * least K2 values are >= tau = tv[K2 - 1]: the candidates with key >= key(tau), kept in index order, contain the
 * top-K2 and every tie at its cut-off, and their top-K2 is the same (proofs/Proofs/Head.lean: topk_filter). */

typedef struct {
  long nt;   /* first member: the task count, as for every generated task function */
  float zlo; /* pt2n_sigmoid_lowcut(tau) */
} pt2n_hk_ctx;

/* order key -> float (inverse of pt2n_fkey) */
PT2N_INLINE float pt2n_fkey_inv(uint32_t k) {
  const uint32_t u = (k & 0x80000000u) ? (k & 0x7FFFFFFFu) : ~k;
  float f;
  memcpy(&f, &u, 4);
  return f;
}

/* A logit cut-off: every float z with key(pt2n_sigmoid_ps(z)) >= key(tau) has !(z < zlo). pt2n_sigmoid_ps is
 * monotone below 2^-5 (each of its 890 fp32 inversions has the larger input in [2^-5, 2^-2), research/kernels/
 * sig_inv.c), so a binary search over the order keys of [-FLT_MAX, pred 2^-5] finds the least z there with
 * sigmoid(z) >= tau, with sigmoid(pred z) < tau (proofs/Proofs/Head.lean: prefilter_superset). -inf, i.e. no
 * prefilter, when tau is above that range or when -FLT_MAX already qualifies. 31 scalar sigmoids. */
static float pt2n_sigmoid_lowcut(float tau) {
  const uint32_t kt = pt2n_fkey(tau);
  uint32_t lo = pt2n_fkey(-0x1.fffffep127f), hi = pt2n_fkey(0x1p-5f) - 1u;
  if (pt2n_fkey(pt2n_sigmoid_ps1(pt2n_fkey_inv(hi))) < kt) return -INFINITY;
  if (pt2n_fkey(pt2n_sigmoid_ps1(pt2n_fkey_inv(lo))) >= kt) return -INFINITY;
  while (hi - lo > 1) { /* sigmoid(lo) < tau <= sigmoid(hi) */
    const uint32_t mid = lo + (hi - lo) / 2;
    if (pt2n_fkey(pt2n_sigmoid_ps1(pt2n_fkey_inv(mid))) >= kt)
      hi = mid;
    else
      lo = mid;
  }
  return pt2n_fkey_inv(hi);
}

/* left-pack positions of the set lanes of an 8-bit mask (pext of 0..7 under the byte-expanded mask) */
PT2N_INLINE __m256i pt2n_pack_perm(unsigned msk) {
  const uint64_t lanes = _pext_u64(0x0706050403020100ull, _pdep_u64(msk, 0x0101010101010101ull) * 0xFFu);
  return _mm256_cvtepu8_epi32(_mm_cvtsi64_si128((long long)lanes));
}

/* Phase 1 (parallel, rows r0..r0+nr of one task), returns the candidate count.
 *  pass 1: gather the logits with !(z < zlo) (NaN passes), left-packed with their flat indices into cv, ci;
 *  pass 2: sigmoid of those only, keeping key >= key(tau), compacted in place.
 * The result is exactly {r L + c : key(sigmoid(X[idx[r]][c])) >= key(tau)} in index order, the pass-1 set being a
 * superset of it. Branch-free left-pack: all 8 lanes are stored and the count advances by the popcount; a store at
 * m covers m..m+7 <= (elements done) + 7, inside the task's own [0, nr L) region (pass 2: m <= j, after the loads). */
static long pt2n_head_gsig_filter(const float *X, long sxr, const int64_t *idx, long is, long nr, long L, float tau,
                                  float zlo, uint32_t base, float *cv, uint32_t *ci) {
  const __m256 vlo = _mm256_set1_ps(zlo);
  long m = 0;
  for (long r = 0; r < nr; r++) {
    const float *xr = X + idx[r * is] * sxr;
    const uint32_t p0 = base + (uint32_t)(r * L);
    long c = 0;
    for (; c + 8 <= L; c += 8) {
      const __m256 z = _mm256_loadu_ps(xr + c);
      const unsigned msk = (unsigned)_mm256_movemask_ps(_mm256_cmp_ps(z, vlo, _CMP_NLT_UQ));
      const __m256i perm = pt2n_pack_perm(msk);
      _mm256_storeu_ps(cv + m, _mm256_permutevar8x32_ps(z, perm));
      _mm256_storeu_si256((__m256i *)(ci + m), _mm256_add_epi32(_mm256_set1_epi32((int)(p0 + (uint32_t)c)), perm));
      m += __builtin_popcount(msk);
    }
    for (; c < L; c++)
      if (!(xr[c] < zlo)) cv[m] = xr[c], ci[m] = p0 + (uint32_t)c, m++;
  }
  const __m256i thr = _mm256_set1_epi32((int)((pt2n_fkey(tau) ^ 0x80000000u) - 1u)); /* sk > thr <=> key >= key(tau) */
  const uint32_t ktau = pt2n_fkey(tau);
  long n = 0, j = 0;
  for (; j + 8 <= m; j += 8) {
    const __m256 s = pt2n_sigmoid_ps(_mm256_loadu_ps(cv + j));
    const __m256i iv = _mm256_loadu_si256((const __m256i *)(ci + j));
    const __m256i u = _mm256_castps_si256(s);
    const __m256i sk = _mm256_xor_si256(u, _mm256_srli_epi32(_mm256_srai_epi32(u, 31), 1));
    const unsigned msk = (unsigned)_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpgt_epi32(sk, thr)));
    const __m256i perm = pt2n_pack_perm(msk);
    _mm256_storeu_ps(cv + n, _mm256_permutevar8x32_ps(s, perm));
    _mm256_storeu_si256((__m256i *)(ci + n), _mm256_permutevar8x32_epi32(iv, perm));
    n += __builtin_popcount(msk);
  }
  for (; j < m; j++) {
    const float sv = pt2n_sigmoid_ps1(cv[j]);
    if (pt2n_fkey(sv) >= ktau) cv[n] = sv, ci[n] = ci[j], n++;
  }
  return n;
}

/* Phase 2 (serial): candidates of task t sit at [r0(t) L, r0(t) L + cnt[t]) with r0(t) = t K1 / nt; compact them in
 * task (= index) order and select. Falls back to the whole array when fewer than K2 candidates (not finite input). */
static void pt2n_head_topk_finish(float *cv, uint32_t *ci, const int64_t *cnt, long nt, long K1, long L, long K2,
                                  float *v, long vs, int64_t *ix, long is, int64_t *pos, pt2n_vi_t *ts,
                                  const float *X, long sxr, const int64_t *idx, long iis) {
  long m = 0;
  for (long t = 0; t < nt; t++) {
    const long off = t * K1 / nt * L, c = (long)cnt[t];
    if (off != m) {
      memmove(cv + m, cv + off, sizeof(float) * (size_t)c);
      memmove(ci + m, ci + off, sizeof(uint32_t) * (size_t)c);
    }
    m += c;
  }
  if (m < K2) {
    for (long r = 0; r < K1; r++) {
      const float *xr = X + idx[r * iis] * sxr;
      pt2n_sigmoid_span(xr, cv + r * L, L);
    }
    pt2n_topk_row(cv, 1, K1 * L, K2, 1, v, vs, ix, is, ts);
    return;
  }
  pt2n_topk_row(cv, 1, m, K2, 1, v, vs, pos, 1, ts);
  for (long j = 0; j < K2; j++) ix[j * is] = (int64_t)ci[pos[j]];
}

#endif /* PT2N_KERNELS_H */
