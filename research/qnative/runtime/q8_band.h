/* q8_band.h: letterbox band reuse (round 13b, opt-in BuildOptions.q8_band; analysis and plan: research/qnative/band.py).
 *
 * A letterboxed input has whole rows of padding at the top and the bottom (landscape images). Every output row of a
 * layer before the global attention whose receptive field lies in those bands does not depend on the image: it equals
 * the same row of the network run on the reference image, the image that is padding everywhere (Lean:
 * proofs/Proofs/Band.lean, band_reuse; receptive fields compose by DependsOn.comp and comb2 (residual inputs,
 * concatenations); shared grids by dependsOn_shared: a 6-pixel tile and a receptive-field window lie inside one row,
 * a Winograd 2-row tile couples its row pair; the per-pixel grids couple nothing).
 *
 * The code generator emits, per model: the segments of every layer output the plan may reuse (fp32 rows of the layer's
 * channel slice, quantize-once codes and steps of its slot, or its receptive-field windows and their steps), the
 * plan q8b_plan(T, B) (rows [r0, r1) each layer computes, from the band sizes T, B of the input), and q8b_after
 * (after a layer: record its rows in the capture run, or copy the reference rows a later layer reads). This header
 * holds the model-independent parts.
 *
 *   - q8b_detect: the number of leading and trailing input rows equal, bit for bit, to the pad value in every
 *     channel. An input without bands (random input, square or portrait image) differs in the first element of row 0
 *     and of the last row, so the check stops at once and the run is the normal one.
 *   - q8b_capture: in the reference run (every row computed), the rows of a segment, each distinct row stored once
 *     (byte comparison: the reference image is constant, so a layer has a few distinct rows near the top and the
 *     bottom and one for all the rows between).
 *   - q8b_fill: rows [a, b) of a segment from its reference rows.
 *   - q8b_top / q8b_bot / q8b_gtop / q8b_gbot / q8b_read: the row arithmetic of Band.lean (rows, rows_top,
 *     rows_bottom) for a layer with K taps, stride s, padding p, reading its source at row >> sh (sh = 1: a residual
 *     at half resolution), whose outputs share grids in groups of g rows.
 */
#ifndef Q8_BAND_H
#define Q8_BAND_H

typedef struct {
  uint8_t *base; /* row h, pixel p: base + h rs + p ps + off, len bytes (ps == len: the row is one run of npix len) */
  long rs, ps, off, len;
  int npix, H;
  uint8_t *ref;  /* reference rows: row h is ref + idx[h] npix len */
  uint16_t *idx;
  int nref;
} q8b_seg_t;

/* ------------------------------------------------------------------------------------------ detection */
PT2N_INLINE int q8b_pad_row(const float *x, int C, int W, long cs, uint32_t bits) {
  const __m256i v = _mm256_set1_epi32((int)bits);
  for (int c = 0; c < C; c++) {
    const uint32_t *p = (const uint32_t *)(x + c * cs);
    if (p[0] != bits) return 0;
    int w = 0;
    for (; w + 32 <= W; w += 32) {
      __m256i a = _mm256_cmpeq_epi32(_mm256_loadu_si256((const __m256i *)(p + w)), v);
      a = _mm256_and_si256(a, _mm256_cmpeq_epi32(_mm256_loadu_si256((const __m256i *)(p + w + 8)), v));
      a = _mm256_and_si256(a, _mm256_cmpeq_epi32(_mm256_loadu_si256((const __m256i *)(p + w + 16)), v));
      a = _mm256_and_si256(a, _mm256_cmpeq_epi32(_mm256_loadu_si256((const __m256i *)(p + w + 24)), v));
      if (_mm256_movemask_epi8(a) != -1) return 0;
    }
    for (; w < W; w++)
      if (p[w] != bits) return 0;
  }
  return 1;
}

/* with several threads the scan runs on the pool: task k checks the rows r = k (mod n), from the top until its first
 * row that is not padding, and from the bottom likewise; the first row that is not padding is the least of the
 * tasks' (every smaller row was checked), the last the greatest */
#define Q8B_MAXDT 64
typedef struct {
  const float *x;
  int C, H, W, n;
  long cs, hs;
  uint32_t bits;
  int first[Q8B_MAXDT], last[Q8B_MAXDT];
} q8b_det_t;
static void q8b_det_task(void *ctx, long k) {
  q8b_det_t *d = (q8b_det_t *)ctx;
  int r = (int)k;
  while (r < d->H && q8b_pad_row(d->x + (long)r * d->hs, d->C, d->W, d->cs, d->bits)) r += d->n;
  d->first[k] = r; /* >= H: every row of the class is padding */
  int b = d->H - 1 - (int)((d->H - 1 - k) % d->n);
  if (r < d->H)
    while (b >= 0 && q8b_pad_row(d->x + (long)b * d->hs, d->C, d->W, d->cs, d->bits)) b -= d->n;
  else
    b = -1;
  d->last[k] = b; /* < 0: every row of the class is padding */
}

/* x: the [C][H][W] fp32 input (channel stride cs, row stride hs, unit column stride); T leading and B trailing rows
 * equal pad bit for bit (an input of padding only: T = B = H). An input whose first and last rows are not padding
 * (no bands) costs two compares. */
static void q8b_detect(const float *x, int C, int H, int W, long cs, long hs, uint32_t bits, int *T, int *B) {
  if (!q8b_pad_row(x, C, W, cs, bits) && !q8b_pad_row(x + (long)(H - 1) * hs, C, W, cs, bits)) {
    *T = *B = 0;
    return;
  }
  const int n = (int)PT2N_MIN((long)Q8B_MAXDT, (long)pt2n_pool.nthreads);
  if (n > 1 && H >= 4 * n) {
    q8b_det_t d = {.x = x, .C = C, .H = H, .W = W, .n = n, .cs = cs, .hs = hs, .bits = bits};
    pt2n_parallel(q8b_det_task, &d, n);
    int f = H, l = -1;
    for (int k = 0; k < n; k++) f = PT2N_MIN(f, d.first[k]), l = PT2N_MAX(l, d.last[k]);
    if (f >= H) {
      *T = *B = H;
      return;
    }
    *T = f;
    *B = H - 1 - l;
    return;
  }
  int t = 0;
  while (t < H && q8b_pad_row(x + (long)t * hs, C, W, cs, bits)) t++;
  int b = t == H ? H : 0;
  while (t + b < H && q8b_pad_row(x + (long)(H - 1 - b) * hs, C, W, cs, bits)) b++;
  *T = t;
  *B = b;
}

/* ------------------------------------------------------------------------------------------ reference rows */
PT2N_INLINE void q8b_gather(const q8b_seg_t *s, int h, uint8_t *row) {
  const uint8_t *src = s->base + (long)h * s->rs + s->off;
  if (s->ps == s->len) {
    memcpy(row, src, (size_t)(s->npix * s->len));
    return;
  }
  for (long p = 0; p < s->npix; p++) memcpy(row + p * s->len, src + p * s->ps, (size_t)s->len);
}

static void q8b_capture(q8b_seg_t *s) {
  const long rl = (long)s->npix * s->len;
  uint8_t *row = (uint8_t *)malloc((size_t)rl);
  int cap = 8;
  free(s->ref);
  free(s->idx);
  s->ref = (uint8_t *)malloc((size_t)(cap * rl));
  s->idx = (uint16_t *)malloc(sizeof(uint16_t) * (size_t)s->H);
  if (!row || !s->ref || !s->idx) abort();
  s->nref = 0;
  for (int h = 0; h < s->H; h++) {
    q8b_gather(s, h, row);
    int j = h ? s->idx[h - 1] : -1; /* most rows repeat the previous one */
    if (j < 0 || memcmp(s->ref + j * rl, row, (size_t)rl)) {
      for (j = 0; j < s->nref; j++)
        if (!memcmp(s->ref + j * rl, row, (size_t)rl)) break;
      if (j == s->nref) {
        if (j == cap) {
          cap *= 2;
          s->ref = (uint8_t *)realloc(s->ref, (size_t)(cap * rl));
          if (!s->ref) abort();
        }
        memcpy(s->ref + j * rl, row, (size_t)rl);
        s->nref++;
      }
    }
    s->idx[h] = (uint16_t)j;
  }
  free(row);
}

#define Q8B_SCATTER(L)                                                                                              \
  for (long p = 0; p < s->npix; p++) memcpy(dst + p * s->ps, src + p * (L), (L))
static void q8b_fill(const q8b_seg_t *s, int a, int b) {
  const long rl = (long)s->npix * s->len;
  for (int h = a; h < b; h++) {
    const uint8_t *src = s->ref + (long)s->idx[h] * rl;
    uint8_t *dst = s->base + (long)h * s->rs + s->off;
    if (s->ps == s->len) {
      memcpy(dst, src, (size_t)rl);
      continue;
    }
    switch (s->len) { /* fixed-size copies for the usual slot widths */
    case 4: Q8B_SCATTER(4); break;
    case 8: Q8B_SCATTER(8); break;
    case 16: Q8B_SCATTER(16); break;
    case 32: Q8B_SCATTER(32); break;
    case 64: Q8B_SCATTER(64); break;
    case 128: Q8B_SCATTER(128); break;
    default: Q8B_SCATTER(s->len); break;
    }
  }
}
#undef Q8B_SCATTER

/* ------------------------------------------------------------------------------------------ row arithmetic */
/* output rows r reading source rows (s r - p + k) >> sh, k < K, of a source with Hs rows whose first Ts rows are pure:
 * the number of leading pure output rows (rows_top; rows past the source's end are padding) */
PT2N_INLINE int q8b_top(int Ts, int Hs, int K, int s, int p, int sh, int OH) {
  if (Ts >= Hs) return OH;
  const int a = (Ts << sh) - K + p; /* pure: s r - p + K - 1 < Ts << sh, i.e. r <= a / s */
  const int t = a < 0 ? 0 : a / s + 1;
  return t < OH ? t : OH;
}
/* the number of trailing pure output rows when the source's last Bs rows are pure (rows_bottom) */
PT2N_INLINE int q8b_bot(int Bs, int Hs, int K, int s, int p, int sh, int OH) {
  if (Bs >= Hs) return OH;
  const int f = ((Hs - Bs) << sh) + p; /* pure: s r - p >= (Hs - Bs) << sh, i.e. r >= ceil(f / s) */
  const int r = f <= 0 ? 0 : (f + s - 1) / s;
  return r >= OH ? 0 : OH - r;
}
/* outputs sharing a grid in groups of g rows (rows g j .. g j + g - 1): a group is pure if all its rows are */
PT2N_INLINE int q8b_gtop(int t, int g, int OH) { return (g == 1 || t >= OH) ? t : t / g * g; }
PT2N_INLINE int q8b_gbot(int b, int g, int OH) {
  if (g == 1 || b >= OH) return b;
  const int r = (OH - b + g - 1) / g * g;
  return r >= OH ? 0 : OH - r;
}
/* output rows [r0, r1) read source rows [lo, hi): widen *lo, *hi to them */
PT2N_INLINE void q8b_read(int r0, int r1, int K, int s, int p, int sh, int Hs, int *lo, int *hi) {
  if (r1 <= r0) return;
  int a = s * r0 - p, e = s * (r1 - 1) - p + K - 1;
  a = (a < 0 ? 0 : a) >> sh;
  e = (e < 0 ? 0 : e) >> sh;
  if (e > Hs - 1) e = Hs - 1;
  if (a < *lo) *lo = a;
  if (e + 1 > *hi) *hi = e + 1;
}

#endif
