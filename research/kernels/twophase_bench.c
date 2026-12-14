/* Two-phase pointwise conv experiment (round 11): GEMM for a batch of tiles into an L1 int32 buffer, then a
 * streaming epilogue (dequantise, SiLU, running max, deferred quantize-once flush) over the buffer. Compared with
 * the current q8_pw_body, which runs each tile's epilogue right after its microkernel. Same arithmetic, so the
 * codes and steps must be bit-identical.
 *
 *   python -m ziglang cc -O3 -march=native -std=gnu11 -fno-math-errno -I research/qnative/runtime \
 *       research/kernels/twophase_bench.c -o tp.exe && tp.exe [cpu] [IC] [OC] [H] [W] [batch_tiles]
 */
#include "pt2n_runtime.h"

#include <stdio.h>

static double now_s(void) {
  LARGE_INTEGER f, c;
  QueryPerformanceFrequency(&f);
  QueryPerformanceCounter(&c);
  return (double)c.QuadPart / (double)f.QuadPart;
}

#define MAXB 16 /* tiles per batch */
static _Alignas(64) int32_t g_abuf[MAXB * Q8_TW * Q8_MAXOC];

/* phase 1 for tiles [t0, t0 + nb): raw accumulators, layout [tile][panel][12 x 8] */
__attribute__((noinline)) static void phase1(const q8_conv_t *c, long t0, int nb, long P) {
  const long np = c->npanels;
  for (int b = 0; b < nb; b++) {
    const long p0 = (t0 + b) * Q8_TW;
    const uint8_t *rows[Q8_TW];
    for (int i = 0; i < Q8_TW; i++) rows[i] = c->qi + PT2N_MIN(p0 + i, P - 1) * c->qi_pix;
    for (long pn = 0; pn < np; pn++) {
      __m256i acc[12];
      q8_ukr_6x16(1, c->ICp, rows, c->w + pn * c->K4 * 64, acc);
      __m256i *dst = (__m256i *)(g_abuf + ((long)b * np + pn) * 96);
      for (int j = 0; j < 12; j++) _mm256_store_si256(dst + j, acc[j]);
    }
  }
}

/* phase 2: per pixel of the batch, dequantise + SiLU + max, fp32 row into ybuf; then the deferred flush */
__attribute__((noinline)) static void phase2(const q8_conv_t *c, long t0, int nb, long P, float *ybuf, float *qmx, long *qpix, float **qrow) {
  const long np = c->npanels, ocp = np * 16;
  int qn = 0;
  for (int b = 0; b < nb; b++) {
    const long p0 = (t0 + b) * Q8_TW;
    const int nt = (int)PT2N_MIN(Q8_TW, P - p0);
    for (int i = 0; i < nt; i++) {
      const __m256 d = _mm256_set1_ps(c->qi_step[(p0 + i) * c->qi_spix]);
      float *yr = ybuf + (long)(qn + i) * ocp;
      __m256 mx = _mm256_setzero_ps();
      for (long pn = 0; pn < np; pn++) {
        const __m256i *a = (const __m256i *)(g_abuf + ((long)b * np + pn) * 96) + 2 * i;
        const __m256 sw0 = _mm256_loadu_ps(c->sw + pn * 16), sw1 = _mm256_loadu_ps(c->sw + pn * 16 + 8);
#ifdef TP_MAGIC
#define TP_CVT(x) q8_i2f22(x)
#else
#define TP_CVT(x) _mm256_cvtepi32_ps(x)
#endif
#ifdef TP_X2
#define TP_SILU(x) q8_silu2x_gce_ps(x)
#else
#define TP_SILU(x) q8_silu_ps(x)
#endif
        __m256 v0 = _mm256_fmadd_ps(TP_CVT(_mm256_load_si256(a)), _mm256_mul_ps(d, sw0),
                                    _mm256_loadu_ps(c->b + pn * 16));
        __m256 v1 = _mm256_fmadd_ps(TP_CVT(_mm256_load_si256(a + 1)), _mm256_mul_ps(d, sw1),
                                    _mm256_loadu_ps(c->b + pn * 16 + 8));
        v0 = TP_SILU(v0);
        v1 = TP_SILU(v1);
        mx = _mm256_max_ps(mx, _mm256_max_ps(v0, v1));
        _mm256_store_ps(yr + pn * 16, v0);
        _mm256_store_ps(yr + pn * 16 + 8, v1);
      }
      qmx[qn + i] = q8_hmax(mx);
      qpix[qn + i] = p0 + i;
      qrow[qn + i] = yr;
    }
    qn += nt;
  }
#ifdef TP_X2
  q8_qo_flush(c, qmx, qpix, qrow, qn, 1);
#else
  q8_qo_flush(c, qmx, qpix, qrow, qn, 0);
#endif
}

static int g_mode; /* 1: phase 1 only, 2: phase 2 only, 3: both */
static int g_nb = 8;
static void twophase(const q8_conv_t *c) {
  const long P = (long)c->OH * c->OW, ntiles = PT2N_CDIV(P, Q8_TW);
  static _Alignas(64) float ybuf[MAXB * Q8_TW * Q8_MAXOC];
  _Alignas(32) float qmx[MAXB * Q8_TW + 8];
  long qpix[MAXB * Q8_TW];
  float *qrow[MAXB * Q8_TW];
  for (long t = 0; t < ntiles; t += g_nb) {
    const int nb = (int)PT2N_MIN(g_nb, ntiles - t);
    if (g_mode & 1) phase1(c, t, nb, P);
    if (g_mode & 2) phase2(c, t, nb, P, ybuf, qmx, qpix, qrow);
  }
}

int main(int argc, char **argv) {
  const int cpu = argc > 1 ? atoi(argv[1]) : 10, IC = argc > 2 ? atoi(argv[2]) : 32, OC = argc > 3 ? atoi(argv[3]) : 32;
  const int H = argc > 4 ? atoi(argv[4]) : 160, W = argc > 5 ? atoi(argv[5]) : 160;
  g_nb = argc > 6 ? atoi(argv[6]) : 8;
  if (g_nb > MAXB) g_nb = MAXB;
  SetThreadAffinityMask(GetCurrentThread(), 1ull << cpu);
  SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST);
  const int npn = (OC + 15) / 16, ICp = (IC + 3) & ~3;
  const long Kt = ICp, P = (long)H * W;
  float *y = (float *)_aligned_malloc(sizeof(float) * P * OC, 64);
  int8_t *w = (int8_t *)_aligned_malloc(npn * Kt * 16, 64);
  float *sw = (float *)_aligned_malloc(sizeof(float) * npn * 16, 64), *b = (float *)_aligned_malloc(sizeof(float) * npn * 16, 64);
  float *cs = (float *)_aligned_malloc(sizeof(float) * npn * 16, 64);
  uint32_t seed = 12345;
#define RND() (seed = seed * 1664525u + 1013904223u, (seed >> 8) * (1.0f / 16777216.0f))
  for (long i = 0; i < npn * Kt * 16; i++) w[i] = (int8_t)((int)(RND() * 255.0f) - 127);
  for (int i = 0; i < npn * 16; i++) sw[i] = 0.035f / sqrtf((float)Kt), b[i] = 0.1f, cs[i] = 0.0f;
  uint8_t *qi = (uint8_t *)_aligned_malloc((size_t)P * IC + 64, 64);
  float *qs = (float *)_aligned_malloc(sizeof(float) * P, 64);
  for (long i = 0; i < P * IC; i++) qi[i] = (uint8_t)(RND() * 255.0f);
  for (long i = 0; i < P; i++) qs[i] = 0.01f * (0.5f + RND());
  uint8_t *qo[2];
  float *qst[2];
  for (int k = 0; k < 2; k++) {
    qo[k] = (uint8_t *)_aligned_malloc((size_t)P * OC + 64, 64);
    qst[k] = (float *)_aligned_malloc(sizeof(float) * P, 64);
    memset(qo[k], 0, (size_t)P * OC);
    memset(qst[k], 0, sizeof(float) * P);
  }
  q8_conv_t c = {.x = NULL, .N = 1, .IH = H, .IW = W, .IC = IC, .y = y, .yn = P * OC, .yh = (long)W * OC, .yw = OC,
                 .OH = H, .OW = W, .OC = OC, .w = w, .sw = sw, .b = b, .cs = cs, .KH = 1, .KW = 1, .SH = 1, .SW = 1,
                 .act = PT2N_ACT_SILU};
  c.qi = qi, c.qi_pix = IC, c.qi_step = qs, c.qi_spix = 1, c.qi_floor = -0.2785f, c.qi_nseg = 1;
  c.seg_k0[0] = 0, c.seg_k1[0] = ICp, c.seg_slot[0] = 0;
  c.qo = qo[0], c.qo_step = qst[0], c.qo_pix = OC, c.qo_spix = 1, c.qo_floor = -0.2785f, c.y_store = 0;
  /* baseline (q8_conv derives ICp, K4, npanels, pwfast) */
  double best0 = 1e30;
  for (int r = 0; r < 40; r++) {
    q8_conv_t cc = c;
    const double t0 = now_s();
    q8_conv(&cc);
    const double t = now_s() - t0;
    if (r >= 3 && t < best0) best0 = t;
  }
  q8_conv_t cd = c;
  cd.ICp = ICp, cd.K4 = Kt / 4, cd.npanels = npn, cd.qo = qo[1], cd.qo_step = qst[1];
  double best[4] = {1e30, 1e30, 1e30, 1e30};
  for (int r = 0; r < 40; r++)
    for (g_mode = 1; g_mode <= 3; g_mode++) {
      const double t0 = now_s();
      twophase(&cd);
      const double t = now_s() - t0;
      if (r >= 3 && t < best[g_mode]) best[g_mode] = t;
    }
  long dc = 0, ds = 0;
  for (long i = 0; i < P * OC; i++) dc += qo[0][i] != qo[1][i];
  for (long i = 0; i < P; i++) ds += memcmp(&qst[0][i], &qst[1][i], 4) != 0;
  printf("1x1 %d->%d @%dx%d, batch %d tiles: current %.1f us | gemm-only %.1f  epilogue-only %.1f  two-phase %.1f us"
         " | codes differ %ld/%ld, steps differ %ld/%ld\n",
         IC, OC, H, W, g_nb, best0 * 1e6, best[1] * 1e6, best[2] * 1e6, best[3] * 1e6, dc, P * OC, ds, P);
  return 0;
}
