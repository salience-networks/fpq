/* Dynamic int8 GEMM (q8_dgemm, attention) vs fp32 pt2n_gemm: accuracy against a double reference, the
 * per-output error bound of dgemm_error (QOnce.lean), and timing of each phase on one core.
 *   dgemm_test.exe [cpu] [reps]
 * Shapes and strides are YOLO26n's attention: qkv buffer [400 tokens][256] (head h at 128 h: q 0..31,
 * k 32..63, v 64..127), logits / P [2][400][400], output [400][128]. */
#include "pt2n_runtime.h"

#include <stdio.h>
#include <stdlib.h>

static double now_s(void) {
  LARGE_INTEGER f, c;
  QueryPerformanceFrequency(&f);
  QueryPerformanceCounter(&c);
  return (double)c.QuadPart / (double)f.QuadPart;
}

static uint64_t rng = 0x9E3779B97F4A7C15ULL;
static double urand(void) {
  rng ^= rng << 13, rng ^= rng >> 7, rng ^= rng << 17;
  return (double)(rng >> 11) * (1.0 / 9007199254740992.0);
}
static double nrand(void) {
  double u = urand(), v = urand();
  if (u < 1e-300) u = 1e-300;
  return sqrt(-2.0 * log(u)) * cos(6.283185307179586 * v);
}

static int cmp_d(const void *a, const void *b) {
  const double x = *(const double *)a, y = *(const double *)b;
  return x < y ? -1 : x > y;
}

/* check one q8_dgemm call against double: max error / bound, max relative-to-rms error */
static void check(const char *name, q8_dgemm_t *g) {
  q8_dgemm(g);
  double worst = 0.0, maxerr = 0.0, sum2 = 0.0, err2 = 0.0;
  long viol = 0, cnt = 0;
  for (long b = 0; b < g->batch; b++)
    for (long m = 0; m < g->M; m++) {
      const float *r = g->R + b * g->r_bs + m * g->r_ms;
      float mn = INFINITY, mx = -INFINITY;
      for (long k = 0; k < g->K; k++) mn = fminf(mn, r[k * g->r_ks]), mx = fmaxf(mx, r[k * g->r_ks]);
      const double D = (mx - mn) / 255.0;
      for (long n = 0; n < g->N; n++) {
        const float *w = g->W + b * g->w_bs + n * g->w_ns;
        double amax = 0.0;
        for (long k = 0; k < g->K; k++) amax = fmax(amax, fabs(w[k * g->w_ks]));
        const double E = amax / 127.0;
        double ref = 0.0, bound = 0.0;
        for (long k = 0; k < g->K; k++) {
          const double x = r[k * g->r_ks], y = w[k * g->w_ks];
          ref += x * y;
          bound += (D / 2) * fabs(y) + fabs(x) * (E / 2) + (D / 2) * (E / 2);
        }
        ref *= g->alpha, bound *= fabs(g->alpha);
        const double got = g->C[b * g->c_bs + m * g->c_ms + n * g->c_ns];
        const double e = fabs(got - ref);
        /* fp32 epilogue slack: a few ulps of the largest term */
        const double slack = 1e-5 * (fabs(ref) + fabs(g->alpha) * (fabs(mn) + D * 255) * amax * g->K) + 1e-30;
        if (e > bound + slack) viol++;
        if (bound > 0) worst = fmax(worst, e / bound);
        maxerr = fmax(maxerr, e);
        sum2 += ref * ref, err2 += e * e, cnt++;
      }
    }
  printf("%-5s outputs %ld  rms(ref) %.4g  rms(err) %.4g (%.3f%%)  max err %.4g  max err/bound %.3f  bound violations %ld\n",
         name, cnt, sqrt(sum2 / cnt), sqrt(err2 / cnt), 100.0 * sqrt(err2 / sum2), maxerr, worst, viol);
}

static double med_time(void (*fn)(void *), void *ctx, int reps) {
  double t[64];
  if (reps > 64) reps = 64;
  for (int i = 0; i < 3; i++) fn(ctx);
  for (int i = 0; i < reps; i++) {
    const double t0 = now_s();
    for (int j = 0; j < 20; j++) fn(ctx);
    t[i] = (now_s() - t0) / 20.0;
  }
  qsort(t, reps, sizeof(double), cmp_d);
  return t[reps / 2] * 1e6;
}

static void run_q8(void *c) { q8_dgemm((q8_dgemm_t *)c); }
static void run_q8_quant(void *c) { q8_dgemm_qtask(c, 0); }
static void run_q8_gemm(void *c) {
  q8_dgemm_t *g = (q8_dgemm_t *)c;
  for (long t = 0; t < g->ntg; t++) q8_dgemm_gtask(c, t);
}
static void run_f32(void *c) { pt2n_gemm((pt2n_gemm_t *)c); }
static void run_smq(void *c) { q8_smq((q8_smq_t *)c); }
typedef struct {
  const float *x;
  float *y;
  long rows, n;
} sm_ref_t;
static void run_sm(void *c) {
  const sm_ref_t *s = (const sm_ref_t *)c;
  for (long r = 0; r < s->rows; r++) pt2n_softmax_row(s->x + r * s->n, 1, s->y + r * s->n, 1, s->n);
}

int main(int argc, char **argv) {
  const int cpu = argc > 1 ? atoi(argv[1]) : 10, reps = argc > 2 ? atoi(argv[2]) : 31;
  SetThreadAffinityMask(GetCurrentThread(), (DWORD_PTR)1 << cpu);
  const long T = 400, CH = 256;
  float *qkv = (float *)_aligned_malloc(sizeof(float) * T * CH, 64);
  float *logit = (float *)_aligned_malloc(sizeof(float) * 2 * T * T, 64);
  float *P = (float *)_aligned_malloc(sizeof(float) * 2 * T * T, 64);
  float *out = (float *)_aligned_malloc(sizeof(float) * T * 128, 64);
  uint8_t *scr = (uint8_t *)_aligned_malloc(8 << 20, 64);
  for (long i = 0; i < T * CH; i++) qkv[i] = (float)nrand();
  /* P: softmax rows of random logits with a few strong keys (peaked attention) */
  for (long b = 0; b < 2; b++)
    for (long m = 0; m < T; m++) {
      float *p = P + (b * T + m) * T;
      double mx = -1e30, s = 0.0;
      for (long k = 0; k < T; k++) {
        p[k] = (float)(2.0 * nrand() + (urand() < 0.02 ? 6.0 : 0.0));
        mx = fmax(mx, p[k]);
      }
      for (long k = 0; k < T; k++) s += (p[k] = (float)exp(p[k] - mx));
      for (long k = 0; k < T; k++) p[k] = (float)(p[k] / s);
    }

  q8_dgemm_t qk = {.M = T, .N = T, .K = 32, .batch = 2, .alpha = 0.1767766922712326f, .R = qkv, .r_bs = 128,
                   .r_ms = CH, .r_ks = 1, .W = qkv + 32, .w_bs = 128, .w_ks = 1, .w_ns = CH, .C = logit,
                   .c_bs = T * T, .c_ms = T, .c_ns = 1, .scratch = scr};
  q8_dgemm_t pv = {.M = T, .N = 64, .K = T, .batch = 2, .alpha = 1.0f, .R = P, .r_bs = T * T, .r_ms = T,
                   .r_ks = 1, .W = qkv + 64, .w_bs = 128, .w_ks = CH, .w_ns = 1, .C = out, .c_bs = 64,
                   .c_ms = 128, .c_ns = 1, .scratch = scr};
  check("QK^T", &qk);
  check("PV", &pv);

  pt2n_gemm_t fqk = {.M = T, .N = T, .K = 32, .batch = 2, .alpha = 0.1767766922712326f, .A = qkv, .a_bs = 128,
                     .a_rs = CH, .a_cs = 1, .B = qkv + 32, .b_bs = 128, .b_rs = 1, .b_cs = CH, .C = logit,
                     .c_bs = T * T, .c_rs = T, .scratch = (float *)scr};
  pt2n_gemm_t fpv = {.M = T, .N = 64, .K = T, .batch = 2, .alpha = 1.0f, .A = P, .a_bs = T * T, .a_rs = T,
                     .a_cs = 1, .B = qkv + 64, .b_bs = 128, .b_rs = CH, .b_cs = 1, .C = out, .c_bs = 64,
                     .c_rs = 128, .scratch = (float *)scr};
  const double f1 = med_time(run_f32, &fqk, reps), f2 = med_time(run_f32, &fpv, reps);
  const double a1 = med_time(run_q8, &qk, reps), a2 = med_time(run_q8, &pv, reps);
  q8_dgemm(&qk);
  const double a1q = med_time(run_q8_quant, &qk, reps), a1g = med_time(run_q8_gemm, &qk, reps);
  q8_dgemm(&pv);
  const double a2q = med_time(run_q8_quant, &pv, reps), a2g = med_time(run_q8_gemm, &pv, reps);
  printf("QK^T  fp32 %.1f us   int8 %.1f us  (quantize %.1f + gemm %.1f)  %.1f GMAC/s in gemm\n", f1, a1, a1q,
         a1g, 2.0 * T * T * 32 / a1g / 1e3);
  {
    q8_dgemm_t r = pv, c = pv;
    r.npn = 0, c.rblk = 0;
    printf("PV quantize split: rows %.1f us, panels %.1f us\n", med_time(run_q8_quant, &r, reps),
           med_time(run_q8_quant, &c, reps));
  }
  printf("PV    fp32 %.1f us   int8 %.1f us  (quantize %.1f + gemm %.1f)  %.1f GMAC/s in gemm\n", f2, a2, a2q,
         a2g, 2.0 * T * 64 * T / a2g / 1e3);

  /* fused softmax -> codes on the QK^T logits vs fp32 softmax + q8_dgemm_row */
  q8_dgemm(&qk); /* logits */
  uint8_t *codes = (uint8_t *)_aligned_malloc(2 * T * T + 64 + 2 * T * 8, 64);
  q8_smq_t sq = {.x = logit, .out = codes, .rows = 2 * T, .n = T, .Kp = T, .alpha = 1.0f};
  sm_ref_t sr = {.x = logit, .y = P, .rows = 2 * T, .n = T};
  const double tsq = med_time(run_smq, &sq, reps), tsm = med_time(run_sm, &sr, reps);
  run_sm(&sr);
  q8_dgemm(&pv); /* rows of P quantized by q8_dgemm_row */
  long diff = 0, diff2 = 0;
  for (long i = 0; i < 2 * T * T; i++) {
    const int d = (int)codes[i] - (int)pv.rq[i];
    diff += d != 0, diff2 += d > 1 || d < -1;
  }
  const float *Ls = (const float *)(codes + q8_smq_grid_off(2 * T, T)), *Ds = Ls + 2 * T;
  double gl = 0, gd = 0;
  for (long r = 0; r < 2 * T; r++)
    gl = fmax(gl, fabs(Ls[r] - pv.rl[r]) / pv.rd[r]), gd = fmax(gd, fabs(Ds[r] / pv.rd[r] - 1.0));
  printf("softmax: fused->codes %.1f us, fp32 softmax %.1f us (+ row quantize above); codes differing %ld of %ld "
         "(by >1: %ld), max |dL|/D %.2e, max |dD/D| %.2e\n",
         tsq, tsm, diff, 2 * T * T, diff2, gl, gd);
  return 0;
}
