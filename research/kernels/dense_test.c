/* Test + benchmark entry points for runtime/q8_dense.h, loaded with ctypes by dense_check.py / dense_bench.py.
 *   python -m ziglang cc -O3 -march=native -std=gnu11 -fno-math-errno -fno-trapping-math -shared
 *       -I research/qnative/runtime research/kernels/dense_test.c -o <dir>/dense_test.dll
 * (the engine's flags, compiler.build_shared). Every entry point runs with FTZ/DAZ like pt2n_run. Tensors are passed
 * NHWC with explicit pixel strides (>= C) so non-dense layouts (channel slices) are exercised too. */
#include "pt2n_runtime.h"
#include "q8_dense.h"

#include <stdio.h>

#define API __declspec(dllexport)

static unsigned dt_csr_enter(void) {
  const unsigned c = _mm_getcsr();
  _mm_setcsr(c | PT2N_MXCSR_FTZ_DAZ);
  return c;
}

API int dt_init(int threads) { return pt2n_pool_init(threads, -1); }
API int dt_threads(void) { return pt2n_pool.nthreads; }
API void dt_shutdown(void) { pt2n_pool_shutdown(); }

static double dt_now(void) { return (double)pt2n_now_ns() * 1e-9; }

/* tables: [i0 | i1 | l0 | l1] for inspection (out entries each) */
API void dt_axis(int in, int out, int align, double sf, int32_t *i0, int32_t *i1, float *l0, float *l1) {
  void *mem = malloc(sizeof(int32_t) * (size_t)PT2N_AXIS_WORDS(out));
  pt2n_axis_t a;
  pt2n_axis_init(&a, mem, in, out, align, sf);
  for (int d = 0; d < out; d++) i0[d] = a.i0[d], i1[d] = a.i1[d], l0[d] = a.l0[d], l1[d] = a.l1[d];
  free(mem);
}

/* ---------------------------------------------------------------- bilinear */
typedef struct {
  pt2n_bilin_t u;
  void *mh, *mw;
} dt_bilin_job;

static void dt_bilin_setup(dt_bilin_job *j, const float *x, int N, int C, int IH, int IW, long xw, float *y, int OH,
                           int OW, long yw, const float *r, long rw, int align, double sf, int order, int clv, int direct) {
  memset(j, 0, sizeof *j);
  pt2n_bilin_t *u = &j->u;
  u->x = x, u->xw = xw, u->xh = (long)IW * xw, u->xn = (long)IH * IW * xw, u->N = N, u->IH = IH, u->IW = IW, u->C = C;
  u->y = y, u->yw = yw, u->yh = (long)OW * yw, u->yn = (long)OH * OW * yw, u->OH = OH, u->OW = OW;
  u->r = r, u->rw = rw, u->rh = (long)OW * rw, u->rn = (long)OH * OW * rw;
  j->mh = malloc(sizeof(int32_t) * (size_t)PT2N_AXIS_WORDS(OH));
  j->mw = malloc(sizeof(int32_t) * (size_t)PT2N_AXIS_WORDS(OW));
  pt2n_axis_init(&u->th, j->mh, IH, OH, align, sf);
  pt2n_axis_init(&u->tw, j->mw, IW, OW, align, sf);
  u->order = order, u->clv = clv, u->direct = direct;
}

API int dt_bilinear(const float *x, int N, int C, int IH, int IW, long xw, float *y, int OH, int OW, long yw,
                    const float *r, long rw, int align, double sf, int order, int clv, int direct) {
  const unsigned csr = dt_csr_enter();
  dt_bilin_job j;
  dt_bilin_setup(&j, x, N, C, IH, IW, xw, y, OH, OW, yw, r, rw, align, sf, order, clv, direct);
  const pt2n_task_fn fn = pt2n_bilinear(&j.u);
  free(j.mh), free(j.mw);
  _mm_setcsr(csr);
  return fn == pt2n_bilin_g_task ? 0 : (fn == pt2n_bilin_gd_task ? 1 : 2);
}

/* times[0..iters): seconds per call */
API void dt_bench_bilinear(const float *x, int N, int C, int IH, int IW, float *y, int OH, int OW, const float *r,
                           int align, double sf, int order, int iters, double *times) {
  const unsigned csr = dt_csr_enter();
  dt_bilin_job j;
  dt_bilin_setup(&j, x, N, C, IH, IW, C, y, OH, OW, C, r, C, align, sf, order, 8, 0);
  for (int i = 0; i < iters; i++) {
    const double t0 = dt_now();
    pt2n_bilinear(&j.u);
    times[i] = dt_now() - t0;
  }
  free(j.mh), free(j.mw);
  _mm_setcsr(csr);
}

/* ---------------------------------------------------------------- argmax / fused upsample + argmax */
API void dt_argmax(const float *x, int N, int C, int H, int W, long xw, uint8_t *y) {
  const unsigned csr = dt_csr_enter();
  pt2n_argmax_t a = {.x = x, .xw = xw, .xh = (long)W * xw, .xn = (long)H * W * xw, .N = N, .H = H, .W = W, .C = C,
                     .y = y, .yh = W, .yn = (long)H * W};
  pt2n_argmax_u8(&a);
  _mm_setcsr(csr);
}

typedef struct {
  pt2n_upargmax_t u;
  void *mh, *mw;
} dt_uparg_job;
static void dt_uparg_setup(dt_uparg_job *j, const float *x, int N, int C, int IH, int IW, long xw, uint8_t *y, int OH,
                           int OW, int align, double sf, int dom) {
  memset(j, 0, sizeof *j);
  pt2n_upargmax_t *u = &j->u;
  u->x = x, u->xw = xw, u->xh = (long)IW * xw, u->xn = (long)IH * IW * xw, u->N = N, u->IH = IH, u->IW = IW, u->C = C;
  u->y = y, u->yh = OW, u->yn = (long)OH * OW, u->OH = OH, u->OW = OW;
  j->mh = malloc(sizeof(int32_t) * (size_t)PT2N_AXIS_WORDS(OH));
  j->mw = malloc(sizeof(int32_t) * (size_t)PT2N_AXIS_WORDS(OW));
  pt2n_axis_init(&u->th, j->mh, IH, OH, align, sf);
  pt2n_axis_init(&u->tw, j->mw, IW, OW, align, sf);
  u->dom = dom;
}
API int dt_upargmax(const float *x, int N, int C, int IH, int IW, long xw, uint8_t *y, int OH, int OW, int align,
                    double sf, int dom) {
  if (C > PT2N_UPARG_MAXC) return -1;
  const unsigned csr = dt_csr_enter();
  dt_uparg_job j;
  dt_uparg_setup(&j, x, N, C, IH, IW, xw, y, OH, OW, align, sf, dom);
  const int wide = pt2n_upargmax(&j.u) < 0 ? -1 : j.u.wide;
  free(j.mh), free(j.mw);
  _mm_setcsr(csr);
  return wide;
}
API void dt_bench_upargmax(const float *x, int N, int C, int IH, int IW, uint8_t *y, int OH, int OW, int align,
                           double sf, int dom, int iters, double *times) {
  const unsigned csr = dt_csr_enter();
  dt_uparg_job j;
  dt_uparg_setup(&j, x, N, C, IH, IW, C, y, OH, OW, align, sf, dom);
  for (int i = 0; i < iters; i++) {
    const double t0 = dt_now();
    pt2n_upargmax(&j.u);
    times[i] = dt_now() - t0;
  }
  free(j.mh), free(j.mw);
  _mm_setcsr(csr);
}

/* ---------------------------------------------------------------- depth tail */
typedef struct {
  pt2n_dtail_t u;
  void *mh, *mw;
} dt_dtail_job;
static void dt_dtail_setup(dt_dtail_job *j, const float *x, int N, int IH, int IW, long xw, float *y, int OH, int OW,
                           float lo, float hi, float a, float b, int align, double sf) {
  memset(j, 0, sizeof *j);
  pt2n_dtail_t *u = &j->u;
  u->x = x, u->xw = xw, u->xh = (long)IW * xw, u->xn = (long)IH * IW * xw, u->N = N, u->IH = IH, u->IW = IW;
  u->y = y, u->yh = OW, u->yn = (long)OH * OW, u->OH = OH, u->OW = OW;
  u->lo = lo, u->hi = hi, u->a = a, u->b = b;
  j->mh = malloc(sizeof(int32_t) * (size_t)PT2N_AXIS_WORDS(OH));
  j->mw = malloc(sizeof(int32_t) * (size_t)PT2N_AXIS_WORDS(OW));
  pt2n_axis_init(&u->th, j->mh, IH, OH, align, sf);
  pt2n_axis_init(&u->tw, j->mw, IW, OW, align, sf);
}
API int dt_depth_tail(const float *x, int N, int IH, int IW, long xw, float *y, int OH, int OW, float lo, float hi,
                      float a, float b, int align, double sf) {
  const unsigned csr = dt_csr_enter();
  dt_dtail_job j;
  dt_dtail_setup(&j, x, N, IH, IW, xw, y, OH, OW, lo, hi, a, b, align, sf);
  const int rc = pt2n_depth_tail(&j.u) < 0 ? -1 : j.u.wide;
  free(j.mh), free(j.mw);
  _mm_setcsr(csr);
  return rc;
}
API void dt_bench_depth_tail(const float *x, int N, int IH, int IW, float *y, int OH, int OW, float lo, float hi,
                             float a, float b, int align, double sf, int iters, double *times) {
  const unsigned csr = dt_csr_enter();
  dt_dtail_job j;
  dt_dtail_setup(&j, x, N, IH, IW, 1, y, OH, OW, lo, hi, a, b, align, sf);
  for (int i = 0; i < iters; i++) {
    const double t0 = dt_now();
    pt2n_depth_tail(&j.u);
    times[i] = dt_now() - t0;
  }
  free(j.mh), free(j.mw);
  _mm_setcsr(csr);
}

/* exp alone (n floats) */
API void dt_exp_cr(const float *x, float *y, long long n) {
  const unsigned csr = dt_csr_enter();
  long long i = 0;
  for (; i + 8 <= n; i += 8) _mm256_storeu_ps(y + i, pt2n_exp_cr_ps(_mm256_loadu_ps(x + i)));
  if (i < n) {
    _Alignas(32) float t[8] = {0};
    for (long long k = i; k < n; k++) t[k - i] = x[k];
    _mm256_store_ps(t, pt2n_exp_cr_ps(_mm256_load_ps(t)));
    for (long long k = i; k < n; k++) y[k] = t[k - i];
  }
  _mm_setcsr(csr);
}
/* exhaustive: every float in [lo, hi] (same sign), our exp vs round_f32(exp(double)) from the C library;
 * out[0] = count, out[1] = mismatches, out[2] = max |ulp| */
API void dt_exp_sweep(float lo, float hi, long long *out) {
  const unsigned csr = dt_csr_enter();
  uint32_t a, b;
  memcpy(&a, &lo, 4), memcpy(&b, &hi, 4);
  if (a > b) { const uint32_t t = a; a = b, b = t; }
  long long cnt = 0, bad = 0, mx = 0;
  _Alignas(32) float xs[8], ys[8];
  for (uint64_t k = a; k <= b; k += 8) {
    int m = 0;
    for (; m < 8 && k + m <= b; m++) {
      const uint32_t w = (uint32_t)(k + m);
      memcpy(&xs[m], &w, 4);
    }
    for (int q = m; q < 8; q++) xs[q] = 0.0f;
    _mm256_store_ps(ys, pt2n_exp_cr_ps(_mm256_load_ps(xs)));
    for (int q = 0; q < m; q++) {
      const float ref = (float)exp((double)xs[q]);
      int32_t ri, yi;
      memcpy(&ri, &ref, 4), memcpy(&yi, &ys[q], 4);
      const long long d = (long long)ri - yi;
      cnt++;
      if (d) bad++, mx = PT2N_MAX(mx, d < 0 ? -d : d);
    }
  }
  out[0] = cnt, out[1] = bad, out[2] = mx;
  _mm_setcsr(csr);
}

/* ---------------------------------------------------------------- depth-to-space / ConvTranspose lowering */
API void dt_d2s(const float *z, int N, int IH, int IW, int Cout, int s, float *y) {
  const unsigned csr = dt_csr_enter();
  pt2n_d2s_t d = {.x = z, .xw = (long)s * s * Cout, .xh = (long)IW * s * s * Cout, .xn = (long)IH * IW * s * s * Cout,
                  .N = N, .IH = IH, .IW = IW, .y = y, .yw = Cout, .yh = (long)s * IW * Cout,
                  .yn = (long)s * IH * s * IW * Cout, .Cout = Cout, .s = s};
  pt2n_d2s(&d);
  _mm_setcsr(csr);
}

/* ConvTranspose2d(Cin, Cout, k = s, stride = s) with torch weight W [Cin][Cout][s][s] and bias [Cout] on x NHWC
 * [N][IH][IW][Cin] -> y NHWC [N][s IH][s IW][Cout], through the engine's fp32 conv kernel (pt2n_conv):
 *   mode 0: one 1x1 conv to s*s*Cout channels (weights W1 = re-layout below) into z, then pt2n_d2s;
 *   mode 1: s 1x1 convs (conv a: rows [a s Cout, (a + 1) s Cout) of W1) writing straight into y (strided output). */
static float *dt_pack_1x1(const float *W1, int OC, int IC, float **braw, const float *b1) {
  const int np = (OC + 15) / 16;
  float *w = (float *)_aligned_malloc(sizeof(float) * (size_t)np * IC * 16, 64);
  float *b = (float *)_aligned_malloc(sizeof(float) * (size_t)np * 16, 64);
  for (int p = 0; p < np; p++)
    for (int k = 0; k < IC; k++)
      for (int jj = 0; jj < 16; jj++) {
        const int o = p * 16 + jj;
        w[((size_t)p * IC + k) * 16 + jj] = o < OC ? W1[(size_t)o * IC + k] : 0.0f;
      }
  for (int o = 0; o < np * 16; o++) b[o] = o < OC ? b1[o] : 0.0f;
  *braw = b;
  return w;
}
static void dt_conv1x1(const float *x, int N, int IH, int IW, int IC, const float *w, const float *b, int OC, float *y,
                       long yn, long yh, long yw) {
  pt2n_conv_t c;
  memset(&c, 0, sizeof c);
  c.x = x, c.xw = IC, c.xh = (long)IW * IC, c.xn = (long)IH * IW * IC, c.xc = 1;
  c.N = N, c.IH = IH, c.IW = IW, c.IC = IC;
  c.y = y, c.yn = yn, c.yh = yh, c.yw = yw, c.OH = IH, c.OW = IW, c.OC = OC;
  c.w = w, c.b = b, c.KH = c.KW = 1, c.SH = c.SW = 1, c.PH = c.PW = 0, c.DH = c.DW = 1;
  c.act = PT2N_ACT_NONE, c.G = 1;
  pt2n_conv(&c);
}
typedef struct {
  int N, IH, IW, Cin, Cout, s, mode;
  float *wp[8], *bp[8]; /* mode 0: [0] = all s*s*Cout rows; mode 1: [a] = rows of output row phase a */
  float *z;             /* mode 0: the [N][IH][IW][s*s*Cout] intermediate */
} dt_convT_job;

static void dt_convT_prepare(dt_convT_job *j, int N, int IH, int IW, int Cin, const float *W, const float *bias,
                             int Cout, int s, int mode) {
  memset(j, 0, sizeof *j);
  j->N = N, j->IH = IH, j->IW = IW, j->Cin = Cin, j->Cout = Cout, j->s = s, j->mode = mode;
  const int OC = s * s * Cout;
  /* the re-layout: W1[(a s + b) Cout + co][ci] = W[ci][co][a][b], b1[(a s + b) Cout + co] = bias[co] */
  float *W1 = (float *)malloc(sizeof(float) * (size_t)OC * Cin), *b1 = (float *)malloc(sizeof(float) * (size_t)OC);
  for (int a = 0; a < s; a++)
    for (int bb = 0; bb < s; bb++)
      for (int co = 0; co < Cout; co++) {
        const int o = (a * s + bb) * Cout + co;
        for (int ci = 0; ci < Cin; ci++) W1[(size_t)o * Cin + ci] = W[(((size_t)ci * Cout + co) * s + a) * s + bb];
        b1[o] = bias[co];
      }
  if (mode == 0) {
    j->wp[0] = dt_pack_1x1(W1, OC, Cin, &j->bp[0], b1);
    j->z = (float *)malloc(sizeof(float) * (size_t)N * IH * IW * OC);
  } else {
    for (int a = 0; a < s; a++)
      j->wp[a] = dt_pack_1x1(W1 + (size_t)a * s * Cout * Cin, s * Cout, Cin, &j->bp[a], b1 + (size_t)a * s * Cout);
  }
  free(W1), free(b1);
}
static void dt_convT_run(dt_convT_job *j, const float *x, float *y) {
  const int N = j->N, IH = j->IH, IW = j->IW, Cin = j->Cin, Cout = j->Cout, s = j->s, OC = s * s * Cout;
  const long yw = Cout, yh = (long)s * IW * Cout, yn = (long)s * IH * yh;
  if (j->mode == 0) {
    dt_conv1x1(x, N, IH, IW, Cin, j->wp[0], j->bp[0], OC, j->z, (long)IH * IW * OC, (long)IW * OC, OC);
    pt2n_d2s_t d = {.x = j->z, .xw = OC, .xh = (long)IW * OC, .xn = (long)IH * IW * OC, .N = N, .IH = IH, .IW = IW,
                    .y = y, .yw = yw, .yh = yh, .yn = yn, .Cout = Cout, .s = s};
    pt2n_d2s(&d);
  } else {
    /* conv a writes output rows s*h + a: base y + a*yh, row stride s*yh, pixel stride s*Cout (its s*Cout channels
     * are the s horizontally adjacent output pixels (2w + b), b = 0..s-1, each Cout wide) */
    for (int a = 0; a < s; a++) dt_conv1x1(x, N, IH, IW, Cin, j->wp[a], j->bp[a], s * Cout, y + a * yh, yn, s * yh, s * yw);
  }
}
static void dt_convT_free(dt_convT_job *j) {
  for (int a = 0; a < 8; a++)
    if (j->wp[a]) _aligned_free(j->wp[a]), _aligned_free(j->bp[a]);
  free(j->z);
}
API void dt_convT(const float *x, int N, int IH, int IW, int Cin, const float *W, const float *bias, int Cout, int s,
                  float *y, int mode) {
  const unsigned csr = dt_csr_enter();
  dt_convT_job j;
  dt_convT_prepare(&j, N, IH, IW, Cin, W, bias, Cout, s, mode);
  dt_convT_run(&j, x, y);
  dt_convT_free(&j);
  _mm_setcsr(csr);
}
API void dt_bench_convT(const float *x, int N, int IH, int IW, int Cin, const float *W, const float *bias, int Cout,
                        int s, float *y, int mode, int iters, double *times) {
  const unsigned csr = dt_csr_enter();
  dt_convT_job j;
  dt_convT_prepare(&j, N, IH, IW, Cin, W, bias, Cout, s, mode);
  for (int i = 0; i < iters; i++) {
    const double t0 = dt_now();
    dt_convT_run(&j, x, y);
    times[i] = dt_now() - t0;
  }
  dt_convT_free(&j);
  _mm_setcsr(csr);
}
API void dt_bench_d2s(const float *z, int N, int IH, int IW, int Cout, int s, float *y, int iters, double *times) {
  const unsigned csr = dt_csr_enter();
  pt2n_d2s_t d = {.x = z, .xw = (long)s * s * Cout, .xh = (long)IW * s * s * Cout, .xn = (long)IH * IW * s * s * Cout,
                  .N = N, .IH = IH, .IW = IW, .y = y, .yw = Cout, .yh = (long)s * IW * Cout,
                  .yn = (long)s * IH * s * IW * Cout, .Cout = Cout, .s = s};
  for (int i = 0; i < iters; i++) {
    const double t0 = dt_now();
    pt2n_d2s(&d);
    times[i] = dt_now() - t0;
  }
  _mm_setcsr(csr);
}
API void dt_bench_argmax(const float *x, int N, int C, int H, int W, uint8_t *y, int iters, double *times) {
  const unsigned csr = dt_csr_enter();
  pt2n_argmax_t a = {.x = x, .xw = C, .xh = (long)W * C, .xn = (long)H * W * C, .N = N, .H = H, .W = W, .C = C,
                     .y = y, .yh = W, .yn = (long)H * W};
  for (int i = 0; i < iters; i++) {
    const double t0 = dt_now();
    pt2n_argmax_u8(&a);
    times[i] = dt_now() - t0;
  }
  _mm_setcsr(csr);
}
