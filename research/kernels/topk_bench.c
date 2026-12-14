/* Single-thread timing of pt2n_topk_row (pt2n_kernels.h) on head-like data, and a check of a candidate variant.
 *   topk_bench.exe [cpu] */
#include "pt2n_runtime.h"
#include "pt2n_kernels.h"

#include <stdio.h>

static double now_s(void) {
  LARGE_INTEGER f, c;
  QueryPerformanceFrequency(&f);
  QueryPerformanceCounter(&c);
  return (double)c.QuadPart / (double)f.QuadPart;
}

static uint32_t rs = 12345;
static float urand(void) { return (rs = rs * 1664525u + 1013904223u, (rs >> 8) * (1.0f / 16777216.0f)); }
static float nrand(void) {
  float u = urand() + 1e-7f, v = urand();
  return sqrtf(-2.0f * logf(u)) * cosf(6.2831853f * v);
}

int main(int argc, char **argv) {
  const int cpu = argc > 1 ? atoi(argv[1]) : 10;
  SetThreadAffinityMask(GetCurrentThread(), 1ull << cpu);
  const long N1 = 80000, N2 = 8400, K = 1000;
  float *x1 = (float *)_aligned_malloc(sizeof(float) * N1, 64), *x2 = (float *)_aligned_malloc(sizeof(float) * N2, 64);
  /* 1000 anchors x 80 classes: one strong class per anchor, the rest background */
  for (long a = 0; a < 1000; a++) {
    const int cls = (int)(urand() * 80);
    for (int c = 0; c < 80; c++) {
      const float z = c == cls ? 1.5f * nrand() - 1.0f : 1.5f * nrand() - 7.0f;
      x1[a * 80 + c] = 1.0f / (1.0f + expf(-z));
    }
  }
  for (long i = 0; i < N2; i++) x2[i] = 1.0f / (1.0f + expf(-(2.0f * nrand() - 5.0f)));
  pt2n_vi_t *scr = (pt2n_vi_t *)_aligned_malloc(sizeof(pt2n_vi_t) * N1, 64);
  float *v = (float *)malloc(sizeof(float) * K);
  int64_t *ix = (int64_t *)malloc(sizeof(int64_t) * K);
  for (int pass = 0; pass < 2; pass++) {
    const float *xs[2] = {x1, x2};
    const long ns[2] = {N1, N2};
    for (int w = 0; w < 2; w++) {
      double best = 1e9, bestf = 1e9;
      for (int r = 0; r < 300; r++) {
        double t0 = now_s();
        pt2n_topk_row(xs[w], 1, ns[w], K, 1, v, 1, ix, 1, scr);
        double t = now_s() - t0;
        if (t < best) best = t;
        t0 = now_s();
        pt2n_topk_row_full(xs[w], 1, ns[w], K, 1, v, 1, ix, 1, scr);
        t = now_s() - t0;
        if (t < bestf) bestf = t;
      }
      if (pass) printf("n=%ld k=%ld: sampled %.2f us   full %.2f us\n", ns[w], K, best * 1e6, bestf * 1e6);
    }
  }
  return 0;
}
