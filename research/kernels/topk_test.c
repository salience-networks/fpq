/* Exactness + speed of the sampled-threshold top-k (pt2n_topk_row) against the full algorithm (pt2n_topk_row_full).
 *   python -m ziglang cc -O3 -march=native -std=gnu11 -I research/qnative/runtime research/kernels/topk_test.c -o tk.exe
 */
#include "pt2n_runtime.h"
#include "pt2n_kernels.h"

#include <stdio.h>

static uint64_t rs = 88172645463325252ull;
static uint64_t rnd(void) {
  rs ^= rs << 13, rs ^= rs >> 7, rs ^= rs << 17;
  return rs;
}
static double unif(void) { return (double)(rnd() >> 11) * (1.0 / 9007199254740992.0); }
static double gauss(void) {
  double u = unif() + 1e-300, w = unif();
  return sqrt(-2.0 * log(u)) * cos(6.283185307179586 * w);
}

static double now_s(void) {
  LARGE_INTEGER f, c;
  QueryPerformanceFrequency(&f);
  QueryPerformanceCounter(&c);
  return (double)c.QuadPart / (double)f.QuadPart;
}

/* kinds: 0 sigmoid class scores (per-anchor boosts), 1 uniform, 2 heavy ties (few levels), 3 all equal,
 * 4 mixed signs incl. +-0, 5 NaN and inf sprinkled, 6 sorted ascending, 7 sorted descending */
static void fill(float *x, long n, int kind) {
  for (long i = 0; i < n; i++) {
    double z;
    switch (kind) {
    case 0:
      z = -7.0 + 2.0 * gauss() + ((rnd() % 80) == 0 ? 6.0 + 2.0 * gauss() : 0.0);
      x[i] = (float)(1.0 / (1.0 + exp(-z)));
      break;
    case 1: x[i] = (float)unif(); break;
    case 2: x[i] = (float)(rnd() % 7) * 0.125f; break;
    case 3: x[i] = 0.5f; break;
    case 4: {
      const uint64_t r = rnd() % 10;
      x[i] = r == 0 ? 0.0f : (r == 1 ? -0.0f : (float)gauss());
      break;
    }
    case 5: {
      const uint64_t r = rnd() % 50;
      x[i] = r == 0 ? NAN : (r == 1 ? INFINITY : (r == 2 ? -INFINITY : (r == 3 ? -NAN : (float)gauss())));
      break;
    }
    case 6: x[i] = (float)i * 1e-3f; break;
    default: x[i] = (float)(n - i) * 1e-3f; break;
    }
  }
}

int main(void) {
  const long NMAX = 200000;
  float *x = malloc(sizeof(float) * NMAX), *v1 = malloc(sizeof(float) * NMAX), *v2 = malloc(sizeof(float) * NMAX);
  int64_t *i1 = malloc(8 * NMAX), *i2 = malloc(8 * NMAX);
  pt2n_vi_t *s1 = malloc(16 * NMAX), *s2 = malloc(16 * NMAX);
  const long ns[] = {4096, 5000, 8400, 80000, 200000};
  const long ks[] = {1, 7, 100, 1000, 1024, 2100};
  long cases = 0, bad = 0;
  for (int kind = 0; kind < 8; kind++)
    for (int a = 0; a < 5; a++)
      for (int b = 0; b < 6; b++)
        for (int largest = 0; largest < 2; largest++)
          for (int rep = 0; rep < 6; rep++) {
            const long n = ns[a], k = ks[b];
            if (k > n) continue;
            fill(x, n, kind);
            pt2n_topk_row_full(x, 1, n, k, largest, v1, 1, i1, 1, s1);
            pt2n_topk_row(x, 1, n, k, largest, v2, 1, i2, 1, s2);
            cases++;
            if (memcmp(v1, v2, sizeof(float) * k) || memcmp(i1, i2, 8 * k)) {
              if (bad < 5) printf("MISMATCH kind %d n %ld k %ld largest %d\n", kind, n, k, largest);
              bad++;
            }
          }
  printf("%ld cases, %ld mismatches\n", cases, bad);
  /* speed on class-score-like data */
  const long tn[] = {80000, 8400};
  for (int a = 0; a < 2; a++) {
    const long n = tn[a], k = 1000;
    fill(x, n, 0);
    double b1 = 1e9, b2 = 1e9;
    for (int r = 0; r < 300; r++) {
      double t0 = now_s();
      pt2n_topk_row_full(x, 1, n, k, 1, v1, 1, i1, 1, s1);
      double t1 = now_s();
      pt2n_topk_row(x, 1, n, k, 1, v2, 1, i2, 1, s2);
      double t2 = now_s();
      if (t1 - t0 < b1) b1 = t1 - t0;
      if (t2 - t1 < b2) b2 = t2 - t1;
    }
    printf("n %6ld k %ld: full %.1f us, sampled %.1f us\n", n, k, b1 * 1e6, b2 * 1e6);
  }
  return bad != 0;
}
