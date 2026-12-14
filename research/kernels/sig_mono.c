/* Exhaustive monotonicity of fp32 sigmoid kernels over every finite fp32 input, in increasing order.
 * If s(x) <= s(x') for all x < x', then max_i s(z_i) == s(max_i z_i) bit for bit, and the class-max of the
 * detection head can run on logits.
 *   sig_mono.exe [rcp|div|exp] [ftz]
 *     rcp: pt2n_sigmoid_ps (rcp + one Newton step), the conv-epilogue sigmoid
 *     div: same exp(-x), then a correctly rounded 1/(1+e)
 *     exp: the exp(-x) part alone (checked for non-increase) */
#include "pt2n_runtime.h"

#include <stdio.h>

static float f_of(uint32_t u) {
  float f;
  memcpy(&f, &u, 4);
  return f;
}

/* exp(-x) exactly as in pt2n_sigmoid_ps */
static inline __m256 expneg(__m256 x) {
  const __m256 magic = _mm256_set1_ps(12583039.0f);
  const __m256 xc = _mm256_min_ps(_mm256_max_ps(x, _mm256_set1_ps(-87.0f)), _mm256_set1_ps(87.0f));
  const __m256 t = _mm256_fnmadd_ps(xc, _mm256_set1_ps(1.44269504088896341f), magic);
  const __m256 n = _mm256_sub_ps(t, magic);
  __m256 r = _mm256_fnmsub_ps(n, _mm256_set1_ps(0.693359375f), xc);
  r = _mm256_fnmadd_ps(n, _mm256_set1_ps(-2.12194440e-4f), r);
  const __m256 s = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_castps_si256(t), 23));
  __m256 p = _mm256_fmadd_ps(_mm256_set1_ps(0x1.0F9F9Cp-7f), r, _mm256_set1_ps(0x1.573A1Ap-5f));
  p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0x1.555A80p-3f));
  p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0x1.FFFDC6p-2f));
  p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0x1.FFFFF6p-1f));
  return _mm256_fmadd_ps(_mm256_mul_ps(r, s), p, s);
}

int main(int argc, char **argv) {
  int mode = 0; /* 0 rcp, 1 div, 2 exp */
  for (int a = 1; a < argc; a++) {
    if (!strcmp(argv[a], "ftz")) _mm_setcsr(_mm_getcsr() | 0x8040);
    if (!strcmp(argv[a], "div")) mode = 1;
    if (!strcmp(argv[a], "exp")) mode = 2;
  }
  const __m256 one = _mm256_set1_ps(1.0f);
  unsigned long long n = 0, viol = 0;
  float prev = mode == 2 ? INFINITY : -1.0f, worst_drop = 0.0f, wx = 0.0f;
  _Alignas(32) float xs[8], ys[8];
  for (int half = 0; half < 2; half++) {
    const uint64_t cnt = half == 0 ? 0xFF7FFFFFull - 0x80000000ull + 1 : 0x7F7FFFFFull + 1;
    for (uint64_t i = 0; i < cnt; i += 8) {
      int m = (int)PT2N_MIN(8, cnt - i);
      for (int j = 0; j < 8; j++) {
        const uint64_t k = i + (uint64_t)PT2N_MIN(j, m - 1);
        xs[j] = half == 0 ? f_of((uint32_t)(0xFF7FFFFFull - k)) : f_of((uint32_t)k);
      }
      const __m256 x = _mm256_load_ps(xs);
      __m256 y;
      if (mode == 0) y = pt2n_sigmoid_ps(x);
      else if (mode == 1) y = _mm256_div_ps(one, _mm256_add_ps(expneg(x), one));
      else y = expneg(x);
      _mm256_store_ps(ys, y);
      for (int j = 0; j < m; j++) {
        if (mode != 2 && !(ys[j] >= 0.0f && ys[j] <= 1.0f)) {
          printf("out of range at x=%.9g: %.9g\n", xs[j], ys[j]);
          return 1;
        }
        const int bad = mode == 2 ? ys[j] > prev : ys[j] < prev;
        if (bad) {
          viol++;
          const float drop = fabsf(prev - ys[j]) / (mode == 2 ? fabsf(prev) : 1.0f);
          if (drop > worst_drop) worst_drop = drop, wx = xs[j];
        }
        prev = ys[j];
        n++;
      }
    }
  }
  printf("mode %s: checked %llu finite fp32 inputs in increasing order: %llu order violations",
         mode == 0 ? "rcp" : mode == 1 ? "div" : "exp", n, viol);
  if (viol) printf(" (largest %s %.3g at x = %.9g)", mode == 2 ? "relative rise" : "drop", worst_drop, wx);
  printf("\n");
  return 0;
}
