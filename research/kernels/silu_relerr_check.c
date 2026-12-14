/* Exhaustive relative error of the runtime SiLU (q8_silu_ps) against a double-precision reference, over every
 * float32 input with |x| <= 60 (the range where SiLU is a normal, non-underflowing number). With
 * QOnce.surrogate_licence_rel, a relative error delta costs at most 255*delta code steps on every floor-pinned
 * grid. Outside the range: x > 60 gives x*(1 - ~1e-26), and x < -60 gives a value in (-6e-25, 0], absolute
 * error < 1e-24 (checked below on all inputs).
 *
 *   python -m ziglang cc -O3 -march=native -std=gnu11 -fno-math-errno -I research/qnative/runtime \
 *       research/kernels/silu_relerr_check.c -o research/kernels/silu_relerr_check.exe
 */
#include "pt2n_runtime.h"

#include <stdio.h>

int main(void) {
  double max_rel = 0.0, max_abs_out = 0.0, max_abs_tiny = 0.0;
  float x_rel = 0.0f, x_abs = 0.0f;
  unsigned long long n_in = 0, n_out = 0;
  _Alignas(32) float xs[8], ys[8];
  for (unsigned long long i = 0; i < (1ull << 32); i += 8) {
    for (int j = 0; j < 8; j++) {
      const uint32_t b = (uint32_t)(i + j);
      memcpy(&xs[j], &b, 4);
    }
    _mm256_store_ps(ys, q8_silu_ps(_mm256_load_ps(xs)));
    for (int j = 0; j < 8; j++) {
      const float x = xs[j];
      if (!(fabsf(x) < INFINITY)) continue; /* NaN / inf */
      const double xd = (double)x;
      if (fabsf(x) <= 60.0f) {
        if (x == 0.0f) continue;
        const double ref = xd / (1.0 + exp(-xd));
        if (fabs(ref) < 1e-30) { /* tiny (incl. denormal) inputs: absolute error only */
          const double ab = fabs((double)ys[j] - ref);
          if (ab > max_abs_tiny) max_abs_tiny = ab;
          continue;
        }
        const double rel = fabs((double)ys[j] - ref) / fabs(ref);
        if (rel > max_rel) max_rel = rel, x_rel = x;
        n_in++;
      } else {
        const double ref = xd < 0 ? xd * exp(xd) / (1.0 + exp(xd)) : xd / (1.0 + exp(-xd));
        const double ab = x < 0 ? fabs((double)ys[j] - ref) : fabs((double)ys[j] - ref) / xd;
        if (ab > max_abs_out) max_abs_out = ab, x_abs = x;
        n_out++;
      }
    }
  }
  printf("|x|<=60, |silu|>=1e-30: %llu inputs, max relative error %.3e at x=%.9g\n", n_in, max_rel, x_rel);
  printf("|silu|<1e-30: max absolute error %.3e\n", max_abs_tiny);
  printf("|x|>60 : %llu inputs, max error (abs for x<-60, rel for x>60) %.3e at x=%.9g\n", n_out, max_abs_out, x_abs);
  printf("licence: <= %.4f code steps from the activation approximation (255 * delta)\n", 255.0 * max_rel);
  return 0;
}
