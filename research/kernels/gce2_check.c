/* Exhaustive certificate for the GCE-2 SiLU (q8_silu_gce2_ps in q8_kernels.h, -DQ8_SILU_GCE2) over every finite float32
 * input:
 *   (1) floor: the output never falls below -0.28 (Lean: QOnce.silu_floor; the floor-pinned grid needs y >= L);
 *   (2) finiteness: every finite input gives a finite output;
 *   (3) the grid-relative error 255 |y - silu(x)| / (max(y, 0) + 0.28) against a double-precision reference
 *       x / (1 + e^-x). By QOnce.surrogate_licence_grid this bounds the activation's cost in code steps on every
 *       floor-pinned grid that holds y;
 *   (4) for reference, the absolute error on |x| < 16.
 * Infinite inputs are reported separately (the deployed epilogue never produces them: z = fma(acc, s, b)).
 *
 *   python -m ziglang cc -O3 -march=native -std=gnu11 -fno-math-errno -I research/qnative/runtime \
 *       research/kernels/gce2_check.c -o research/kernels/gce2_check.exe
 */
#include "pt2n_runtime.h"

#include <stdio.h>

int main(void) {
  double max_rel = 0.0, max_abs = 0.0, min_out = 1e30;
  float x_rel = 0.0f, x_abs = 0.0f, x_min = 0.0f;
  unsigned long long n = 0, below = 0, nonfinite = 0;
  _Alignas(32) float xs[8], ys[8];
  for (unsigned long long i = 0; i < (1ull << 32); i += 8) {
    for (int j = 0; j < 8; j++) {
      const uint32_t b = (uint32_t)(i + j);
      memcpy(&xs[j], &b, 4);
    }
    _mm256_store_ps(ys, q8_silu_gce2_ps(_mm256_load_ps(xs)));
    for (int j = 0; j < 8; j++) {
      const float x = xs[j], y = ys[j];
      if (x != x || fabsf(x) == INFINITY) continue; /* NaN / infinite input */
      n++;
      if (y != y || fabsf(y) == INFINITY) {
        nonfinite++;
        continue;
      }
      if ((double)y < min_out) min_out = y, x_min = x;
      if (y < -0.28f) below++;
      const double xd = x, ref = xd / (1.0 + exp(-xd));
      const double e = fabs((double)y - ref);
      const double r = 255.0 * e / (((double)y > 0.0 ? (double)y : 0.0) + 0.28);
      if (r > max_rel) max_rel = r, x_rel = x;
      if (fabs(xd) < 16.0 && e > max_abs) max_abs = e, x_abs = x;
    }
  }
  _Alignas(32) float inf8[8] = {INFINITY, -INFINITY, 3.0e38f, -3.0e38f, 1e30f, -1e30f, 0.0f, -0.0f}, o8[8];
  _mm256_store_ps(o8, q8_silu_gce2_ps(_mm256_load_ps(inf8)));
  printf("finite inputs %llu: min output %.9g at x=%.9g, outputs below -0.28: %llu, non-finite outputs: %llu\n", n,
         min_out, x_min, below, nonfinite);
  printf("max grid-relative error 255|y - silu|/(max(y,0)+0.28) = %.4f code steps at x=%.9g\n", max_rel, x_rel);
  printf("max |y - silu| on |x| < 16 = %.4e at x=%.9g (%.4f code steps on the smallest grid)\n", max_abs, x_abs,
         255.0 * max_abs / 0.28);
  printf("x = +inf, -inf, 3e38, -3e38, 1e30, -1e30, 0, -0  ->  %g %g %g %g %g %g %g %g\n", o8[0], o8[1], o8[2], o8[3],
         o8[4], o8[5], o8[6], o8[7]);
  return 0;
}
