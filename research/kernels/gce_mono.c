/* Exhaustive monotonicity check of the deployed GCE SiLU (q8_silu_ps), under the deployed MXCSR (FTZ + DAZ).
 *
 * If (i) GCE is non-decreasing over the non-negative floats (in increasing order) and (ii) GCE(z) <= 0 for every
 * z <= 0, then for any channel values z_c the producer's grid maximum can be taken before the activation:
 *     max(max_c GCE(z_c), 0) = max(GCE(max(max_c z_c, 0)), 0).
 * This program checks (i) and (ii) over every float and reports the largest violation of each.
 *
 *   python -m ziglang cc -O3 -march=native -std=gnu11 -fno-math-errno -I research/qnative/runtime \
 *       research/kernels/gce_mono.c -o research/kernels/gce_mono.exe
 */
#include "pt2n_runtime.h"

#include <stdio.h>

int main(void) {
  _mm_setcsr(_mm_getcsr() | PT2N_MXCSR_FTZ_DAZ);
  _Alignas(32) float xs[8], ys[8];
  /* (i) non-negative floats in increasing order: bit patterns 0x00000000 .. 0x7F7FFFFF (finite) */
  float prev = -1e30f, x_prev = 0.0f;
  unsigned long long drops = 0;
  double worst_drop = 0.0;
  float x_worst = 0.0f;
  for (uint32_t i = 0; i < 0x7F800000u; i += 8) {
    for (int j = 0; j < 8; j++) {
      const uint32_t b = i + (uint32_t)j;
      memcpy(&xs[j], &b, 4);
    }
    _mm256_store_ps(ys, q8_silu_ps(_mm256_load_ps(xs)));
    for (int j = 0; j < 8; j++) {
      const float y = ys[j];
      if (y < prev) {
        drops++;
        if ((double)prev - y > worst_drop) worst_drop = (double)prev - y, x_worst = xs[j];
      }
      if (y > prev || drops == 0 || y >= prev) prev = y;
      prev = y > prev ? y : prev; /* compare against the running maximum: a drop below it breaks the identity */
      x_prev = xs[j];
    }
  }
  printf("(i) z >= 0: %llu inputs below the running maximum; largest gap %.3e (at z = %.9g); GCE(max finite) = %.9g\n",
         drops, worst_drop, x_worst, prev);
  /* (ii) non-positive floats: bit patterns 0x80000000 .. 0xFF7FFFFF, plus +0 */
  double ymax = -1e30;
  float x_ymax = 0.0f;
  unsigned long long pos = 0;
  for (uint32_t i = 0x80000000u; i < 0xFF800000u; i += 8) {
    for (int j = 0; j < 8; j++) {
      const uint32_t b = i + (uint32_t)j;
      memcpy(&xs[j], &b, 4);
    }
    _mm256_store_ps(ys, q8_silu_ps(_mm256_load_ps(xs)));
    for (int j = 0; j < 8; j++) {
      if (ys[j] > 0.0f) pos++;
      if (ys[j] > ymax) ymax = ys[j], x_ymax = xs[j];
    }
  }
  xs[0] = 0.0f;
  _mm256_store_ps(ys, q8_silu_ps(_mm256_set1_ps(0.0f)));
  printf("(ii) z <= 0: %llu inputs with GCE(z) > 0; max GCE(z) = %.9g (at z = %.9g); GCE(+0) = %.9g\n", pos, ymax,
         x_ymax, ys[0]);
  (void)x_prev;
  return 0;
}
