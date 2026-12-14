/* Accuracy + throughput check of the vector sigmoid / SiLU against double precision.
 * Build: python -m ziglang cc -O3 -march=native -std=gnu11 -I pt2native/runtime scripts/act_accuracy.c -o artifacts/act_accuracy.exe
 */
#include "pt2n_runtime.h"
#include <stdio.h>

int main(void) {
  double max_rel_sig = 0, max_abs_silu = 0, max_rel_silu = 0, worst_x = 0;
  for (double xd = -100.0; xd <= 100.0; xd += 1.0 / 4096) {
    float xs[8];
    for (int i = 0; i < 8; i++) xs[i] = (float)(xd + i * (1.0 / 32768));
    float sg[8], sl[8];
    _mm256_storeu_ps(sg, pt2n_sigmoid_ps(_mm256_loadu_ps(xs)));
    _mm256_storeu_ps(sl, pt2n_silu_ps(_mm256_loadu_ps(xs)));
    for (int i = 0; i < 8; i++) {
      const double x = xs[i], s = 1.0 / (1.0 + exp(-x)), si = x * s;
      if (s > 1e-30) {
        const double rel = fabs(sg[i] - s) / s;
        if (rel > max_rel_sig) {
          max_rel_sig = rel;
          worst_x = x;
        }
      }
      max_abs_silu = fmax(max_abs_silu, fabs(sl[i] - si));
      if (fabs(si) > 1e-30) max_rel_silu = fmax(max_rel_silu, fabs(sl[i] - si) / fabs(si));
    }
  }
  printf("sigmoid max rel err %.3e (at x=%.4f)\nsilu max abs err %.3e, max rel err %.3e\n", max_rel_sig, worst_x,
         max_abs_silu, max_rel_silu);
  /* throughput */
  __m256 acc[8];
  for (int i = 0; i < 8; i++) acc[i] = _mm256_set1_ps(0.1f * (float)i - 0.3f);
  const long reps = 20000000;
  long long t0 = pt2n_now_ns();
  for (long r = 0; r < reps; r++)
    for (int i = 0; i < 8; i++) {
      acc[i] = pt2n_silu_ps(acc[i]);
      __asm__ volatile("" : "+x"(acc[i]));
    }
  long long t1 = pt2n_now_ns();
  float o[8];
  _mm256_storeu_ps(o, acc[0]);
  printf("silu throughput: %.2f ns per 8-float vector (%f)\n", (double)(t1 - t0) / (reps * 8.0), o[0]);
  return 0;
}
