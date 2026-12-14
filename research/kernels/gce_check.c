/* Exhaustive certificate for the deployed GCE SiLU (q8_silu_ps in q8_kernels.h): over every float32 input
 * (NaN skipped), (1) the output never falls below the certified floor -0.28 (Lean: QOnce.silu_floor; the
 * floor-pinned grid needs y >= L), and (2) the absolute error against a double-precision reference
 * z / (1 + e^-z). By QOnce.surrogate_licence an absolute error eps costs at most 255 eps / 0.28 code steps.
 *
 *   python -m ziglang cc -O3 -march=native -std=gnu11 -fno-math-errno -I research/qnative/runtime \
 *       research/kernels/gce_check.c -o research/kernels/gce_check.exe
 */
#include "pt2n_runtime.h"

#include <stdio.h>

int main(int argc, char **argv) {
  /* "ftz": evaluate the kernel under the deployed MXCSR (flush-to-zero + denormals-are-zero, PT2N_MXCSR_FTZ_DAZ,
   * set by the runtime and every worker), and the reference with the default MXCSR (under DAZ even the
   * float -> double conversion would read a subnormal input as 0) */
  const int ftz = argc > 1 && strcmp(argv[1], "ftz") == 0;
  const unsigned csr0 = _mm_getcsr(), csr1 = csr0 | PT2N_MXCSR_FTZ_DAZ;
  double max_err = 0.0, min_out = 1e30;
  float x_err = 0.0f, x_min = 0.0f;
  unsigned long long n = 0, below = 0, nonfinite = 0;
  _Alignas(32) float xs[8], ys[8];
  if (ftz) printf("kernel evaluated with MXCSR = 0x%04x (FTZ + DAZ)\n", csr1);
  for (unsigned long long i = 0; i < (1ull << 32); i += 8) {
    for (int j = 0; j < 8; j++) {
      const uint32_t b = (uint32_t)(i + j);
      memcpy(&xs[j], &b, 4);
    }
    if (ftz) _mm_setcsr(csr1);
    _mm256_store_ps(ys, q8_silu_ps(_mm256_load_ps(xs)));
    if (ftz) _mm_setcsr(csr0);
    for (int j = 0; j < 8; j++) {
      const float x = xs[j], y = ys[j];
      if (x != x) continue; /* NaN input */
      n++;
      if (y != y || (fabsf(y) == INFINITY && fabsf(x) != INFINITY)) {
        nonfinite++;
        continue;
      }
      if ((double)y < min_out) min_out = y, x_min = x;
      if (y < -0.28f) below++;
      if (fabsf(x) == INFINITY) continue;
      const double xd = x, ref = xd / (1.0 + exp(-xd));
      const double e = fabs((double)y - ref);
      if (e > max_err) max_err = e, x_err = x;
    }
  }
  printf("inputs %llu (NaN skipped): min output %.9g at x=%.9g, outputs below -0.28: %llu, non-finite: %llu\n", n,
         min_out, x_min, below, nonfinite);
  printf("max |silu_hat - silu| = %.4e at x=%.9g  =>  <= %.4f code steps on every floor-pinned grid\n", max_err,
         x_err, 255.0 * max_err / 0.28);
  return 0;
}
