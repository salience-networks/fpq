/* Exhaustive accuracy of q8_exp_p4 (the fused softmax's exp, q8_kernels.h) over every fp32 d <= 0:
 * max relative error against exp((double)d) for d in [-86, 0], max absolute value below -86.
 *   exp2_cert.exe */
#include "pt2n_runtime.h"

#include <stdio.h>

int main(void) {
  double worst = 0.0, worst_d = 0.0, tail_abs = 0.0;
  unsigned long long n = 0;
  const uint32_t lo = 0x80000000u; /* -0.0f */
  const float stop = -87.5f;
  uint32_t hi;
  memcpy(&hi, &stop, 4);
  _Alignas(32) float d[8], e[8];
  for (uint64_t b = lo; b <= hi; b += 8) {
    for (int i = 0; i < 8; i++) {
      const uint32_t u = (uint32_t)PT2N_MIN(b + (uint64_t)i, (uint64_t)hi);
      memcpy(&d[i], &u, 4);
    }
    _mm256_store_ps(e, q8_exp_p4(_mm256_load_ps(d)));
    for (int i = 0; i < 8; i++) {
      const double ref = exp((double)d[i]);
      if (d[i] >= -86.0f) {
        const double r = fabs((double)e[i] - ref) / ref;
        if (r > worst) worst = r, worst_d = d[i];
      } else {
        tail_abs = fmax(tail_abs, fabs((double)e[i]));
      }
      if (!(e[i] >= 0.0f) || !isfinite(e[i])) {
        printf("bad value at d=%.9g: %g\n", d[i], e[i]);
        return 1;
      }
      n++;
    }
  }
  printf("checked %llu fp32 inputs in [-87.5, 0]: max rel err on [-86, 0] = %.4e (at d = %.9g); "
         "max |result| below -86 = %.3e\n", n, worst, worst_d, tail_abs);
  return 0;
}
