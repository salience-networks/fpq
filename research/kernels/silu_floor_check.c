/* Exhaustive check of the runtime SiLU (q8_silu_ps in q8_kernels.h) against the certified floor -0.28 used by
 * the quantize-once grids (Lean: QOnce.silu_floor proves it for the exact real SiLU). Evaluates every finite
 * float32 input (2^32 bit patterns minus NaN/inf) and reports the minimum output and any value below -0.28.
 *
 *   python -m ziglang cc -O3 -march=native -std=gnu11 -fno-math-errno -I research/qnative/runtime \
 *       research/kernels/silu_floor_check.c -o research/kernels/silu_floor_check.exe
 */
#include "pt2n_runtime.h"

#include <stdio.h>

int main(void) {
  const float L = -0.28f;
  __m256 vmin = _mm256_set1_ps(INFINITY);
  __m256i bad = _mm256_setzero_si256();
  __m256 vnan = _mm256_setzero_ps();
  const __m256i step = _mm256_set1_epi32(8);
  __m256i bits = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
  const __m256 l = _mm256_set1_ps(L);
  unsigned long long n = 0;
  for (unsigned long long i = 0; i < (1ull << 32); i += 8) {
    const __m256 x = _mm256_castsi256_ps(bits);
    bits = _mm256_add_epi32(bits, step);
    const __m256 finite = _mm256_cmp_ps(_mm256_andnot_ps(_mm256_set1_ps(-0.0f), x), _mm256_set1_ps(INFINITY), _CMP_LT_OQ);
    const __m256 y = q8_silu_ps(x);
    const __m256 yf = _mm256_blendv_ps(_mm256_set1_ps(INFINITY), y, finite);
    vmin = _mm256_min_ps(vmin, yf);
    bad = _mm256_sub_epi32(bad, _mm256_castps_si256(_mm256_and_ps(finite, _mm256_cmp_ps(y, l, _CMP_LT_OQ))));
    vnan = _mm256_or_ps(vnan, _mm256_and_ps(finite, _mm256_cmp_ps(y, y, _CMP_UNORD_Q)));
    n += 8;
  }
  float m[8];
  int b[8];
  _mm256_storeu_ps(m, vmin);
  _mm256_storeu_si256((__m256i *)b, bad);
  float mn = m[0];
  long long nb = 0;
  for (int i = 0; i < 8; i++) mn = m[i] < mn ? m[i] : mn, nb += b[i];
  printf("inputs %llu  min silu %.9g  below -0.28: %lld  nan on finite input: %d\n", n, mn, nb,
         _mm256_movemask_ps(vnan) != 0);
  return nb != 0;
}
