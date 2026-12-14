/* Exhaustive checks of the port-aware epilogue rewrites in q8_kernels.h (round 10).
 *
 *   python -m ziglang cc -O2 -march=native -std=gnu11 -fno-math-errno -I research/qnative/runtime \
 *       research/kernels/x2_check.c -o x2_check.exe && x2_check.exe [cpu]
 *
 * 1. q8_silu2x_gce_ps(z) == 2 * q8_silu_gce_ps(z) for every fp32 z except -inf and NaN (as numbers: +0 == -0),
 *    and bit for bit wherever the result is nonzero.
 * 2. q8_i2f22(a) == vcvtdq2ps(a) bit for bit for every int32 a in [-2^22, 2^22).
 * 3. q8_f2i22(v) == vcvtps2dq(v) bit for bit for every fp32 v with |v| < 2^22.
 * 4. The u8 code after vpackssdw / vpackuswb is the same for both roundings for every fp32 v in
 *    (-1.5 * 2^23, 2^31) (above 2^31 vcvtps2dq returns the integer indefinite 0x80000000, code 0, while the
 *    magic path saturates to 255; the floor-pinned producers never get there: their v is at most ~256). */
#include "pt2n_runtime.h"

#include <stdio.h>

static int code_of(__m256i q, int lane) {
  const __m256i b = _mm256_packus_epi16(_mm256_packs_epi32(q, q), _mm256_setzero_si256());
  _Alignas(32) uint8_t t[32];
  _mm256_store_si256((__m256i *)t, b);
  /* packs/packus interleave per 128-bit lane: lane l of q lands at byte (l < 4 ? l : 16 + l - 4) */
  return t[lane < 4 ? lane : 16 + lane - 4];
}

int main(int argc, char **argv) {
  const int cpu = argc > 1 ? atoi(argv[1]) : 10;
  SetThreadAffinityMask(GetCurrentThread(), 1ull << cpu);
  const __m256i lane = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
  /* 1: all 2^32 bit patterns */
  unsigned long long n1 = 0, bad1 = 0, badbits1 = 0, skipped = 0;
  for (uint64_t u0 = 0; u0 < (1ull << 32); u0 += 8) {
    const __m256i ub = _mm256_add_epi32(_mm256_set1_epi32((int)(uint32_t)u0), lane);
    const __m256 z = _mm256_castsi256_ps(ub);
    const __m256 y = q8_silu_gce_ps(z), y2 = q8_silu2x_gce_ps(z);
    const __m256 two_y = _mm256_add_ps(y, y); /* exact doubling */
    const __m256 eq = _mm256_cmp_ps(y2, two_y, _CMP_EQ_OQ);
    const __m256 valid = _mm256_andnot_ps(_mm256_or_ps(_mm256_cmp_ps(z, z, _CMP_UNORD_Q),
                                                       _mm256_cmp_ps(z, _mm256_set1_ps(-INFINITY), _CMP_EQ_OQ)),
                                          _mm256_castsi256_ps(_mm256_set1_epi32(-1)));
    const int vm = _mm256_movemask_ps(valid), em = _mm256_movemask_ps(eq);
    skipped += 8 - __builtin_popcount(vm);
    n1 += __builtin_popcount(vm);
    if ((vm & ~em) != 0) {
      bad1 += __builtin_popcount(vm & ~em);
      if (bad1 < 5) {
        _Alignas(32) float zz[8], a[8], b[8];
        _mm256_store_ps(zz, z), _mm256_store_ps(a, y2), _mm256_store_ps(b, two_y);
        for (int l = 0; l < 8; l++)
          if ((vm & ~em) >> l & 1) printf("  silu2x mismatch z=%a: %a vs 2y=%a\n", zz[l], a[l], b[l]);
      }
    }
    /* bitwise where nonzero */
    const __m256i ne = _mm256_xor_si256(_mm256_castps_si256(y2), _mm256_castps_si256(two_y));
    const __m256 nz = _mm256_cmp_ps(two_y, _mm256_setzero_ps(), _CMP_NEQ_OQ);
    const int bm = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(ne, _mm256_setzero_si256())));
    badbits1 += __builtin_popcount(vm & _mm256_movemask_ps(nz) & ~bm);
  }
  printf("1. silu2x == 2 silu: %llu inputs checked (%llu NaN / -inf skipped): %llu mismatches, %llu bitwise "
         "mismatches among nonzero results\n", n1, skipped, bad1, badbits1);
  /* 2: int32 -> fp32 */
  unsigned long long bad2 = 0;
  for (int64_t a0 = -(1ll << 22); a0 < (1ll << 22); a0 += 8) {
    const __m256i a = _mm256_add_epi32(_mm256_set1_epi32((int)a0), lane);
    const __m256i d = _mm256_xor_si256(_mm256_castps_si256(q8_i2f22(a)), _mm256_castps_si256(_mm256_cvtepi32_ps(a)));
    bad2 += 8 - __builtin_popcount(_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(d, _mm256_setzero_si256()))));
  }
  printf("2. i2f22 == vcvtdq2ps on [-2^22, 2^22): %llu mismatches\n", bad2);
  /* 3 + 4: fp32 -> int32 over all bit patterns, restricted per check */
  unsigned long long n3 = 0, bad3 = 0, n4 = 0, bad4 = 0;
  for (uint64_t u0 = 0; u0 < (1ull << 32); u0 += 8) {
    const __m256 v = _mm256_castsi256_ps(_mm256_add_epi32(_mm256_set1_epi32((int)(uint32_t)u0), lane));
    const __m256 av = _mm256_andnot_ps(_mm256_set1_ps(-0.0f), v);
    const int in3 = _mm256_movemask_ps(_mm256_cmp_ps(av, _mm256_set1_ps(4194304.0f), _CMP_LT_OQ));
    const int in4 = _mm256_movemask_ps(_mm256_and_ps(_mm256_cmp_ps(v, _mm256_set1_ps(-12582912.0f), _CMP_GT_OQ),
                                                     _mm256_cmp_ps(v, _mm256_set1_ps(2147483648.0f), _CMP_LT_OQ)));
    if (!(in3 | in4)) continue;
    const __m256i qa = q8_f2i22(v), qb = _mm256_cvtps_epi32(v);
    const int same = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(qa, qb)));
    n3 += __builtin_popcount(in3);
    bad3 += __builtin_popcount(in3 & ~same);
    if (in4 & ~same) { /* differing ints: compare the saturated codes */
      for (int l = 0; l < 8; l++)
        if ((in4 & ~same) >> l & 1) bad4 += code_of(qa, l) != code_of(qb, l);
    }
    n4 += __builtin_popcount(in4);
  }
  printf("3. f2i22 == vcvtps2dq for |v| < 2^22: %llu inputs, %llu mismatches\n", n3, bad3);
  printf("4. same u8 code for v in (-1.5 * 2^23, 2^31): %llu inputs, %llu mismatches\n", n4, bad4);
  const int ok = bad1 == 0 && badbits1 == 0 && bad2 == 0 && bad3 == 0 && bad4 == 0;
  printf("%s\n", ok ? "PASS" : "FAIL");
  return ok ? 0 : 1;
}
