/* Epilogue FP-port budget: timing of SiLU formulations (coefficients are placeholders: timing only) and of the
 * quantization step (cvt vs magic-number rounding). L1-resident; TSC cycles per 8 outputs. */
#include <immintrin.h>
#include <intrin.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <windows.h>

#include "gce_coeffs.h"

#define NV 1024
#define REPS 21000

/* current: relu(z) - phi(|z|), centred Horner */
static inline __m256 silu_cur(__m256 z) {
  const __m256 t = _mm256_min_ps(_mm256_andnot_ps(_mm256_set1_ps(-0.0f), z), _mm256_set1_ps(GCE_TMAX));
  const __m256 tp = _mm256_add_ps(t, _mm256_set1_ps(GCE_SHIFT));
  const __m256i k = _mm256_srli_epi32(_mm256_castps_si256(tp), 22);
  const __m256 d = _mm256_sub_ps(tp, _mm256_permutevar8x32_ps(_mm256_load_ps(GCE_CTR), k));
  __m256 p = _mm256_permutevar8x32_ps(_mm256_load_ps(GCE_C[3]), k);
  p = _mm256_fmadd_ps(p, d, _mm256_permutevar8x32_ps(_mm256_load_ps(GCE_C[2]), k));
  p = _mm256_fmadd_ps(p, d, _mm256_permutevar8x32_ps(_mm256_load_ps(GCE_C[1]), k));
  p = _mm256_fmadd_ps(p, d, _mm256_permutevar8x32_ps(_mm256_load_ps(GCE_C[0]), k));
  return _mm256_sub_ps(_mm256_max_ps(z, _mm256_setzero_ps()), p);
}
/* z/2 + psi(|z|), centred */
static inline __m256 silu_psi(__m256 z) {
  const __m256 t = _mm256_min_ps(_mm256_andnot_ps(_mm256_set1_ps(-0.0f), z), _mm256_set1_ps(GCE_TMAX));
  const __m256 tp = _mm256_add_ps(t, _mm256_set1_ps(GCE_SHIFT));
  const __m256i k = _mm256_srli_epi32(_mm256_castps_si256(tp), 22);
  const __m256 d = _mm256_sub_ps(tp, _mm256_permutevar8x32_ps(_mm256_load_ps(GCE_CTR), k));
  __m256 p = _mm256_permutevar8x32_ps(_mm256_load_ps(GCE_C[3]), k);
  p = _mm256_fmadd_ps(p, d, _mm256_permutevar8x32_ps(_mm256_load_ps(GCE_C[2]), k));
  p = _mm256_fmadd_ps(p, d, _mm256_permutevar8x32_ps(_mm256_load_ps(GCE_C[1]), k));
  p = _mm256_fmadd_ps(p, d, _mm256_permutevar8x32_ps(_mm256_load_ps(GCE_C[0]), k));
  return _mm256_fmadd_ps(z, _mm256_set1_ps(0.5f), p);
}
/* z/2 + psi(|z|), Horner directly in t (no centring) */
static inline __m256 silu_psi_nc(__m256 z) {
  const __m256 t = _mm256_min_ps(_mm256_andnot_ps(_mm256_set1_ps(-0.0f), z), _mm256_set1_ps(GCE_TMAX));
  const __m256 tp = _mm256_add_ps(t, _mm256_set1_ps(GCE_SHIFT));
  const __m256i k = _mm256_srli_epi32(_mm256_castps_si256(tp), 22);
  __m256 p = _mm256_permutevar8x32_ps(_mm256_load_ps(GCE_C[3]), k);
  p = _mm256_fmadd_ps(p, t, _mm256_permutevar8x32_ps(_mm256_load_ps(GCE_C[2]), k));
  p = _mm256_fmadd_ps(p, t, _mm256_permutevar8x32_ps(_mm256_load_ps(GCE_C[1]), k));
  p = _mm256_fmadd_ps(p, t, _mm256_permutevar8x32_ps(_mm256_load_ps(GCE_C[0]), k));
  return _mm256_fmadd_ps(z, _mm256_set1_ps(0.5f), p);
}

int32_t acc[NV * 8] __attribute__((aligned(64)));
float yb[NV * 8] __attribute__((aligned(64)));
float mxo[NV * 8] __attribute__((aligned(64)));
uint8_t qo[NV * 8] __attribute__((aligned(64)));

#define LOOP(NAME, SILU)                                                                                              \
  __attribute__((noinline)) static void NAME(const __m256 us0, const __m256 ub0, const __m256 us1, const __m256 ub1) {                       \
    for (int j = 0; j < NV; j += 2) {                                                                                 \
      __m256 v0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_load_si256((const __m256i *)(acc + 8 * j))), us0, ub0);  \
      __m256 v1 =                                                                                                     \
          _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_load_si256((const __m256i *)(acc + 8 * j + 8))), us1, ub1);       \
      v0 = SILU(v0);                                                                                                  \
      v1 = SILU(v1);                                                                                                  \
      _mm256_store_ps(yb + 8 * j, v0);                                                                                \
      _mm256_store_ps(yb + 8 * j + 8, v1);                                                                            \
      _mm256_store_ps(mxo + 4 * j, _mm256_max_ps(v0, v1));                                                            \
    }                                                                                                                 \
  }
LOOP(run_cur, silu_cur)
LOOP(run_psi, silu_psi)
LOOP(run_psinc, silu_psi_nc)

/* pair SiLU: no clamp; index h = min(bits(|z| + S) >> 22, HMAX) for two vectors in one 16-bit op pair
 * (the high halves of both vectors' bits packed into one register), Horner in a = |z|, y = z/2 + P(a) */
static inline void silu_pair(__m256 z0, __m256 z1, __m256 *y0, __m256 *y1) {
  const __m256 sgn = _mm256_set1_ps(-0.0f);
  const __m256 a0 = _mm256_andnot_ps(sgn, z0), a1 = _mm256_andnot_ps(sgn, z1);
  const __m256i b0 = _mm256_castps_si256(_mm256_add_ps(a0, _mm256_set1_ps(GCE_SHIFT)));
  const __m256i b1 = _mm256_castps_si256(_mm256_add_ps(a1, _mm256_set1_ps(GCE_SHIFT)));
  /* even words <- high words of b0, odd words <- high words of b1 */
  const __m256i hi = _mm256_setr_epi8(2, 3, -1, -1, 6, 7, -1, -1, 10, 11, -1, -1, 14, 15, -1, -1,
                                      2, 3, -1, -1, 6, 7, -1, -1, 10, 11, -1, -1, 14, 15, -1, -1);
  const __m256i c = _mm256_or_si256(_mm256_shuffle_epi8(b0, hi), _mm256_and_si256(b1, _mm256_set1_epi32((int)0xFFFF0000u)));
  const __m256i h = _mm256_min_epu16(_mm256_srli_epi16(c, 6), _mm256_set1_epi16(261));
  const __m256i k0 = h;                                  /* bits 0..2 of each dword: even word */
  const __m256i k1 = _mm256_shuffle_epi8(h, hi);         /* odd word -> low word */
  __m256 p0 = _mm256_permutevar8x32_ps(_mm256_load_ps(GCE_C[3]), k0);
  __m256 p1 = _mm256_permutevar8x32_ps(_mm256_load_ps(GCE_C[3]), k1);
  p0 = _mm256_fmadd_ps(p0, a0, _mm256_permutevar8x32_ps(_mm256_load_ps(GCE_C[2]), k0));
  p1 = _mm256_fmadd_ps(p1, a1, _mm256_permutevar8x32_ps(_mm256_load_ps(GCE_C[2]), k1));
  p0 = _mm256_fmadd_ps(p0, a0, _mm256_permutevar8x32_ps(_mm256_load_ps(GCE_C[1]), k0));
  p1 = _mm256_fmadd_ps(p1, a1, _mm256_permutevar8x32_ps(_mm256_load_ps(GCE_C[1]), k1));
  p0 = _mm256_fmadd_ps(p0, a0, _mm256_permutevar8x32_ps(_mm256_load_ps(GCE_C[0]), k0));
  p1 = _mm256_fmadd_ps(p1, a1, _mm256_permutevar8x32_ps(_mm256_load_ps(GCE_C[0]), k1));
  *y0 = _mm256_fmadd_ps(z0, _mm256_set1_ps(0.5f), p0);
  *y1 = _mm256_fmadd_ps(z1, _mm256_set1_ps(0.5f), p1);
}
__attribute__((noinline)) static void run_pair(const __m256 us0, const __m256 ub0, const __m256 us1, const __m256 ub1) {
  for (int j = 0; j < NV; j += 2) {
    __m256 v0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_load_si256((const __m256i *)(acc + 8 * j))), us0, ub0);
    __m256 v1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_load_si256((const __m256i *)(acc + 8 * j + 8))), us1, ub1);
    silu_pair(v0, v1, &v0, &v1);
    _mm256_store_ps(yb + 8 * j, v0);
    _mm256_store_ps(yb + 8 * j + 8, v1);
    _mm256_store_ps(mxo + 4 * j, _mm256_max_ps(v0, v1));
  }
}
/* same, but single-vector index (vpsrld + vpminud per vector) */
static inline __m256 silu_one(__m256 z) {
  const __m256 a = _mm256_andnot_ps(_mm256_set1_ps(-0.0f), z);
  const __m256i b = _mm256_castps_si256(_mm256_add_ps(a, _mm256_set1_ps(GCE_SHIFT)));
  const __m256i k = _mm256_min_epu32(_mm256_srli_epi32(b, 22), _mm256_set1_epi32(261));
  __m256 p = _mm256_permutevar8x32_ps(_mm256_load_ps(GCE_C[3]), k);
  p = _mm256_fmadd_ps(p, a, _mm256_permutevar8x32_ps(_mm256_load_ps(GCE_C[2]), k));
  p = _mm256_fmadd_ps(p, a, _mm256_permutevar8x32_ps(_mm256_load_ps(GCE_C[1]), k));
  p = _mm256_fmadd_ps(p, a, _mm256_permutevar8x32_ps(_mm256_load_ps(GCE_C[0]), k));
  return _mm256_fmadd_ps(z, _mm256_set1_ps(0.5f), p);
}
LOOP(run_one, silu_one)

/* quantization of 4 vectors (32 outputs) per step: cvt + packs (current) vs magic-number rounding */
__attribute__((noinline)) static void q_cvt(void) {
  const __m256i perm = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
  for (int j = 0; j < NV; j += 4) {
    const __m256 is = _mm256_set1_ps(mxo[j]), of = _mm256_set1_ps(mxo[j + 1]);
    __m256i v[4];
    for (int k = 0; k < 4; k++) v[k] = _mm256_cvtps_epi32(_mm256_fmadd_ps(_mm256_load_ps(yb + 8 * (j + k)), is, of));
    const __m256i bb = _mm256_permutevar8x32_epi32(
        _mm256_packus_epi16(_mm256_packs_epi32(v[0], v[1]), _mm256_packs_epi32(v[2], v[3])), perm);
    _mm256_store_si256((__m256i *)(qo + 8 * j), bb);
  }
}
__attribute__((noinline)) static void q_magic(void) {
  const __m256i perm = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
  const __m256i mg = _mm256_set1_epi32(0x4B400000);
  for (int j = 0; j < NV; j += 4) {
    const __m256 is = _mm256_set1_ps(mxo[j]), of = _mm256_set1_ps(mxo[j + 1] + 12582912.0f);
    __m256i v[4];
    for (int k = 0; k < 4; k++)
      v[k] = _mm256_sub_epi32(_mm256_castps_si256(_mm256_fmadd_ps(_mm256_load_ps(yb + 8 * (j + k)), is, of)), mg);
    const __m256i bb = _mm256_permutevar8x32_epi32(
        _mm256_packus_epi16(_mm256_packs_epi32(v[0], v[1]), _mm256_packs_epi32(v[2], v[3])), perm);
    _mm256_store_si256((__m256i *)(qo + 8 * j), bb);
  }
}

static double timeit(void (*f)(void)) {
  unsigned long long best = ~0ull;
  for (int t = 0; t < 7; t++) {
    unsigned long long t0 = __rdtsc();
    for (int r = 0; r < REPS / 7; r++) { f(); __asm__ volatile("" ::: "memory"); }
    unsigned long long t1 = __rdtsc();
    if (t1 - t0 < best) best = t1 - t0;
  }
  return (double)best / ((double)(REPS / 7) * NV);
}
static __m256 g_us0, g_ub0, g_us1, g_ub1;
__attribute__((noinline)) static void w_cur(void) { run_cur(g_us0, g_ub0, g_us1, g_ub1); }
__attribute__((noinline)) static void w_psi(void) { run_psi(g_us0, g_ub0, g_us1, g_ub1); }
__attribute__((noinline)) static void w_psinc(void) { run_psinc(g_us0, g_ub0, g_us1, g_ub1); }
__attribute__((noinline)) static void w_pair(void) { run_pair(g_us0, g_ub0, g_us1, g_ub1); }
__attribute__((noinline)) static void w_one(void) { run_one(g_us0, g_ub0, g_us1, g_ub1); }

int main(int argc, char **argv) {
  int cpu = argc > 1 ? atoi(argv[1]) : 12;
  SetThreadAffinityMask(GetCurrentThread(), 1ull << cpu);
  SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST);
  srand(7);
  for (int i = 0; i < NV * 8; i++) acc[i] = (rand() % 60001) - 30000;
  g_us0 = _mm256_setr_ps(1e-4f, 2e-4f, 3e-4f, 1.5e-4f, 2.5e-4f, 0.7e-4f, 1.1e-4f, 3.3e-4f);
  g_us1 = _mm256_setr_ps(2e-4f, 1e-4f, 0.5e-4f, 1.5e-4f, 4e-4f, 0.9e-4f, 1.3e-4f, 2.3e-4f);
  g_ub0 = _mm256_setr_ps(0.1f, -0.2f, 0.3f, -1.0f, 0.5f, -0.05f, 0.0f, 1.0f);
  g_ub1 = _mm256_setr_ps(-0.1f, 0.2f, -0.3f, 1.0f, -0.5f, 0.05f, 0.0f, -1.0f);
  w_cur();
  for (int i = 0; i < NV * 8; i++) mxo[i] = (i & 1) ? 0.3f : 40.0f; /* inv, offset for the quant loops */
  struct { const char *n; void (*f)(void); } T[] = {
      {"dequant + SiLU current (relu - phi, centred)", w_cur},
      {"dequant + SiLU z/2 + psi(|z|), centred", w_psi},
      {"dequant + SiLU z/2 + psi(|z|), Horner in t", w_psinc},
      {"dequant + SiLU no clamp, 16-bit pair index", w_pair},
      {"dequant + SiLU no clamp, 32-bit index", w_one},
      {"quantize: fma + cvt + packs", q_cvt},
      {"quantize: magic fma + vpsubd + packs", q_magic},
  };
  for (int round = 0; round < 2; round++)
    for (int i = 0; i < 7; i++) {
      const double c = timeit(T[i].f);
      if (round) printf("  %-48s %.3f TSC cyc / 8 outputs (~%.2f core cyc)\n", T[i].n, c, c * 5.2 / 3.69);
    }
  return 0;
}
