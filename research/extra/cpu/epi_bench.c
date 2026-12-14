/* Epilogue throughput: dequant + GCE SiLU + per-pixel running max (+ optional in-register quantization),
 * over L1-resident accumulators. Variants move FP-port ops (min/max) onto the ALU ports (vpsubd/vblendvps).
 * Reports TSC cycles per 8 outputs and checks every variant against V0 bit for bit. */
#include <immintrin.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <windows.h>
#include <intrin.h>

#include "gce_coeffs.h"

#define NV 1024 /* vectors of 8 accumulators (32 KB) */
#define REPS 20000

static inline __m256 silu0(__m256 z) {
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
/* relu by blend on the sign bit; clamp by integer compare of non-negative float bits */
static inline __m256 silu1(__m256 z) {
  const __m256 a = _mm256_andnot_ps(_mm256_set1_ps(-0.0f), z);
  const __m256 tm = _mm256_set1_ps(GCE_TMAX);
  const __m256 dif = _mm256_castsi256_ps(_mm256_sub_epi32(_mm256_castps_si256(tm), _mm256_castps_si256(a)));
  const __m256 t = _mm256_blendv_ps(a, tm, dif); /* a > TMAX  <=>  bits(TMAX) - bits(a) < 0 */
  const __m256 tp = _mm256_add_ps(t, _mm256_set1_ps(GCE_SHIFT));
  const __m256i k = _mm256_srli_epi32(_mm256_castps_si256(tp), 22);
  const __m256 d = _mm256_sub_ps(tp, _mm256_permutevar8x32_ps(_mm256_load_ps(GCE_CTR), k));
  __m256 p = _mm256_permutevar8x32_ps(_mm256_load_ps(GCE_C[3]), k);
  p = _mm256_fmadd_ps(p, d, _mm256_permutevar8x32_ps(_mm256_load_ps(GCE_C[2]), k));
  p = _mm256_fmadd_ps(p, d, _mm256_permutevar8x32_ps(_mm256_load_ps(GCE_C[1]), k));
  p = _mm256_fmadd_ps(p, d, _mm256_permutevar8x32_ps(_mm256_load_ps(GCE_C[0]), k));
  return _mm256_sub_ps(_mm256_blendv_ps(z, _mm256_setzero_ps(), z), p);
}
/* only the relu by blend */
static inline __m256 silu2(__m256 z) {
  const __m256 t = _mm256_min_ps(_mm256_andnot_ps(_mm256_set1_ps(-0.0f), z), _mm256_set1_ps(GCE_TMAX));
  const __m256 tp = _mm256_add_ps(t, _mm256_set1_ps(GCE_SHIFT));
  const __m256i k = _mm256_srli_epi32(_mm256_castps_si256(tp), 22);
  const __m256 d = _mm256_sub_ps(tp, _mm256_permutevar8x32_ps(_mm256_load_ps(GCE_CTR), k));
  __m256 p = _mm256_permutevar8x32_ps(_mm256_load_ps(GCE_C[3]), k);
  p = _mm256_fmadd_ps(p, d, _mm256_permutevar8x32_ps(_mm256_load_ps(GCE_C[2]), k));
  p = _mm256_fmadd_ps(p, d, _mm256_permutevar8x32_ps(_mm256_load_ps(GCE_C[1]), k));
  p = _mm256_fmadd_ps(p, d, _mm256_permutevar8x32_ps(_mm256_load_ps(GCE_C[0]), k));
  return _mm256_sub_ps(_mm256_blendv_ps(z, _mm256_setzero_ps(), z), p);
}
/* running max over values clipped at 0, by integer order of non-negative float bits (vmx >= +0 always) */
static inline __m256 imax0(__m256 vmx, __m256 v) {
  const __m256 vc = _mm256_blendv_ps(v, _mm256_setzero_ps(), v); /* max(v, 0) up to the sign of zero */
  const __m256 dif = _mm256_castsi256_ps(_mm256_sub_epi32(_mm256_castps_si256(vmx), _mm256_castps_si256(vc)));
  return _mm256_blendv_ps(vmx, vc, dif);
}

static int32_t acc[NV * 8] __attribute__((aligned(64)));
static float yout[8][NV * 8] __attribute__((aligned(64)));
static float mxo[8][NV] __attribute__((aligned(64)));

#define LOOP(V, SILU, MAXOP)                                                                                          \
  static void run##V(const __m256 us0, const __m256 ub0, const __m256 us1, const __m256 ub1, float *y, float *mx) { \
    for (int j = 0; j < NV; j += 2) {                                                                                 \
      __m256 v0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_load_si256((const __m256i *)(acc + 8 * j))), us0, ub0);  \
      __m256 v1 =                                                                                                     \
          _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_load_si256((const __m256i *)(acc + 8 * j + 8))), us1, ub1);       \
      v0 = SILU(v0);                                                                                                  \
      v1 = SILU(v1);                                                                                                  \
      __m256 m = _mm256_setzero_ps();                                                                                 \
      m = MAXOP(m, v0);                                                                                               \
      m = MAXOP(m, v1);                                                                                               \
      _mm256_store_ps(y + 8 * j, v0);                                                                                 \
      _mm256_store_ps(y + 8 * j + 8, v1);                                                                             \
      _mm256_store_ps(mx + 4 * j, m);                                                                                 \
    }                                                                                                                 \
  }
#define FMAX(a, b) _mm256_max_ps(a, b)
LOOP(0, silu0, FMAX)
LOOP(1, silu2, FMAX)
LOOP(2, silu1, FMAX)
LOOP(3, silu1, imax0)
LOOP(4, silu0, imax0)

int main(int argc, char **argv) {
  int cpu = argc > 1 ? atoi(argv[1]) : 12;
  SetThreadAffinityMask(GetCurrentThread(), 1ull << cpu);
  SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST);
  srand(7);
  for (int i = 0; i < NV * 8; i++) acc[i] = (rand() % 60001) - 30000 + (i % 97 == 0 ? 4000000 : 0) - (i % 89 == 0 ? 3000000 : 0);
  const __m256 us0 = _mm256_setr_ps(1e-4f, 2e-4f, 3e-4f, 1.5e-4f, 2.5e-4f, 0.7e-4f, 1.1e-4f, 3.3e-4f);
  const __m256 us1 = _mm256_setr_ps(2e-4f, 1e-4f, 0.5e-4f, 1.5e-4f, 4e-4f, 0.9e-4f, 1.3e-4f, 2.3e-4f);
  const __m256 ub0 = _mm256_setr_ps(0.1f, -0.2f, 0.3f, -1.0f, 0.5f, -0.05f, 0.0f, 1.0f);
  const __m256 ub1 = _mm256_setr_ps(-0.1f, 0.2f, -0.3f, 1.0f, -0.5f, 0.05f, 0.0f, -1.0f);
  void (*fn[5])(const __m256, const __m256, const __m256, const __m256, float *, float *) = {run0, run1, run2, run3, run4};
  const char *nm[5] = {"V0 current (vminps, vmaxps x2)", "V1 relu by blend", "V2 relu + clamp by blend",
                       "V3 relu + clamp + pixel max by blend", "V4 pixel max by blend only"};
  for (int v = 0; v < 5; v++) fn[v](us0, ub0, us1, ub1, yout[v], mxo[v]);
  for (int v = 1; v < 5; v++) {
    int bad = 0, badm = 0;
    for (int i = 0; i < NV * 8; i++) bad += memcmp(&yout[v][i], &yout[0][i], 4) != 0;
    for (int i = 0; i < NV * 4; i++) badm += (mxo[v][i] != mxo[0][i]); /* +0 vs -0 compare equal */
    printf("%-40s y mismatches %d, max mismatches %d\n", nm[v], bad, badm);
  }
  for (int round = 0; round < 2; round++)
    for (int v = 0; v < 5; v++) {
      unsigned long long best = ~0ull;
      for (int t = 0; t < 7; t++) {
        unsigned long long t0 = __rdtsc();
        for (int r = 0; r < REPS / 7; r++) fn[v](us0, ub0, us1, ub1, yout[v], mxo[v]);
        unsigned long long t1 = __rdtsc();
        if (t1 - t0 < best) best = t1 - t0;
      }
      const double per8 = (double)best / ((double)(REPS / 7) * NV);
      if (round) printf("%-40s %.3f TSC cyc / 8 outputs  (~%.2f core cyc at 5.2 GHz)\n", nm[v], per8, per8 * 5.2 / 3.69);
    }
  return 0;
}
