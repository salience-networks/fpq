/* Throughput of SiLU epilogue variants on one P-core: the current exp-based q8_silu_ps against GCE
 * (silu = max(z,0) - phi(|z|), phi piecewise polynomial over the half-binades of |z| + 1, coefficients looked
 * up per lane by vpermps). Each step does what the conv epilogue does: int32 -> fp32 dequant (cvt + fma),
 * SiLU, running max, store. Optionally interleaves NV independent VNNI ops per vector (GEMM port pressure).
 *
 *   python -m ziglang cc -O3 -march=native -std=gnu11 -fno-math-errno -I research/qnative/runtime \
 *       research/kernels/silu_bench.c -o research/kernels/silu_bench.exe
 *   silu_bench.exe <cpu> [ghz]
 */
#include "pt2n_runtime.h"

#include <stdio.h>

#include "gce_coeffs.h"
#include "gce_coeffs_d3.h"

static __m256 T4[5], CT4, M4[5], T3[4], CT3, M3[4];

PT2N_INLINE __m256 gce4_center(__m256 z) {
  const __m256 t = _mm256_min_ps(_mm256_andnot_ps(_mm256_set1_ps(-0.0f), z), _mm256_set1_ps(GCE_TMAX));
  const __m256 tp = _mm256_add_ps(t, _mm256_set1_ps(1.0f));
  const __m256i k = _mm256_srli_epi32(_mm256_castps_si256(tp), 22);
  const __m256 d = _mm256_sub_ps(tp, _mm256_permutevar8x32_ps(CT4, k));
  __m256 p = _mm256_permutevar8x32_ps(T4[4], k);
  p = _mm256_fmadd_ps(p, d, _mm256_permutevar8x32_ps(T4[3], k));
  p = _mm256_fmadd_ps(p, d, _mm256_permutevar8x32_ps(T4[2], k));
  p = _mm256_fmadd_ps(p, d, _mm256_permutevar8x32_ps(T4[1], k));
  p = _mm256_fmadd_ps(p, d, _mm256_permutevar8x32_ps(T4[0], k));
  return _mm256_sub_ps(_mm256_max_ps(z, _mm256_setzero_ps()), p);
}
/* mantissa coordinate: m = 1.(low 22 mantissa bits of t') in [1, 1.5), polynomial in m (no center lookup) */
PT2N_INLINE __m256 gce4_mant(__m256 z) {
  const __m256 t = _mm256_min_ps(_mm256_andnot_ps(_mm256_set1_ps(-0.0f), z), _mm256_set1_ps(GCE_TMAX));
  const __m256 tp = _mm256_add_ps(t, _mm256_set1_ps(1.0f));
  const __m256i k = _mm256_srli_epi32(_mm256_castps_si256(tp), 22);
  const __m256 m = _mm256_or_ps(_mm256_and_ps(tp, _mm256_castsi256_ps(_mm256_set1_epi32(0x003FFFFF))),
                                _mm256_set1_ps(1.0f));
  __m256 p = _mm256_permutevar8x32_ps(M4[4], k);
  p = _mm256_fmadd_ps(p, m, _mm256_permutevar8x32_ps(M4[3], k));
  p = _mm256_fmadd_ps(p, m, _mm256_permutevar8x32_ps(M4[2], k));
  p = _mm256_fmadd_ps(p, m, _mm256_permutevar8x32_ps(M4[1], k));
  p = _mm256_fmadd_ps(p, m, _mm256_permutevar8x32_ps(M4[0], k));
  return _mm256_sub_ps(_mm256_max_ps(z, _mm256_setzero_ps()), p);
}
PT2N_INLINE __m256 gce3_center(__m256 z) {
  const __m256 t = _mm256_min_ps(_mm256_andnot_ps(_mm256_set1_ps(-0.0f), z), _mm256_set1_ps(GCE_TMAX));
  const __m256 tp = _mm256_add_ps(t, _mm256_set1_ps(1.0f));
  const __m256i k = _mm256_srli_epi32(_mm256_castps_si256(tp), 22);
  const __m256 d = _mm256_sub_ps(tp, _mm256_permutevar8x32_ps(CT3, k));
  __m256 p = _mm256_permutevar8x32_ps(T3[3], k);
  p = _mm256_fmadd_ps(p, d, _mm256_permutevar8x32_ps(T3[2], k));
  p = _mm256_fmadd_ps(p, d, _mm256_permutevar8x32_ps(T3[1], k));
  p = _mm256_fmadd_ps(p, d, _mm256_permutevar8x32_ps(T3[0], k));
  return _mm256_sub_ps(_mm256_max_ps(z, _mm256_setzero_ps()), p);
}
PT2N_INLINE __m256 gce3_mant(__m256 z) {
  const __m256 t = _mm256_min_ps(_mm256_andnot_ps(_mm256_set1_ps(-0.0f), z), _mm256_set1_ps(GCE_TMAX));
  const __m256 tp = _mm256_add_ps(t, _mm256_set1_ps(1.0f));
  const __m256i k = _mm256_srli_epi32(_mm256_castps_si256(tp), 22);
  const __m256 m = _mm256_or_ps(_mm256_and_ps(tp, _mm256_castsi256_ps(_mm256_set1_epi32(0x003FFFFF))),
                                _mm256_set1_ps(1.0f));
  __m256 p = _mm256_permutevar8x32_ps(M3[3], k);
  p = _mm256_fmadd_ps(p, m, _mm256_permutevar8x32_ps(M3[2], k));
  p = _mm256_fmadd_ps(p, m, _mm256_permutevar8x32_ps(M3[1], k));
  p = _mm256_fmadd_ps(p, m, _mm256_permutevar8x32_ps(M3[0], k));
  return _mm256_sub_ps(_mm256_max_ps(z, _mm256_setzero_ps()), p);
}
PT2N_INLINE __m256 relu_only(__m256 z) { return _mm256_max_ps(z, _mm256_setzero_ps()); }

/* centered coefficients c_j (in d = t' - ctr) -> monomial coefficients in m, where t' - ctr = s (m - mc),
 * s = 2^e of the segment, mc = 1.25 */
static void to_mant(const float *C, int deg, int stride, const float *ctr, float *out /* [deg+1][8] */) {
  for (int k = 0; k < 8; k++) {
    const double tp_c = ctr[k];
    int e = 0;
    while ((double)(1 << (e + 1)) <= tp_c) e++;
    const double s = (double)(1 << e), mc = 1.25; /* t' - ctr = s (m - 1.25) on both half-binades */
    double a[8] = {0};                                /* p(d) = sum c_j d^j, d = s m - s mc */
    for (int j = deg; j >= 0; j--) {                  /* Horner on polynomials in m: a = a * (s m - s mc) + c_j */
      double na[8] = {0};
      for (int i = 0; i <= deg; i++) {
        if (i + 1 <= deg) na[i + 1] += a[i] * s;
        na[i] -= a[i] * s * mc;
      }
      na[0] += C[j * stride + k];
      for (int i = 0; i <= deg; i++) a[i] = na[i];
    }
    for (int i = 0; i <= deg; i++) out[i * 8 + k] = (float)a[i];
  }
}

#define N 4096
static int32_t acc_in[N];
static float out[N];

#define BENCH(NAME, FN, NV)                                                                                      \
  static double NAME(int reps) {                                                                                 \
    const __m256 sc = _mm256_set1_ps(3e-4f), bi = _mm256_set1_ps(-0.5f);                                         \
    __m256 vmx = _mm256_setzero_ps(), vmx1 = vmx, vmx2 = vmx, vmx3 = vmx;                                        \
    __m256i v0 = _mm256_setzero_si256(), v1 = v0, v2 = v0, v3 = v0, v4 = v0, v5 = v0;                           \
    const __m256i wa = _mm256_set1_epi32(0x01020304), wb = _mm256_set1_epi32(0x05060708);                       \
    double best = 1e30;                                                                                          \
    for (int r = 0; r < reps; r++) {                                                                             \
      const unsigned long long t0 = __rdtsc();                                                                   \
      for (int it = 0; it < 64; it++)                                                                            \
        _Pragma("clang loop unroll_count(4)") for (int i = 0; i < N; i += 8) {                                   \
          const __m256 z = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_load_si256((const __m256i *)(acc_in + i))), \
                                           sc, bi);                                                              \
          const __m256 y = FN(z);                                                                                \
          switch ((i >> 3) & 3) { case 0: vmx = _mm256_max_ps(vmx, y); break; case 1: vmx1 = _mm256_max_ps(vmx1, y); break; \
            case 2: vmx2 = _mm256_max_ps(vmx2, y); break; default: vmx3 = _mm256_max_ps(vmx3, y); }             \
          _mm256_store_ps(out + i, y);                                                                           \
          if (NV >= 2) v0 = _mm256_dpbusd_avx_epi32(v0, wa, wb), v1 = _mm256_dpbusd_avx_epi32(v1, wb, wa);      \
          if (NV >= 4) v2 = _mm256_dpbusd_avx_epi32(v2, wa, wb), v3 = _mm256_dpbusd_avx_epi32(v3, wb, wa);      \
          if (NV >= 6) v4 = _mm256_dpbusd_avx_epi32(v4, wa, wb), v5 = _mm256_dpbusd_avx_epi32(v5, wb, wa);      \
          __asm__ volatile("" : "+x"(v0), "+x"(v1), "+x"(v2), "+x"(v3), "+x"(v4), "+x"(v5));                   \
        }                                                                                                        \
      const double c = (double)(__rdtsc() - t0) / (64.0 * N / 8);                                                \
      if (c < best) best = c;                                                                                    \
    }                                                                                                            \
    vmx = _mm256_max_ps(_mm256_max_ps(vmx, vmx1), _mm256_max_ps(vmx2, vmx3));                                 \
    _mm256_storeu_ps(out, _mm256_add_ps(vmx, _mm256_castsi256_ps(_mm256_add_epi32(                               \
                                                 _mm256_add_epi32(v0, v1), _mm256_add_epi32(_mm256_add_epi32(v2, v3), \
                                                                                     _mm256_add_epi32(v4, v5)))))); \
    return best;                                                                                                 \
  }

#define VARIANTS(X, NV) \
  X(b_relu_##NV, relu_only, NV) X(b_exp_##NV, q8_silu_ps, NV) X(b_g4c_##NV, gce4_center, NV) \
  X(b_g4m_##NV, gce4_mant, NV) X(b_g3c_##NV, gce3_center, NV) X(b_g3m_##NV, gce3_mant, NV)
VARIANTS(BENCH, 0)
VARIANTS(BENCH, 2)
VARIANTS(BENCH, 4)
VARIANTS(BENCH, 6)

int main(int argc, char **argv) {
  const int cpu = argc > 1 ? atoi(argv[1]) : 10;
  const double ghz = argc > 2 ? atof(argv[2]) : 5.39;
  SetThreadAffinityMask(GetCurrentThread(), 1ull << cpu);
  SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST);
  for (int j = 0; j < 5; j++) T4[j] = _mm256_loadu_ps(GCE_C[j]);
  for (int j = 0; j < 4; j++) T3[j] = _mm256_loadu_ps(GCE3_C[j]);
  CT4 = _mm256_loadu_ps(GCE_CTR), CT3 = _mm256_loadu_ps(GCE3_CTR);
  float m4[5 * 8], m3[4 * 8];
  to_mant(&GCE_C[0][0], 4, 8, GCE_CTR, m4);
  to_mant(&GCE3_C[0][0], 3, 8, GCE3_CTR, m3);
  for (int j = 0; j < 5; j++) M4[j] = _mm256_loadu_ps(m4 + 8 * j);
  for (int j = 0; j < 4; j++) M3[j] = _mm256_loadu_ps(m3 + 8 * j);
  uint32_t seed = 1;
  for (int i = 0; i < N; i++) seed = seed * 1664525u + 1013904223u, acc_in[i] = (int32_t)(seed >> 12) - (1 << 19);
  /* accuracy of the variants against double precision on a dense grid */
  const char *names[5] = {"exp (current)", "gce4 center", "gce4 mant", "gce3 center", "gce3 mant"};
  __m256 (*fns[5])(__m256) = {q8_silu_ps, gce4_center, gce4_mant, gce3_center, gce3_mant};
  for (int f = 0; f < 5; f++) {
    double me = 0;
    for (long i = -4000000; i <= 4000000; i += 8) {
      _Alignas(32) float zz[8], yy[8];
      for (int j = 0; j < 8; j++) zz[j] = (float)(i + j) * 1e-5f;
      _mm256_store_ps(yy, fns[f](_mm256_load_ps(zz)));
      for (int j = 0; j < 8; j++) {
        const double z = zz[j], e = fabs(yy[j] - z / (1.0 + exp(-z)));
        if (e > me) me = e;
      }
    }
    printf("%-14s max abs err on [-40, 40]: %.3e\n", names[f], me);
  }
  const double tsc_ghz = 3.69, k = ghz / tsc_ghz;
  printf("core cycles per 8 outputs (cvt+fma+act+max+store [+ NV VNNI]), %.2f GHz core\n", ghz);
  printf("  NV   relu    exp   g4c   g4m   g3c   g3m\n");
#define ROW(NV)                                                                                                  \
  printf("  %d  %5.2f  %5.2f %5.2f %5.2f %5.2f %5.2f\n", NV, k * b_relu_##NV(30), k * b_exp_##NV(30),          \
         k * b_g4c_##NV(30), k * b_g4m_##NV(30), k * b_g3c_##NV(30), k * b_g3m_##NV(30));
  ROW(0) ROW(2) ROW(4) ROW(6)
  return 0;
}
