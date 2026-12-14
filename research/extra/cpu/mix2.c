/* Which epilogue ops compete with int8 VNNI for ports on Lion Cove? 8 register-resident chains of VNNI and 8 of
 * op X per iteration (independent), operands from volatile loads. Compare "VNNI + X" with "VNNI alone" and "X
 * alone": if X runs on other ports, VNNI keeps its rate in the mix. */
#include <immintrin.h>
#include <stdio.h>
#include <stdlib.h>
#include <windows.h>

#define N 30000000L
static double now(void) {
  LARGE_INTEGER f, c;
  QueryPerformanceFrequency(&f);
  QueryPerformanceCounter(&c);
  return (double)c.QuadPart / (double)f.QuadPart;
}
static volatile int sink;

#define VNNI(x) x = _mm256_dpbusd_avx_epi32(x, bi, ci)
#define FMA(x) x = _mm256_fmadd_ps(x, bf, cf)
#define ADDPS(x) x = _mm256_add_ps(x, cf)
#define SUBPS(x) x = _mm256_sub_ps(x, cf)
#define MAXPS(x) x = _mm256_max_ps(x, cf)
#define MINPS(x) x = _mm256_min_ps(x, bf)
#define MULPS(x) x = _mm256_mul_ps(x, bf)
#define CVTI2F(x) x = _mm256_cvtepi32_ps(_mm256_castps_si256(x))
#define CVTF2I(x) x = _mm256_cvtps_epi32(_mm256_castsi256_ps(x))
#define SRLI(x) x = _mm256_srli_epi32(x, 1)
#define ANDN(x) x = _mm256_andnot_ps(mf, x)
#define PERMPS(x) x = _mm256_permutevar8x32_ps(x, pi)
#define PACKS(x) x = _mm256_packs_epi32(x, ci)
#define MAXD(x) x = _mm256_max_epi32(x, ci)
#define NOP(x) (void)0

#define EIGHT(OP, p) OP(p##0); OP(p##1); OP(p##2); OP(p##3); OP(p##4); OP(p##5); OP(p##6); OP(p##7);

#define RUN(NAME, OPA, OPB, TA, TB, INA, INB, NA, NB)                                                                 \
  {                                                                                                                   \
    TA a0 = INA, a1 = INA, a2 = INA, a3 = INA, a4 = INA, a5 = INA, a6 = INA, a7 = INA;                                \
    TB b0 = INB, b1 = INB, b2 = INB, b3 = INB, b4 = INB, b5 = INB, b6 = INB, b7 = INB;                                \
    double t0 = now();                                                                                                \
    for (long it = 0; it < N; it++) {                                                                                 \
      EIGHT(OPA, a) EIGHT(OPB, b)                                                                                     \
    }                                                                                                                 \
    double t1 = now();                                                                                                \
    TA sa = a0;                                                                                                       \
    TB sb = b0;                                                                                                       \
    int s = ((int *)&sa)[0] + ((int *)&sb)[0] + ((int *)&a7)[1] + ((int *)&b7)[1] + ((int *)&a3)[2] + ((int *)&b3)[2]; \
    s += ((int *)&a1)[0] + ((int *)&a2)[0] + ((int *)&a4)[0] + ((int *)&a5)[0] + ((int *)&a6)[0];                    \
    s += ((int *)&b1)[0] + ((int *)&b2)[0] + ((int *)&b4)[0] + ((int *)&b5)[0] + ((int *)&b6)[0];                    \
    sink += s;                                                                                                        \
    double ns = (t1 - t0) * 1e9 / N;                                                                                  \
    printf("  %-22s %6.3f ns/iter  VNNI-side %5.2f/ns  X-side %5.2f/ns\n", NAME, ns, NA / ns, NB / ns);            \
  }

int main(int argc, char **argv) {
  int cpu = argc > 1 ? atoi(argv[1]) : 10;
  SetThreadAffinityMask(GetCurrentThread(), 1ull << cpu);
  SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST);
  Sleep(10);
  volatile float vf = 0.999f;
  volatile int vi = 0x01020304;
  const __m256 bf = _mm256_set1_ps(vf), cf = _mm256_set1_ps(vf * 0.001f), mf = _mm256_set1_ps(-0.0f * vf);
  const __m256i bi = _mm256_set1_epi32(vi), ci = _mm256_set1_epi32(vi ^ 0x00FF00FF);
  const __m256i pi = _mm256_setr_epi32(vi & 7, 1, 2, 3, 4, 5, 6, 7);
  const __m256 f1 = _mm256_set1_ps(vf);
  const __m256i i1 = _mm256_set1_epi32(vi);
  printf("logical cpu %d (8+8 chains)\n", cpu);
  for (int rep = 0; rep < 2; rep++) {
    RUN("VNNI alone", VNNI, NOP, __m256i, __m256i, i1, i1, 8, 0)
    RUN("FMA alone", FMA, NOP, __m256, __m256, f1, f1, 8, 0)
    RUN("vaddps alone", ADDPS, NOP, __m256, __m256, f1, f1, 8, 0)
    RUN("vmaxps alone", MAXPS, NOP, __m256, __m256, f1, f1, 8, 0)
    RUN("vmulps alone", MULPS, NOP, __m256, __m256, f1, f1, 8, 0)
    RUN("vcvtdq2ps alone", CVTI2F, NOP, __m256, __m256, f1, f1, 8, 0)
    RUN("vcvtps2dq alone", CVTF2I, NOP, __m256i, __m256i, i1, i1, 8, 0)
    RUN("vpsrld alone", SRLI, NOP, __m256i, __m256i, i1, i1, 8, 0)
    RUN("VNNI + FMA", VNNI, FMA, __m256i, __m256, i1, f1, 8, 8)
    RUN("VNNI + vaddps", VNNI, ADDPS, __m256i, __m256, i1, f1, 8, 8)
    RUN("VNNI + vsubps", VNNI, SUBPS, __m256i, __m256, i1, f1, 8, 8)
    RUN("VNNI + vmaxps", VNNI, MAXPS, __m256i, __m256, i1, f1, 8, 8)
    RUN("VNNI + vminps", VNNI, MINPS, __m256i, __m256, i1, f1, 8, 8)
    RUN("VNNI + vmulps", VNNI, MULPS, __m256i, __m256, i1, f1, 8, 8)
    RUN("VNNI + vcvtdq2ps", VNNI, CVTI2F, __m256i, __m256, i1, f1, 8, 8)
    RUN("VNNI + vcvtps2dq", VNNI, CVTF2I, __m256i, __m256i, i1, i1, 8, 8)
    RUN("VNNI + vpsrld", VNNI, SRLI, __m256i, __m256i, i1, i1, 8, 8)
    RUN("VNNI + vandnps", VNNI, ANDN, __m256i, __m256, i1, f1, 8, 8)
    RUN("VNNI + vpermps", VNNI, PERMPS, __m256i, __m256, i1, f1, 8, 8)
    RUN("VNNI + vpackssdw", VNNI, PACKS, __m256i, __m256i, i1, i1, 8, 8)
    RUN("VNNI + vpmaxsd", VNNI, MAXD, __m256i, __m256i, i1, i1, 8, 8)
    RUN("FMA + vaddps", FMA, ADDPS, __m256, __m256, f1, f1, 8, 8)
    RUN("FMA + vmaxps", FMA, MAXPS, __m256, __m256, f1, f1, 8, 8)
    if (rep == 0) printf("  -- second pass --\n");
  }
  return 0;
}
