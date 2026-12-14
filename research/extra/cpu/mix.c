/* Port-sharing probe: can int8 VNNI, fp32 FMA, integer adds, shuffles and IFMA issue concurrently?
 * 8 register-resident chains of op A and 8 of op B per iteration; operands come from volatile loads (no folding). */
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

#define FMA(x) x = _mm256_fmadd_ps(x, bf, cf)
#define VNNI(x) x = _mm256_dpbusd_avx_epi32(x, bi, ci)
#define VNNIW(x) x = _mm256_dpwssd_avx_epi32(x, bi, ci)
#define ADDD(x) x = _mm256_add_epi32(x, di)
#define XOR(x) x = _mm256_xor_si256(x, di)
#define SHUF(x) x = _mm256_shuffle_epi8(x, bi)
#define IFMA(x) x = _mm256_madd52lo_avx_epu64(x, bi, ci)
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
    printf("  %-30s %6.3f ns/iter  A %5.2f/ns  B %5.2f/ns  total %5.2f instr/ns\n", NAME, ns, NA / ns, NB / ns,    \
           (NA + NB) / ns);                                                                                           \
  }

int main(int argc, char **argv) {
  int cpu = argc > 1 ? atoi(argv[1]) : 11;
  SetThreadAffinityMask(GetCurrentThread(), 1ull << cpu);
  SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST);
  Sleep(10);
  volatile float vf = 0.999f;
  volatile int vi = 0x01020304;
  const __m256 bf = _mm256_set1_ps(vf), cf = _mm256_set1_ps(vf * 0.001f);
  const __m256i bi = _mm256_set1_epi32(vi), ci = _mm256_set1_epi32(vi ^ 0x00FF00FF), di = _mm256_set1_epi32(vi + 7);
  const __m256 f1 = _mm256_set1_ps(vf);
  const __m256i i1 = _mm256_set1_epi32(vi);
  printf("logical cpu %d (8+8 chains)\n", cpu);
  for (int rep = 0; rep < 2; rep++) {
    RUN("FMA alone", FMA, NOP, __m256, __m256, f1, f1, 8, 0)
    RUN("VNNI u8s8 alone", VNNI, NOP, __m256i, __m256i, i1, i1, 8, 0)
    RUN("vpaddd alone", ADDD, NOP, __m256i, __m256i, i1, i1, 8, 0)
    RUN("IFMA alone", IFMA, NOP, __m256i, __m256i, i1, i1, 8, 0)
    RUN("FMA + VNNI", FMA, VNNI, __m256, __m256i, f1, i1, 8, 8)
    RUN("FMA + VNNI16", FMA, VNNIW, __m256, __m256i, f1, i1, 8, 8)
    RUN("VNNI + vpaddd", VNNI, ADDD, __m256i, __m256i, i1, i1, 8, 8)
    RUN("VNNI + vpxor", VNNI, XOR, __m256i, __m256i, i1, i1, 8, 8)
    RUN("VNNI + vpshufb", VNNI, SHUF, __m256i, __m256i, i1, i1, 8, 8)
    RUN("FMA + vpshufb", FMA, SHUF, __m256, __m256i, f1, i1, 8, 8)
    RUN("FMA + vpaddd", FMA, ADDD, __m256, __m256i, f1, i1, 8, 8)
    RUN("VNNI + IFMA", VNNI, IFMA, __m256i, __m256i, i1, i1, 8, 8)
    RUN("FMA + IFMA", FMA, IFMA, __m256, __m256i, f1, i1, 8, 8)
    if (rep == 0) printf("  -- second pass --\n");
  }
  return 0;
}
