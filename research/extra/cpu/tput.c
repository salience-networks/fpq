/* Instruction throughput microbenchmark: 12 independent accumulator chains per op, pinned to one logical CPU. */
#include <immintrin.h>
#include <stdio.h>
#include <stdlib.h>
#include <windows.h>

#define N 20000000L
static double now(void) {
  LARGE_INTEGER f, c;
  QueryPerformanceFrequency(&f);
  QueryPerformanceCounter(&c);
  return (double)c.QuadPart / (double)f.QuadPart;
}
static volatile int sink;

#define BENCH(NAME, T, INIT, OP, SINKEXPR)                                                                             \
  {                                                                                                                    \
    T a0 = INIT, a1 = INIT, a2 = INIT, a3 = INIT, a4 = INIT, a5 = INIT, a6 = INIT, a7 = INIT, a8 = INIT, a9 = INIT,  \
      a10 = INIT, a11 = INIT;                                                                                          \
    double t0 = now();                                                                                                 \
    for (long i = 0; i < N; i++) {                                                                                     \
      a0 = OP(a0); a1 = OP(a1); a2 = OP(a2); a3 = OP(a3); a4 = OP(a4); a5 = OP(a5);                                   \
      a6 = OP(a6); a7 = OP(a7); a8 = OP(a8); a9 = OP(a9); a10 = OP(a10); a11 = OP(a11);                               \
      __asm__ volatile("" ::: "memory");                                                                               \
    }                                                                                                                  \
    double t1 = now();                                                                                                 \
    T s = a0; s = SINKEXPR(s, a1); s = SINKEXPR(s, a2); s = SINKEXPR(s, a3); s = SINKEXPR(s, a4);                    \
    s = SINKEXPR(s, a5); s = SINKEXPR(s, a6); s = SINKEXPR(s, a7); s = SINKEXPR(s, a8); s = SINKEXPR(s, a9);          \
    s = SINKEXPR(s, a10); s = SINKEXPR(s, a11);                                                                        \
    sink += *(int *)&s;                                                                                                \
    double gops = 12.0 * N / (t1 - t0) / 1e9;                                                                          \
    printf("  %-34s %7.2f Ginstr/s\n", NAME, gops);                                                                    \
    res[nres++] = gops;                                                                                                \
  }

static __m256 bf, cf;
static __m256i bi, ci;

#define FMA(x) _mm256_fmadd_ps(x, bf, cf)
#define ADDPS(x) _mm256_add_ps(x, bf)
#define DPBUSD(x) _mm256_dpbusd_avx_epi32(x, bi, ci)
#define DPWSSD(x) _mm256_dpwssd_avx_epi32(x, bi, ci)
#define DPBSSD(x) _mm256_dpbssd_epi32(x, bi, ci)
#define DPWSUD(x) _mm256_dpwsud_epi32(x, bi, ci)
#define MADDUBS(x) _mm256_maddubs_epi16(x, bi)
#define MADDWD(x) _mm256_madd_epi16(x, bi)
#define PADDD(x) _mm256_add_epi32(x, bi)
#define PSHUFB(x) _mm256_shuffle_epi8(bi, x)
#define GF2AFF(x) _mm256_gf2p8affine_epi64_epi8(x, bi, 0)
#define IFMA(x) _mm256_madd52lo_avx_epu64(x, bi, ci)
#define CLMUL(x) _mm256_clmulepi64_epi128(x, bi, 0)
#define PMULLD(x) _mm256_mullo_epi32(x, bi)
#define PMULDQ(x) _mm256_mul_epi32(x, bi)
#define CVTPH(x) _mm256_cvtph_ps(_mm256_castsi256_si128(x))
#define ADDPS_S(s, a) _mm256_add_ps(s, a)
#define ADDI_S(s, a) _mm256_add_epi32(s, a)

int main(int argc, char **argv) {
  int cpu = argc > 1 ? atoi(argv[1]) : 2;
  SetThreadAffinityMask(GetCurrentThread(), 1ull << cpu);
  SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST);
  Sleep(10);
  bf = _mm256_set1_ps(0.999f);
  cf = _mm256_set1_ps(0.001f);
  bi = _mm256_set1_epi32(0x01020304);
  ci = _mm256_set1_epi32(0x00010001);
  double res[32];
  int nres = 0;
  printf("logical cpu %d (12 independent chains; ymm ops)\n", cpu);
  for (int rep = 0; rep < 2; rep++) {
    nres = 0;
    BENCH("vfmadd231ps (8 fp32 MAC)", __m256, _mm256_set1_ps(1.0f), FMA, ADDPS_S)
    BENCH("vaddps", __m256, _mm256_set1_ps(1.0f), ADDPS, ADDPS_S)
    BENCH("vpdpbusd  (32 u8*s8 MAC)", __m256i, _mm256_set1_epi32(1), DPBUSD, ADDI_S)
    BENCH("vpdpbssd  (32 s8*s8 MAC)", __m256i, _mm256_set1_epi32(1), DPBSSD, ADDI_S)
    BENCH("vpdpwssd  (16 s16*s16 MAC)", __m256i, _mm256_set1_epi32(1), DPWSSD, ADDI_S)
    BENCH("vpdpwsud  (16 s16*u16 MAC)", __m256i, _mm256_set1_epi32(1), DPWSUD, ADDI_S)
    BENCH("vpmaddubsw (32 u8*s8 -> 16 s16)", __m256i, _mm256_set1_epi32(1), MADDUBS, ADDI_S)
    BENCH("vpmaddwd (16 s16 -> 8 s32)", __m256i, _mm256_set1_epi32(1), MADDWD, ADDI_S)
    BENCH("vpaddd", __m256i, _mm256_set1_epi32(1), PADDD, ADDI_S)
    BENCH("vpshufb (32 x 16-entry LUT)", __m256i, _mm256_set1_epi32(1), PSHUFB, ADDI_S)
    BENCH("vgf2p8affineqb (32 x 8x8 bitmat)", __m256i, _mm256_set1_epi32(1), GF2AFF, ADDI_S)
    BENCH("vpmadd52luq (4 x 52b IFMA)", __m256i, _mm256_set1_epi32(1), IFMA, ADDI_S)
    BENCH("vpclmulqdq (2 x 64x64 clmul)", __m256i, _mm256_set1_epi32(1), CLMUL, ADDI_S)
    BENCH("vpmulld (8 x 32b mul)", __m256i, _mm256_set1_epi32(1), PMULLD, ADDI_S)
    BENCH("vpmuldq (4 x 32x32->64)", __m256i, _mm256_set1_epi32(1), PMULDQ, ADDI_S)
    if (rep == 0) printf("  -- second pass --\n");
  }
  double fma = res[0];
  printf("  => ratio vs FMA instr/s: ");
  const char *nm[] = {"fma", "addps", "dpbusd", "dpbssd", "dpwssd", "dpwsud", "maddubs", "maddwd", "paddd", "pshufb", "gf2aff", "ifma", "clmul", "pmulld", "pmuldq"};
  for (int i = 0; i < nres; i++) printf("%s=%.2f ", nm[i], res[i] / fma);
  printf("\n");
  return 0;
}
