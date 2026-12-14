/* Port-structure probe: throughput of single ops and of 1:1 mixes (12 independent chains, ymm), one logical CPU.
 * A mix that runs at the sum of the two single rates uses disjoint ports; one that runs at the single rate shares. */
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
static double fma_rate;

#define BODY12(OPA, OPB)                                                                                              \
  a0 = OPA(a0); a1 = OPB(a1); a2 = OPA(a2); a3 = OPB(a3); a4 = OPA(a4); a5 = OPB(a5);                               \
  a6 = OPA(a6); a7 = OPB(a7); a8 = OPA(a8); a9 = OPB(a9); a10 = OPA(a10); a11 = OPB(a11);

#define BENCH(NAME, OPA, OPB)                                                                                         \
  {                                                                                                                   \
    __m256 a0 = _mm256_set1_ps(1.0f), a1 = a0, a2 = a0, a3 = a0, a4 = a0, a5 = a0, a6 = a0, a7 = a0, a8 = a0,       \
           a9 = a0, a10 = a0, a11 = a0;                                                                               \
    double t0 = now();                                                                                                \
    for (long i = 0; i < N; i++) {                                                                                    \
      BODY12(OPA, OPB)                                                                                                \
      __asm__ volatile("" : "+x"(a0), "+x"(a1), "+x"(a2), "+x"(a3), "+x"(a4), "+x"(a5));                          \
      __asm__ volatile("" : "+x"(a6), "+x"(a7), "+x"(a8), "+x"(a9), "+x"(a10), "+x"(a11));                        \
    }                                                                                                                 \
    double t1 = now();                                                                                                \
    __m256 s = _mm256_add_ps(_mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3)),                            \
                             _mm256_add_ps(_mm256_add_ps(a4, a5), _mm256_add_ps(a6, a7)));                            \
    s = _mm256_add_ps(s, _mm256_add_ps(_mm256_add_ps(a8, a9), _mm256_add_ps(a10, a11)));                             \
    sink += _mm256_movemask_ps(s);                                                                                    \
    double g = 12.0 * N / (t1 - t0) / 1e9;                                                                            \
    if (fma_rate == 0) fma_rate = g;                                                                                  \
    printf("  %-28s %6.2f Ginstr/s  = %.2f per cycle (FMA = 2)\n", NAME, g, 2.0 * g / fma_rate);                    \
  }

static __m256 bf, cf;
static __m256i bi, ci, idx;
#define I(x) _mm256_castps_si256(x)
#define F(x) _mm256_castsi256_ps(x)
#define FMA(x) _mm256_fmadd_ps(x, bf, cf)
#define PERMPS(x) _mm256_permutevar8x32_ps(x, idx)
#define PERMD(x) F(_mm256_permutevar8x32_epi32(I(x), idx))
#define PSHUFB(x) F(_mm256_shuffle_epi8(I(x), ci))
#define DPB(x) F(_mm256_dpbusd_avx_epi32(I(x), bi, ci))
#define MULHRS(x) F(_mm256_mulhrs_epi16(I(x), bi))
#define CVTDQ(x) _mm256_cvtepi32_ps(I(x))
#define CVTPS(x) F(_mm256_cvtps_epi32(x))
#define MAXPS(x) _mm256_max_ps(x, bf)
#define ANDN(x) _mm256_andnot_ps(bf, x)
#define SRLI(x) F(_mm256_srli_epi32(I(x), 3))
#define PADDD(x) F(_mm256_add_epi32(I(x), bi))
#define ZXBW(x) F(_mm256_cvtepu8_epi16(_mm256_castsi256_si128(I(x))))
#define PACKUS(x) F(_mm256_packus_epi16(I(x), bi))
#define PERMQ(x) F(_mm256_permute4x64_epi64(I(x), 0xD8))
#define BLENDV(x) _mm256_blendv_ps(x, bf, cf)
#define BLENDI(x) _mm256_blend_ps(x, bf, 0x55)
#define SHUFPS(x) _mm256_shuffle_ps(x, bf, 0x44)
#define UNPCK(x) _mm256_unpacklo_ps(x, bf)
#define PERM2F(x) _mm256_permute2f128_ps(x, bf, 0x21)
#define MINPS(x) _mm256_min_ps(x, bf)
#define PMAXSD(x) F(_mm256_max_epi32(I(x), bi))
#define PMINUD(x) F(_mm256_min_epu32(I(x), bi))
#define PSLLD(x) F(_mm256_slli_epi32(I(x), 3))
#define PSRLVD(x) F(_mm256_srlv_epi32(I(x), ci))
#define PAND(x) F(_mm256_and_si256(I(x), bi))
#define SUBPS(x) _mm256_sub_ps(x, bf)
#define MULPS(x) _mm256_mul_ps(x, bf)
#define CVTT(x) F(_mm256_cvttps_epi32(x))
#define RCPPS(x) _mm256_rcp_ps(x)
#define PCMPGT(x) F(_mm256_cmpgt_epi32(I(x), bi))
#define CMPPS(x) _mm256_cmp_ps(x, bf, 1)
#define PSRLDQ(x) F(_mm256_srli_si256(I(x), 3))
#define PMULLW(x) F(_mm256_mullo_epi16(I(x), bi))
#define PSIGN(x) F(_mm256_sign_epi32(I(x), bi))
#define PABSD(x) F(_mm256_abs_epi32(I(x)))

int main(int argc, char **argv) {
  int cpu = argc > 1 ? atoi(argv[1]) : 12;
  SetThreadAffinityMask(GetCurrentThread(), 1ull << cpu);
  SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST);
  Sleep(10);
  bf = _mm256_set1_ps(0.999f);
  cf = _mm256_set1_ps(0.001f);
  bi = _mm256_set1_epi32(0x01020304);
  ci = _mm256_set1_epi32(0x00010001);
  idx = _mm256_setr_epi32(3, 1, 2, 0, 7, 5, 6, 4);
  printf("logical cpu %d\n", cpu);
  BENCH("fma", FMA, FMA)
  BENCH("vpermps", PERMPS, PERMPS)
  BENCH("vpermd", PERMD, PERMD)
  BENCH("vpshufb", PSHUFB, PSHUFB)
  BENCH("vpdpbusd", DPB, DPB)
  BENCH("vpmulhrsw", MULHRS, MULHRS)
  BENCH("vcvtdq2ps", CVTDQ, CVTDQ)
  BENCH("vcvtps2dq", CVTPS, CVTPS)
  BENCH("vmaxps", MAXPS, MAXPS)
  BENCH("vminps", MINPS, MINPS)
  BENCH("vandnps", ANDN, ANDN)
  BENCH("vpsrld imm", SRLI, SRLI)
  BENCH("vpaddd", PADDD, PADDD)
  BENCH("vpmovzxbw y<-x", ZXBW, ZXBW)
  BENCH("vpackuswb", PACKUS, PACKUS)
  BENCH("vpermq", PERMQ, PERMQ)
  BENCH("vblendvps", BLENDV, BLENDV)
  BENCH("vblendps imm", BLENDI, BLENDI)
  BENCH("vshufps", SHUFPS, SHUFPS)
  BENCH("vunpcklps", UNPCK, UNPCK)
  BENCH("vperm2f128", PERM2F, PERM2F)
  BENCH("vpmaxsd", PMAXSD, PMAXSD)
  BENCH("vpminud", PMINUD, PMINUD)
  BENCH("vpslld imm", PSLLD, PSLLD)
  BENCH("vpsrlvd", PSRLVD, PSRLVD)
  BENCH("vpand", PAND, PAND)
  BENCH("vsubps", SUBPS, SUBPS)
  BENCH("vmulps", MULPS, MULPS)
  BENCH("vcvttps2dq", CVTT, CVTT)
  BENCH("vrcpps", RCPPS, RCPPS)
  BENCH("vpcmpgtd", PCMPGT, PCMPGT)
  BENCH("vcmpps", CMPPS, CMPPS)
  BENCH("vpsrldq (byte shift)", PSRLDQ, PSRLDQ)
  BENCH("vpmullw", PMULLW, PMULLW)
  BENCH("vpabsd", PABSD, PABSD)
  printf(" mixes (1:1):\n");
  BENCH("fma + vpmaxsd", FMA, PMAXSD)
  BENCH("fma + vpminud", FMA, PMINUD)
  BENCH("fma + vpand", FMA, PAND)
  BENCH("fma + vpsrldq", FMA, PSRLDQ)
  BENCH("fma + vpcmpgtd", FMA, PCMPGT)
  BENCH("vpermps + vpmaxsd", PERMPS, PMAXSD)
  BENCH("vpermps + vpsrld", PERMPS, SRLI)
  BENCH("vpermps + vpsrldq", PERMPS, PSRLDQ)
  BENCH("fma + vpermps", FMA, PERMPS)
  BENCH("fma + vpdpbusd", FMA, DPB)
  BENCH("vpdpbusd + vpermps", DPB, PERMPS)
  BENCH("vpdpbusd + vpshufb", DPB, PSHUFB)
  BENCH("vpdpbusd + vpmulhrsw", DPB, MULHRS)
  BENCH("vpdpbusd + vpaddd", DPB, PADDD)
  BENCH("vpdpbusd + vmaxps", DPB, MAXPS)
  BENCH("vpdpbusd + vcvtdq2ps", DPB, CVTDQ)
  BENCH("fma + vmaxps", FMA, MAXPS)
  BENCH("fma + vpaddd", FMA, PADDD)
  BENCH("fma + vcvtdq2ps", FMA, CVTDQ)
  BENCH("fma + vpsrld", FMA, SRLI)
  BENCH("fma + vandnps", FMA, ANDN)
  BENCH("vpermps + vpshufb", PERMPS, PSHUFB)
  BENCH("vpermps + vmaxps", PERMPS, MAXPS)
  BENCH("vpermps + vpaddd", PERMPS, PADDD)
  BENCH("vpermps + vpackuswb", PERMPS, PACKUS)
  BENCH("vpermps + vpmovzxbw", PERMPS, ZXBW)
  BENCH("vpmulhrsw + vpmovzxbw", MULHRS, ZXBW)
  BENCH("vpackuswb + vpmovzxbw", PACKUS, ZXBW)
  BENCH("vmaxps + vpaddd", MAXPS, PADDD)
  return 0;
}
