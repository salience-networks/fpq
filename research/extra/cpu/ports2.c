/* Port probe 2: 16-bit integer min/max/saturating ops, blends with variable masks, misc. 12 independent chains. */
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
    __m256 s = _mm256_or_ps(_mm256_or_ps(_mm256_or_ps(a0, a1), _mm256_or_ps(a2, a3)),                                \
                            _mm256_or_ps(_mm256_or_ps(a4, a5), _mm256_or_ps(a6, a7)));                                \
    s = _mm256_or_ps(s, _mm256_or_ps(_mm256_or_ps(a8, a9), _mm256_or_ps(a10, a11)));                                 \
    sink += _mm256_movemask_ps(s);                                                                                    \
    double g = 12.0 * N / (t1 - t0) / 1e9;                                                                            \
    if (fma_rate == 0) fma_rate = g;                                                                                  \
    printf("  %-28s %6.2f Ginstr/s  = %.2f per cycle (FMA = 2)\n", NAME, g, 2.0 * g / fma_rate);                    \
  }

static __m256 bf, cf, mk;
static __m256i bi, ci;
#define I(x) _mm256_castps_si256(x)
#define F(x) _mm256_castsi256_ps(x)
#define FMA(x) _mm256_fmadd_ps(x, bf, cf)
#define PERMPS(x) _mm256_permutevar8x32_ps(bf, I(x))
#define PMINUW(x) F(_mm256_min_epu16(I(x), bi))
#define PMAXSW(x) F(_mm256_max_epi16(I(x), bi))
#define PMINSW(x) F(_mm256_min_epi16(I(x), bi))
#define PSUBUSW(x) F(_mm256_subs_epu16(I(x), bi))
#define PADDUSW(x) F(_mm256_adds_epu16(I(x), bi))
#define PAVGW(x) F(_mm256_avg_epu16(I(x), bi))
#define PMINUB(x) F(_mm256_min_epu8(I(x), bi))
#define BLENDV(x) _mm256_blendv_ps(x, bf, mk)
#define BLENDVX(x) _mm256_blendv_ps(bf, cf, x)
#define PBLENDVB(x) F(_mm256_blendv_epi8(I(x), bi, I(mk)))
#define PSIGND(x) F(_mm256_sign_epi32(I(x), bi))
#define PABSW(x) F(_mm256_abs_epi16(I(x)))
#define PCMPEQD(x) F(_mm256_cmpeq_epi32(I(x), bi))
#define PSRAW(x) F(_mm256_srai_epi16(I(x), 3))
#define PSRLW(x) F(_mm256_srli_epi16(I(x), 3))
#define PSHUFLW(x) F(_mm256_shufflelo_epi16(I(x), 0x1B))
#define PALIGNR(x) F(_mm256_alignr_epi8(I(x), bi, 3))
#define PACKSSDW(x) F(_mm256_packs_epi32(I(x), bi))
#define PUNPCKLWD(x) F(_mm256_unpacklo_epi16(I(x), bi))
#define PSHUFD(x) F(_mm256_shuffle_epi32(I(x), 0x1B))
#define PERMILPS(x) _mm256_permute_ps(x, 0x1B)
#define ORPS(x) _mm256_or_ps(x, bf)
#define PSUBD(x) F(_mm256_sub_epi32(I(x), bi))
#define VMOVSHDUP(x) _mm256_movehdup_ps(x)
#define BLENDW(x) F(_mm256_blend_epi16(I(x), bi, 0x55))
#define PBLENDD(x) F(_mm256_blend_epi32(I(x), bi, 0x55))
#define PMULHUW(x) F(_mm256_mulhi_epu16(I(x), bi))

int main(int argc, char **argv) {
  int cpu = argc > 1 ? atoi(argv[1]) : 12;
  SetThreadAffinityMask(GetCurrentThread(), 1ull << cpu);
  SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST);
  Sleep(10);
  bf = _mm256_set1_ps(0.999f);
  cf = _mm256_set1_ps(0.001f);
  mk = _mm256_castsi256_ps(_mm256_setr_epi32(-1, 0, -1, 0, 0, -1, 0, -1));
  bi = _mm256_set1_epi32(0x01020304);
  ci = _mm256_set1_epi32(0x00010001);
  printf("logical cpu %d\n", cpu);
  BENCH("fma", FMA, FMA)
  BENCH("vpminuw", PMINUW, PMINUW)
  BENCH("vpmaxsw", PMAXSW, PMAXSW)
  BENCH("vpminsw", PMINSW, PMINSW)
  BENCH("vpsubusw", PSUBUSW, PSUBUSW)
  BENCH("vpaddusw", PADDUSW, PADDUSW)
  BENCH("vpavgw", PAVGW, PAVGW)
  BENCH("vpminub", PMINUB, PMINUB)
  BENCH("vblendvps (mask reg)", BLENDV, BLENDV)
  BENCH("vblendvps (data as mask)", BLENDVX, BLENDVX)
  BENCH("vpblendvb", PBLENDVB, PBLENDVB)
  BENCH("vpsignd", PSIGND, PSIGND)
  BENCH("vpabsw", PABSW, PABSW)
  BENCH("vpcmpeqd", PCMPEQD, PCMPEQD)
  BENCH("vpsraw", PSRAW, PSRAW)
  BENCH("vpsrlw", PSRLW, PSRLW)
  BENCH("vpshuflw", PSHUFLW, PSHUFLW)
  BENCH("vpalignr", PALIGNR, PALIGNR)
  BENCH("vpackssdw", PACKSSDW, PACKSSDW)
  BENCH("vpunpcklwd", PUNPCKLWD, PUNPCKLWD)
  BENCH("vpshufd", PSHUFD, PSHUFD)
  BENCH("vpermilps imm", PERMILPS, PERMILPS)
  BENCH("vorps", ORPS, ORPS)
  BENCH("vpsubd", PSUBD, PSUBD)
  BENCH("vmovshdup", VMOVSHDUP, VMOVSHDUP)
  BENCH("vpblendw", BLENDW, BLENDW)
  BENCH("vpblendd", PBLENDD, PBLENDD)
  BENCH("vpmulhuw", PMULHUW, PMULHUW)
  BENCH("vpermps (data index)", PERMPS, PERMPS)
  printf(" mixes (1:1) with fma:\n");
  BENCH("fma + vpminuw", FMA, PMINUW)
  BENCH("fma + vpmaxsw", FMA, PMAXSW)
  BENCH("fma + vpsubusw", FMA, PSUBUSW)
  BENCH("fma + vpavgw", FMA, PAVGW)
  BENCH("fma + vblendvps", FMA, BLENDV)
  BENCH("fma + vpblendvb", FMA, PBLENDVB)
  BENCH("fma + vpsrlw", FMA, PSRLW)
  BENCH("fma + vpshufd", FMA, PSHUFD)
  BENCH("fma + vpermilps", FMA, PERMILPS)
  BENCH("fma + vpalignr", FMA, PALIGNR)
  BENCH("fma + vpsubd", FMA, PSUBD)
  BENCH("fma + vpblendd", FMA, PBLENDD)
  BENCH("vpermps + vpminuw", PERMPS, PMINUW)
  BENCH("vpermps + vblendvps", PERMPS, BLENDV)
  BENCH("vpermps + vpshufd", PERMPS, PSHUFD)
  BENCH("vpermps + vpermilps", PERMPS, PERMILPS)
  return 0;
}
