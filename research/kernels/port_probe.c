/* Port-sharing probe for the conv epilogue (round 10): which ops compete with int8 VNNI on this core? Inline asm
 * (exact stream, no spills, no folding). Each iteration: 6 accumulating VNNI ops (ymm0-5, independent chains) and/or 6 ops X writing ymm6-11
 * from the sources ymm14/15 (no dependency chain, so X is throughput-bound). VNNI alone runs at its 2/cycle; if X
 * uses other ports, "VNNI + X" keeps the VNNI time, else the two add up. */
#include <stdio.h>
#include <stdlib.h>
#include <windows.h>

static double now(void) {
  LARGE_INTEGER f, c;
  QueryPerformanceFrequency(&f);
  QueryPerformanceCounter(&c);
  return (double)c.QuadPart / (double)f.QuadPart;
}

#define A6(op) op " %%ymm14, %%ymm15, %%ymm0\n\t" op " %%ymm14, %%ymm15, %%ymm1\n\t" op " %%ymm14, %%ymm15, %%ymm2\n\t" op " %%ymm14, %%ymm15, %%ymm3\n\t" op " %%ymm14, %%ymm15, %%ymm4\n\t" op " %%ymm14, %%ymm15, %%ymm5\n\t"
#define B6(op) op " %%ymm14, %%ymm15, %%ymm6\n\t" op " %%ymm14, %%ymm15, %%ymm7\n\t" op " %%ymm14, %%ymm15, %%ymm8\n\t" op " %%ymm14, %%ymm15, %%ymm9\n\t" op " %%ymm14, %%ymm15, %%ymm10\n\t" op " %%ymm14, %%ymm15, %%ymm11\n\t"
#define C6(op) op " %%ymm14, %%ymm6\n\t" op " %%ymm15, %%ymm7\n\t" op " %%ymm14, %%ymm8\n\t" op " %%ymm15, %%ymm9\n\t" op " %%ymm14, %%ymm10\n\t" op " %%ymm15, %%ymm11\n\t"
#define S6(op) op " $3, %%ymm14, %%ymm6\n\t" op " $3, %%ymm15, %%ymm7\n\t" op " $3, %%ymm14, %%ymm8\n\t" op " $3, %%ymm15, %%ymm9\n\t" op " $3, %%ymm14, %%ymm10\n\t" op " $3, %%ymm15, %%ymm11\n\t"
#define V6 A6("%{vex%} vpdpbusd")
#define BV6 "vblendvps %%ymm14, %%ymm15, %%ymm14, %%ymm6\n\t vblendvps %%ymm15, %%ymm14, %%ymm15, %%ymm7\n\t vblendvps %%ymm14, %%ymm15, %%ymm14, %%ymm8\n\t vblendvps %%ymm15, %%ymm14, %%ymm15, %%ymm9\n\t vblendvps %%ymm14, %%ymm15, %%ymm14, %%ymm10\n\t vblendvps %%ymm15, %%ymm14, %%ymm15, %%ymm11\n\t"
#define NONE ""

#define LOOP(NAME, BODY, NA, NB)                                                                                     \
  {                                                                                                                  \
    long n = 50000000;                                                                                               \
    double t0 = now();                                                                                               \
    __asm__ volatile("vxorps %%ymm0,%%ymm0,%%ymm0\n\t vxorps %%ymm6,%%ymm6,%%ymm6\n\t"                               \
                     "vpcmpeqd %%ymm14,%%ymm14,%%ymm14\n\t vpsrld $25, %%ymm14, %%ymm14\n\t"                          \
                     "vpcmpeqd %%ymm15,%%ymm15,%%ymm15\n\t vpsrld $26, %%ymm15, %%ymm15\n\t vcvtdq2ps %%ymm14, %%ymm14\n\t vcvtdq2ps %%ymm15, %%ymm15\n\t" \
                     "1:\n\t" BODY "dec %0\n\t jnz 1b\n\t"                                                            \
                     : "+r"(n)                                                                                       \
                     :                                                                                               \
                     : "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6", "xmm7", "xmm8", "xmm9", "xmm10",      \
                       "xmm11", "xmm14", "xmm15", "cc");                                                             \
    double t1 = now();                                                                                               \
    double ns = (t1 - t0) * 1e9 / 50000000.0;                                                                        \
    printf("  %-28s %6.3f ns/iter   total %5.2f instr/ns\n", NAME, ns, (NA + NB) / ns);                             \
  }

#define PAIR(NAME, XB)                                                  \
  LOOP(NAME " x6 alone", XB, 0, 6)                                      \
  LOOP("VNNI x6 + " NAME " x6", V6 XB, 6, 6)

int main(int argc, char **argv) {
  int cpu = argc > 1 ? atoi(argv[1]) : 10;
  SetThreadAffinityMask(GetCurrentThread(), 1ull << cpu);
  SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST);
  Sleep(10);
  printf("logical cpu %d (6 VNNI chains + 6 independent ops, inline asm)\n", cpu);
  for (int rep = 0; rep < 2; rep++) {
    LOOP("VNNI x6 alone", V6, 6, 0)
    PAIR("vfmadd231ps(acc)", B6("vfmadd231ps"))
    PAIR("vmulps", B6("vmulps"))
    PAIR("vaddps", B6("vaddps"))
    PAIR("vsubps", B6("vsubps"))
    PAIR("vmaxps", B6("vmaxps"))
    PAIR("vminps", B6("vminps"))
    PAIR("vcvtdq2ps", C6("vcvtdq2ps"))
    PAIR("vcvtps2dq", C6("vcvtps2dq"))
    PAIR("vpsrld imm", S6("vpsrld"))
    PAIR("vandnps", B6("vandnps"))
    PAIR("vpermps", B6("vpermps"))
    PAIR("vpackssdw", B6("vpackssdw"))
    PAIR("vpackuswb", B6("vpackuswb"))
    PAIR("vpmaxsd", B6("vpmaxsd"))
    PAIR("vpaddd", B6("vpaddd"))
    PAIR("vpmulhrsw", B6("vpmulhrsw"))
    PAIR("vpmaddubsw", B6("vpmaddubsw"))
    PAIR("vcmpltps", B6("vcmpltps"))
    PAIR("vblendvps", BV6)
    PAIR("vpsubd", B6("vpsubd"))
    PAIR("vpsrad imm", S6("vpsrad"))
    LOOP("vaddps x6 + vpermps x6", A6("vaddps") B6("vpermps"), 6, 6)
    LOOP("vaddps x6 + vblendvps x6", A6("vaddps") BV6, 6, 6)
    LOOP("vpermps x6 + vblendvps x6", A6("vpermps") BV6, 6, 6)
    LOOP("VNNI x6 + vaddps x3 + vpermps x3", V6 "vaddps %%ymm14, %%ymm15, %%ymm6\n\t vaddps %%ymm14, %%ymm15, %%ymm7\n\t vaddps %%ymm14, %%ymm15, %%ymm8\n\t vpermps %%ymm14, %%ymm15, %%ymm9\n\t vpermps %%ymm14, %%ymm15, %%ymm10\n\t vpermps %%ymm14, %%ymm15, %%ymm11\n\t", 6, 6)
    if (rep == 0) printf("  -- second pass --\n");
  }
  return 0;
}
