/* Port-sharing probe in inline asm (exact instruction stream, no spills, no folding).
 * Each loop iteration issues 6 independent ops of kind A (ymm0-5) and 6 of kind B (ymm6-11); ymm14/15 are sources.
 * If A and B share the same two ports, total ~2/cycle; if disjoint, up to ~4/cycle (latency permitting). */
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
/* 2-operand-source integer ops: dst = dst OP src  (AT&T: op src2, src1, dst) */
#define B6I(op) op " %%ymm6, %%ymm15, %%ymm6\n\t" op " %%ymm7, %%ymm15, %%ymm7\n\t" op " %%ymm8, %%ymm15, %%ymm8\n\t" op " %%ymm9, %%ymm15, %%ymm9\n\t" op " %%ymm10, %%ymm15, %%ymm10\n\t" op " %%ymm11, %%ymm15, %%ymm11\n\t"
#define NONE ""

#define LOOP(NAME, BODY, NA, NB)                                                                                     \
  {                                                                                                                  \
    long n = 50000000;                                                                                               \
    double t0 = now();                                                                                               \
    __asm__ volatile("vxorps %%ymm0,%%ymm0,%%ymm0\n\t vxorps %%ymm6,%%ymm6,%%ymm6\n\t"                               \
                     "vpcmpeqd %%ymm14,%%ymm14,%%ymm14\n\t vpsrld $25, %%ymm14, %%ymm14\n\t"                          \
                     "vpcmpeqd %%ymm15,%%ymm15,%%ymm15\n\t vpsrld $26, %%ymm15, %%ymm15\n\t vcvtdq2ps %%ymm14, %%ymm14\n\t vcvtdq2ps %%ymm15, %%ymm15\n\t"                          \
                     "1:\n\t" BODY "dec %0\n\t jnz 1b\n\t"                                                            \
                     : "+r"(n)                                                                                       \
                     :                                                                                               \
                     : "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6", "xmm7", "xmm8", "xmm9", "xmm10",      \
                       "xmm11", "xmm14", "xmm15", "cc");                                                             \
    double t1 = now();                                                                                               \
    double ns = (t1 - t0) * 1e9 / 50000000.0;                                                                        \
    printf("  %-34s %6.3f ns/iter   total %5.2f instr/ns\n", NAME, ns, (NA + NB) / ns);                             \
  }

int main(int argc, char **argv) {
  int cpu = argc > 1 ? atoi(argv[1]) : 11;
  SetThreadAffinityMask(GetCurrentThread(), 1ull << cpu);
  SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST);
  Sleep(10);
  printf("logical cpu %d (6+6 independent chains, inline asm)\n", cpu);
  for (int rep = 0; rep < 2; rep++) {
    LOOP("FMA x6", A6("vfmadd231ps"), 6, 0)
    LOOP("FMA x12", A6("vfmadd231ps") B6("vfmadd231ps"), 6, 6)
    LOOP("VNNI(u8s8) x12", A6("%{vex%} vpdpbusd") B6("%{vex%} vpdpbusd"), 6, 6)
    LOOP("VNNI16 x12", A6("%{vex%} vpdpwssd") B6("%{vex%} vpdpwssd"), 6, 6)
    LOOP("FMA x6 + VNNI x6", A6("vfmadd231ps") B6("%{vex%} vpdpbusd"), 6, 6)
    LOOP("FMA x6 + VNNI16 x6", A6("vfmadd231ps") B6("%{vex%} vpdpwssd"), 6, 6)
    LOOP("VNNI x6 + vpaddd x6", A6("%{vex%} vpdpbusd") B6I("vpaddd"), 6, 6)
    LOOP("VNNI x6 + vpxor x6", A6("%{vex%} vpdpbusd") B6I("vpxor"), 6, 6)
    LOOP("VNNI x6 + vpshufb x6", A6("%{vex%} vpdpbusd") B6I("vpshufb"), 6, 6)
    LOOP("FMA x6 + vpaddd x6", A6("vfmadd231ps") B6I("vpaddd"), 6, 6)
    LOOP("FMA x6 + vpshufb x6", A6("vfmadd231ps") B6I("vpshufb"), 6, 6)
    LOOP("vpaddd x12", B6I("vpaddd") B6I("vpaddd"), 6, 6)
    LOOP("IFMA52lo x12", A6("%{vex%} vpmadd52luq") B6("%{vex%} vpmadd52luq"), 6, 6)
    LOOP("VNNI x6 + IFMA x6", A6("%{vex%} vpdpbusd") B6("%{vex%} vpmadd52luq"), 6, 6)
    LOOP("FMA x6 + IFMA x6", A6("vfmadd231ps") B6("%{vex%} vpmadd52luq"), 6, 6)
    LOOP("vgf2p8affineqb x12", "vgf2p8affineqb $0, %%ymm14, %%ymm0, %%ymm0\n\t vgf2p8affineqb $0, %%ymm14, %%ymm1, %%ymm1\n\t vgf2p8affineqb $0, %%ymm14, %%ymm2, %%ymm2\n\t vgf2p8affineqb $0, %%ymm14, %%ymm3, %%ymm3\n\t vgf2p8affineqb $0, %%ymm14, %%ymm4, %%ymm4\n\t vgf2p8affineqb $0, %%ymm14, %%ymm5, %%ymm5\n\t" "vgf2p8affineqb $0, %%ymm14, %%ymm6, %%ymm6\n\t vgf2p8affineqb $0, %%ymm14, %%ymm7, %%ymm7\n\t vgf2p8affineqb $0, %%ymm14, %%ymm8, %%ymm8\n\t vgf2p8affineqb $0, %%ymm14, %%ymm9, %%ymm9\n\t vgf2p8affineqb $0, %%ymm14, %%ymm10, %%ymm10\n\t vgf2p8affineqb $0, %%ymm14, %%ymm11, %%ymm11\n\t", 6, 6)
    if (rep == 0) printf("  -- second pass --\n");
  }
  return 0;
}


