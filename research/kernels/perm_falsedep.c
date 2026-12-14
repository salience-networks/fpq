/* Does vpermd / vpermps wait for the old value of its destination register on this core (a false dependency)?
 *
 * Each iteration runs a chain of 5 dependent FMAs on ymm0 (~20 cycles), then overwrites ymm0 with a permute whose
 * sources do not depend on ymm0. Without a false dependency the next iteration's chain starts from the permute's
 * result at once and iterations overlap (a few cycles each); with one, every iteration waits for the previous
 * chain (~23 cycles). The "xor" variants zero ymm0 first (a dependency-breaking idiom), as LLVM does.
 *
 *   python -m ziglang cc -O2 -march=native research/kernels/perm_falsedep.c -o research/kernels/perm_falsedep.exe
 *   perm_falsedep.exe [cpu]
 */
#include <immintrin.h>
#include <stdio.h>
#include <stdlib.h>
#include <windows.h>

#define N 20000000L

static double tsc_ghz(void) {
  LARGE_INTEGER f, a, b;
  QueryPerformanceFrequency(&f);
  QueryPerformanceCounter(&a);
  const unsigned long long t0 = __rdtsc();
  do QueryPerformanceCounter(&b);
  while ((double)(b.QuadPart - a.QuadPart) / f.QuadPart < 0.2);
  return (double)(__rdtsc() - t0) / ((double)(b.QuadPart - a.QuadPart) / f.QuadPart) / 1e9;
}

#define CHAIN5                                                                                                    \
  "vfmadd213ps %%ymm2, %%ymm1, %%ymm0\n\t"                                                                       \
  "vfmadd213ps %%ymm2, %%ymm1, %%ymm0\n\t"                                                                       \
  "vfmadd213ps %%ymm2, %%ymm1, %%ymm0\n\t"                                                                       \
  "vfmadd213ps %%ymm2, %%ymm1, %%ymm0\n\t"                                                                       \
  "vfmadd213ps %%ymm2, %%ymm1, %%ymm0\n\t"

static unsigned long long run(int variant) {
  long n = N;
  const unsigned long long t0 = __rdtsc();
  switch (variant) {
    case 0: /* chain only, then a true dependency: ymm0 = ymm0 + ymm2 (control: fully serial, ~5*4+add) */
      __asm__ volatile("vxorps %%ymm0, %%ymm0, %%ymm0\n\t"
                       "vbroadcastss %[one], %%ymm1\n\t"
                       "vxorps %%ymm2, %%ymm2, %%ymm2\n\t"
                       "1:\n\t" CHAIN5 "vaddps %%ymm2, %%ymm0, %%ymm0\n\t"
                       "dec %[n]\n\t"
                       "jnz 1b\n\t"
                       : [n] "+r"(n)
                       : [one] "m"((float){1.0f})
                       : "xmm0", "xmm1", "xmm2", "cc");
      break;
    case 1: /* vpermd into ymm0 from independent sources */
      __asm__ volatile("vxorps %%ymm0, %%ymm0, %%ymm0\n\t"
                       "vbroadcastss %[one], %%ymm1\n\t"
                       "vxorps %%ymm2, %%ymm2, %%ymm2\n\t"
                       "vpxor %%ymm3, %%ymm3, %%ymm3\n\t"
                       "vbroadcastss %[one], %%ymm4\n\t"
                       "1:\n\t" CHAIN5 "vpermd %%ymm4, %%ymm3, %%ymm0\n\t"
                       "dec %[n]\n\t"
                       "jnz 1b\n\t"
                       : [n] "+r"(n)
                       : [one] "m"((float){1.0f})
                       : "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "cc");
      break;
    case 2: /* same, with a dependency-breaking zero first */
      __asm__ volatile("vxorps %%ymm0, %%ymm0, %%ymm0\n\t"
                       "vbroadcastss %[one], %%ymm1\n\t"
                       "vxorps %%ymm2, %%ymm2, %%ymm2\n\t"
                       "vpxor %%ymm3, %%ymm3, %%ymm3\n\t"
                       "vbroadcastss %[one], %%ymm4\n\t"
                       "1:\n\t" CHAIN5 "vxorps %%ymm0, %%ymm0, %%ymm0\n\t"
                       "vpermd %%ymm4, %%ymm3, %%ymm0\n\t"
                       "dec %[n]\n\t"
                       "jnz 1b\n\t"
                       : [n] "+r"(n)
                       : [one] "m"((float){1.0f})
                       : "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "cc");
      break;
    case 3: /* vpermps into ymm0 from independent sources */
      __asm__ volatile("vxorps %%ymm0, %%ymm0, %%ymm0\n\t"
                       "vbroadcastss %[one], %%ymm1\n\t"
                       "vxorps %%ymm2, %%ymm2, %%ymm2\n\t"
                       "vpxor %%ymm3, %%ymm3, %%ymm3\n\t"
                       "vbroadcastss %[one], %%ymm4\n\t"
                       "1:\n\t" CHAIN5 "vpermps %%ymm4, %%ymm3, %%ymm0\n\t"
                       "dec %[n]\n\t"
                       "jnz 1b\n\t"
                       : [n] "+r"(n)
                       : [one] "m"((float){1.0f})
                       : "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "cc");
      break;
    case 4: /* vpermps with a dependency-breaking zero first */
      __asm__ volatile("vxorps %%ymm0, %%ymm0, %%ymm0\n\t"
                       "vbroadcastss %[one], %%ymm1\n\t"
                       "vxorps %%ymm2, %%ymm2, %%ymm2\n\t"
                       "vpxor %%ymm3, %%ymm3, %%ymm3\n\t"
                       "vbroadcastss %[one], %%ymm4\n\t"
                       "1:\n\t" CHAIN5 "vxorps %%ymm0, %%ymm0, %%ymm0\n\t"
                       "vpermps %%ymm4, %%ymm3, %%ymm0\n\t"
                       "dec %[n]\n\t"
                       "jnz 1b\n\t"
                       : [n] "+r"(n)
                       : [one] "m"((float){1.0f})
                       : "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "cc");
      break;
    case 5: /* vpermilps (in-lane, variable) into ymm0 from independent sources */
      __asm__ volatile("vxorps %%ymm0, %%ymm0, %%ymm0\n\t"
                       "vbroadcastss %[one], %%ymm1\n\t"
                       "vxorps %%ymm2, %%ymm2, %%ymm2\n\t"
                       "vpxor %%ymm3, %%ymm3, %%ymm3\n\t"
                       "vbroadcastss %[one], %%ymm4\n\t"
                       "1:\n\t" CHAIN5 "vpermilps %%ymm3, %%ymm4, %%ymm0\n\t"
                       "dec %[n]\n\t"
                       "jnz 1b\n\t"
                       : [n] "+r"(n)
                       : [one] "m"((float){1.0f})
                       : "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "cc");
      break;
  }
  return __rdtsc() - t0;
}

int main(int argc, char **argv) {
  const int cpu = argc > 1 ? atoi(argv[1]) : 10;
  SetThreadAffinityMask(GetCurrentThread(), 1ull << cpu);
  SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST);
  const double ghz = tsc_ghz();
  static const char *names[] = {"serial control (chain + dependent add)", "vpermd, no zeroing",
                                "vxorps + vpermd", "vpermps, no zeroing", "vxorps + vpermps",
                                "vpermilps (variable), no zeroing"};
  printf("CPU %d, TSC %.3f GHz; TSC ticks per iteration (min of 5):\n", cpu, ghz);
  for (int v = 0; v < 6; v++) {
    unsigned long long best = ~0ull;
    for (int r = 0; r < 5; r++) {
      const unsigned long long t = run(v);
      if (t < best) best = t;
    }
    printf("  %-40s %6.2f\n", names[v], (double)best / N);
  }
  return 0;
}
