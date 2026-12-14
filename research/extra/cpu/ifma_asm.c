/* Real throughput of vpmadd52luq / vpmadd52huq / vpdpbusd / vpdpwssd with inline asm (the compiler cannot fold). */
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

#define BODY(INS)                                                                                                      \
  INS " %%ymm14, %%ymm15, %%ymm0\n\t" INS " %%ymm14, %%ymm15, %%ymm1\n\t" INS " %%ymm14, %%ymm15, %%ymm2\n\t" INS     \
      " %%ymm14, %%ymm15, %%ymm3\n\t" INS " %%ymm14, %%ymm15, %%ymm4\n\t" INS " %%ymm14, %%ymm15, %%ymm5\n\t" INS     \
      " %%ymm14, %%ymm15, %%ymm6\n\t" INS " %%ymm14, %%ymm15, %%ymm7\n\t" INS " %%ymm14, %%ymm15, %%ymm8\n\t" INS     \
      " %%ymm14, %%ymm15, %%ymm9\n\t" INS " %%ymm14, %%ymm15, %%ymm10\n\t" INS " %%ymm14, %%ymm15, %%ymm11\n\t"

#define RUN(NAME, INS)                                                                                                 \
  {                                                                                                                    \
    double t0 = now();                                                                                                 \
    for (long i = 0; i < N; i++) {                                                                                     \
      __asm__ volatile(BODY(INS)::: "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6", "xmm7", "xmm8", "xmm9",    \
                       "xmm10", "xmm11");                                                                              \
    }                                                                                                                  \
    double t1 = now();                                                                                                 \
    printf("  %-28s %6.2f Ginstr/s\n", NAME, 12.0 * N / (t1 - t0) / 1e9);                                              \
  }

int main(int argc, char **argv) {
  int cpu = argc > 1 ? atoi(argv[1]) : 10;
  SetThreadAffinityMask(GetCurrentThread(), 1ull << cpu);
  SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST);
  __asm__ volatile("vpcmpeqd %%ymm14, %%ymm14, %%ymm14\n\tvpsrlq $20, %%ymm14, %%ymm14\n\tvmovdqa %%ymm14, %%ymm15" ::
                       : "xmm14", "xmm15");
  printf("logical cpu %d, 12 independent chains\n", cpu);
  for (int rep = 0; rep < 2; rep++) {
    RUN("vpmadd52luq (4 x 52b)", "%{vex%} vpmadd52luq");
    RUN("vpmadd52huq (4 x 52b)", "%{vex%} vpmadd52huq");
    RUN("vpdpbusd (32 u8*s8)", "%{vex%} vpdpbusd");
    RUN("vpdpwssd (16 s16*s16)", "%{vex%} vpdpwssd");
    RUN("vpaddq", "vpaddq");
  }
  return 0;
}
