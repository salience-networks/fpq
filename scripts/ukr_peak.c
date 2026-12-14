/* Peak test for the 6x16 GEMM microkernel: L1-resident vs. L2-streaming operands.
 * Build: python -m ziglang cc -O3 -march=native -std=gnu11 -I pt2native/runtime scripts/ukr_peak.c -o artifacts/ukr_peak.exe
 */
#include "pt2n_runtime.h"
#include <stdio.h>

static double run_act(long kc, long reps, long nb, int act);
static double run(long kc, long reps, long nb) { return run_act(kc, reps, nb, PT2N_ACT_NONE); }
static double run_act(long kc, long reps, long nb, int act) {
  float *A = _mm_malloc(sizeof(float) * 6 * kc * nb, 64), *B = _mm_malloc(sizeof(float) * 16 * kc, 64);
  float Y[6 * 16];
  for (long i = 0; i < 6 * kc * nb; i++) A[i] = 0.001f * (float)(i % 97);
  for (long i = 0; i < 16 * kc; i++) B[i] = 0.001f * (float)(i % 89);
  const float *ind[6];
  float *y[6];
  for (int i = 0; i < 6; i++) y[i] = Y + 16 * i;
  long long t0 = pt2n_now_ns();
  for (long r = 0; r < reps; r++)
    for (long b = 0; b < nb; b++) {
      for (int i = 0; i < 6; i++) ind[i] = A + (b * 6 + i) * kc;
      if (act == PT2N_ACT_SILU) pt2n_ukr_6x16(1, kc, ind, B, B, y, NULL, 16, PT2N_ACT_SILU, 0, 1.0f);
      else pt2n_ukr_6x16(1, kc, ind, B, NULL, y, NULL, 16, PT2N_ACT_NONE, 0, 1.0f);
      __asm__ volatile("" : : "r"(Y) : "memory");
    }
  long long t1 = pt2n_now_ns();
  double gf = 2.0 * 6 * 16 * (double)kc * (double)reps * (double)nb / (double)(t1 - t0);
  _mm_free(A);
  _mm_free(B);
  return gf;
}

int main(int argc, char **argv) {
  int core = argc > 1 ? atoi(argv[1]) : 12;
  SetThreadAffinityMask(GetCurrentThread(), 1ull << core);
  run(256, 20000, 1);
  printf("kc=256  (L1)                        : %.1f GF/s\n", run(256, 200000, 1));
  printf("kc=256  x32 tiles (A 192KB, B 16KB) : %.1f GF/s\n", run(256, 10000, 32));
  printf("kc=1152 x32 tiles (B 73KB)          : %.1f GF/s\n", run(1152, 2000, 32));
  printf("kc=4608 x32 tiles (B 295KB)         : %.1f GF/s\n", run(4608, 500, 32));
  printf("kc=128  x32 tiles none              : %.1f GF/s\n", run_act(128, 20000, 32, PT2N_ACT_NONE));
  printf("kc=128  x32 tiles silu              : %.1f GF/s\n", run_act(128, 20000, 32, PT2N_ACT_SILU));
  printf("kc=64   x32 tiles silu              : %.1f GF/s\n", run_act(64, 40000, 32, PT2N_ACT_SILU));
  return 0;
}
