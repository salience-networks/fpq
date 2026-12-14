/* Fixed cost of one pt2n_parallel call (dispatch + completion barrier) on the qnative thread pool.
 *   pool_bench.exe [threads]   (process pinned to the P-cores used by qbench: 1,10,11,12,13,22,23,0) */
#include "pt2n_runtime.h"

#include <stdio.h>

static volatile long sink;
static void nop_task(void *ctx, long t) { (void)ctx, (void)t; }
static void work_task(void *ctx, long t) { /* ~0.5 us of work per task */
  long s = 0;
  for (long i = 0; i < 600; i++) s += i * t;
  sink = s;
  (void)ctx;
}

static double now_s(void) {
  LARGE_INTEGER f, c;
  QueryPerformanceFrequency(&f);
  QueryPerformanceCounter(&c);
  return (double)c.QuadPart / (double)f.QuadPart;
}

int main(int argc, char **argv) {
  const int T = argc > 1 ? atoi(argv[1]) : 8;
  const int cores[8] = {1, 10, 11, 12, 13, 22, 23, 0};
  DWORD_PTR mask = 0;
  for (int i = 0; i < T && i < 8; i++) mask |= (DWORD_PTR)1 << cores[i];
  SetProcessAffinityMask(GetCurrentProcess(), mask);
  pt2n_pool_init(T, -1);
  const long reps = 200000;
  for (int pass = 0; pass < 2; pass++) {
    for (long nt = 1; nt <= 32; nt *= 2) {
      double t0 = now_s();
      for (long r = 0; r < reps; r++) pt2n_parallel(nop_task, NULL, nt);
      const double tn = (now_s() - t0) / reps * 1e6;
      t0 = now_s();
      for (long r = 0; r < reps / 4; r++) pt2n_parallel(work_task, NULL, nt);
      const double tw = (now_s() - t0) / (reps / 4) * 1e6;
      if (pass) printf("T=%d ntasks=%2ld: empty call %.3f us   with ~0.5us tasks %.3f us\n", T, nt, tn, tw);
    }
  }
  /* reference: one task's work alone */
  double t0 = now_s();
  for (long r = 0; r < reps; r++) work_task(NULL, r);
  printf("one task alone: %.3f us\n", (now_s() - t0) / reps * 1e6);
  return 0;
}
