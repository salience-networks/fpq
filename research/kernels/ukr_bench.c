/* Microkernel alone on L1-resident data: cycles per 6-pixel tile for the K x K row structure (ks rows of kc bytes)
 * against one row of the same total K. ukr_bench.exe [cpu] [reps] */
#include "pt2n_runtime.h"

#include <stdio.h>

static _Alignas(64) uint8_t g_patch[4096];
static _Alignas(64) int8_t g_w[64 * 1024];
static _Alignas(64) int32_t g_out[96];

__attribute__((noinline)) static void run(int half, long ks, long kc, long reps, const uint8_t *const *ind) {
  __m256i acc[12];
  for (long r = 0; r < reps; r++) {
    __asm__ volatile("" : : "r"(ind), "r"(g_out), "r"(g_w), "r"(g_patch) : "memory"); /* recompute every time */
    q8_ukr(half, ks, kc, ind, g_w, acc);
    for (int j = 0; j < 12; j++) _mm256_store_si256((__m256i *)g_out + j, acc[j]);
  }
}

int main(int argc, char **argv) {
  const int cpu = argc > 1 ? atoi(argv[1]) : 10;
  const long reps = argc > 2 ? atol(argv[2]) : 2000000;
  SetThreadAffinityMask(GetCurrentThread(), 1ull << cpu);
  SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST);
  for (int i = 0; i < 4096; i++) g_patch[i] = (uint8_t)(i * 7);
  for (int i = 0; i < 64 * 1024; i++) g_w[i] = (int8_t)(i * 13);
  const struct {
    int half;
    long ks, kc;
    const char *what;
  } cfg[] = {{1, 3, 48, "6x8,  3 rows x 48 B (16->8 3x3)"},  {1, 1, 144, "6x8,  1 row x 144 B"},
             {0, 3, 24, "6x16, 3 rows x 24 B (8->16 3x3)"},  {0, 1, 72, "6x16, 1 row x 72 B"},
             {0, 3, 48, "6x16, 3 rows x 48 B (16->x 3x3)"},  {0, 1, 144, "6x16, 1 row x 144 B"},
             {0, 3, 192, "6x16, 3 rows x 192 B (64->x 3x3)"}, {0, 1, 576, "6x16, 1 row x 576 B"},
             {0, 1, 32, "6x16, 1 row x 32 B (32->x 1x1)"}};
  for (unsigned k = 0; k < sizeof cfg / sizeof cfg[0]; k++) {
    const uint8_t *ind[6 * 16];
    const long pw = 8;
    for (long kh = 0; kh < cfg[k].ks; kh++)
      for (int i = 0; i < 6; i++) ind[kh * 6 + i] = g_patch + (kh * pw * 16 + i * 16) % 2048;
    double best = 1e30;
    for (int round = 0; round < 5; round++) {
      const unsigned long long t0 = __rdtsc();
      run(cfg[k].half, cfg[k].ks, cfg[k].kc, reps, ind);
      const double t = (double)(__rdtsc() - t0) / reps;
      if (t < best) best = t;
    }
    const long K = cfg[k].ks * cfg[k].kc;
    const double vnni = (double)(K / 4) * (cfg[k].half ? 6 : 12); /* VNNI ops per tile */
    printf("%-36s K %4ld: %6.1f TSC cycles/tile = ~%6.1f core; VNNI bound %5.1f core -> %3.0f%%\n", cfg[k].what, K, best,
           best * 1.44, vnni / 2, 100.0 * (vnni / 2) / (best * 1.44));
  }
  return 0;
}
