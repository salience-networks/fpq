/* Is the per-tile work latency-bound? Real 6x16 VNNI microkernel + real GCE epilogue (dequant, SiLU, max,
 * store), tile after tile, in program order
 *   seq : GEMM(t), EPI(t)                      (current kernel)
 *   pipe: GEMM(t), EPI(t-1)                    (software-pipelined: the epilogue's inputs are long ready)
 * L2-resident operands; TSC cycles per tile (96 outputs). */
#include "pt2n_runtime.h"

#include <intrin.h>
#include <stdio.h>

#define NT 4096
#define RROWS 2048
static uint8_t *A;
static int8_t *W;
static float Y[64 * 96] __attribute__((aligned(64)));
static float MX[64 * 8] __attribute__((aligned(64)));
static __m256 g_us0, g_us1, g_ub0, g_ub1;

static inline void epi(const __m256i acc[12], float *y, float *mx) {
  const __m256 us0 = g_us0, us1 = g_us1, ub0 = g_ub0, ub1 = g_ub1;
  __m256 vmx[8];
  for (int i = 0; i < 8; i++) vmx[i] = _mm256_setzero_ps();
  for (int i = 0; i < 6; i++) {
    __m256 v0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(acc[2 * i]), us0, ub0);
    __m256 v1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(acc[2 * i + 1]), us1, ub1);
    v0 = q8_silu_ps(v0);
    v1 = q8_silu_ps(v1);
    vmx[i] = _mm256_max_ps(vmx[i], _mm256_max_ps(v0, v1));
    _mm256_storeu_ps(y + 16 * i, v0);
    _mm256_storeu_ps(y + 16 * i + 8, v1);
  }
  _mm256_storeu_ps(mx, q8_hmax8(vmx));
}

static inline void ptrs(long t, long K, const uint8_t **ind) {
  for (int i = 0; i < 6; i++) ind[i] = A + ((t * 6 + i) % RROWS) * K;
}

__attribute__((noinline)) static void run_seq(long K) {
  for (long t = 0; t < NT; t++) {
    const uint8_t *ind[6];
    ptrs(t, K, ind);
    __m256i acc[12];
    q8_ukr_6x16(1, K, ind, W, acc);
    epi(acc, Y + (t & 63) * 96, MX + (t & 63) * 8);
  }
}
__attribute__((noinline)) static void run_pipe(long K) {
  __m256i accP[12], accC[12];
  const uint8_t *ind[6];
  ptrs(0, K, ind);
  q8_ukr_6x16(1, K, ind, W, accP);
  for (long t = 1; t < NT; t++) {
    ptrs(t, K, ind);
    q8_ukr_6x16(1, K, ind, W, accC);
    epi(accP, Y + ((t - 1) & 63) * 96, MX + ((t - 1) & 63) * 8);
    for (int j = 0; j < 12; j++) accP[j] = accC[j];
  }
  epi(accP, Y + ((NT - 1) & 63) * 96, MX + ((NT - 1) & 63) * 8);
}
__attribute__((noinline)) static void run_gemm(long K) {
  for (long t = 0; t < NT; t++) {
    const uint8_t *ind[6];
    ptrs(t, K, ind);
    __m256i acc[12];
    q8_ukr_6x16(1, K, ind, W, acc);
    _mm256_storeu_si256((__m256i *)(Y + (t & 63) * 96), _mm256_add_epi32(acc[0], acc[11]));
  }
}

static double timeit(void (*f)(long), long K) {
  unsigned long long best = ~0ull;
  for (int r = 0; r < 9; r++) {
    unsigned long long t0 = __rdtsc();
    f(K);
    unsigned long long t1 = __rdtsc();
    if (t1 - t0 < best) best = t1 - t0;
  }
  return (double)best / NT;
}

int main(int argc, char **argv) {
  int cpu = argc > 1 ? atoi(argv[1]) : 12;
  SetThreadAffinityMask(GetCurrentThread(), 1ull << cpu);
  SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST);
  A = (uint8_t *)_aligned_malloc((size_t)RROWS * 1152, 64);
  W = (int8_t *)_aligned_malloc((size_t)1152 / 4 * 64, 64);
  srand(3);
  for (long i = 0; i < (long)RROWS * 1152; i++) A[i] = (uint8_t)(rand() & 255);
  for (long i = 0; i < 1152 / 4 * 64; i++) W[i] = (int8_t)((rand() % 255) - 127);
  g_us0 = _mm256_set1_ps(1.3e-5f), g_us1 = _mm256_set1_ps(0.9e-5f);
  g_ub0 = _mm256_setr_ps(-3, -2, -1, -0.5f, 0, 0.5f, 1, 2), g_ub1 = _mm256_setr_ps(2, 1, 0.5f, 0, -0.5f, -1, -2, -3);
  printf("TSC cycles per 6x16 tile (96 outputs), cpu %d\n", cpu);
  const long Ks[] = {16, 32, 48, 64, 96, 128, 288, 576, 1152};
  for (int round = 0; round < 2; round++)
    for (int j = 0; j < 9; j++) {
      const long K = Ks[j];
      const double g = timeit(run_gemm, K), s = timeit(run_seq, K), p = timeit(run_pipe, K);
      if (round) printf("  K=%5ld  gemm only %7.1f   seq %7.1f   pipe %7.1f   pipe/seq %.3f\n", K, g, s, p, p / s);
    }
  return 0;
}
