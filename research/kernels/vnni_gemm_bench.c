/* Baseline int8 VNNI GEMM microkernel (u8 activations x s8 weights -> s32), the "plain int8" competitor.
 *
 * C[M x N] += A[M x K] (u8, row-major, K % 4 == 0) * B[K x N] (s8), with B packed as
 *   Bp[N/16][K/4][16][4]  (for each 16-wide column panel: K/4 groups of 16 lanes x 4 consecutive k).
 * Microkernel 6 x 16: per 4-k step, 2 weight loads, 6 dword broadcasts, 12 vpdpbusd.
 *
 * Reports achieved int8 MAC/cycle-equivalent (GMAC/s) for YOLO26n-like layer shapes, single thread, pinned.
 * Build: python -m ziglang cc -O3 -mavx2 -mfma -mavxvnni -o vnni_gemm_bench.exe vnni_gemm_bench.c
 */
#include <immintrin.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <windows.h>

static double now(void) {
  LARGE_INTEGER f, c;
  QueryPerformanceFrequency(&f);
  QueryPerformanceCounter(&c);
  return (double)c.QuadPart / (double)f.QuadPart;
}

static inline void ukr_6x16(long K4, const uint8_t *a0, const uint8_t *a1, const uint8_t *a2, const uint8_t *a3,
                            const uint8_t *a4, const uint8_t *a5, const int8_t *b, int32_t *c, long ldc) {
  __m256i c00 = _mm256_setzero_si256(), c01 = _mm256_setzero_si256();
  __m256i c10 = _mm256_setzero_si256(), c11 = _mm256_setzero_si256();
  __m256i c20 = _mm256_setzero_si256(), c21 = _mm256_setzero_si256();
  __m256i c30 = _mm256_setzero_si256(), c31 = _mm256_setzero_si256();
  __m256i c40 = _mm256_setzero_si256(), c41 = _mm256_setzero_si256();
  __m256i c50 = _mm256_setzero_si256(), c51 = _mm256_setzero_si256();
  for (long k = 0; k < K4; k++) {
    const __m256i b0 = _mm256_load_si256((const __m256i *)b), b1 = _mm256_load_si256((const __m256i *)(b + 32));
    b += 64;
    __m256i a;
#define STEP(i)                                                                                                       \
  a = _mm256_set1_epi32(*(const int32_t *)(a##i + 4 * k));                                                           \
  c##i##0 = _mm256_dpbusd_avx_epi32(c##i##0, a, b0);                                                                 \
  c##i##1 = _mm256_dpbusd_avx_epi32(c##i##1, a, b1);
    STEP(0) STEP(1) STEP(2) STEP(3) STEP(4) STEP(5)
#undef STEP
  }
#define ST(i)                                                                                                         \
  _mm256_storeu_si256((__m256i *)(c + i * ldc), _mm256_add_epi32(_mm256_loadu_si256((__m256i *)(c + i * ldc)), c##i##0)); \
  _mm256_storeu_si256((__m256i *)(c + i * ldc + 8), _mm256_add_epi32(_mm256_loadu_si256((__m256i *)(c + i * ldc + 8)), c##i##1));
  ST(0) ST(1) ST(2) ST(3) ST(4) ST(5)
#undef ST
}

static void gemm(long M, long N, long K, const uint8_t *A, const int8_t *Bp, int32_t *C) {
  const long K4 = K / 4;
  for (long n0 = 0; n0 < N; n0 += 16) {
    const int8_t *bp = Bp + (n0 / 16) * K * 16;
    for (long m = 0; m + 6 <= M; m += 6) {
      const uint8_t *a = A + m * K;
      ukr_6x16(K4, a, a + K, a + 2 * K, a + 3 * K, a + 4 * K, a + 5 * K, bp, C + m * N + n0, N);
    }
  }
}

static void ref(long M, long N, long K, const uint8_t *A, const int8_t *B, int32_t *C) {
  for (long m = 0; m < M; m++)
    for (long n = 0; n < N; n++) {
      int32_t s = 0;
      for (long k = 0; k < K; k++) s += (int32_t)A[m * K + k] * (int32_t)B[k * N + n];
      C[m * N + n] += s;
    }
}

static void pack(long N, long K, const int8_t *B, int8_t *Bp) {
  for (long n0 = 0; n0 < N; n0 += 16)
    for (long k4 = 0; k4 < K / 4; k4++)
      for (int l = 0; l < 16; l++)
        for (int j = 0; j < 4; j++) Bp[((n0 / 16) * (K / 4) + k4) * 64 + l * 4 + j] = B[(k4 * 4 + j) * N + n0 + l];
}

int main(int argc, char **argv) {
  int cpu = argc > 1 ? atoi(argv[1]) : 11;
  SetThreadAffinityMask(GetCurrentThread(), 1ull << cpu);
  SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST);
  /* (name, M = output pixels, N = OC, K = IC*kh*kw) of YOLO26n layers; M rounded to a multiple of 6 */
  struct { const char *name; long M, N, K; } L[] = {
      {"1x1 96->128 @80x80", 6396, 128, 96},   {"3x3s2 64->64 @80x80", 6396, 64, 576},
      {"3x3s2 128->128 @40x40", 1596, 128, 1152}, {"1x1 48->64 @160x160", 25596, 64, 48},
      {"1x1 256->64 @80x80", 6396, 64, 256},   {"1x1 512->256 @20x20", 396, 256, 512},
  };
  printf("cpu %d: int8 VNNI 6x16 GEMM (A L2-resident per layer, no epilogue)\n", cpu);
  for (unsigned li = 0; li < sizeof(L) / sizeof(L[0]); li++) {
    const long M = L[li].M, N = L[li].N, K = L[li].K;
    uint8_t *A = _aligned_malloc(M * K, 64);
    int8_t *B = _aligned_malloc(K * N, 64), *Bp = _aligned_malloc(K * N, 64);
    int32_t *C = _aligned_malloc(M * N * 4, 64), *R = _aligned_malloc(M * N * 4, 64);
    srand(1);
    for (long i = 0; i < M * K; i++) A[i] = (uint8_t)(rand() & 255);
    for (long i = 0; i < K * N; i++) B[i] = (int8_t)((rand() & 255) - 128);
    pack(N, K, B, Bp);
    memset(C, 0, M * N * 4);
    memset(R, 0, M * N * 4);
    gemm(M, N, K, A, Bp, C);
    ref(M, N, K, A, B, R);
    long bad = 0;
    for (long i = 0; i < M * N; i++) bad += C[i] != R[i];
    int reps = (int)(4e9 / (2.0 * M * N * K)) + 3;
    double best = 1e9;
    for (int r = 0; r < reps; r++) {
      double t0 = now();
      gemm(M, N, K, A, Bp, C);
      double t = now() - t0;
      if (t < best) best = t;
    }
    const double gmacs = (double)M * N * K / best / 1e9;
    printf("  %-24s M=%6ld N=%4ld K=%5ld  %8.3f ms  %7.1f GMAC/s  (%s)\n", L[li].name, M, N, K, best * 1e3, gmacs,
           bad ? "MISMATCH" : "exact");
    _aligned_free(A); _aligned_free(B); _aligned_free(Bp); _aligned_free(C); _aligned_free(R);
  }
  return 0;
}
