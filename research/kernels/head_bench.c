/* Single-thread timing of the YOLO end2end head selection on dumped real inputs (dump files head_<tag>.bin from
 * head_dump.py: logits [8400][80] f32, anchor top-k indices [1000] i64, values [1000] f32):
 *   old   gather rows + pt2n_sigmoid_span + pt2n_topk_row(80000, 1000)
 *   cur   pt2n_head_gsig_filter (branchy extraction) + pt2n_head_topk_finish
 *   pack  the same filter with a branch-free left-pack (256-entry vpermps table)
 * All three must give identical values and indices.
 *   head_bench.exe <file.bin> [cpu] */
#include "pt2n_runtime.h"
#include "pt2n_kernels.h"

#include <stdio.h>

static double now_s(void) {
  LARGE_INTEGER f, c;
  QueryPerformanceFrequency(&f);
  QueryPerformanceCounter(&c);
  return (double)c.QuadPart / (double)f.QuadPart;
}

enum { NA = 8400, L = 80, K1 = 1000, K2 = 1000, N = K1 * L };

static _Alignas(32) uint32_t pk_lut[256][8];

static long gsig_pack(const float *X, long sxr, const int64_t *idx, long is, long nr, long Lc, float tau, uint32_t base,
                      float *cv, uint32_t *ci) {
  const __m256i thr = _mm256_set1_epi32((int)((pt2n_fkey(tau) ^ 0x80000000u) - 1u));
  const uint32_t ktau = pt2n_fkey(tau);
  long m = 0;
  for (long r = 0; r < nr; r++) {
    const float *xr = X + idx[r * is] * sxr;
    const uint32_t p0 = base + (uint32_t)(r * Lc);
    long c = 0;
    for (; c + 8 <= Lc; c += 8) {
      const __m256 s = pt2n_sigmoid_ps(_mm256_loadu_ps(xr + c));
      const __m256i u = _mm256_castps_si256(s);
      const __m256i sk = _mm256_xor_si256(u, _mm256_srli_epi32(_mm256_srai_epi32(u, 31), 1));
      const unsigned msk = (unsigned)_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpgt_epi32(sk, thr)));
      const __m256i perm = _mm256_load_si256((const __m256i *)pk_lut[msk]);
      _mm256_storeu_ps(cv + m, _mm256_permutevar8x32_ps(s, perm));
      _mm256_storeu_si256((__m256i *)(ci + m), _mm256_add_epi32(_mm256_set1_epi32((int)(p0 + (uint32_t)c)), perm));
      m += __builtin_popcount(msk);
    }
    for (; c < Lc; c++) {
      const float sv = pt2n_sigmoid_ps1(xr[c]);
      if (pt2n_fkey(sv) >= ktau) cv[m] = sv, ci[m] = p0 + (uint32_t)c, m++;
    }
  }
  return m;
}

int main(int argc, char **argv) {
  if (argc < 2) return 1;
  const int cpu = argc > 2 ? atoi(argv[2]) : 10;
  SetThreadAffinityMask(GetCurrentThread(), 1ull << cpu);
  for (int msk = 0; msk < 256; msk++) {
    int j = 0;
    for (int b = 0; b < 8; b++)
      if (msk >> b & 1) pk_lut[msk][j++] = (uint32_t)b;
    for (; j < 8; j++) pk_lut[msk][j] = 0;
  }
  float *X = (float *)_aligned_malloc(sizeof(float) * NA * L, 64);
  int64_t *ti = (int64_t *)malloc(sizeof(int64_t) * K1);
  float *tv = (float *)malloc(sizeof(float) * K1);
  FILE *f = fopen(argv[1], "rb");
  if (!f || fread(X, sizeof(float), NA * L, f) != NA * L || fread(ti, 8, K1, f) != K1 || fread(tv, 4, K1, f) != K1) {
    fprintf(stderr, "bad input\n");
    return 1;
  }
  fclose(f);
  /* the dump holds class probabilities: back to logits, then the anchor maxima and top-k as the model computes them */
  for (long i = 0; i < (long)NA * L; i++) {
    const double p = X[i];
    X[i] = p >= 1.0 ? 30.0f : p <= 0.0 ? -100.0f : (float)log(p / (1.0 - p));
  }
  {
    float *mx = (float *)malloc(sizeof(float) * NA);
    pt2n_vi_t *t0s = (pt2n_vi_t *)_aligned_malloc(sizeof(pt2n_vi_t) * NA, 64);
    pt2n_sigmax_rows(X, NA, L, L, mx, 1);
    pt2n_topk_row(mx, 1, NA, K1, 1, tv, 1, ti, 1, t0s);
    free(mx);
    _aligned_free(t0s);
  }
  const float tau = tv[K2 - 1];
  float *s = (float *)_aligned_malloc(sizeof(float) * N, 64), *cv = (float *)_aligned_malloc(sizeof(float) * N, 64);
  uint32_t *ci = (uint32_t *)_aligned_malloc(sizeof(uint32_t) * N, 64);
  pt2n_vi_t *ts = (pt2n_vi_t *)_aligned_malloc(sizeof(pt2n_vi_t) * N, 64);
  int64_t *pos = (int64_t *)malloc(8 * K2), cnt[1];
  float v0[K2], v1[K2], v2[K2];
  int64_t i0[K2], i1[K2], i2[K2];
  double t_g = 1e9, t_k = 1e9, t_f = 1e9, t_fin = 1e9, t_p = 1e9, t_pfin = 1e9;
  long m1 = 0, m2 = 0;
  for (int rep = 0; rep < 400; rep++) {
    double t0 = now_s();
    for (long r = 0; r < K1; r++) pt2n_sigmoid_span(X + ti[r] * L, s + r * L, L);
    double t1 = now_s();
    pt2n_topk_row(s, 1, N, K2, 1, v0, 1, i0, 1, ts);
    double t2 = now_s();
    m1 = pt2n_head_gsig_filter(X, L, ti, 1, K1, L, tau, pt2n_sigmoid_lowcut(tau), 0, cv, ci);
    double t3 = now_s();
    cnt[0] = m1;
    pt2n_head_topk_finish(cv, ci, cnt, 1, K1, L, K2, v1, 1, i1, 1, pos, ts, X, L, ti, 1);
    double t4 = now_s();
    m2 = gsig_pack(X, L, ti, 1, K1, L, tau, 0, cv, ci);
    double t5 = now_s();
    cnt[0] = m2;
    pt2n_head_topk_finish(cv, ci, cnt, 1, K1, L, K2, v2, 1, i2, 1, pos, ts, X, L, ti, 1);
    double t6 = now_s();
#define MN(a, b) a = (b) < a ? (b) : a
    MN(t_g, t1 - t0);
    MN(t_k, t2 - t1);
    MN(t_f, t3 - t2);
    MN(t_fin, t4 - t3);
    MN(t_p, t5 - t4);
    MN(t_pfin, t6 - t5);
  }
  int ok = memcmp(v0, v1, sizeof v0) == 0 && memcmp(i0, i1, sizeof i0) == 0 && memcmp(v0, v2, sizeof v0) == 0 &&
           memcmp(i0, i2, sizeof i0) == 0 && m1 == m2;
  /* the model's layout: rows of 84 floats (4 box + 80 class), 4 inline tasks at 1 thread, values to stride 6;
   * optionally with the caches flushed before each call (a 64 MiB sweep) */
  {
    const long RS = 84;
    float *X84 = (float *)_aligned_malloc(sizeof(float) * NA * RS, 64);
    for (long a = 0; a < NA; a++)
      for (long c = 0; c < RS; c++) X84[a * RS + c] = c < 4 ? 0.0f : X[a * L + c - 4];
    const long FL = 64l << 20;
    char *fl = (char *)malloc((size_t)FL);
    memset(fl, 1, (size_t)FL);
    float v3[K2 * 6];
    int64_t i3[K2], cnt4[4];
    for (int cold = 0; cold < 2; cold++) {
      double best = 1e9, bf = 1e9, sum = 0;
      int reps = cold ? 40 : 400;
      for (int rep = 0; rep < reps; rep++) {
        if (cold) {
          volatile long acc = 0;
          for (long q = 0; q < FL; q += 64) acc += fl[q];
          /* the model's reduce_max reads all of X just before: bring it back */
          float mx[NA];
          pt2n_sigmax_rows(X84 + 4, NA, RS, L, mx, 1);
        }
        double t0 = now_s();
        for (long t = 0; t < 4; t++) {
          const long r0 = t * K1 / 4, r1 = (t + 1) * K1 / 4;
          cnt4[t] = pt2n_head_gsig_filter(X84 + 4, RS, ti + r0, 1, r1 - r0, L, tau, pt2n_sigmoid_lowcut(tau), (uint32_t)(r0 * L), cv + r0 * L,
                                          ci + r0 * L);
        }
        double t1 = now_s();
        pt2n_head_topk_finish(cv, ci, cnt4, 4, K1, L, K2, v3 + 4, 6, i3, 1, pos, ts, X84 + 4, RS, ti, 1);
        double t2 = now_s();
        if (t2 - t0 < best) best = t2 - t0;
        if (t1 - t0 < bf) bf = t1 - t0;
        sum += t2 - t0;
      }
      int ok3 = memcmp(i0, i3, sizeof i0) == 0;
      for (long j = 0; j < K2; j++) ok3 &= v3[4 + 6 * j] == v0[j];
      printf("  model layout, %s: best %6.2f us (filter %6.2f)  mean %6.2f us  identical %s\n", cold ? "cold" : "warm",
             best * 1e6, bf * 1e6, sum / reps * 1e6, ok3 ? "yes" : "NO");
      ok &= ok3;
    }
  }
  /* hypothesis: the candidate stores miss on cold scratch lines one at a time. Flush only cv/ci (X stays hot). */
  for (int var = 0; var < 2; var++) {
    double best = 1e9, sum = 0;
    const int reps = 200;
    long mm = 0;
    for (int rep = 0; rep < reps; rep++) {
      for (long q = 0; q < N; q += 16) _mm_clflush(cv + q), _mm_clflush(ci + q);
      _mm_mfence();
      double t0 = now_s();
      mm = var ? gsig_pack(X, L, ti, 1, K1, L, tau, 0, cv, ci) : pt2n_head_gsig_filter(X, L, ti, 1, K1, L, tau, pt2n_sigmoid_lowcut(tau), 0, cv, ci);
      double t = now_s() - t0;
      if (t < best) best = t;
      sum += t;
    }
    printf("  %s filter, cv/ci flushed: best %6.2f us  mean %6.2f us  (m %ld)\n", var ? "pack" : "cur ", best * 1e6,
           sum / reps * 1e6, mm);
  }
  printf("%s: candidates %ld  identical %s\n", argv[1], m1, ok ? "yes" : "NO");
  printf("  old  gather+sigmoid %6.2f us  topk %6.2f us  total %6.2f us\n", t_g * 1e6, t_k * 1e6, (t_g + t_k) * 1e6);
  printf("  cur  filter         %6.2f us  finish %6.2f us  total %6.2f us\n", t_f * 1e6, t_fin * 1e6,
         (t_f + t_fin) * 1e6);
  printf("  pack filter         %6.2f us  finish %6.2f us  total %6.2f us\n", t_p * 1e6, t_pfin * 1e6,
         (t_p + t_pfin) * 1e6);
  return !ok;
}
