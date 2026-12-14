/* Multi-thread scaling of one qnative int8 conv layer (q8_kernels.h) in isolation, quantize-once in and out.
 *
 *   python -m ziglang cc -O3 -march=native -std=gnu11 -I research/qnative/runtime research/kernels/q8_mt_bench.c -o q8mt.exe
 *   q8mt.exe T IC OC H W K S [mode] [cpu0 cpu1 ...]
 *
 * mode: 3 = quantize-once input and output (default), 10 = image stem (NCHW fp32 input) with quantize-once output.
 * Prints the best time of many calls at 1 thread and at T threads, and the speedup.
 */
#include "pt2n_runtime.h"

#include <stdio.h>

static double now_s(void) {
  LARGE_INTEGER f, c;
  QueryPerformanceFrequency(&f);
  QueryPerformanceCounter(&c);
  return (double)c.QuadPart / (double)f.QuadPart;
}

static double bench(q8_conv_t *c0, int reps, double *med) {
  double best = 1e30, ts[400];
  for (int r = 0; r < reps; r++) {
    q8_conv_t c = *c0;
    const double t0 = now_s();
    q8_conv(&c);
    ts[r] = now_s() - t0;
    if (ts[r] < best) best = ts[r];
  }
  for (int i = 1; i < reps; i++)
    for (int k = i; k > 0 && ts[k] < ts[k - 1]; k--) {
      double t = ts[k];
      ts[k] = ts[k - 1], ts[k - 1] = t;
    }
  *med = ts[reps / 2];
  return best;
}

static int g_cpus[64], g_ncpu;
static volatile long g_slot;
static void pin_self(void *ctx, long t) {
  (void)ctx, (void)t;
  static _Thread_local int done = 0;
  if (!done && g_ncpu) {
    long k = InterlockedIncrement(&g_slot);
    if (k < g_ncpu) SetThreadAffinityMask(GetCurrentThread(), 1ull << g_cpus[k]);
    done = 1;
  }
  Sleep(30); /* keep this worker busy so every worker gets one task */
}

int main(int argc, char **argv) {
  if (argc < 8) {
    fprintf(stderr, "usage: %s T IC OC H W K S [mode] [cpu0 cpu1 ...]\n", argv[0]);
    return 1;
  }
  const int T = atoi(argv[1]), IC = atoi(argv[2]), OC = atoi(argv[3]), H = atoi(argv[4]), W = atoi(argv[5]);
  const int K = atoi(argv[6]), S = atoi(argv[7]), mode = argc > 8 ? atoi(argv[8]) : 3;
  for (int i = 9; i < argc && g_ncpu < 64; i++) g_cpus[g_ncpu++] = atoi(argv[i]);
  if (g_ncpu) SetThreadAffinityMask(GetCurrentThread(), 1ull << g_cpus[0]);
  const int P = K / 2, OH = (H + 2 * P - K) / S + 1, OW = (W + 2 * P - K) / S + 1;
  const int ICp = (IC + 3) & ~3, npn = (OC + 15) / 16;
  const long Kt = (long)K * K * ICp;
  float *x = (float *)_aligned_malloc(sizeof(float) * H * W * IC, 64);
  float *y = (float *)_aligned_malloc(sizeof(float) * OH * OW * OC, 64);
  int8_t *w = (int8_t *)_aligned_malloc(npn * Kt * 16, 64);
  float *sw = (float *)_aligned_malloc(sizeof(float) * npn * 16, 64), *b = (float *)_aligned_malloc(sizeof(float) * npn * 16, 64);
  float *cs = (float *)_aligned_malloc(sizeof(float) * npn * 16, 64);
  uint32_t seed = 12345;
#define RND() (seed = seed * 1664525u + 1013904223u, (seed >> 8) * (1.0f / 16777216.0f))
  for (long i = 0; i < (long)H * W * IC; i++) x[i] = RND();
  for (long i = 0; i < npn * Kt * 16; i++) w[i] = (int8_t)((int)(RND() * 255.0f) - 127);
  for (int i = 0; i < npn * 16; i++) sw[i] = 0.035f / sqrtf((float)Kt), b[i] = 0.1f, cs[i] = 0.0f;
  q8_conv_t c = {.x = x, .xn = (long)H * W * IC, .xh = (long)W * IC, .xw = IC, .N = 1, .IH = H, .IW = W, .IC = IC,
                 .y = y, .yn = (long)OH * OW * OC, .yh = (long)OW * OC, .yw = OC, .OH = OH, .OW = OW, .OC = OC,
                 .w = w, .sw = sw, .b = b, .cs = cs, .KH = K, .KW = K, .SH = S, .SW = S, .PH = P, .PW = P,
                 .act = PT2N_ACT_SILU};
  if (mode & 1) {
    uint8_t *qi = (uint8_t *)_aligned_malloc((size_t)H * W * IC + 64, 64);
    float *qs = (float *)_aligned_malloc(sizeof(float) * H * W, 64);
    for (long i = 0; i < (long)H * W * IC; i++) qi[i] = (uint8_t)(RND() * 255.0f);
    for (long i = 0; i < (long)H * W; i++) qs[i] = 0.01f * (0.5f + RND());
    c.qi = qi, c.qi_pix = IC, c.qi_step = qs, c.qi_spix = 1, c.qi_floor = -0.2785f, c.qi_nseg = 1;
    c.seg_k0[0] = 0, c.seg_k1[0] = IC / 4 * 4, c.seg_slot[0] = 0;
  }
  if (mode & 8) {
    c.img = 1, c.xc = (long)H * W, c.xh = W, c.xw = 1, c.xn = (long)IC * H * W;
    c.ximg = (uint8_t *)_aligned_malloc((size_t)(H + 2 * P) * (W + 2 * P) * 4 + 64, 64);
  }
  c.y_store = 1;
  if (mode & 2) {
    c.qo = (uint8_t *)_aligned_malloc((size_t)OH * OW * OC + 64, 64);
    c.qo_step = (float *)_aligned_malloc(sizeof(float) * OH * OW, 64);
    c.qo_pix = OC, c.qo_spix = 1, c.qo_floor = -0.2785f, c.y_store = 0;
  }
  const double macs = (double)OH * OW * OC * K * K * IC;
  const int reps = macs > 2e8 ? 60 : 300;
  double m1, mT;
  pt2n_pool_init(1, -1);
  bench(&c, 20, &m1);
  const double t1 = bench(&c, reps, &m1);
  pt2n_pool_init(T, -1);
  if (g_ncpu) pt2n_parallel(pin_self, NULL, T); /* best effort: pins the workers that pick up a task */
  bench(&c, 20, &mT);
  const double tT = bench(&c, reps, &mT);
  printf("conv %dx%d s%d %3d->%3d @%3dx%3d %6.1f MMAC  1T best %7.1f us (med %7.1f)  %dT best %6.1f us (med %6.1f)"
         "  speedup %.2fx (ideal %.1f us)\n",
         K, K, S, IC, OC, H, W, macs / 1e6, t1 * 1e6, m1 * 1e6, T, tT * 1e6, mT * 1e6, t1 / tT, t1 * 1e6 / T);
  return 0;
}
