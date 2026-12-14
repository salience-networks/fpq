/* Single-thread timing of one qnative int8 conv layer (q8_kernels.h) on random data, split into components.
 *
 *   python -m ziglang cc -O3 -march=native -I research/qnative/runtime research/kernels/q8_layer_bench.c -o q8lb.exe
 *   q8lb.exe <cpu> IC OC H W K S [act]     e.g. q8lb.exe 11 96 128 80 80 1 1
 *
 * Prints ns per call and cycles per output element (at the measured TSC rate) for: the full layer, the layer
 * without SiLU, and the layer on a constant-zero input (quantization still runs, GEMM is the same work).
 */
#include "pt2n_runtime.h"

#include <stdio.h>

static double now_s(void) {
  LARGE_INTEGER f, c;
  QueryPerformanceFrequency(&f);
  QueryPerformanceCounter(&c);
  return (double)c.QuadPart / (double)f.QuadPart;
}

static double bench(q8_conv_t *c0, int reps) {
  double best = 1e30;
  for (int r = 0; r < reps; r++) {
    q8_conv_t c = *c0;
    const double t0 = now_s();
    q8_conv(&c);
    const double t = now_s() - t0;
    if (t < best) best = t;
  }
  return best;
}

int main(int argc, char **argv) {
  if (argc < 8) {
    fprintf(stderr, "usage: %s cpu IC OC H W K S [act] [mode] [nseg]\n"
            "  mode bit 1: quantize-once input (u8 codes + per-pixel steps), bit 2: quantize-once output (no fp32),"
            " bit 4: per-tap exact K x K (with bit 1)\n",
            argv[0]);
    return 1;
  }
  const int cpu = atoi(argv[1]), IC = atoi(argv[2]), OC = atoi(argv[3]), H = atoi(argv[4]), W = atoi(argv[5]);
  const int K = atoi(argv[6]), S = atoi(argv[7]), act = argc > 8 ? atoi(argv[8]) : PT2N_ACT_SILU;
  const int mode = argc > 9 ? atoi(argv[9]) : 0, nseg = argc > 10 ? atoi(argv[10]) : 1;
  SetThreadAffinityMask(GetCurrentThread(), 1ull << cpu);
  SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST);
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
  for (long i = 0; i < (long)H * W * IC; i++) x[i] = 4.0f * RND() - 1.0f;
  for (long i = 0; i < npn * Kt * 16; i++) w[i] = (int8_t)((int)(RND() * 255.0f) - 127);
  for (int i = 0; i < npn * 16; i++) sw[i] = 0.035f / sqrtf((float)Kt), b[i] = 0.1f, cs[i] = 0.0f; /* z ~ N(0, 3^2) */
  q8_conv_t c = {.x = x, .xn = (long)H * W * IC, .xh = (long)W * IC, .xw = IC, .N = 1, .IH = H, .IW = W, .IC = IC,
                 .y = y, .yn = (long)OH * OW * OC, .yh = (long)OW * OC, .yw = OC, .OH = OH, .OW = OW, .OC = OC,
                 .w = w, .sw = sw, .b = b, .cs = cs, .KH = K, .KW = K, .SH = S, .SW = S, .PH = P, .PW = P,
                 .act = act};
  if (mode & 1) { /* consumer of a quantize-once shadow */
    uint8_t *qi = (uint8_t *)_aligned_malloc((size_t)H * W * IC + 64, 64);
    float *qs = (float *)_aligned_malloc(sizeof(float) * H * W * nseg, 64);
    for (long i = 0; i < (long)H * W * IC; i++) qi[i] = (uint8_t)(RND() * 255.0f);
    for (long i = 0; i < (long)H * W * nseg; i++) qs[i] = 0.01f * (0.5f + RND());
    c.qi = qi, c.qi_pix = IC, c.qi_step = qs, c.qi_spix = nseg, c.qi_floor = -0.2785f, c.qi_nseg = nseg;
    for (int s = 0; s < nseg; s++)
      c.seg_k0[s] = IC * s / nseg / 4 * 4, c.seg_k1[s] = IC * (s + 1) / nseg / 4 * 4, c.seg_slot[s] = s;
  }
  if (mode & 4) { /* per-tap exact K x K consumer: floor terms of every tap (zeros are fine for timing) */
    c.taps = 1;
    c.cst = (const float *)_aligned_malloc(sizeof(float) * K * K * npn * 16, 64);
    memset((void *)c.cst, 0, sizeof(float) * K * K * npn * 16);
  }
  if (mode & 8) { /* image stem: NCHW input, channel stride H*W */
    for (long i = 0; i < (long)H * W * IC; i++) x[i] = RND();
    c.img = 1, c.xc = (long)H * W, c.xh = W, c.xw = 1, c.xn = (long)IC * H * W;
    c.ximg = (uint8_t *)_aligned_malloc((size_t)(H + 2 * P) * (W + 2 * P) * 4 + 64, 64);
  }
#ifdef Q8_A22
  { /* the code generator's acc22 test: 255 * max(sum w+, -sum w-) < 2^22 for every output channel */
    long long worst = 0;
    for (int o = 0; o < npn * 16; o++) {
      long long sp = 0, sn = 0;
      for (long k = 0; k < Kt; k++) {
        const int v = w[((o / 16) * (Kt / 4) + k / 4) * 64 + (o % 16) * 4 + k % 4];
        if (v > 0) sp += v; else sn -= v;
      }
      if (sp > worst) worst = sp;
      if (sn > worst) worst = sn;
    }
    c.acc22 = 255 * worst < (1 << 22) && !getenv("Q8LB_NO_A22");
  }
#endif
  c.y_store = 1;
  if (mode & 2) { /* producer of a quantize-once shadow, no fp32 copy */
    c.qo = (uint8_t *)_aligned_malloc((size_t)OH * OW * OC + 64, 64);
    c.qo_step = (float *)_aligned_malloc(sizeof(float) * OH * OW, 64);
    c.qo_pix = OC, c.qo_spix = 1, c.qo_floor = -0.2785f, c.y_store = 0;
  }
  /* TSC rate */
  const unsigned long long c0 = __rdtsc();
  const double t0 = now_s();
  while (now_s() - t0 < 0.05) {
  }
  const double ghz = (double)(__rdtsc() - c0) / (now_s() - t0) / 1e9;
  const double macs = (double)OH * OW * OC * K * K * IC, outs = (double)OH * OW * OC;
  const int reps = macs > 2e8 ? 20 : 60;
  bench(&c, 3);
  const double tf = bench(&c, reps);
  c.act = PT2N_ACT_NONE;
  const double tn = bench(&c, reps);
  c.act = act;
  double td[8];
  for (int d = 1; d < 8; d++) {
    c.dbg = d;
    td[d] = bench(&c, reps);
  }
  c.dbg = 0;
  printf("[mode %d nseg %d] ", mode, nseg);
  printf("conv %dx%d s%d %d->%d @%dx%d: %.1f MMAC  full %.1f us (%.0f GMAC/s, %.2f cyc/out)  no-act %.1f us  "
         "act %.2f cyc/out  [tsc %.2f GHz]\n",
         K, K, S, IC, OC, H, W, macs / 1e6, tf * 1e6, macs / tf / 1e9, tf * ghz * 1e9 / outs, tn * 1e6,
         (tf - tn) * ghz * 1e9 / outs, ghz);
  c.dbg = 8;
  const double tq8 = bench(&c, reps);
  c.dbg = 15;
  const double tq15 = bench(&c, reps);
  c.dbg = 0;
  c.dbg = 16;
  const double tq16 = bench(&c, reps);
  c.dbg = 32;
  const double tq32 = bench(&c, reps);
  c.dbg = 64;
  const double tq64 = bench(&c, reps);
  c.dbg = 0;
  c.dbg = 128;
  const double tq128 = bench(&c, reps);
  c.dbg = 0;
  printf("   us: kxk-setup-const-steps %.1f  regrid-independent-of-setup %.1f\n", tq64 * 1e6, tq128 * 1e6);
  if (c.img) {
    c.dbg = 1 << 20;
    const double tpre = bench(&c, reps);
    c.dbg = 1 << 21;
    const double tbody = bench(&c, reps);
    c.dbg = (1 << 21) | 15;
    const double tskel = bench(&c, reps);
    c.dbg = 0;
    printf("   us: image pre-pass only %.1f  conv without pre-pass %.1f  tile skeleton only %.1f\n", tpre * 1e6,
           tbody * 1e6, tskel * 1e6);
  }
  printf("   us: -qo %.1f  rest(-all,-qo) %.1f  qo-const-grid %.1f  qo-no-codes %.1f\n", tq8 * 1e6, tq15 * 1e6,
         tq16 * 1e6, tq32 * 1e6);
  printf("   us: -quant %.1f  -gemm %.1f  -epi %.1f  only-quant(-gemm-epi) %.1f  only-gemm %.1f  only-epi %.1f  "
         "rest(-all) %.1f   => quant %.0f%%  gemm %.0f%%  epi %.0f%%\n",
         td[1] * 1e6, td[2] * 1e6, td[4] * 1e6, td[6] * 1e6, td[5] * 1e6, td[3] * 1e6, td[7] * 1e6,
         100 * (tf - td[1]) / tf, 100 * (tf - td[2]) / tf, 100 * (tf - td[4]) / tf);
  return 0;
}
