/* Bit-identity of the two-phase pointwise body with 1-4 producer segments (round 11) against the generic body.
 * Runs q8_conv twice on random quantize-once inputs: as configured (pwfast, two-phase) and with a benchmarking
 * bit that selects the generic body (dbg = 1 << 22, no other effect), then compares the codes and steps.
 *
 *   python -m ziglang cc -O3 -march=native -std=gnu11 -fno-math-errno -I research/qnative/runtime \
 *       research/kernels/nseg_check.c -o nseg_check.exe && nseg_check.exe
 */
#include "pt2n_runtime.h"

#include <stdio.h>

static uint32_t seed = 12345;
static float rnd(void) {
  seed = seed * 1664525u + 1013904223u;
  return (float)(seed >> 8) * (1.0f / 16777216.0f);
}

/* one layer: IC channels split into nseg equal segments, OC outputs, H x W pixels; returns differing codes + steps */
static long check(int IC, int OC, int H, int W, int nseg, int y_store) {
  const int npn = (OC + 15) / 16, ICp = (IC + 3) & ~3;
  const long P = (long)H * W;
  float *y[2];
  int8_t *w = (int8_t *)_aligned_malloc((size_t)npn * ICp * 16, 64);
  float *sw = (float *)_aligned_malloc(sizeof(float) * npn * 16, 64), *b = (float *)_aligned_malloc(sizeof(float) * npn * 16, 64);
  float *cs = (float *)_aligned_malloc(sizeof(float) * npn * 16, 64);
  for (long i = 0; i < (long)npn * ICp * 16; i++) w[i] = (int8_t)((int)(rnd() * 255.0f) - 127);
  for (int i = 0; i < npn * 16; i++) sw[i] = 0.035f / sqrtf((float)ICp) * (0.5f + rnd()), b[i] = rnd() - 0.5f, cs[i] = 0.0f;
  uint8_t *qi = (uint8_t *)_aligned_malloc((size_t)P * IC + 64, 64);
  float *qs = (float *)_aligned_malloc(sizeof(float) * P * 4, 64);
  for (long i = 0; i < P * IC; i++) qi[i] = (uint8_t)(rnd() * 255.0f);
  for (long i = 0; i < P * 4; i++) qs[i] = 0.01f * (0.5f + rnd());
  uint8_t *qo[2];
  float *qst[2];
  for (int k = 0; k < 2; k++) {
    y[k] = (float *)_aligned_malloc(sizeof(float) * P * OC, 64);
    qo[k] = (uint8_t *)_aligned_malloc((size_t)P * OC + 64, 64);
    qst[k] = (float *)_aligned_malloc(sizeof(float) * P, 64);
    memset(y[k], 0, sizeof(float) * P * OC);
    memset(qo[k], 0, (size_t)P * OC);
    memset(qst[k], 0, sizeof(float) * P);
  }
  for (int k = 0; k < 2; k++) {
    q8_conv_t c = {.x = NULL, .N = 1, .IH = H, .IW = W, .IC = IC, .y = y[k], .yn = P * OC, .yh = (long)W * OC,
                   .yw = OC, .OH = H, .OW = W, .OC = OC, .w = w, .sw = sw, .b = b, .cs = cs, .KH = 1, .KW = 1,
                   .SH = 1, .SW = 1, .act = PT2N_ACT_SILU};
    c.qi = qi, c.qi_pix = IC, c.qi_step = qs, c.qi_spix = 4, c.qi_floor = -0.28f, c.qi_nseg = nseg;
    for (int s = 0; s < nseg; s++) /* equal segments, multiples of 4 */
      c.seg_k0[s] = s * (ICp / nseg), c.seg_k1[s] = s == nseg - 1 ? ICp : (s + 1) * (ICp / nseg), c.seg_slot[s] = s;
    c.qo = qo[k], c.qo_step = qst[k], c.qo_pix = OC, c.qo_spix = 1, c.qo_floor = -0.28f, c.y_store = y_store;
    if (k == 1) c.dbg = 1 << 22; /* generic body */
    q8_conv(&c);
    if (k == 0 && !c.pwfast) printf("  (layer did not take the pointwise fast path)\n");
  }
  long d = 0;
  for (long i = 0; i < P * OC; i++) d += qo[0][i] != qo[1][i];
  for (long i = 0; i < P; i++) d += memcmp(&qst[0][i], &qst[1][i], 4) != 0;
  if (y_store)
    for (long i = 0; i < P * OC; i++) d += memcmp(&y[0][i], &y[1][i], 4) != 0;
  return d;
}

int main(void) {
  const int cfg[][6] = {{48, 64, 40, 40, 3, 0}, {96, 128, 20, 20, 3, 0}, {64, 32, 37, 23, 4, 0}, {192, 128, 20, 20, 3, 1},
                        {64, 64, 40, 40, 2, 0}, {32, 32, 40, 40, 1, 0}, {128, 64, 17, 19, 4, 1}};
  long total = 0;
  for (unsigned k = 0; k < sizeof cfg / sizeof cfg[0]; k++) {
    const long d = check(cfg[k][0], cfg[k][1], cfg[k][2], cfg[k][3], cfg[k][4], cfg[k][5]);
    printf("1x1 %3d->%3d @%dx%d, %d segments, y_store %d: %ld differences\n", cfg[k][0], cfg[k][1], cfg[k][2],
           cfg[k][3], cfg[k][4], cfg[k][5], d);
    total += d;
  }
  printf("%s\n", total ? "FAIL" : "PASS: two-phase and generic bodies agree bit for bit");
  return total != 0;
}
