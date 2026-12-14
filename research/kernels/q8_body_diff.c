/* Bit-exactness of the two-phase bodies (q8_kxk_body2s, q8_pwx_body2s) against the generic body on one random int8
 * conv layer (model-family study, 2026-12-13). The same layer runs twice: dbg = 0 (the two-phase body when the
 * gate admits the activation) and dbg = 1 << 22 (an otherwise unused bit: the generic body).
 *
 *   python -m ziglang cc -O3 -march=native -std=gnu11 -fno-math-errno -fno-trapping-math -DQ8_2PHASE_ALL_ACTS
 *     -I research/qnative/runtime research/kernels/q8_body_diff.c -o q8bd.exe
 *   q8bd.exe IC OC H W K S act [mode] [res] [seed]
 *
 * act: PT2N_ACT_* id. mode bit 1: codes in (else fp32 in), bit 2: codes out only (else fp32 out). res: 1 = residual
 * added before the activation (ResNet), 2 = after. Prints the derived body flags and the first mismatches.
 */
#include "pt2n_runtime.h"

#include <stdio.h>

int main(int argc, char **argv) {
  if (argc < 8) {
    fprintf(stderr, "usage: %s IC OC H W K S act [mode] [res] [seed]\n", argv[0]);
    return 2;
  }
  const int IC = atoi(argv[1]), OC = atoi(argv[2]), H = atoi(argv[3]), W = atoi(argv[4]);
  const int K = atoi(argv[5]), S = atoi(argv[6]), act = atoi(argv[7]);
  const int mode = argc > 8 ? atoi(argv[8]) : 3, res = argc > 9 ? atoi(argv[9]) : 0;
  uint32_t seed = argc > 10 ? (uint32_t)atoi(argv[10]) : 12345u;
  const float L = -9.5367431640625e-07f; /* the code generator's floor for ReLU-family producers (-2^-20) */
  const int P = K / 2, OH = (H + 2 * P - K) / S + 1, OW = (W + 2 * P - K) / S + 1;
  const int ICp = (IC + 3) & ~3, npn = (OC + 15) / 16;
  const long Kt = (long)K * K * ICp, NO = (long)OH * OW * OC;
#define RND() (seed = seed * 1664525u + 1013904223u, (seed >> 8) * (1.0f / 16777216.0f))
  float *x = (float *)_aligned_malloc(sizeof(float) * H * W * IC + 64, 64);
  int8_t *w = (int8_t *)_aligned_malloc(npn * Kt * 16, 64);
  float *sw = (float *)_aligned_malloc(sizeof(float) * npn * 16, 64), *b = (float *)_aligned_malloc(sizeof(float) * npn * 16, 64);
  float *cs = (float *)_aligned_malloc(sizeof(float) * npn * 16, 64);
  float *r = (float *)_aligned_malloc(sizeof(float) * NO + 64, 64);
  for (long i = 0; i < (long)H * W * IC; i++) x[i] = 4.0f * RND() - 1.0f;
  for (long i = 0; i < npn * Kt * 16; i++) w[i] = (int8_t)((int)(RND() * 255.0f) - 127);
  for (int o = 0; o < npn * 16; o++) { /* padded output lanes: zero weights and bias, as the code generator emits */
    const int real = o < OC;
    sw[o] = real ? 0.035f / sqrtf((float)Kt) : 0.0f, b[o] = real ? 0.4f * RND() - 0.25f : 0.0f;
    cs[o] = real ? 0.02f * RND() : 0.0f;
    if (!real)
      for (long k = 0; k < Kt; k++) w[((o / 16) * (Kt / 4) + k / 4) * 64 + (o % 16) * 4 + k % 4] = 0;
  }
  for (long i = 0; i < NO; i++) r[i] = 2.0f * RND() - 1.0f;
  q8_conv_t c = {.x = x, .xn = (long)H * W * IC, .xh = (long)W * IC, .xw = IC, .N = 1, .IH = H, .IW = W, .IC = IC,
                 .yn = NO, .yh = (long)OW * OC, .yw = OC, .OH = OH, .OW = OW, .OC = OC,
                 .w = w, .sw = sw, .b = b, .cs = cs, .KH = K, .KW = K, .SH = S, .SW = S, .PH = P, .PW = P,
                 .act = act};
  if (res) c.r = r, c.rn = NO, c.rh = (long)OW * OC, c.rw = OC, c.res_pre = res == 1;
  if (mode & 1) {
    uint8_t *qi = (uint8_t *)_aligned_malloc((size_t)H * W * IC + 64, 64);
    float *qs = (float *)_aligned_malloc(sizeof(float) * H * W + 64, 64);
    for (long i = 0; i < (long)H * W * IC; i++) qi[i] = (uint8_t)(RND() * 255.0f);
    for (long i = 0; i < (long)H * W; i++) qs[i] = 0.01f * (0.5f + RND());
    c.qi = qi, c.qi_pix = IC, c.qi_step = qs, c.qi_spix = 1, c.qi_floor = L, c.qi_nseg = 1;
    c.seg_k0[0] = 0, c.seg_k1[0] = IC, c.seg_slot[0] = 0;
  }
  float *yA = (float *)_aligned_malloc(sizeof(float) * NO + 64, 64), *yB = (float *)_aligned_malloc(sizeof(float) * NO + 64, 64);
  uint8_t *qA = (uint8_t *)_aligned_malloc((size_t)NO + 64, 64), *qB = (uint8_t *)_aligned_malloc((size_t)NO + 64, 64);
  float *sA = (float *)_aligned_malloc(sizeof(float) * OH * OW + 64, 64), *sB = (float *)_aligned_malloc(sizeof(float) * OH * OW + 64, 64);
  memset(yA, 0, sizeof(float) * NO), memset(yB, 0, sizeof(float) * NO);
  memset(qA, 0, (size_t)NO), memset(qB, 0, (size_t)NO);
  q8_conv_t a = c, g = c;
  a.y = yA, g.y = yB;
  if (mode & 2) {
    a.qo = qA, a.qo_step = sA, g.qo = qB, g.qo_step = sB;
    a.qo_pix = g.qo_pix = OC, a.qo_spix = g.qo_spix = 1, a.qo_floor = g.qo_floor = L, a.y_store = g.y_store = 0;
  } else {
    a.y_store = g.y_store = 1;
  }
  g.dbg = 1 << 22;
  q8_conv(&a);
  q8_conv(&g);
  long bad = 0;
  double worst = 0.0;
  if (mode & 2) {
    for (long p = 0; p < (long)OH * OW; p++) {
      const int stepbad = memcmp(&sA[p], &sB[p], sizeof(float)) != 0;
      long cb = 0;
      for (int o = 0; o < OC; o++) cb += qA[p * OC + o] != qB[p * OC + o];
      if (stepbad || cb) {
        if (bad < 5)
          printf("  pixel (%ld, %ld): step %.9g vs %.9g, %ld of %d codes differ\n", p / OW, p % OW, sA[p], sB[p], cb, OC);
        bad++;
      }
    }
  } else {
    for (long i = 0; i < NO; i++)
      if (memcmp(&yA[i], &yB[i], sizeof(float))) {
        const double d = fabs((double)yA[i] - yB[i]);
        if (d > worst) worst = d;
        if (bad < 5) printf("  y[%ld] (pixel %ld, ch %ld): %.9g vs %.9g\n", i, i / OC, i % OC, yA[i], yB[i]);
        bad++;
      }
  }
  printf("IC %d OC %d %dx%d K%d S%d act %d mode %d res %d: kxk2 %d pwx2 %d (generic run: %d %d) -> %s (%ld %s differ%s)\n",
         IC, OC, H, W, K, S, act, mode, res, a.kxk2, a.pwx2, g.kxk2, g.pwx2, bad ? "MISMATCH" : "bit-exact", bad,
         (mode & 2) ? "pixels" : "values", "");
  if (!(mode & 2) && bad) printf("  max |diff| %.6g\n", worst);
  return bad ? 1 : 0;
}
