/* Inversion widths of the fp32 sigmoid pt2n_sigmoid_ps (pt2n_runtime.h), exhaustively over every finite input.
 *
 * s is not exactly monotone in fp32 (sig_mono.c: 890 one-ulp drops). For the detection head we want
 * max_c s(z_c) from the logits: with z* = max_c z_c, any class whose score beats s(z*) has z_c < z* and
 * s(z_c) > s(z*), an "inversion" ending at z*. Its width is z* - z_c. This program computes, for every x',
 *     w(x') = x' - min{ x < x' : s(x) > s(x') }   (0 if there is none)
 * and reports the maximum of w over each binade of x' (sign, exponent). The head then evaluates s on every
 * class with z_c >= z* - W(z*) (W = the binade bound plus a rounding margin) and takes their maximum, which equals
 * max_c s(z_c) bit for bit.
 *   sig_inv.exe [out.h] */
#include "pt2n_runtime.h"

#include <stdio.h>

static float f_of(uint32_t u) {
  float f;
  memcpy(&f, &u, 4);
  return f;
}

#define RING 4096
int main(int argc, char **argv) {
  /* records: points where the running maximum strictly increased (x, value), most recent last */
  static double rx[RING];
  static float rv[RING];
  long nrec = 0;
  float runmax = -1.0f;
  static double wmax[2][256];
  static float wat[2][256];
  unsigned long long ninv = 0, deepest = 0;
  _Alignas(32) float xs[8], ys[8];
  for (int half = 0; half < 2; half++) {
    const uint64_t cnt = half == 0 ? 0xFF7FFFFFull - 0x80000000ull + 1 : 0x7F7FFFFFull + 1;
    for (uint64_t i = 0; i < cnt; i += 8) {
      const int m = (int)PT2N_MIN(8, cnt - i);
      for (int j = 0; j < 8; j++) {
        const uint64_t k = i + (uint64_t)PT2N_MIN(j, m - 1);
        xs[j] = half == 0 ? f_of((uint32_t)(0xFF7FFFFFull - k)) : f_of((uint32_t)k);
      }
      _mm256_store_ps(ys, pt2n_sigmoid_ps(_mm256_load_ps(xs)));
      for (int j = 0; j < m; j++) {
        const float y = ys[j];
        if (y > runmax) {
          runmax = y;
          rx[nrec % RING] = xs[j], rv[nrec % RING] = y;
          nrec++;
        } else if (y < runmax) {
          /* earliest record whose value exceeds y: walk back while the previous record still exceeds y */
          long r = nrec - 1;
          unsigned long long d = 0;
          while (r > 0 && rv[(r - 1) % RING] > y) {
            r--;
            if (++d >= RING - 1) {
              printf("ring too small at x=%.9g\n", xs[j]);
              return 1;
            }
          }
          if (d > deepest) deepest = d;
          const double w = (double)xs[j] - rx[r % RING];
          uint32_t u;
          memcpy(&u, &xs[j], 4);
          const int sg = u >> 31, e = (u >> 23) & 255;
          if (w > wmax[sg][e]) wmax[sg][e] = w, wat[sg][e] = xs[j];
          ninv++;
        }
      }
    }
  }
  printf("inversions: %llu points with a larger score at a smaller input; deepest record walk %llu\n", ninv,
         deepest);
  double wall = 0;
  for (int sg = 0; sg < 2; sg++)
    for (int e = 0; e < 256; e++)
      if (wmax[sg][e] > 0) {
        printf("  %s2^%-4d max width %.6g (at x' = %.9g)\n", sg ? "-" : "+", e - 127, wmax[sg][e], wat[sg][e]);
        if (wmax[sg][e] > wall) wall = wmax[sg][e];
      }
  printf("overall max width %.6g\n", wall);
  if (argc > 1) {
    FILE *f = fopen(argv[1], "w");
    if (!f) return 1;
    fprintf(f, "/* written by research/kernels/sig_inv.c: max inversion width of pt2n_sigmoid_ps per binade of x'\n"
               " * (index = sign * 256 + biased exponent), exhaustive over all finite fp32 inputs */\n");
    fprintf(f, "static const float PT2N_SIG_INVW[512] = {");
    for (int sg = 0; sg < 2; sg++)
      for (int e = 0; e < 256; e++) fprintf(f, "%s%.9g", (sg || e) ? ", " : "", (double)(float)wmax[sg][e]);
    fprintf(f, "};\n");
    fclose(f);
  }
  return 0;
}
