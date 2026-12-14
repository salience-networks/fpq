/* The engine's row-plan functions (copied verbatim from q8_band.h into fns.h by extract.py) over a grid of
 * arguments, in the same order and format as BandEval.lean, for a line-by-line comparison. */
#include "band_rowplan_fns.h" /* written by band_rowplan_extract.py */
int main(void) {
  FILE *o = fopen("c_out.txt", "wb");
  const int Hl[] = {1, 2, 5, 20, 40}, Kl[] = {1, 2, 3, 5, 7}, sl[] = {1, 2, 3};
  for (int hi = 0; hi < 5; hi++)
    for (int Ts = 0; Ts < Hl[hi]; Ts++)
      for (int ki = 0; ki < 5; ki++)
        for (int si = 0; si < 3; si++)
          for (int p = 0; p <= 3; p++)
            for (int OH = 1; OH <= 50; OH++) {
              const int Hs = Hl[hi], K = Kl[ki], s = sl[si];
              fprintf(o, "%d %d %d %d %d %d %d %d\n", Ts, Hs, K, s, p, OH, q8b_top(Ts, Hs, K, s, p, 0, OH),
                      q8b_bot(Ts, Hs, K, s, p, 0, OH));
            }
  for (int OH = 1; OH <= 60; OH++)
    for (int g = 1; g <= 4; g++)
      for (int t = 0; t < OH; t++) fprintf(o, "%d %d %d %d %d\n", OH, g, t, q8b_gtop(t, g, OH), q8b_gbot(t, g, OH));
  fclose(o);
  return 0;
}
