/* q8_sparse.h: contract-exact sparse box branch (round 18, opt-in BuildOptions.q8_sparse; pass:
 * qnative/passes.sparse_box_head).
 *
 * In the end2end detection head the box branch of each scale (conv 3x3 -> conv 3x3 -> conv 1x1 with 4 channels) is
 * read only at the anchors of the selected rows (box_decode_gather, passes.lazy_box_decode). The evaluation contract
 * (ultralytics val: the rows with conf > 0.001 among the first max_det = 300) reads the boxes of the first nv rows
 * only, because the rows are sorted by conf. The pass moves the box branch after the selection; q8sp_build then
 * marks, per scale, the tiles each box layer computes, so that the boxes of those rows are bit-identical to the dense
 * run's:
 *   - conv3 (1x1, tiles of 6 consecutive pixels): the tiles holding the anchors' pixels P;
 *   - conv2 (3x3 stride 1, tiles of 6 pixels of one row): the tiles holding P;
 *   - conv1 (3x3 stride 1, row tiles): every tile of rows R-1..R+1 and tile columns t-1..t+1 of each conv2 tile
 *     (R, t). The 3 x 8 input patch of a conv2 tile and the receptive-field windows (r, t) it reads (columns
 *     6t-1..6t+6 of row r, one grid over all their pixels; q8plan.plan_rfw) lie in those tiles.
 * A tile performs the same operations as in the dense run whatever other tiles run: its patch, its grids and its
 * per-pixel output grids depend on its own inputs only, and a window producer flushes a window from its own pixels
 * when they all lie in one run (q8_kxk_body2r). So every value a visible row reads is the dense run's, bit for bit.
 * The other pixels of a box layer hold stale values that no visible row reads, and box_decode_gather writes the
 * boxes of rows >= nv as 0.
 */
#ifndef Q8_SPARSE_H
#define Q8_SPARSE_H

typedef struct {
  int H, W, a0;          /* the scale's grid and its first anchor */
  int32_t *r1, *r2, *r3; /* run lists of conv1 (3x3), conv2 (3x3), conv3 (1x1): q8_conv_t.runs */
} q8sp_scale_t;

/* the run list of mask m over nt tiles: R[0] runs, R[1] tiles in them, then [a, b) pairs, a run never crossing a
 * multiple of `chunk` (a row of tiles: a run is then one range of a window producer). R holds 2 nt + 4 ints. */
static void q8sp_runs(const uint8_t *m, long nt, long chunk, int32_t *R) {
  long nr = 0, tot = 0;
  for (long t = 0; t < nt;) {
    if (!m[t]) {
      t++;
      continue;
    }
    const long lim = PT2N_MIN(nt, (t / chunk + 1) * chunk);
    long b = t + 1;
    while (b < lim && m[b]) b++;
    R[2 + 2 * nr] = (int32_t)t, R[3 + 2 * nr] = (int32_t)b;
    nr++, tot += b - t;
    t = b;
  }
  R[0] = (int32_t)nr, R[1] = (int32_t)tot;
}

/* the contract's visible rows (the first rows with score >= thr, at most `rows`; >= keeps the row at thr whether a
 * validator compares in float32 or in double), then the run lists of every box layer. Returns nv. work holds
 * cdiv(H W, 6) + 2 cdiv(W, 6) H bytes of the largest scale. */
static int q8sp_build(const float *score, long ss, const int64_t *ai, long as, int K, int rows, float thr,
                      const q8sp_scale_t *sc, int nsc, uint8_t *work) {
  int nv = 0;
  const int lim = rows < K ? rows : K;
  while (nv < lim && score[nv * ss] >= thr) nv++;
  for (int s = 0; s < nsc; s++) {
    const long H = sc[s].H, W = sc[s].W, tpr = PT2N_CDIV(W, 6), npx = H * W, nt = tpr * H, ntp = PT2N_CDIV(npx, 6);
    uint8_t *m3 = work, *m2 = m3 + ntp, *m1 = m2 + nt;
    memset(work, 0, (size_t)(ntp + 2 * nt));
    for (int j = 0; j < nv; j++) {
      const long a = (long)ai[j * as] - sc[s].a0;
      if (a < 0 || a >= npx) continue;
      m3[a / 6] = 1;
      m2[(a / W) * tpr + (a % W) / 6] = 1;
    }
    for (long t = 0; t < nt; t++) {
      if (!m2[t]) continue;
      const long R = t / tpr, u = t % tpr;
#if defined(Q8SP_POISON) && Q8SP_POISON == 1 /* checks only (research/sparse_check.py): a closure one tile too small */
      for (long r = R - 1; r <= R + 1; r++) {
        if (r < 0 || r >= H) continue;
        for (long v = u; v <= u; v++)
          if (v >= 0 && v < tpr) m1[r * tpr + v] = 1;
      }
#else
      for (long r = R - 1; r <= R + 1; r++) {
        if (r < 0 || r >= H) continue;
        for (long v = u - 1; v <= u + 1; v++)
          if (v >= 0 && v < tpr) m1[r * tpr + v] = 1;
      }
#endif
    }
    q8sp_runs(m1, nt, tpr, sc[s].r1);
    q8sp_runs(m2, nt, tpr, sc[s].r2);
    q8sp_runs(m3, ntp, tpr, sc[s].r3);
  }
  return nv;
}

#endif
