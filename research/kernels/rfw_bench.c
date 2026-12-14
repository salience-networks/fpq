/* RFW experiment (receptive-field row-window grids) on one YOLO26n C3k edge, single thread:
 *   producer model.16.m.0.m.0.cv1 (q8s_n510) -> consumer model.16.m.0.m.0.cv2 (q8s_n514, + residual),
 *   both 3x3 s1 16->16 @80x80, GPTQ weights of the r12u build (blob incbin'd as the network does).
 *
 * A (baseline, q8_kernels.h untouched): producer q8_kxk_body2s with the per-pixel flush (q8_qo_flush); consumer
 *   q8_kxk_body2s, whose phase 1 re-grids each tile's 3 x 8 patch onto the tile step (q8_fill3).
 * B (RFW): producer = the same phase 1 and phase 2 code, but the flush writes one window per (output row r, tile t):
 *   the 8 pixels of columns 6t-1 .. 6t+6 (halo duplicated; columns outside the image are the value 0), 16 codes
 *   each, on the window's own floor-pinned grid D_w = (max(window maxima, 0) - L)/255 (same operations as
 *   q8_qo_flush). Layout wq[(r * 14 + t) * 128 + j * 16 + c], steps ws[r * 14 + t].
 *   Consumer: no fill and no re-grid. For kernel row kh the microkernel reads window (oh - 1 + kh, t) in place
 *   (ks = 1, kc = 48: q8_ukr_6x16 called once per kernel row), giving 3 int32 partials; phase 2 computes
 *   z = fma(A2, D2 sw, fma(A1, D1 sw, fma(A0, D0 sw, b'))), then residual, SiLU, max, rows and the same flush.
 *   A kernel row in the vertical padding is skipped (A = 0, D = 0) and its floor term L sw colsum_kh, folded into
 *   b' by the code generator, is removed (rfw_bpad).
 * Controls: A without the fill (dbg = 1, the bench switch of q8_kxk_fill: interior tiles skip it), and B without the
 *   split (one ukr call over the three windows, one partial, one step: wrong values, same zero-copy reads), so
 *   fill cost = A - A_nofill and split cost = B - B_nosplit.
 *
 *   toolchain\py\Scripts\python.exe -m ziglang cc -O3 -march=native -std=gnu11 -fno-math-errno
 *       -I research/qnative/runtime research/kernels/rfw_bench.c -o <scratch>/rfw_bench.exe
 *   rfw_bench.exe <rfw_data.bin from rfw_prep.py> <dump dir> [reps = 1000] [cpu = 12]
 * Writes <dump dir>/rfw_dump_<k>.bin per image (layout in rfw_check.py) and prints min / median times of the
 * interleaved A/B repetitions on image 0.
 */
#include "pt2n_runtime.h"

#include <stdio.h>

__asm__(".section .rdata,\"dr\"\n.p2align 6\n.globl rfw_wblob\nrfw_wblob:\n.incbin "
        "\"artifacts/qnative/yolo26n_q8gptq_r12u/"
        "yolo26n_q8gptq_r12u.weights.bin\"\n.byte 0\n.text\n");
extern const unsigned char rfw_wblob[];
#define WBL rfw_wblob

#define RFW_W 80
#define RFW_TPR 14 /* tiles per row */
#define RFW_WPX 8  /* pixels per window (5 s + 3) */
#define RFW_WB 128 /* bytes per window */
#define RFW_PMX 96 /* per-row pixel maxima, column + 1 indexing, zero padding */

/* arena (link-time constant addresses, as the network's g_arena) */
#define OFF_XF 0L        /* x: the edge producer's input as fp32 (and the consumer's residual) */
#define OFF_XQ 409600L   /* x codes */
#define OFF_XS 512064L   /* x steps */
#define OFF_Y1F 537664L  /* producer fp32 output (capture runs only, y_store = 1) */
#define OFF_Y1Q 947264L  /* A: producer per-pixel codes */
#define OFF_Y1S 1049728L /* A: per-pixel steps */
#define OFF_W1Q 1075328L /* B: windows */
#define OFF_W1S 1218752L /* B: window steps */
#define OFF_OA 1223232L  /* consumer A fp32 output */
#define OFF_ZAQ 1632832L
#define OFF_ZAS 1735296L
#define OFF_OB 1760896L /* consumer B fp32 output */
#define OFF_ZBQ 2170496L
#define OFF_ZBS 2272960L
#define OFF_ZW 2298560L /* a zero window (no-split control at the image border) */
#define ARENA_BYTES 2298752L
static unsigned char rfw_arena[ARENA_BYTES] __attribute__((aligned(64)));
#define RA rfw_arena

#define F_COMMON                                                                                                    \
  .N = 1, .IH = 80, .IW = 80, .IC = 16, .OH = 80, .OW = 80, .OC = 16, .KH = 3, .KW = 3, .SH = 1, .SW = 1, .PH = 1,  \
  .PW = 1, .res_pre = 0, .acc22 = 1, .qi_pix = 16, .qi_spix = 1, .qi_floor = -0.28f, .qi_nseg = 1, .seg_k0 = {0},  \
  .seg_k1 = {16}, .seg_slot = {0}, .qo_pix = 16, .qo_spix = 1, .act = PT2N_ACT_SILU
#define F_PROD                                                                                                      \
  F_COMMON, .x = (const float *)(RA + OFF_XF), .xn = 102400, .xh = 1280, .xw = 16, .y = (float *)(RA + OFF_Y1F),   \
  .yn = 102400, .yh = 1280, .yw = 16, .w = (const int8_t *)(WBL + 1571968), .sw = (const float *)(WBL + 1574272), \
  .cs = (const float *)(WBL + 1574400), .b = (const float *)(WBL + 1574464), .qi = (const uint8_t *)(RA + OFF_XQ), \
  .qi_step = (const float *)(RA + OFF_XS), .qo = (uint8_t *)(RA + OFF_Y1Q), .qo_step = (float *)(RA + OFF_Y1S),    \
  .qo_floor = -0.28f
#define F_CONS(OOUT, OQ, OS, OQI, OSI)                                                                              \
  F_COMMON, .x = (const float *)(RA + OFF_Y1F), .xn = 102400, .xh = 1280, .xw = 16, .y = (float *)(RA + OOUT),     \
  .yn = 102400, .yh = 1280, .yw = 16, .w = (const int8_t *)(WBL + 1574528), .sw = (const float *)(WBL + 1576832), \
  .cs = (const float *)(WBL + 1576960), .b = (const float *)(WBL + 1577024), .r = (const float *)(RA + OFF_XF),    \
  .rn = 102400, .rh = 1280, .rw = 16, .qi = (const uint8_t *)(RA + OQI), .qi_step = (const float *)(RA + OSI),     \
  .qo = (uint8_t *)(RA + OQ), .qo_step = (float *)(RA + OS), .qo_floor = -0.56f, .y_store = 1

static float rfw_bpad[3][16] __attribute__((aligned(32))); /* b' - L sw colsum_kh: kernel row kh in the padding */
static const float rfw_zero16[16] __attribute__((aligned(32))) = {0};

/* ------------------------------------------------------------------------------------------ B producer */
PT2N_INLINE const float *rfw_rowbase(const q8_conv_t *c, const float *rowbuf, long row) {
  return c->y_store ? c->y + row * c->yh : rowbuf + (row & 1) * (long)c->OW * 16;
}
/* windows [w0, w1) of output row `row`: maxima pm[6t .. 6t + 7] (column + 1 indexing), then the codes of the 8
 * columns 6t - 1 .. 6t + 6 with the operations of q8_qo_flush's 16-channel path (hs = 1); a column outside the
 * image is the value 0, i.e. the code rne(-L / D_w) */
PT2N_INLINE void rfw_wflush(const q8_conv_t *c, const float *rowbuf, const float *pm, long row, int w0, int w1,
                            uint8_t *wq, float *ws) {
  const __m256 L = _mm256_set1_ps(c->qo_floor), nL = _mm256_set1_ps(-c->qo_floor);
  const __m256i perm = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
  const float *rb = rfw_rowbase(c, rowbuf, row);
  _Alignas(32) float mw[8], dd[8], ii[8], oo[8];
  for (int g = w0; g < w1; g += 8) {
    const int ng = PT2N_MIN(8, w1 - g);
    for (int k = 0; k < 8; k++) mw[k] = k < ng ? q8_hmax(_mm256_loadu_ps(pm + 6 * (g + k))) : 0.0f;
    const __m256 rng = _mm256_sub_ps(_mm256_load_ps(mw), L); /* >= -L > 0 */
    const __m256 inv = _mm256_div_ps(_mm256_set1_ps(255.0f), rng);
    _mm256_store_ps(dd, _mm256_mul_ps(rng, _mm256_set1_ps(1.0f / 255.0f)));
    _mm256_store_ps(ii, inv);
    _mm256_store_ps(oo, _mm256_mul_ps(nL, inv));
    for (int k = 0; k < ng; k++) {
      const long t = g + k, c0 = 6 * t - 1;
      ws[row * RFW_TPR + t] = dd[k];
      uint8_t *dst = wq + (row * RFW_TPR + t) * RFW_WB;
      const __m256 is = _mm256_set1_ps(ii[k]), of = _mm256_set1_ps(oo[k]);
      const int inner = c0 >= 0 && c0 + RFW_WPX <= c->OW;
      /* slots the consumer reads: columns up to OW (its right padding column); the last tile of a row needs 4 */
      const int nslot = (int)PT2N_MIN(RFW_WPX, (c->OW - c0 + 2) & ~1);
      for (int j = 0; j < nslot; j += 2) {
        const float *p0 = rb + (c0 + j) * 16, *p1 = p0 + 16;
        if (!inner) {
          p0 = (c0 + j >= 0 && c0 + j < c->OW) ? p0 : rfw_zero16;
          p1 = (c0 + j + 1 >= 0 && c0 + j + 1 < c->OW) ? p1 : rfw_zero16;
        }
        const __m256i v0 = Q8_F2I(_mm256_fmadd_ps(_mm256_loadu_ps(p0), is, of));
        const __m256i v1 = Q8_F2I(_mm256_fmadd_ps(_mm256_loadu_ps(p0 + 8), is, of));
        const __m256i v2 = Q8_F2I(_mm256_fmadd_ps(_mm256_loadu_ps(p1), is, of));
        const __m256i v3 = Q8_F2I(_mm256_fmadd_ps(_mm256_loadu_ps(p1 + 8), is, of));
        _mm256_storeu_si256((__m256i *)(dst + j * 16),
                            _mm256_permutevar8x32_epi32(
                                _mm256_packus_epi16(_mm256_packs_epi32(v0, v1), _mm256_packs_epi32(v2, v3)), perm));
      }
    }
  }
}

/* q8_kxk_body2s (res = 0) with the window flush: phases 1 and 2 are the baseline's code; the fp32 rows go to a
 * two-row ring (or to c->y when y_store) and the pixel maxima to pmx; after each batch the windows whose 8 pixels
 * are all done are flushed. N = 1, OC = 16 (one panel). */
PT2N_INLINE void rfw_prod_body(const q8_conv_t *c, long t0, long t1, const int act, uint8_t *wq, float *ws) {
  const long per_img = c->ntiles, np = c->npanels;
  const int KH = c->KH, ICp = c->ICp;
  const long ks = KH, kc = (long)c->KW * ICp;
  const float *const swp = c->sw, *const bp = c->b;
  _Alignas(64) uint8_t patch[Q8_MAXPATCH];
  _Alignas(32) float rowbuf[2 * RFW_W * 16];
  _Alignas(32) float pmx[2][RFW_PMX];
  _Alignas(64) int32_t abuf[Q8_PW_ABUF * 96];
  const int bt = (int)PT2N_MAX(1, PT2N_MIN(Q8_QCAP / Q8_TW, Q8_PW_ABUF / np)); /* 8 tiles, as the baseline */
  float DTb[Q8_QCAP / Q8_TW];
  float *yrow[Q8_QCAP / Q8_TW][Q8_TW];
  long rowb[Q8_QCAP / Q8_TW], colb[Q8_QCAP / Q8_TW];
  int nts[Q8_QCAP / Q8_TW];
  int wnext[2] = {0, 0};
  memset(pmx, 0, sizeof pmx);
  long n = t0 / per_img, tt = t0 % per_img, cur_row = tt / c->tpr, cur_col = tt % c->tpr;
  for (long t = t0; t < t1;) {
    const int nb = (int)PT2N_MIN(bt, t1 - t);
    for (int bi = 0; bi < nb; bi++) { /* phase 1: the baseline's patch fill and microkernels */
      const long row = cur_row, ow0 = cur_col * Q8_TW;
      const int nt = (int)PT2N_MIN(Q8_TW, c->OW - ow0);
      const long ih0 = row * c->SH - c->PH, iw0 = ow0 * c->SW - c->PW;
      const int pw = (nt - 1) * c->SW + c->KW;
      DTb[bi] = q8_kxk_fill(c, n, ih0, iw0, nt, pw, patch);
      const uint8_t *ind[Q8_TW * 16];
      for (int kh = 0; kh < KH; kh++)
        for (int i = 0; i < Q8_TW; i++)
          ind[kh * Q8_TW + i] = patch + ((long)kh * pw + (i < nt ? i : 0) * c->SW) * ICp;
      for (long pn = 0; pn < np; pn++) {
        __m256i acc[12];
        q8_ukr(c->OC - pn * 16 <= 8, ks, kc, ind, c->w + pn * c->K4 * 64, acc);
        __m256i *dst = (__m256i *)(abuf + ((long)bi * np + pn) * 96);
        for (int j = 0; j < 12; j++) _mm256_store_si256(dst + j, acc[j]);
      }
      float *rb = (float *)rfw_rowbase(c, rowbuf, row);
      for (int i = 0; i < Q8_TW; i++) yrow[bi][i] = i >= nt ? NULL : rb + (ow0 + i) * 16;
      rowb[bi] = row, colb[bi] = cur_col, nts[bi] = nt;
      if (++tt == per_img) tt = 0, n++, cur_row = cur_col = 0;
      else if (++cur_col == c->tpr) cur_col = 0, cur_row++;
    }
    for (int bi = 0; bi < nb; bi++) { /* phase 2: the baseline's epilogue; maxima to pmx */
      const int nt = nts[bi];
      const __m256 d = _mm256_set1_ps(DTb[bi]);
      float *pm = pmx[rowb[bi] & 1] + colb[bi] * Q8_TW + 1;
      for (int i = 0; i < nt; i++) {
        const int32_t *a = abuf + (long)bi * np * 96 + 16 * i;
        float *yr = yrow[bi][i];
        __m256 mx = _mm256_setzero_ps();
        for (long pn = 0; pn < np; pn++, a += 96) {
          const int half = c->OC - pn * 16 <= 8, nr = (int)PT2N_MIN(16, c->OC - pn * 16);
          const __m256 us0 = _mm256_mul_ps(d, _mm256_loadu_ps(swp + pn * 16));
          const __m256 us1 = _mm256_mul_ps(d, _mm256_loadu_ps(swp + pn * 16 + 8));
          __m256 v0 = _mm256_fmadd_ps(q8_i2f(_mm256_load_si256((const __m256i *)a), act), us0,
                                      _mm256_loadu_ps(bp + pn * 16));
          __m256 v1 = _mm256_fmadd_ps(q8_i2f(_mm256_load_si256((const __m256i *)(a + 8)), act), us1,
                                      _mm256_loadu_ps(bp + pn * 16 + 8));
          v0 = q8_act_ps(v0, act);
          if (half) {
            v1 = _mm256_setzero_ps();
            mx = _mm256_max_ps(mx, v0);
          } else {
            v1 = q8_act_ps(v1, act);
            mx = _mm256_max_ps(mx, _mm256_max_ps(v0, v1));
          }
          pt2n_store16(yr + pn * 16, v0, v1, nr);
        }
        pm[i] = q8_hmax(mx);
      }
    }
    for (int bi = 0; bi < nb; bi++) { /* flush the complete windows of each row the batch touched */
      const long row = rowb[bi];
      if (bi + 1 < nb && rowb[bi + 1] == row) continue;
      const int dn = (int)colb[bi] + 1, bound = dn >= c->tpr ? (int)c->tpr : dn - 1;
      int *wn = &wnext[row & 1];
      if (*wn < bound) {
        rfw_wflush(c, rowbuf, pmx[row & 1], row, *wn, bound, wq, ws);
        *wn = bound;
      }
      if (dn >= c->tpr) *wn = 0;
    }
    t += nb;
  }
}

/* ------------------------------------------------------------------------------------------ B consumer */
PT2N_INLINE void rfw_cons_body(const q8_conv_t *c, long t0, long t1, const int act, const int res,
                               const uint8_t *wq, const float *ws, const int nosplit) {
  const long per_img = c->ntiles;
  const int res_pre = c->res_pre;
  const float *const swp = c->sw, *const bp = c->b;
  _Alignas(32) float ybuf[Q8_TW * Q8_MAXOC];
  _Alignas(64) int32_t abuf[(Q8_QCAP / Q8_TW) * 3 * 96]; /* [tile][kernel row][12 x 8] */
  _Alignas(32) float qmx[Q8_QCAP + 8];
  long qpix[Q8_QCAP];
  float *qrow[Q8_QCAP];
  const int bt = Q8_QCAP / Q8_TW; /* 8 tiles, as the baseline (one panel) */
  float D3[Q8_QCAP / Q8_TW][3];
  int padk[Q8_QCAP / Q8_TW];
  float *yrow[Q8_QCAP / Q8_TW][Q8_TW];
  const float *rrow[Q8_QCAP / Q8_TW][Q8_TW];
  long pix0s[Q8_QCAP / Q8_TW];
  int nts[Q8_QCAP / Q8_TW];
  int qn = 0;
  for (int i = 0; i < Q8_QCAP + 8; i += 8) _mm256_store_ps(qmx + i, _mm256_setzero_ps());
  long n = t0 / per_img, tt = t0 % per_img, cur_row = tt / c->tpr, cur_col = tt % c->tpr;
  for (long t = t0; t < t1;) {
    const int nb = (int)PT2N_MIN(bt, t1 - t);
    int qb = qn;
    for (int bi = 0; bi < nb; bi++) { /* phase 1: windows read in place, no fill */
      const long row = cur_row, tc = cur_col, ow0 = tc * Q8_TW;
      const int nt = (int)PT2N_MIN(Q8_TW, c->OW - ow0);
      int pk = -1;
      if (!nosplit) {
        Q8_NOUNROLL
        for (int kh = 0; kh < 3; kh++) {
          const long ih = row - 1 + kh;
          __m256i *dst = (__m256i *)(abuf + ((long)bi * 3 + kh) * 96);
          if (ih < 0 || ih >= c->IH) {
            pk = kh;
            D3[bi][kh] = 0.0f;
            for (int j = 0; j < 12; j++) _mm256_store_si256(dst + j, _mm256_setzero_si256());
            continue;
          }
          const uint8_t *base = wq + (ih * RFW_TPR + tc) * RFW_WB;
          const uint8_t *ind[Q8_TW];
          for (int i = 0; i < Q8_TW; i++) ind[i] = base + (i < nt ? i : 0) * 16;
          __m256i acc[12];
          q8_ukr_6x16(1, 48, ind, c->w + kh * 768, acc);
          for (int j = 0; j < 12; j++) _mm256_store_si256(dst + j, acc[j]);
          D3[bi][kh] = ws[ih * RFW_TPR + tc];
        }
      } else { /* control: one call over the three windows, one partial (not exact) */
        const uint8_t *ind[3 * Q8_TW];
        float dm = 0.0f;
        for (int kh = 0; kh < 3; kh++) {
          const long ih = row - 1 + kh;
          const int ok = ih >= 0 && ih < c->IH;
          const uint8_t *base = ok ? wq + (ih * RFW_TPR + tc) * RFW_WB : (const uint8_t *)(RA + OFF_ZW);
          for (int i = 0; i < Q8_TW; i++) ind[kh * Q8_TW + i] = base + (i < nt ? i : 0) * 16;
          if (ok) dm = PT2N_MAX(dm, ws[ih * RFW_TPR + tc]);
        }
        __m256i acc[12];
        q8_ukr_6x16(3, 48, ind, c->w, acc);
        __m256i *dst = (__m256i *)(abuf + (long)bi * 3 * 96);
        for (int j = 0; j < 12; j++) _mm256_store_si256(dst + j, acc[j]);
        D3[bi][0] = dm;
      }
      padk[bi] = pk;
      float *yb = c->y + n * c->yn;
      const float *rb = res ? c->r + n * c->rn : NULL;
      for (int i = 0; i < Q8_TW; i++) {
        const long owi = ow0 + (i < nt ? i : 0);
        yrow[bi][i] = i >= nt ? NULL : (c->y_store ? yb + row * c->yh + owi * c->yw : ybuf + (long)(qb + i) * 16);
        rrow[bi][i] = (res && i < nt) ? rb + (row >> c->rup) * c->rh + (owi >> c->rup) * c->rw : NULL;
      }
      pix0s[bi] = (n * c->OH + row) * c->OW + ow0;
      nts[bi] = nt;
      qb += nt;
      if (++tt == per_img) tt = 0, n++, cur_row = cur_col = 0;
      else if (++cur_col == c->tpr) cur_col = 0, cur_row++;
    }
    for (int bi = 0; bi < nb; bi++) { /* phase 2: z = fma(A2, D2 sw, fma(A1, D1 sw, fma(A0, D0 sw, b'))) */
      const int nt = nts[bi];
      const float *bsel = padk[bi] < 0 ? bp : rfw_bpad[padk[bi]];
      const __m256 sw0 = _mm256_loadu_ps(swp), sw1 = _mm256_loadu_ps(swp + 8);
      const __m256 b0 = _mm256_loadu_ps(bsel), b1 = _mm256_loadu_ps(bsel + 8);
      const __m256 d0 = _mm256_set1_ps(D3[bi][0]), d1 = _mm256_set1_ps(D3[bi][1]), d2 = _mm256_set1_ps(D3[bi][2]);
      const __m256 u00 = _mm256_mul_ps(d0, sw0), u01 = _mm256_mul_ps(d0, sw1); /* D_kh sw, per tile */
      const __m256 u10 = _mm256_mul_ps(d1, sw0), u11 = _mm256_mul_ps(d1, sw1);
      const __m256 u20 = _mm256_mul_ps(d2, sw0), u21 = _mm256_mul_ps(d2, sw1);
      for (int i = 0; i < nt; i++) {
        const int32_t *a = abuf + (long)bi * 3 * 96 + 16 * i;
        float *yr = yrow[bi][i];
        __m256 v0 = _mm256_fmadd_ps(q8_i2f(_mm256_load_si256((const __m256i *)a), act), u00, b0);
        __m256 v1 = _mm256_fmadd_ps(q8_i2f(_mm256_load_si256((const __m256i *)(a + 8)), act), u01, b1);
        if (!nosplit) {
          v0 = _mm256_fmadd_ps(q8_i2f(_mm256_load_si256((const __m256i *)(a + 96)), act), u10, v0);
          v1 = _mm256_fmadd_ps(q8_i2f(_mm256_load_si256((const __m256i *)(a + 104)), act), u11, v1);
          v0 = _mm256_fmadd_ps(q8_i2f(_mm256_load_si256((const __m256i *)(a + 192)), act), u20, v0);
          v1 = _mm256_fmadd_ps(q8_i2f(_mm256_load_si256((const __m256i *)(a + 200)), act), u21, v1);
        }
        __m256 r0 = _mm256_setzero_ps(), r1 = _mm256_setzero_ps();
        if (res) {
          pt2n_load16(rrow[bi][i], &r0, &r1, 16);
          if (res_pre) {
            v0 = _mm256_add_ps(v0, r0);
            v1 = _mm256_add_ps(v1, r1);
          }
        }
        v0 = q8_act_ps(v0, act);
        if (res && !res_pre) v0 = _mm256_add_ps(v0, r0);
        v1 = q8_act_ps(v1, act);
        if (res && !res_pre) v1 = _mm256_add_ps(v1, r1);
        const __m256 mx = _mm256_max_ps(_mm256_setzero_ps(), _mm256_max_ps(v0, v1));
        pt2n_store16(yr, v0, v1, 16);
        qmx[qn + i] = q8_hmax(mx);
        qpix[qn + i] = pix0s[bi] + i;
        qrow[qn + i] = yr;
      }
      qn += nt;
    }
    q8_qo_flush(c, qmx, qpix, qrow, qn, 0);
    qn = 0;
    t += nb;
  }
}

/* ------------------------------------------------------------------------------------------ layer tasks */
/* each a compile-time constant layer, as Q8_SPEC_TASK; single task over all 1120 tiles (1 thread) */
#define RFW_TASK(name, BODYCALL, ...)                                                                               \
  __attribute__((noinline)) static void name(void) {                                                               \
    q8_conv_t s = {__VA_ARGS__};                                                                                     \
    q8_conv_derive(&s);                                                                                              \
    const q8_conv_t *c = &s;                                                                                         \
    BODYCALL;                                                                                                        \
  }
RFW_TASK(a_prod_t, q8_kxk_body2s(c, 0, c->ntiles, q8_conv_actflags(c), 0), F_PROD, .y_store = 0)
RFW_TASK(a_prod_c, q8_kxk_body2s(c, 0, c->ntiles, q8_conv_actflags(c), 0), F_PROD, .y_store = 1)
RFW_TASK(b_prod_t, rfw_prod_body(c, 0, c->ntiles, q8_conv_actflags(c), RA + OFF_W1Q, (float *)(RA + OFF_W1S)),
         F_PROD, .y_store = 0)
RFW_TASK(b_prod_c, rfw_prod_body(c, 0, c->ntiles, q8_conv_actflags(c), RA + OFF_W1Q, (float *)(RA + OFF_W1S)),
         F_PROD, .y_store = 1)
RFW_TASK(a_cons_t, q8_kxk_body2s(c, 0, c->ntiles, q8_conv_actflags(c), 1),
         F_CONS(OFF_OA, OFF_ZAQ, OFF_ZAS, OFF_Y1Q, OFF_Y1S))
RFW_TASK(a_cons_n, q8_kxk_body2s(c, 0, c->ntiles, PT2N_ACT_NONE, 1), F_CONS(OFF_OA, OFF_ZAQ, OFF_ZAS, OFF_Y1Q, OFF_Y1S))
RFW_TASK(a_cons_nf, q8_kxk_body2s(c, 0, c->ntiles, PT2N_ACT_SILU, 1),
         F_CONS(OFF_OA, OFF_ZAQ, OFF_ZAS, OFF_Y1Q, OFF_Y1S), .dbg = 1)
RFW_TASK(b_cons_t,
         rfw_cons_body(c, 0, c->ntiles, q8_conv_actflags(c), 1, RA + OFF_W1Q, (const float *)(RA + OFF_W1S), 0),
         F_CONS(OFF_OB, OFF_ZBQ, OFF_ZBS, OFF_W1Q, OFF_W1S))
RFW_TASK(b_cons_n, rfw_cons_body(c, 0, c->ntiles, PT2N_ACT_NONE, 1, RA + OFF_W1Q, (const float *)(RA + OFF_W1S), 0),
         F_CONS(OFF_OB, OFF_ZBQ, OFF_ZBS, OFF_W1Q, OFF_W1S))
RFW_TASK(b_cons_ns,
         rfw_cons_body(c, 0, c->ntiles, q8_conv_actflags(c), 1, RA + OFF_W1Q, (const float *)(RA + OFF_W1S), 1),
         F_CONS(OFF_OB, OFF_ZBQ, OFF_ZBS, OFF_W1Q, OFF_W1S))

/* x -> the per-pixel codes the network's model.16.m.0.cv1 writes (same max and q8_qo_flush) */
static void quant_input(void) {
  q8_conv_t cq = {.OC = 16, .qo = RA + OFF_XQ, .qo_pix = 16, .qo_step = (float *)(RA + OFF_XS), .qo_spix = 1,
                  .qo_floor = -0.28f};
  const float *x = (const float *)(RA + OFF_XF);
  _Alignas(32) float qmx[Q8_QCAP + 8];
  long qpix[Q8_QCAP];
  float *qrow[Q8_QCAP];
  for (long p0 = 0; p0 < 6400; p0 += Q8_QCAP) {
    const int qn = (int)PT2N_MIN(Q8_QCAP, 6400 - p0);
    for (int i = 0; i < Q8_QCAP + 8; i++) qmx[i] = 0.0f;
    for (int i = 0; i < qn; i++) {
      const float *r = x + (p0 + i) * 16;
      qmx[i] = q8_hmax(_mm256_max_ps(_mm256_setzero_ps(), _mm256_max_ps(_mm256_loadu_ps(r), _mm256_loadu_ps(r + 8))));
      qpix[i] = p0 + i;
      qrow[i] = (float *)r;
    }
    q8_qo_flush(&cq, qmx, qpix, qrow, qn, 0);
  }
}

static void init_bpad(void) {
  const int8_t *w = (const int8_t *)(WBL + 1574528);
  const float *sw = (const float *)(WBL + 1576832), *b = (const float *)(WBL + 1577024);
  for (int kh = 0; kh < 3; kh++)
    for (int o = 0; o < 16; o++) {
      int cs = 0;
      for (int k = kh * 48; k < kh * 48 + 48; k++) cs += w[(k / 4) * 64 + o * 4 + k % 4];
      volatile float cst = (-0.28f * sw[o]) * (float)cs; /* separate rounding, no contraction */
      rfw_bpad[kh][o] = b[o] - cst;
    }
}

static void dump(FILE *f, long off, size_t bytes) { fwrite(RA + off, 1, bytes, f); }

static int cmp_u64(const void *a, const void *b) {
  const unsigned long long x = *(const unsigned long long *)a, y = *(const unsigned long long *)b;
  return x < y ? -1 : x > y;
}

int main(int argc, char **argv) {
  if (argc < 3) {
    fprintf(stderr, "usage: %s rfw_data.bin dump_dir [reps] [cpu]\n", argv[0]);
    return 1;
  }
  const int reps = argc > 3 ? atoi(argv[3]) : 1000, cpu = argc > 4 ? atoi(argv[4]) : 12;
  SetThreadAffinityMask(GetCurrentThread(), 1ull << cpu);
  FILE *fd = fopen(argv[1], "rb");
  if (!fd) return fprintf(stderr, "cannot open %s\n", argv[1]), 1;
  int hdr[4];
  if (fread(hdr, 4, 4, fd) != 4 || hdr[1] != 80 || hdr[2] != 80 || hdr[3] != 16) return fprintf(stderr, "bad data\n"), 1;
  const int nimg = hdr[0];
  float *xs = (float *)malloc(sizeof(float) * 102400 * nimg);
  if (fread(xs, sizeof(float), 102400L * nimg, fd) != 102400UL * nimg) return fprintf(stderr, "short data\n"), 1;
  fclose(fd);
  init_bpad();
  static uint8_t keepq[143360];
  static float keeps[6400];
  for (int k = 0; k < nimg; k++) { /* correctness runs and dumps */
    memcpy(RA + OFF_XF, xs + 102400L * k, 409600);
    quant_input();
    char path[1024];
    snprintf(path, sizeof path, "%s/rfw_dump_%d.bin", argv[2], k);
    FILE *f = fopen(path, "wb");
    if (!f) return fprintf(stderr, "cannot write %s\n", path), 1;
    dump(f, OFF_XQ, 102400), dump(f, OFF_XS, 25600);
    a_prod_c(); /* A producer, rows captured */
    dump(f, OFF_Y1F, 409600), dump(f, OFF_Y1Q, 102400), dump(f, OFF_Y1S, 25600);
    memcpy(keepq, RA + OFF_Y1Q, 102400), memcpy(keeps, RA + OFF_Y1S, 25600);
    a_prod_t(); /* the timed configuration (no fp32 rows) writes the same codes */
    const int a_same = !memcmp(keepq, RA + OFF_Y1Q, 102400) && !memcmp(keeps, RA + OFF_Y1S, 25600);
    b_prod_c();
    dump(f, OFF_Y1F, 409600), dump(f, OFF_W1Q, 143360), dump(f, OFF_W1S, 4480);
    memcpy(keepq, RA + OFF_W1Q, 143360), memcpy(keeps, RA + OFF_W1S, 4480);
    b_prod_t();
    const int b_same = !memcmp(keepq, RA + OFF_W1Q, 143360) && !memcmp(keeps, RA + OFF_W1S, 4480);
    a_cons_n(), dump(f, OFF_OA, 409600);
    b_cons_n(), dump(f, OFF_OB, 409600);
    a_cons_t(), dump(f, OFF_OA, 409600), dump(f, OFF_ZAQ, 102400), dump(f, OFF_ZAS, 25600);
    b_cons_t(), dump(f, OFF_OB, 409600), dump(f, OFF_ZBQ, 102400), dump(f, OFF_ZBS, 25600);
    fwrite(rfw_bpad, sizeof(float), 48, f);
    fclose(f);
    printf("image %d: timed producers write the same codes as the capture runs: A %s, B %s\n", k,
           a_same ? "yes" : "NO", b_same ? "yes" : "NO");
  }
  /* timing on image 0: interleaved, alternating order */
  memcpy(RA + OFF_XF, xs, 409600);
  quant_input();
  a_prod_t(), b_prod_t();
  typedef void (*fn_t)(void);
  fn_t fns[6] = {a_prod_t, b_prod_t, a_cons_t, b_cons_t, a_cons_nf, b_cons_ns};
  const char *names[6] = {"A producer (per-pixel flush)", "B producer (window flush)", "A consumer (q8_fill3 re-grid)",
                          "B consumer (RFW, 3 ukr calls)", "A consumer without the fill", "B consumer without the split"};
  const unsigned long long c0 = __rdtsc();
  LARGE_INTEGER qf, qa, qb;
  QueryPerformanceFrequency(&qf);
  QueryPerformanceCounter(&qa);
  do QueryPerformanceCounter(&qb); while ((double)(qb.QuadPart - qa.QuadPart) / qf.QuadPart < 0.05);
  const double tsc_ghz = (double)(__rdtsc() - c0) / ((double)(qb.QuadPart - qa.QuadPart) / qf.QuadPart) / 1e9;
  for (int w = 0; w < 30; w++)
    for (int v = 0; v < 6; v++) fns[v]();
  unsigned long long *cyc = (unsigned long long *)malloc(sizeof(unsigned long long) * 6 * reps);
  for (int r = 0; r < reps; r++)
    for (int q = 0; q < 6; q++) {
      const int v = (r & 1) ? 5 - q : q;
      const unsigned long long t0 = __rdtsc();
      fns[v]();
      cyc[(long)v * reps + r] = __rdtsc() - t0;
    }
  double mn[6], md[6];
  printf("\n%d interleaved repetitions on CPU %d (TSC %.3f GHz), image 0; microseconds\n", reps, cpu, tsc_ghz);
  for (int v = 0; v < 6; v++) {
    qsort(cyc + (long)v * reps, reps, sizeof(unsigned long long), cmp_u64);
    mn[v] = cyc[(long)v * reps] / tsc_ghz / 1e3;
    md[v] = cyc[(long)v * reps + reps / 2] / tsc_ghz / 1e3;
    printf("  %-32s min %7.2f  median %7.2f\n", names[v], mn[v], md[v]);
  }
  printf("\n  pair A (producer + consumer)    min %7.2f  median %7.2f\n", mn[0] + mn[2], md[0] + md[2]);
  printf("  pair B                          min %7.2f  median %7.2f\n", mn[1] + mn[3], md[1] + md[3]);
  printf("  pair saving B vs A              min %7.2f  median %7.2f\n", mn[0] + mn[2] - mn[1] - mn[3],
         md[0] + md[2] - md[1] - md[3]);
  printf("  fill cost   = A cons - A cons without fill   min %6.2f  median %6.2f\n", mn[2] - mn[4], md[2] - md[4]);
  printf("  split cost  = B cons - B cons without split  min %6.2f  median %6.2f\n", mn[3] - mn[5], md[3] - md[5]);
  printf("  split / fill (medians) %.2f\n", (md[3] - md[5]) / (md[2] - md[4]));
  return 0;
}
