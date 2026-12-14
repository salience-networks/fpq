/* Carry-sparse nested F(2,2) Winograd ("difference-domain", exact) for FPQ's 3 x 3 stride-2 / stride-1 int8 convs on
 * AVX-VNNI, against the direct kernel (q8_ukr_6x16), on the same real codes and the same 2-row tile grid.
 *
 *   toolchain\py\Scripts\python.exe -m ziglang cc -O3 -march=native -std=gnu11 -fno-math-errno
 *       -I research/qnative/runtime research/kernels/wcs_bench.c -o wcs_bench.exe
 *   wcs_bench.exe [-r reps=60] [-c cpu=11] [-s sort=3] [-g groups per weight pass; default auto: 1, or 4 when the
 *                 transformed weights 25 C OC exceed 1.5 MB] [-f MB: cold mode, sweep MB before every timed run and
 *                 re-read the layer input; -f 96 evicts L3, -f 4 only L2] [-o patch offset] wcs_<layer>_<image>.bin ...
 *   (files from research/kernels/wcs_dump.py; single thread, pinned to the given CPU; network estimate from the
 *   measured speedups: research/kernels/wcs_net_est.py)
 *   Stride 1 uses the same 9 classes with adjacent-pixel differences (tile = 2 x 6 outputs, 4 x 8 patch). Timed
 *   winograd configurations: residual pieces P (8-channel, paired) or I (16-channel, inline in K order) x carries
 *   B (row buckets in registers) or L (entry lists); the best is reported. The q8 kernels come from the round-12
 *   header snapshot research/kernels/wcs_q8_kernels_r12.h. The patch notes below describe stride 2.
 *
 * Grid (both sides): one tile = 2 output rows x 6 output columns; D_T = max producer step over its 5 x 13 receptive
 * field; codes re-gridded U' = (U M + 2^14) >> 15, M = min(2^15 - 1, rne(2^15 D / D_T)) (q8_rg_row); padding code
 * rne(-L / D_T). Both sides fill the same 5 x 13 patch per tile with the same function (wcs_fill).
 *   direct:   per 16-channel panel, two q8_ukr_6x16 calls per tile (one per output row, K = 9 IC).
 *   winograd: per 2 x 2 output block, 25 transformed values per input channel (16 neighbour differences fed as
 *             (t + 128) mod 256, 9 raw codes) in 9 accumulator classes grouped by the outputs they feed; per group
 *             of 6 blocks (2 tiles) and panel: 9 class GEMMs (K = 4, 2 or 1 x IC; rolled VNNI loops), residual VNNIs
 *             for transformed weights outside s8 (static lists; default layout: 8-channel pieces of the two halves
 *             of a panel paired into one 12-VNNI step), the carries 256 h G of the differences outside [-128, 127]
 *             (transform masks -> per output-row buckets -> int16 row sums in registers), the static -128 sum G
 *             bias, the output transform (y00 = A00 + S01 + S10 + S11, ...).
 * Both store the int32 sums (no epilogue) to out[OH][OWp][OC] and are compared with a scalar reference (any
 * difference = kill). -s permutes input and output channels (a free compile-time relabelling: producer rows and
 * consumer columns): 1 sorts both by transformed-weight overflow counts, 2 also alternates the sorted output
 * channels between the halves of each panel, 3 (default) instead picks per panel the half split that minimizes the
 * paired residual steps; all paths run on the permuted layer. Timing: interleaved repetitions of all variants, TSC
 * min and median; then an rdtsc-instrumented pass for the cost split (the instrumentation inflates small phases).
 */
/* q8 kernels from the round-12 snapshot research/kernels/wcs_q8_kernels_r12.h (the live header is being edited by
 * another session): keep pt2n_runtime.h from pulling in research/qnative/runtime/q8_kernels.h */
#define Q8_KERNELS_H
#include "pt2n_runtime.h"
#undef Q8_KERNELS_H
#include "wcs_q8_kernels_r12.h"

#include <stdio.h>

#define WCS_PR 5  /* largest patch: 2 output rows x 6 output columns at stride 2 (stride 1: 4 x 8) */
#define WCS_PW 13
#define WCS_MAXGB 8 /* groups per weight pass (-g) */
#define NCLS 9
#define NDIFF 16
#define NWORD 20 /* per (block, 32-channel chunk): 16 carry masks (h != 0) + 4 masks (|h| = 2) of the mixed slots */
#define MAXPN 64
#define WCS_NORES 1
#define WCS_NOCARRY 2
#define WCS_NOFILL 4
#define WCS_PAIRED 8 /* residual pieces at 8-channel granularity, the two halves paired into one step */
#define WCS_OLDCARRY 16 /* carries as +/- entry lists applied to the int16 rows in memory (else row buckets) */
#define WCS_XONLY 32 /* fill + transform only (timing) */
#define WCS_INLINE 64 /* residual steps at 16 channels, right after their main K4 step (one broadcast per row) */

/* classes: A00 A01 A10 A11 (one output each), S01 S10 S12 S21 (two outputs), S11 (all four).
 * Slot weights as tap masks (tap = kh * 3 + kw); slot activations (block columns cb..cb+4 of the 5-row patch):
 *   e[r][s] = P(2r, cb+2s), x[r][j] = P(2r, cb+1+2j), z[i][s] = P(1+2i, cb+2s), o[i][j] = P(1+2i, cb+1+2j)
 *   A00: (e00-e01-e10+e11) w00 | (x00-x10) w01 | (z00-z01) w10 | o00 w11
 *   A01: (e02-e01-e12+e11) w02 | (x01-x11) w01 | (z02-z01) w12 | o01 w11
 *   A10: (e20-e21-e10+e11) w20 | (x20-x10) w21 | (z10-z11) w10 | o10 w11
 *   A11: (e22-e21-e12+e11) w22 | (x21-x11) w21 | (z12-z11) w12 | o11 w11
 *   S01: (e01-e11)(w00+w02) | z01 (w10+w12)     S10: (e10-e11)(w00+w20) | x10 (w01+w21)
 *   S12: (e12-e11)(w02+w22) | x11 (w01+w21)     S21: (e21-e11)(w20+w22) | z11 (w10+w12)
 *   S11: e11 (w00+w02+w20+w22)
 *   y00 = A00+S01+S10+S11, y01 = A01+S01+S12+S11, y10 = A10+S10+S21+S11, y11 = A11+S12+S21+S11 */
static const int ncl_slots[NCLS] = {4, 4, 4, 4, 2, 2, 2, 2, 1};
static const int cl_off[NCLS] = {0, 4, 8, 12, 16, 18, 20, 22, 24}; /* first slot of each class in a block's 25 */
#define TP(k) (1 << (k))
static const int cl_taps2[NCLS][4] = {{TP(0), TP(1), TP(3), TP(4)},     {TP(2), TP(1), TP(5), TP(4)},
                                     {TP(6), TP(7), TP(3), TP(4)},     {TP(8), TP(7), TP(5), TP(4)},
                                     {TP(0) | TP(2), TP(3) | TP(5)},   {TP(0) | TP(6), TP(1) | TP(7)},
                                     {TP(2) | TP(8), TP(1) | TP(7)},   {TP(6) | TP(8), TP(3) | TP(5)},
                                     {TP(0) | TP(2) | TP(6) | TP(8)}};
#undef TP
static int cl_taps[NCLS][4]; /* the file's table: cl_taps2 (stride 2) or its remap (stride 1) */
/* stride 1 uses the same classes with the 1-D roles  y0 = w0 (x0 - x1) + w2 x2 + (w0 + w1) x1,
 * y1 = (w0 + w1) x1 + w1 (x2 - x1) + w2 x3: patch positions map 0,1,2,3,4 -> 0,2,1,3,2 and taps 0,1,2 -> 0,2,1 */
static void wcs_set_taps(int S) {
  static const int pt[3] = {0, 2, 1};
  for (int X = 0; X < NCLS; X++)
    for (int sl = 0; sl < 4; sl++) {
      int m = 0;
      for (int t = 0; t < 9; t++)
        if (cl_taps2[X][sl] >> t & 1) m |= 1 << (S == 2 ? t : 3 * pt[t / 3] + pt[t % 3]);
      cl_taps[X][sl] = m;
    }
}
static const int cl_diff[NCLS][4] = {{1, 1, 1, 0}, {1, 1, 1, 0}, {1, 1, 1, 0}, {1, 1, 1, 0}, {1, 0},
                                     {1, 0},       {1, 0},       {1, 0},       {0}};
/* difference index k (0..15) -> class, slot: k < 12: class k / 3, slot k % 3 (slot 0 = 2-D mixed); k >= 12: S class */
static const int k_cls[NDIFF] = {0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 5, 6, 7};
static const int k_slot[NDIFF] = {0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 0, 0, 0};
static const int pos_cls[4][4] = {{0, 4, 5, 8}, {1, 4, 6, 8}, {2, 5, 7, 8}, {3, 6, 7, 8}}; /* y00 y01 y10 y11 */

typedef struct {
  int32_t acc, g; /* int32 offsets: accumulator row (class * 6 + block) * OC, signed G256 row */
} wcs_ent;

struct wcs_wd {
  const uint8_t *op; /* operand bytes of the word's 32 lanes */
  int32_t gb2;       /* 2 x G16 offset of lane 0 */
  int32_t sidx;      /* sign word index */
  uint32_t mix;      /* all ones for the mixed slots */
  int16_t r0, r1, d1, pad; /* carry rows fed; d1 = rows - 1 */
};

typedef struct {
  int H, W, C, OC, OH, OW, TPR, NRP, OWp, NCH, npn;
  int S, PR, PW, GB; /* stride, patch rows and columns, groups per weight pass */
  long ntiles, ngroups;
  float L;
  const uint8_t *U; /* [H][W][C] */
  const float *D;   /* [H][W] */
  const int8_t *Wt; /* [OC][C][9] */
  /* direct */
  int8_t *wd; /* [npn][9C/4][16][4] */
  long K4d;
  /* winograd */
  int KX[NCLS];
  int nstep[NCLS][MAXPN];   /* K4 steps per (class, panel): KX / 4 main steps, then the residual steps */
  int32_t *ko[NCLS][MAXPN]; /* activation byte offset of each step */
  int8_t *wx[NCLS][MAXPN];  /* weights of each step, [16 OC][4]: main = clamped to s8, residual = s8 pieces */
  int nstep2[NCLS][MAXPN];  /* paired variant: main steps, then residual steps of two 8-channel pieces */
  int32_t *ko2[NCLS][MAXPN]; /* activation byte offsets (half 0, half 1) of each paired step */
  int8_t *wx2[NCLS][MAXPN];  /* weights of each paired step, [16 OC][4] (OC 0..7 from the first offset) */
  long nres_pair;            /* paired residual steps over all (class, panel) */
  int nstep3[NCLS][MAXPN];   /* inline layout: main steps with their 16-channel residual steps right after them */
  int32_t *ko3[NCLS][MAXPN];
  int8_t *wx3[NCLS][MAXPN];
  long nres_tot, nres8;     /* residual steps (16 channels) over all (class, panel); 8-channel groups for comparison */
  int ngm, k_gm[NDIFF], gm_mask[NDIFF];
  int16_t *G16;   /* [ngm][C][OC]: full transformed weight of each difference-slot matrix (|G| <= 254) */
  int32_t *obias; /* [4][OC]: -128 x sum of the difference slots' full weights, per output position */
  int32_t *w_g, *w_s;
  int32_t (*w_pos)[2];  /* per carry word: the 1 or 2 output positions (0..3 = y00 y01 y10 y11) its class feeds */
  int32_t *w_npos;
  uint32_t *w_mix;      /* per carry word: all ones for the mixed slots (sign from the sign word), else 0 */
  const uint8_t **w_op; /* per carry word: operand bytes of its 32 lanes (1-D slots: h = -1 iff operand >= 128) */
  /* scratch */
  uint8_t *patch, *blk, *cls[NCLS]; /* blk: [6 blocks][25 slots][C]; cls[X] = blk + cl_off[X] C (block stride 25 C) */
  uint32_t *cw, *sw; /* carry words [NCH][NWORD][6 blocks], sign words [NCH][16][6] (mixed slots only) */
  uint16_t *wl;      /* nonzero carry words of the group */
  wcs_ent *pl, *nl;  /* carry entries of the group, h = +1 and h = -1 */
  int16_t *c16;      /* [6 blocks][4 output positions][OC] carry sums of the group (sum of h G, pair layout) */
  long *nslow;       /* groups that needed the int32 fallback */
  int c16cap;        /* largest entry count per carry row that cannot overflow int16: 32767 / max |G| */
  int32_t *bk;       /* carry row buckets [24][bkcap]: entries 2 x (G16 offset) + (h < 0) */
  int32_t *bn;       /* entries per bucket */
  int bkcap;
  int32_t *w_r0, *w_r1; /* per carry word: the carry rows (block * 4 + output position) it feeds */
  struct wcs_wd *wd2;    /* per carry word: everything the decode needs, one 32-byte record */
  int32_t *accp;     /* [GB][9 classes][6 blocks][16] class accumulators of one panel */
  int32_t *c32;      /* [GB][24][OC] int32 carry rows of groups that took the fallback */
} wcs_t;

static uint8_t nzlut[256][8]; /* positions of the set bits of a byte, ascending */

static int g_poff = 0; /* patch buffer offset in bytes (-o) */
static void *amalloc(size_t n) {
  uint8_t *p = (uint8_t *)malloc(n + 128);
  if (!p) {
    fprintf(stderr, "out of memory\n");
    exit(1);
  }
  memset(p, 0, n + 128);
  return (void *)(((uintptr_t)p + 63) & ~(uintptr_t)63);
}

/* ------------------------------------------------------------------------------------------ patch fill (shared) */
PT2N_INLINE void wcs_rg_pix(const uint8_t *src, uint8_t *dst, int C, __m256i m) {
  for (int ch = 0; ch < C; ch += 32)
    _mm256_storeu_si256((__m256i *)(dst + ch), q8_rg32(_mm256_loadu_si256((const __m256i *)(src + ch)), m, m));
}

static void wcs_fill(const wcs_t *x, int rp, int t, uint8_t *patch) {
  const int C = x->C, H = x->H, W = x->W, PR = x->PR, PW = x->PW;
  const int ih0 = 2 * x->S * rp - 1, iw0 = 6 * x->S * t - 1;
  const __m256i lane = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
  __m256 s0[WCS_PR], s1[WCS_PR];
  const int inter = ih0 >= 0 && ih0 + PR <= H && iw0 >= 0 && iw0 + PW <= W;
  if (inter) {
    const __m256i mh = _mm256_cmpgt_epi32(_mm256_set1_epi32(PW - 8), lane);
    for (int r = 0; r < PR; r++) {
      const float *sb = x->D + (long)(ih0 + r) * W + iw0;
      s0[r] = _mm256_loadu_ps(sb);
      s1[r] = _mm256_maskload_ps(sb + 8, mh);
    }
  } else {
    _Alignas(32) float st[WCS_PR][16];
    for (int r = 0; r < PR; r++) {
      const int ih = ih0 + r;
      for (int j = 0; j < 16; j++) {
        const int iw = iw0 + j;
        st[r][j] = (ih >= 0 && ih < H && j < PW && iw >= 0 && iw < W) ? x->D[(long)ih * W + iw] : 0.0f;
      }
      s0[r] = _mm256_load_ps(st[r]);
      s1[r] = _mm256_load_ps(st[r] + 8);
    }
  }
  __m256 vdt = _mm256_max_ps(s0[0], s1[0]);
  for (int r = 1; r < PR; r++) vdt = _mm256_max_ps(vdt, _mm256_max_ps(s0[r], s1[r]));
  float DT = q8_hmax(vdt);
  if (!(DT > 0.0f)) DT = 1.0f;
  const float inv = 1.0f / DT;
  const __m256 k15 = _mm256_set1_ps(inv * 32768.0f);
  int upad = (int)lrintf(-x->L * inv);
  upad = upad < 0 ? 0 : (upad > 255 ? 255 : upad);
  const __m256i lim = _mm256_set1_epi32(32767);
  for (int r = 0; r < PR; r++) {
    const __m256i M0 = _mm256_min_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(s0[r], k15)), lim);
    const __m256i M1 = _mm256_min_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(s1[r], k15)), lim);
    const __m256i MM0 = _mm256_or_si256(M0, _mm256_slli_epi32(M0, 16));
    const __m256i MM1 = _mm256_or_si256(M1, _mm256_slli_epi32(M1, 16));
    const int ih = ih0 + r;
    uint8_t *dst = patch + (long)r * PW * C;
    if (inter) {
      q8_rg_row(x->U + ((long)ih * W + iw0) * C, C, dst, PW, C, MM0, MM1);
      continue;
    }
    const int rv = ih >= 0 && ih < H;
    for (int j = 0; j < PW; j++) {
      const int iw = iw0 + j;
      if (rv && iw >= 0 && iw < W)
        wcs_rg_pix(x->U + ((long)ih * W + iw) * C, dst + (long)j * C, C, q8_sel(j < 8 ? MM0 : MM1, j & 7, j & 7));
      else
        memset(dst + (long)j * C, upad, (size_t)C);
    }
  }
}

/* ------------------------------------------------------------------------------------------ direct */
__attribute__((noinline)) static void run_direct(const wcs_t *x, int32_t *out, uint64_t *prof, const int flags) {
  const int C = x->C, OC = x->OC;
  uint8_t *patch = x->patch;
  const uint8_t *ind0[18], *ind1[18];
  for (int kh = 0; kh < 3; kh++)
    for (int i = 0; i < 6; i++) {
      ind0[kh * 6 + i] = patch + ((long)kh * x->PW + x->S * i) * C;
      ind1[kh * 6 + i] = patch + ((long)(x->S + kh) * x->PW + x->S * i) * C;
    }
  for (long T = 0; T < x->ntiles; T++) {
    const int rp = (int)(T / x->TPR), t = (int)(T % x->TPR);
    const uint64_t t0 = prof ? __rdtsc() : 0;
    if (!(flags & WCS_NOFILL)) wcs_fill(x, rp, t, patch);
    const uint64_t t1 = prof ? __rdtsc() : 0;
    int32_t *o0 = out + ((long)(2 * rp) * x->OWp + 6 * t) * OC, *o1 = o0 + (long)x->OWp * OC;
    for (int pn = 0; pn < x->npn; pn++) {
      __m256i acc[12];
      const int8_t *wp = x->wd + (long)pn * x->K4d * 64;
      q8_ukr_6x16(3, 3L * C, ind0, wp, acc);
      for (int i = 0; i < 6; i++) {
        _mm256_storeu_si256((__m256i *)(o0 + (long)i * OC + pn * 16), acc[2 * i]);
        _mm256_storeu_si256((__m256i *)(o0 + (long)i * OC + pn * 16 + 8), acc[2 * i + 1]);
      }
      q8_ukr_6x16(3, 3L * C, ind1, wp, acc);
      for (int i = 0; i < 6; i++) {
        _mm256_storeu_si256((__m256i *)(o1 + (long)i * OC + pn * 16), acc[2 * i]);
        _mm256_storeu_si256((__m256i *)(o1 + (long)i * OC + pn * 16 + 8), acc[2 * i + 1]);
      }
    }
    if (prof) {
      const uint64_t t2 = __rdtsc();
      prof[0] += t1 - t0;
      prof[1] += t2 - t1;
    }
  }
}

/* ------------------------------------------------------------------------------------------ winograd */
/* one 2 x 2 output block (patch columns cb .. cb + 4): its 25 values per channel into the 9 class rows `rows`;
 * per 32-channel chunk q the carry masks (h != 0) and sign masks (h < 0) of the 16 differences, and the |h| = 2
 * masks of the 4 mixed ones. Loads are issued at use (the class stores may alias the patch: no long live ranges). */
PT2N_INLINE int wcs_pm(const int S, const int v) { return S == 2 ? v : (v == 1 || v == 4 ? 2 : (v == 2 ? 1 : v)); }
PT2N_INLINE void wcs_xform(const int S, const uint8_t *P, const int C, const int NCH, const int cb, uint8_t *const B,
                           uint32_t *cw, uint32_t *sw) {
  const int PW = S == 2 ? 13 : 8; /* patch positions below are stride-2 coordinates, mapped by wcs_pm for stride 1 */
  const __m256i x80 = _mm256_set1_epi8((char)0x80), z = _mm256_setzero_si256();
  const __m256i c128 = _mm256_set1_epi16(128), cff = _mm256_set1_epi16(0xFF), two = _mm256_set1_epi8(2);
  /* the block's class rows: one base, offsets fold to immediates when C is a constant at the call site */
  uint8_t *const r0 = B, *const r1 = B + 4 * C, *const r2 = B + 8 * C, *const r3 = B + 12 * C, *const r4 = B + 16 * C;
  uint8_t *const r5 = B + 18 * C, *const r6 = B + 20 * C, *const r7 = B + 22 * C, *const r8 = B + 24 * C;
  Q8_NOUNROLL
  for (int q = 0; q < NCH; q++) {
    const long ch = 32L * q;
    uint32_t *cwq = cw + q * NWORD, *swq = sw + q * 16; /* words [block][q][k]: cw, sw point at this block */
#define LD(r, c) _mm256_loadu_si256((const __m256i *)(P + ((long)wcs_pm(S, r) * PW + cb + wcs_pm(S, c)) * C + ch))
#define ST(R, s, v) _mm256_storeu_si256((__m256i *)((R) + (long)(s) * C + ch), v)
    /* raw codes */
    ST(r0, 3, LD(1, 1)); /* o00 */
    ST(r1, 3, LD(1, 3)); /* o01 */
    ST(r2, 3, LD(3, 1)); /* o10 */
    ST(r3, 3, LD(3, 3)); /* o11 */
    ST(r4, 1, LD(1, 2)); /* z01 */
    ST(r5, 1, LD(2, 1)); /* x10 */
    ST(r6, 1, LD(2, 3)); /* x11 */
    ST(r7, 1, LD(3, 2)); /* z11 */
    ST(r8, 0, LD(2, 2)); /* e11 */
    /* 1-D differences a - b: operand (a - b) mod 256 ^ 0x80; carry iff a - b leaves [-128, 127] (saturation); the
     * carry's sign is recovered from the operand (h = +1: operand in [0, 127]; h = -1: operand in [129, 255]) */
#define D1(R, s, k, EA, EB)                                                                                          \
  {                                                                                                                  \
    const __m256i _a = EA, _b = EB;                                                                                  \
    const __m256i wr = _mm256_sub_epi8(_a, _b);                                                                      \
    const __m256i sat = _mm256_subs_epi8(_mm256_xor_si256(_a, x80), _mm256_xor_si256(_b, x80));                      \
    ST(R, s, _mm256_xor_si256(wr, x80));                                                                             \
    cwq[k] = ~(uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(wr, sat));                                            \
  }
    D1(r0, 1, 1, LD(0, 1), LD(2, 1))  /* x00 - x10 */
    D1(r0, 2, 2, LD(1, 0), LD(1, 2))  /* z00 - z01 */
    D1(r1, 1, 4, LD(0, 3), LD(2, 3))  /* x01 - x11 */
    D1(r1, 2, 5, LD(1, 4), LD(1, 2))  /* z02 - z01 */
    D1(r2, 1, 7, LD(4, 1), LD(2, 1))  /* x20 - x10 */
    D1(r2, 2, 8, LD(3, 0), LD(3, 2))  /* z10 - z11 */
    D1(r3, 1, 10, LD(4, 3), LD(2, 3)) /* x21 - x11 */
    D1(r3, 2, 11, LD(3, 4), LD(3, 2)) /* z12 - z11 */
    D1(r4, 0, 12, LD(0, 2), LD(2, 2)) /* e01 - e11 */
    D1(r5, 0, 13, LD(2, 0), LD(2, 2)) /* e10 - e11 */
    D1(r6, 0, 14, LD(2, 4), LD(2, 2)) /* e12 - e11 */
    D1(r7, 0, 15, LD(4, 2), LD(2, 2)) /* e21 - e11 */
#undef D1
    /* 2-D mixed differences, exact in 16 bits (in-lane unpack; packus / packs restore the byte order) */
#define W16(L_, H_, EA, EB)                                                                                          \
  {                                                                                                                  \
    const __m256i _a = EA, _b = EB;                                                                                  \
    L_ = _mm256_sub_epi16(_mm256_unpacklo_epi8(_a, z), _mm256_unpacklo_epi8(_b, z));                                 \
    H_ = _mm256_sub_epi16(_mm256_unpackhi_epi8(_a, z), _mm256_unpackhi_epi8(_b, z));                                 \
  }
#define DM(R, k, TL, TH)                                                                                             \
  {                                                                                                                  \
    const __m256i vl = _mm256_add_epi16(TL, c128), vh = _mm256_add_epi16(TH, c128);                                  \
    ST(R, 0, _mm256_packus_epi16(_mm256_and_si256(vl, cff), _mm256_and_si256(vh, cff)));                              \
    const __m256i hb = _mm256_packs_epi16(_mm256_srai_epi16(vl, 8), _mm256_srai_epi16(vh, 8));                       \
    cwq[k] = ~(uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(hb, z));                                              \
    swq[k] = (uint32_t)_mm256_movemask_epi8(hb);                                                                     \
    cwq[16 + (k) / 3] = (uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(_mm256_abs_epi8(hb), two));                 \
  }
    {
      __m256i ml, mh, nl, nh;
      W16(ml, mh, LD(0, 2), LD(2, 2)) /* a1 = e01 - e11 */
      W16(nl, nh, LD(0, 0), LD(2, 0)) /* a0 = e00 - e10 */
      DM(r0, 0, _mm256_sub_epi16(nl, ml), _mm256_sub_epi16(nh, mh)) /* te00 = a0 - a1 */
      W16(nl, nh, LD(0, 4), LD(2, 4)) /* a2 = e02 - e12 */
      DM(r1, 3, _mm256_sub_epi16(nl, ml), _mm256_sub_epi16(nh, mh)) /* te02 = a2 - a1 */
      W16(ml, mh, LD(4, 2), LD(2, 2)) /* b1 = e21 - e11 */
      W16(nl, nh, LD(4, 0), LD(2, 0)) /* b0 = e20 - e10 */
      DM(r2, 6, _mm256_sub_epi16(nl, ml), _mm256_sub_epi16(nh, mh)) /* te20 = b0 - b1 */
      W16(nl, nh, LD(4, 4), LD(2, 4)) /* b2 = e22 - e12 */
      DM(r3, 9, _mm256_sub_epi16(nl, ml), _mm256_sub_epi16(nh, mh)) /* te22 = b2 - b1 */
    }
#undef W16
#undef DM
#undef LD
#undef ST
  }
}
/* the transform with C as a compile-time constant for the common widths */
#define WCS_XF(P_, j_, B_, cw_, sw_)                                                                                 \
  do {                                                                                                               \
    if (x->S == 2) {                                                                                                 \
      if (C == 128) wcs_xform(2, P_, 128, 4, 4 * (j_), B_, cw_, sw_);                                                \
      else if (C == 64) wcs_xform(2, P_, 64, 2, 4 * (j_), B_, cw_, sw_);                                             \
      else wcs_xform(2, P_, C, NCH, 4 * (j_), B_, cw_, sw_);                                                         \
    } else {                                                                                                         \
      if (C == 128) wcs_xform(1, P_, 128, 4, 2 * (j_), B_, cw_, sw_);                                                \
      else if (C == 64) wcs_xform(1, P_, 64, 2, 2 * (j_), B_, cw_, sw_);                                             \
      else wcs_xform(1, P_, C, NCH, 2 * (j_), B_, cw_, sw_);                                                         \
    }                                                                                                                \
  } while (0)

/* q8_ukr_6x16 with an explicit activation byte offset per K4 step: the class GEMM's main steps (0, 4, 8, ...) and
 * then its residual steps (the activation group of a transformed weight outside s8 times one s8 piece) run in one
 * rolled loop on the same 12 accumulators */
#define WCS_ROW(i)                                                                                                   \
  a = _mm256_set1_epi32(q8_ld32(a##i + k));                                                                        \
  c##i##0 = _mm256_dpbusd_avx_epi32(c##i##0, a, b0);                                                               \
  c##i##1 = _mm256_dpbusd_avx_epi32(c##i##1, a, b1);
PT2N_INLINE void wcs_ukr_idx(long n, const int32_t *ko, const uint8_t *const *ind, const int8_t *w, __m256i acc[12]) {
  __m256i c00 = _mm256_setzero_si256(), c01 = _mm256_setzero_si256();
  __m256i c10 = _mm256_setzero_si256(), c11 = _mm256_setzero_si256();
  __m256i c20 = _mm256_setzero_si256(), c21 = _mm256_setzero_si256();
  __m256i c30 = _mm256_setzero_si256(), c31 = _mm256_setzero_si256();
  __m256i c40 = _mm256_setzero_si256(), c41 = _mm256_setzero_si256();
  __m256i c50 = _mm256_setzero_si256(), c51 = _mm256_setzero_si256();
  const uint8_t *a0 = ind[0], *a1 = ind[1], *a2 = ind[2], *a3 = ind[3], *a4 = ind[4], *a5 = ind[5];
  Q8_NOUNROLL
  for (long s = 0; s < n; s++) {
    const long k = ko[s];
    const __m256i b0 = _mm256_load_si256((const __m256i *)w), b1 = _mm256_load_si256((const __m256i *)(w + 32));
    w += 64;
    __m256i a;
    WCS_ROW(0) WCS_ROW(1) WCS_ROW(2) WCS_ROW(3) WCS_ROW(4) WCS_ROW(5)
  }
  acc[0] = c00, acc[1] = c01, acc[2] = c10, acc[3] = c11, acc[4] = c20, acc[5] = c21;
  acc[6] = c30, acc[7] = c31, acc[8] = c40, acc[9] = c41, acc[10] = c50, acc[11] = c51;
}

/* paired layout: nm main steps (offset 4 s, one broadcast per row), then nr residual steps with one activation offset
 * per 8-channel half (two broadcasts per row) in a second rolled loop */
#define WCS_ROW2(i)                                                                                                  \
  a = _mm256_set1_epi32(q8_ld32(a##i + kA));                                                                       \
  c##i##0 = _mm256_dpbusd_avx_epi32(c##i##0, a, b0);                                                               \
  a = _mm256_set1_epi32(q8_ld32(a##i + kB));                                                                       \
  c##i##1 = _mm256_dpbusd_avx_epi32(c##i##1, a, b1);
PT2N_INLINE void wcs_ukr_idx2(long nm, long nr, const int32_t *ko, const uint8_t *const *ind, const int8_t *w,
                              __m256i acc[12]) {
  __m256i c00 = _mm256_setzero_si256(), c01 = _mm256_setzero_si256();
  __m256i c10 = _mm256_setzero_si256(), c11 = _mm256_setzero_si256();
  __m256i c20 = _mm256_setzero_si256(), c21 = _mm256_setzero_si256();
  __m256i c30 = _mm256_setzero_si256(), c31 = _mm256_setzero_si256();
  __m256i c40 = _mm256_setzero_si256(), c41 = _mm256_setzero_si256();
  __m256i c50 = _mm256_setzero_si256(), c51 = _mm256_setzero_si256();
  const uint8_t *a0 = ind[0], *a1 = ind[1], *a2 = ind[2], *a3 = ind[3], *a4 = ind[4], *a5 = ind[5];
  Q8_NOUNROLL
  for (long k = 0; k < 4 * nm; k += 4) {
    const __m256i b0 = _mm256_load_si256((const __m256i *)w), b1 = _mm256_load_si256((const __m256i *)(w + 32));
    w += 64;
    __m256i a;
    WCS_ROW(0) WCS_ROW(1) WCS_ROW(2) WCS_ROW(3) WCS_ROW(4) WCS_ROW(5)
  }
  ko += 2 * nm;
  Q8_NOUNROLL
  for (long s = 0; s < nr; s++) {
    const long kA = ko[2 * s], kB = ko[2 * s + 1];
    const __m256i b0 = _mm256_load_si256((const __m256i *)w), b1 = _mm256_load_si256((const __m256i *)(w + 32));
    w += 64;
    __m256i a;
    WCS_ROW2(0) WCS_ROW2(1) WCS_ROW2(2) WCS_ROW2(3) WCS_ROW2(4) WCS_ROW2(5)
  }
  acc[0] = c00, acc[1] = c01, acc[2] = c10, acc[3] = c11, acc[4] = c20, acc[5] = c21;
  acc[6] = c30, acc[7] = c31, acc[8] = c40, acc[9] = c41, acc[10] = c50, acc[11] = c51;
}
#undef WCS_ROW2
#undef WCS_ROW

/* carry words of the group -> entry lists (carry row, G16 row) for h = +1 and h = -1; carry row = block * 4 +
 * output position (a class-X carry feeds the 1 or 2 outputs X feeds); |h| = 2 lanes of the mixed slots appear
 * twice. Nonzero words are compacted without branches (byte LUT); the per-word bit loop almost always runs once.
 * Returns the largest number of entries of one carry row (int16 guard: <= 129 entries of |G| <= 254 fit). */
__attribute__((noinline)) static int wcs_decode(const wcs_t *x, const long gof, int *np_, int *nn_) {
  const int NW = 6 * x->NCH * NWORD, OC = x->OC;
  const uint32_t *cw = x->cw, *sw = x->sw;
  uint16_t *wl = x->wl;
  wcs_ent *pl = x->pl, *nl = x->nl;
  const __m256i z = _mm256_setzero_si256();
  int nw = 0, np = 0, nn = 0, cnt[25] = {0};
  for (int w0 = 0; w0 < NW; w0 += 8) {
    const unsigned nz = 0xFFu & ~(unsigned)_mm256_movemask_ps(
                                    _mm256_castsi256_ps(_mm256_cmpeq_epi32(_mm256_load_si256((const __m256i *)(cw + w0)), z)));
    _mm_storeu_si128((__m128i *)(wl + nw), _mm_add_epi16(_mm_cvtepu8_epi16(_mm_loadl_epi64((const __m128i *)nzlut[nz])),
                                                         _mm_set1_epi16((short)w0)));
    nw += __builtin_popcount(nz);
  }
  for (int j = 0; j < nw; j++) {
    const int w = wl[j];
    uint32_t m = cw[w];
    const uint32_t mix = x->w_mix[w], s = sw[x->w_s[w]] & mix;
    const uint8_t *op = x->w_op[w] + gof; /* the operands sit in the class rows of this group */
    const int i4 = (w / (x->NCH * NWORD)) * 4, q0 = i4 + x->w_pos[w][0], q1 = i4 + x->w_pos[w][1];
    const int32_t o0 = q0 * OC, o1 = q1 * OC, gb = x->w_g[w];
    const int npos = x->w_npos[w];
    do {
      const int b = __builtin_ctz(m);
      m &= m - 1;
      const int neg = (int)(((s >> b) & 1) | ((op[b] >> 7) & ~mix & 1));
      const int32_t g = gb + b * OC;
      const wcs_ent e0 = {o0, g}, e1 = {o1, g};
      pl[np] = e0, pl[np + 1] = e1;
      nl[nn] = e0, nl[nn + 1] = e1;
      const int dn = npos * neg; /* arithmetic, not a branch: the sign is unpredictable */
      np += npos - dn;
      nn += dn;
      cnt[q0] += 1;
      cnt[q1] += npos - 1;
    } while (m);
  }
  int mx = 0;
  for (int r = 0; r < 24; r++) mx = cnt[r] > mx ? cnt[r] : mx;
  *np_ = np;
  *nn_ = nn;
  return mx;
}

/* carry entries into the group's int16 carry rows: row +-= G row (int16 lanes; the decode's guard bounds the sums) */
PT2N_INLINE void wcs_carry16(int16_t *c16, const int16_t *G, const wcs_ent *pl, const int np, const wcs_ent *nl, const int nn,
                             const int OC) {
  Q8_NOUNROLL
  for (int e = 0; e < np; e++) {
    int16_t *c = c16 + pl[e].acc;
    const int16_t *g = G + pl[e].g;
    for (int v = 0; v < OC; v += 16)
      _mm256_store_si256((__m256i *)(c + v), _mm256_add_epi16(_mm256_load_si256((const __m256i *)(c + v)), _mm256_load_si256((const __m256i *)(g + v))));
  }
  Q8_NOUNROLL
  for (int e = 0; e < nn; e++) {
    int16_t *c = c16 + nl[e].acc;
    const int16_t *g = G + nl[e].g;
    for (int v = 0; v < OC; v += 16)
      _mm256_store_si256((__m256i *)(c + v), _mm256_sub_epi16(_mm256_load_si256((const __m256i *)(c + v)), _mm256_load_si256((const __m256i *)(g + v))));
  }
}

/* carry words of the group -> per carry row buckets of entries 2 x (G16 offset) + (h < 0); returns the largest
 * bucket (int16 guard) */
__attribute__((noinline)) static int wcs_decode_rows(const wcs_t *x, const long gof) {
  const int NW = 6 * x->NCH * NWORD, OC = x->OC, cap = x->bkcap;
  const uint32_t *cw = x->cw, *sw = x->sw;
  uint16_t *wl = x->wl;
  int32_t *bk = x->bk, *bn = x->bn;
  const __m256i z = _mm256_setzero_si256();
  for (int r = 0; r < 24; r += 8) _mm256_storeu_si256((__m256i *)(bn + r), z);
  int nw = 0;
  for (int w0 = 0; w0 < NW; w0 += 8) {
    const unsigned nz = 0xFFu & ~(unsigned)_mm256_movemask_ps(
                                    _mm256_castsi256_ps(_mm256_cmpeq_epi32(_mm256_load_si256((const __m256i *)(cw + w0)), z)));
    _mm_storeu_si128((__m128i *)(wl + nw), _mm_add_epi16(_mm_cvtepu8_epi16(_mm_loadl_epi64((const __m128i *)nzlut[nz])),
                                                         _mm_set1_epi16((short)w0)));
    nw += __builtin_popcount(nz);
  }
  const struct wcs_wd *wd = x->wd2;
  for (int j = 0; j < nw; j++) {
    const int w = wl[j];
    uint32_t m = cw[w];
    const struct wcs_wd *d = wd + w;
    const uint32_t mix = d->mix, s = sw[d->sidx] & mix;
    const uint8_t *op = d->op + gof;
    const int r0 = d->r0, r1 = d->r1, d1 = d->d1;
    int32_t *b0 = bk + r0 * cap, *b1 = bk + r1 * cap;
    const int32_t gb2 = d->gb2;
    do {
      const int b = __builtin_ctz(m);
      m &= m - 1;
      const int neg = (int)(((s >> b) & 1) | ((op[b] >> 7) & ~mix & 1));
      const int32_t e = gb2 + 2 * b * OC + neg;
      b0[bn[r0]++] = e;
      b1[bn[r1]] = e;
      bn[r1] += d1;
    } while (m);
  }
  int mx = 0;
  for (int r = 0; r < 24; r++) mx = bn[r] > mx ? bn[r] : mx;
  return mx;
}

/* every carry row from its bucket, summed in registers (int16 lanes; the decode's guard bounds the sums) */
__attribute__((noinline)) static long wcs_apply_rows(const wcs_t *x, int16_t *c16) {
  const int OC = x->OC, cap = x->bkcap;
  const int16_t *G = x->G16;
  long ne = 0;
  for (int r = 0; r < 24; r++) {
    const int32_t *b = x->bk + r * cap;
    const int n = x->bn[r];
    ne += n;
    int o0 = 0;
    for (; o0 + 128 <= OC; o0 += 128) {
      __m256i a0 = _mm256_setzero_si256(), a1 = _mm256_setzero_si256();
      __m256i a2 = _mm256_setzero_si256(), a3 = _mm256_setzero_si256();
      __m256i a4 = _mm256_setzero_si256(), a5 = _mm256_setzero_si256();
      __m256i a6 = _mm256_setzero_si256(), a7 = _mm256_setzero_si256();
      Q8_NOUNROLL
      for (int j = 0; j < n; j++) {
        const int32_t e = b[j];
        const int16_t *g = G + (e >> 1) + o0;
        const __m256i sg = _mm256_set1_epi16((short)(1 - 2 * (e & 1)));
#define AG(A, k) A = _mm256_add_epi16(A, _mm256_sign_epi16(_mm256_load_si256((const __m256i *)(g + 16 * (k))), sg))
        AG(a0, 0); AG(a1, 1); AG(a2, 2); AG(a3, 3); AG(a4, 4); AG(a5, 5); AG(a6, 6); AG(a7, 7);
#undef AG
      }
      int16_t *c = c16 + (long)r * OC + o0;
      _mm256_store_si256((__m256i *)c, a0);
      _mm256_store_si256((__m256i *)(c + 16), a1);
      _mm256_store_si256((__m256i *)(c + 32), a2);
      _mm256_store_si256((__m256i *)(c + 48), a3);
      _mm256_store_si256((__m256i *)(c + 64), a4);
      _mm256_store_si256((__m256i *)(c + 80), a5);
      _mm256_store_si256((__m256i *)(c + 96), a6);
      _mm256_store_si256((__m256i *)(c + 112), a7);
    }
    for (; o0 < OC; o0 += 64) {
      __m256i a0 = _mm256_setzero_si256(), a1 = _mm256_setzero_si256();
      __m256i a2 = _mm256_setzero_si256(), a3 = _mm256_setzero_si256();
      Q8_NOUNROLL
      for (int j = 0; j < n; j++) {
        const int32_t e = b[j];
        const int16_t *g = G + (e >> 1) + o0;
        const __m256i sg = _mm256_set1_epi16((short)(1 - 2 * (e & 1)));
        a0 = _mm256_add_epi16(a0, _mm256_sign_epi16(_mm256_load_si256((const __m256i *)g), sg));
        a1 = _mm256_add_epi16(a1, _mm256_sign_epi16(_mm256_load_si256((const __m256i *)(g + 16)), sg));
        a2 = _mm256_add_epi16(a2, _mm256_sign_epi16(_mm256_load_si256((const __m256i *)(g + 32)), sg));
        a3 = _mm256_add_epi16(a3, _mm256_sign_epi16(_mm256_load_si256((const __m256i *)(g + 48)), sg));
      }
      int16_t *c = c16 + (long)r * OC + o0;
      _mm256_store_si256((__m256i *)c, a0);
      _mm256_store_si256((__m256i *)(c + 16), a1);
      _mm256_store_si256((__m256i *)(c + 32), a2);
      _mm256_store_si256((__m256i *)(c + 48), a3);
    }
  }
  return ne;
}

/* the same entries straight into the int32 outputs (fallback when a bucket could overflow int16) */
static void wcs_rows_slow(const wcs_t *x, int32_t *out, const int32_t *obo) {
  const int OC = x->OC, OWp = x->OWp;
  for (int r = 0; r < 24; r++) {
    const int i = r / 4, p = r % 4;
    int32_t *o = out + obo[i] + (p >> 1) * OWp * OC + (p & 1) * OC;
    for (int j = 0; j < x->bn[r]; j++) {
      const int32_t e = x->bk[r * x->bkcap + j];
      for (int oc = 0; oc < OC; oc++)
        o[oc] += (1 - 2 * (e & 1)) * 256 * x->G16[(e >> 1) + (oc & ~15) + 2 * (oc & 7) + ((oc >> 3) & 1)];
    }
  }
}

/* rare fallback (a carry row with more than 129 entries): the entries straight into the int32 outputs */
static void wcs_carry_slow(int32_t *out, const int16_t *G, const wcs_ent *l, const int n, const int OC, const int OWp,
                           const int32_t *obo, const int mul) {
  for (int e = 0; e < n; e++) {
    const int row = l[e].acc / OC, i = row / 4, p = row % 4;
    int32_t *o = out + obo[i] + (p >> 1) * OWp * OC + (p & 1) * OC;
    for (int oc = 0; oc < OC; oc++) o[oc] += mul * G[l[e].g + (oc & ~15) + 2 * (oc & 7) + ((oc >> 3) & 1)];
  }
}

/* output transform of one 16-channel panel for the group's 6 blocks (accumulators [9 classes][6 blocks][16]), plus
 * the static bias and 256 x the int16 carry rows (pairs (G[j], G[j + 8]) -> vpmaddwd with (256, 0) / (0, 256)) */
PT2N_INLINE void wcs_out(const int32_t *accp, const int32_t *obias, const int16_t *c16, const int OC, const int OWp,
                         const int pn, int32_t *const *ob) {
  for (int hf = 0; hf < 2; hf++) {
    const int oc = pn * 16 + hf * 8;
    const __m256i mul = _mm256_set1_epi32(hf ? (256 << 16) : 256);
    const __m256i B00 = _mm256_loadu_si256((const __m256i *)(obias + oc));
    const __m256i B01 = _mm256_loadu_si256((const __m256i *)(obias + OC + oc));
    const __m256i B10 = _mm256_loadu_si256((const __m256i *)(obias + 2 * OC + oc));
    const __m256i B11 = _mm256_loadu_si256((const __m256i *)(obias + 3 * OC + oc));
    for (int i = 0; i < 6; i++) {
      const int32_t *a = accp + i * 16 + hf * 8;
      const int16_t *cr = c16 + (long)i * 4 * OC + pn * 16;
#define AC(X) _mm256_load_si256((const __m256i *)(a + (X) * 96))
#define CV(p) _mm256_madd_epi16(_mm256_load_si256((const __m256i *)(cr + (p) * OC)), mul)
      const __m256i s11 = AC(8), s01 = AC(4), s10 = AC(5), s12 = AC(6), s21 = AC(7);
      int32_t *o = ob[i] + oc;
      const __m256i u0 = _mm256_add_epi32(s01, s11), u1 = _mm256_add_epi32(s21, s11);
      _mm256_storeu_si256((__m256i *)o, _mm256_add_epi32(_mm256_add_epi32(_mm256_add_epi32(AC(0), B00), CV(0)), _mm256_add_epi32(u0, s10)));
      _mm256_storeu_si256((__m256i *)(o + OC),
                          _mm256_add_epi32(_mm256_add_epi32(_mm256_add_epi32(AC(1), B01), CV(1)), _mm256_add_epi32(u0, s12)));
      _mm256_storeu_si256((__m256i *)(o + (long)OWp * OC),
                          _mm256_add_epi32(_mm256_add_epi32(_mm256_add_epi32(AC(2), B10), CV(2)), _mm256_add_epi32(u1, s10)));
      _mm256_storeu_si256((__m256i *)(o + (long)OWp * OC + OC),
                          _mm256_add_epi32(_mm256_add_epi32(_mm256_add_epi32(AC(3), B11), CV(3)), _mm256_add_epi32(u1, s12)));
#undef AC
#undef CV
    }
  }
}

/* int32 fallback of a group whose int16 carry rows could overflow: its entries into c32 rows (x 256) */
static void wcs_slow32(const wcs_t *x, int32_t *c32, const int lists, const int np, const int nn) {
  const int OC = x->OC;
  memset(c32, 0, (size_t)24 * OC * 4);
#define GV(g, oc) x->G16[(g) + ((oc) & ~15) + 2 * ((oc) & 7) + (((oc) >> 3) & 1)]
  if (lists) {
    for (int e = 0; e < np; e++)
      for (int oc = 0; oc < OC; oc++) c32[x->pl[e].acc + oc] += 256 * GV(x->pl[e].g, oc);
    for (int e = 0; e < nn; e++)
      for (int oc = 0; oc < OC; oc++) c32[x->nl[e].acc + oc] -= 256 * GV(x->nl[e].g, oc);
  } else
    for (int r = 0; r < 24; r++)
      for (int j = 0; j < x->bn[r]; j++) {
        const int32_t e = x->bk[r * x->bkcap + j];
        for (int oc = 0; oc < OC; oc++) c32[r * OC + oc] += (1 - 2 * (e & 1)) * 256 * GV(e >> 1, oc);
      }
#undef GV
}

/* prof: 0 fill, 1 transform, 2 class GEMMs (+ residuals), 3 carry decode, 4 carry apply, 5 output transform.
 * Groups are processed GB at a time: fill + transform + carries per group, then per panel each class GEMM for the GB
 * groups back to back (its weights are reused from L1), then their output transforms. */
__attribute__((noinline)) static long run_wino(const wcs_t *x, int32_t *out, uint64_t *prof, const int flags) {
  const int C = x->C, OC = x->OC, NCH = x->NCH, OWp = x->OWp, GB = x->GB;
  const long BS = 150L * C; /* class rows of one group: 6 blocks x 25 slots x C */
  const int lists = (flags & WCS_OLDCARRY) != 0;
  long carries = 0;
  for (long g0 = 0; g0 < x->ngroups; g0 += GB) {
    const int gn = (int)(x->ngroups - g0 < GB ? x->ngroups - g0 : GB);
    int32_t *ob[WCS_MAXGB][6];
    int32_t obo[WCS_MAXGB][6];
    int slow[WCS_MAXGB];
    for (int gi = 0; gi < gn; gi++) {
      const long g = g0 + gi;
      uint8_t *blk = x->blk + gi * BS;
      if (!(flags & WCS_NOFILL))
        for (int hh = 0; hh < 2; hh++) {
          const long T = 2 * g + hh;
          const uint64_t t0 = prof ? __rdtsc() : 0;
          wcs_fill(x, (int)(T / x->TPR), (int)(T % x->TPR), x->patch);
          const uint64_t t1 = prof ? __rdtsc() : 0;
          for (int j = 0; j < 3; j++) {
            const int i = 3 * hh + j;
            WCS_XF(x->patch, j, blk + 25L * C * i, x->cw + i * NCH * NWORD, x->sw + i * NCH * 16);
          }
          if (prof) {
            const uint64_t t2 = __rdtsc();
            prof[0] += t1 - t0;
            prof[1] += t2 - t1;
          }
        }
      if (flags & WCS_XONLY) continue;
      for (int i = 0; i < 6; i++) {
        const long T = 2 * g + i / 3;
        const int rp = (int)(T / x->TPR), t = (int)(T % x->TPR);
        obo[gi][i] = (int32_t)(((long)(2 * rp) * OWp + 6 * t + 2 * (i % 3)) * OC);
        ob[gi][i] = out + obo[gi][i];
      }
      /* carries: known from the transform alone, summed per output row in int16 before the GEMMs */
      int16_t *c16 = x->c16 + (long)gi * 24 * OC;
      const uint64_t c0 = prof ? __rdtsc() : 0;
      int np = 0, nn = 0, mx = 0;
      uint64_t c1;
      if (lists) {
        if (!(flags & WCS_NOCARRY)) mx = wcs_decode(x, gi * BS, &np, &nn);
        c1 = prof ? __rdtsc() : 0;
        memset(c16, 0, (size_t)24 * OC * 2);
        slow[gi] = mx > x->c16cap;
        if (!slow[gi]) wcs_carry16(c16, x->G16, x->pl, np, x->nl, nn, OC);
        carries += np + nn;
      } else {
        if (!(flags & WCS_NOCARRY)) mx = wcs_decode_rows(x, gi * BS);
        else
          memset(x->bn, 0, 24 * 4);
        c1 = prof ? __rdtsc() : 0;
        slow[gi] = mx > x->c16cap;
        if (slow[gi]) memset(c16, 0, (size_t)24 * OC * 2);
        else
          carries += wcs_apply_rows(x, c16);
      }
      if (slow[gi]) {
        wcs_slow32(x, x->c32 + (long)gi * 24 * OC, lists, np, nn);
        x->nslow[0]++;
      }
      if (prof) {
        const uint64_t c2 = __rdtsc();
        prof[3] += c1 - c0;
        prof[4] += c2 - c1;
      }
    }
    if (flags & WCS_XONLY) continue;
    for (int pn = 0; pn < x->npn; pn++) {
      const uint64_t t0 = prof ? __rdtsc() : 0;
      Q8_NOUNROLL
      for (int X = 0; X < NCLS; X++) {
        const long kx = x->KX[X];
        for (int gi = 0; gi < gn; gi++) {
          const uint8_t *ind[6];
          for (int i = 0; i < 6; i++) ind[i] = x->cls[X] + gi * BS + 25L * C * i;
          __m256i acc[12];
          if (flags & WCS_NORES) wcs_ukr_idx2(kx / 4, 0, x->ko2[X][pn], ind, x->wx2[X][pn], acc);
          else if (flags & WCS_PAIRED)
            wcs_ukr_idx2(kx / 4, x->nstep2[X][pn] - kx / 4, x->ko2[X][pn], ind, x->wx2[X][pn], acc);
          else if (flags & WCS_INLINE)
            wcs_ukr_idx(x->nstep3[X][pn], x->ko3[X][pn], ind, x->wx3[X][pn], acc);
          else
            wcs_ukr_idx(x->nstep[X][pn], x->ko[X][pn], ind, x->wx[X][pn], acc);
          int32_t *d = x->accp + (gi * NCLS + X) * 96;
          for (int i = 0; i < 6; i++) {
            _mm256_store_si256((__m256i *)(d + i * 16), acc[2 * i]);
            _mm256_store_si256((__m256i *)(d + i * 16 + 8), acc[2 * i + 1]);
          }
        }
      }
      const uint64_t t1 = prof ? __rdtsc() : 0;
      for (int gi = 0; gi < gn; gi++)
        wcs_out(x->accp + gi * NCLS * 96, x->obias, x->c16 + (long)gi * 24 * OC, OC, OWp, pn, ob[gi]);
      if (prof) {
        const uint64_t t2 = __rdtsc();
        prof[2] += t1 - t0;
        prof[5] += t2 - t1;
      }
    }
    for (int gi = 0; gi < gn; gi++)
      if (slow[gi])
        for (int r = 0; r < 24; r++) {
          int32_t *o = ob[gi][r / 4] + ((r % 4) >> 1) * OWp * OC + (r & 1) * OC;
          const int32_t *c = x->c32 + ((long)gi * 24 + r) * OC;
          for (int oc = 0; oc < OC; oc++) o[oc] += c[oc];
        }
  }
  return carries;
}

/* carry statistics: popcount of each carry word over the layer (fill + transform only) */
static void wcs_stats(const wcs_t *x, double cnt[NWORD]) {
  const int NCH = x->NCH;
  for (int k = 0; k < NWORD; k++) cnt[k] = 0;
  for (long g = 0; g < x->ngroups; g++) {
    for (int hh = 0; hh < 2; hh++) {
      const long T = 2 * g + hh;
      wcs_fill(x, (int)(T / x->TPR), (int)(T % x->TPR), x->patch);
      for (int j = 0; j < 3; j++) {
        const int i = 3 * hh + j;
        const int C = x->C;
        WCS_XF(x->patch, j, x->blk + 25L * C * i, x->cw + i * NCH * NWORD, x->sw + i * NCH * 16);
      }
    }
    for (int w = 0; w < 6 * NCH * NWORD; w++) cnt[w % NWORD] += __builtin_popcount(x->cw[w]);
  }
}

/* ------------------------------------------------------------------------------------------ setup */
static int gsum(const wcs_t *x, int mask, int oc, int c) {
  int s = 0;
  for (int tap = 0; tap < 9; tap++)
    if (mask & (1 << tap)) s += x->Wt[((long)oc * x->C + c) * 9 + tap];
  return s;
}
static int clamp8(int v) { return v < -128 ? -128 : (v > 127 ? 127 : v); }

/* residual pieces of (class X, k4 group) over output channels oc0 .. oc0 + no - 1 beyond the clamped main weight
 * (layout [no][4]); returns their number (at most 3) */
static int wcs_pieces(const wcs_t *x, int X, int oc0, int no, int k4, int8_t out[3][64]) {
  const int C = x->C;
  int rem[64];
  for (int o = 0; o < no; o++)
    for (int b = 0; b < 4; b++) {
      const int k = 4 * k4 + b, s = k / C, c = k % C;
      const int G = gsum(x, cl_taps[X][s], oc0 + o, c);
      rem[o * 4 + b] = G - clamp8(G);
    }
  int n = 0;
  for (;;) {
    int nz = 0;
    for (int e = 0; e < 4 * no; e++) nz |= rem[e] != 0;
    if (!nz) break;
    for (int e = 0; e < 4 * no; e++) {
      const int p = clamp8(rem[e]);
      out[n][e] = (int8_t)p;
      rem[e] -= p;
    }
    n++;
  }
  return n;
}

static void wcs_setup(wcs_t *x) {
  const int C = x->C, OC = x->OC;
  x->OH = (x->H - 1) / x->S + 1; /* 3 x 3, padding 1 */
  x->OW = (x->W - 1) / x->S + 1;
  x->PR = x->S == 2 ? 5 : 4;
  x->PW = x->S == 2 ? 13 : 8;
  x->TPR = (x->OW + 5) / 6;
  x->NRP = (x->OH + 1) / 2;
  x->OWp = x->TPR * 6;
  x->NCH = C / 32;
  x->npn = OC / 16;
  x->ntiles = (long)x->NRP * x->TPR;
  x->ngroups = x->ntiles / 2;
  if (C % 32 || OC % 16 || x->npn > MAXPN || x->ntiles % 2) {
    fprintf(stderr, "unsupported shape C %d OC %d tiles %ld\n", C, OC, x->ntiles);
    exit(1);
  }
  /* direct weights, K order (kh, kw, c) */
  x->K4d = 9L * C / 4;
  x->wd = (int8_t *)amalloc((size_t)x->npn * x->K4d * 64);
  for (int pn = 0; pn < x->npn; pn++)
    for (long k4 = 0; k4 < x->K4d; k4++)
      for (int o = 0; o < 16; o++)
        for (int b = 0; b < 4; b++) {
          const long k = 4 * k4 + b;
          const int tap = (int)(k / C), c = (int)(k % C);
          x->wd[(((long)pn * x->K4d + k4) * 16 + o) * 4 + b] = x->Wt[((long)(pn * 16 + o) * C + c) * 9 + tap];
        }
  /* class step lists: main steps (clamped weights), then residual steps (16 output channels, s8 pieces) */
  x->nres_tot = x->nres8 = x->nres_pair = 0;
  for (int X = 0; X < NCLS; X++) {
    const int KX = x->KX[X] = ncl_slots[X] * C;
    for (int pn = 0; pn < x->npn; pn++) {
      int8_t pc[3][64];
      int nr = 0;
      for (int k4 = 0; k4 < KX / 4; k4++) {
        nr += wcs_pieces(x, X, pn * 16, 16, k4, pc);
        x->nres8 += wcs_pieces(x, X, pn * 16, 8, k4, pc) + wcs_pieces(x, X, pn * 16 + 8, 8, k4, pc);
      }
      x->nres_tot += nr;
      const int ns = x->nstep[X][pn] = KX / 4 + nr;
      int32_t *ko = x->ko[X][pn] = (int32_t *)amalloc((size_t)ns * 4);
      int8_t *wx = x->wx[X][pn] = (int8_t *)amalloc((size_t)ns * 64);
      for (int k4 = 0; k4 < KX / 4; k4++) {
        ko[k4] = 4 * k4;
        for (int o = 0; o < 16; o++)
          for (int b = 0; b < 4; b++) {
            const int k = 4 * k4 + b, s = k / C, c = k % C;
            wx[((long)k4 * 16 + o) * 4 + b] = (int8_t)clamp8(gsum(x, cl_taps[X][s], pn * 16 + o, c));
          }
      }
      int r = KX / 4;
      for (int k4 = 0; k4 < KX / 4; k4++) {
        const int m = wcs_pieces(x, X, pn * 16, 16, k4, pc);
        for (int p = 0; p < m; p++, r++) {
          ko[r] = 4 * k4;
          memcpy(wx + 64L * r, pc[p], 64);
        }
      }
      /* paired variant: residual pieces per 8-channel half; half-0 piece j and half-1 piece j share step j */
      {
        int n8[2] = {0, 0};
        const int cap = 3 * (KX / 4);
        int32_t *l8k = (int32_t *)malloc(sizeof(int32_t) * 2 * cap);
        int8_t *l8w = (int8_t *)malloc((size_t)2 * cap * 32);
        for (int hf = 0; hf < 2; hf++)
          for (int k4 = 0; k4 < KX / 4; k4++) {
            const int m = wcs_pieces(x, X, pn * 16 + 8 * hf, 8, k4, pc);
            for (int p = 0; p < m; p++) {
              const int j = hf * cap + n8[hf]++;
              l8k[j] = 4 * k4;
              memcpy(l8w + 32L * j, pc[p], 32);
            }
          }
        const int npair = n8[0] > n8[1] ? n8[0] : n8[1];
        x->nres_pair += npair;
        const int ns2 = x->nstep2[X][pn] = KX / 4 + npair;
        int32_t *k2 = x->ko2[X][pn] = (int32_t *)amalloc((size_t)ns2 * 8);
        int8_t *w2 = x->wx2[X][pn] = (int8_t *)amalloc((size_t)ns2 * 64);
        for (int k4 = 0; k4 < KX / 4; k4++) {
          k2[2 * k4] = k2[2 * k4 + 1] = 4 * k4;
          memcpy(w2 + 64L * k4, wx + 64L * k4, 64);
        }
        for (int j = 0; j < npair; j++)
          for (int hf = 0; hf < 2; hf++) {
            const long d = KX / 4 + j;
            if (j < n8[hf]) {
              const int jj = hf * cap + j;
              k2[2 * d + hf] = l8k[jj];
              memcpy(w2 + 64 * d + 32 * hf, l8w + 32L * jj, 32);
            } else
              k2[2 * d + hf] = 0; /* zero weights (amalloc zeroes) */
          }
        free(l8k);
        free(l8w);
      }
      /* inline variant: each main step followed by its 16-channel residual pieces (same activation offset) */
      {
        int n3 = KX / 4;
        for (int k4 = 0; k4 < KX / 4; k4++) n3 += wcs_pieces(x, X, pn * 16, 16, k4, pc);
        x->nstep3[X][pn] = n3;
        int32_t *k3 = x->ko3[X][pn] = (int32_t *)amalloc((size_t)n3 * 4);
        int8_t *w3 = x->wx3[X][pn] = (int8_t *)amalloc((size_t)n3 * 64);
        int d = 0;
        for (int k4 = 0; k4 < KX / 4; k4++) {
          k3[d] = 4 * k4;
          memcpy(w3 + 64L * d, wx + 64L * k4, 64);
          d++;
          const int m = wcs_pieces(x, X, pn * 16, 16, k4, pc);
          for (int p2 = 0; p2 < m; p2++, d++) {
            k3[d] = 4 * k4;
            memcpy(w3 + 64L * d, pc[p2], 64);
          }
        }
      }
    }
  }
  /* difference-slot weight matrices (distinct masks) for the carries */
  x->ngm = 0;
  for (int k = 0; k < NDIFF; k++) {
    const int mask = cl_taps[k_cls[k]][k_slot[k]];
    int m = 0;
    while (m < x->ngm && x->gm_mask[m] != mask) m++;
    if (m == x->ngm) x->gm_mask[x->ngm++] = mask;
    x->k_gm[k] = m;
  }
  x->G16 = (int16_t *)amalloc((size_t)x->ngm * C * OC * 2);
  for (int m = 0; m < x->ngm; m++)
    for (int c = 0; c < C; c++)
      for (int oc = 0; oc < OC; oc++) /* per 16 channels: pairs (G[j], G[j + 8]) */
        x->G16[((long)m * C + c) * OC + (oc & ~15) + 2 * (oc & 7) + ((oc >> 3) & 1)] = (int16_t)gsum(x, x->gm_mask[m], oc, c);
  int gmax = 1;
  for (long j = 0; j < (long)x->ngm * C * OC; j++) gmax = abs(x->G16[j]) > gmax ? abs(x->G16[j]) : gmax;
  x->c16cap = 32767 / gmax;
  /* static bias: -128 x sum over channels of the difference slots' full weights */
  int32_t *bcl = (int32_t *)amalloc((size_t)NCLS * OC * 4);
  for (int X = 0; X < NCLS; X++)
    for (int oc = 0; oc < OC; oc++) {
      long s = 0;
      for (int sl = 0; sl < ncl_slots[X]; sl++)
        if (cl_diff[X][sl])
          for (int c = 0; c < C; c++) s += gsum(x, cl_taps[X][sl], oc, c);
      bcl[X * OC + oc] = (int32_t)(-128 * s);
    }
  x->obias = (int32_t *)amalloc((size_t)4 * OC * 4);
  for (int p = 0; p < 4; p++)
    for (int oc = 0; oc < OC; oc++) {
      int32_t s = 0;
      for (int u = 0; u < 4; u++) s += bcl[pos_cls[p][u] * OC + oc];
      x->obias[p * OC + oc] = s;
    }
  /* scratch */
  x->patch = (uint8_t *)amalloc((size_t)WCS_PR * WCS_PW * C + 256) + g_poff; /* -o: patch offset (4K-alias tests) */
  x->blk = (uint8_t *)amalloc((size_t)x->GB * 6 * 25 * C);
  for (int X = 0; X < NCLS; X++) x->cls[X] = x->blk + (long)cl_off[X] * C;
  /* per carry word: accumulator offset, G16 offset (lane 0), sign word index, mixed flag, operand bytes */
  const int NW = 6 * x->NCH * NWORD;
  x->w_g = (int32_t *)amalloc((size_t)NW * 4);
  x->w_s = (int32_t *)amalloc((size_t)NW * 4);
  x->w_pos = (int32_t(*)[2])amalloc((size_t)NW * 8);
  x->w_npos = (int32_t *)amalloc((size_t)NW * 4);
  x->w_r0 = (int32_t *)amalloc((size_t)NW * 4);
  x->w_r1 = (int32_t *)amalloc((size_t)NW * 4);
  x->bkcap = 6 * C + 8; /* a row is fed by at most 6 carry words per 32-channel chunk */
  x->bk = (int32_t *)amalloc((size_t)24 * x->bkcap * 4);
  x->bn = (int32_t *)amalloc(32 * 4);
  x->w_mix = (uint32_t *)amalloc((size_t)NW * 4);
  x->w_op = (const uint8_t **)amalloc((size_t)NW * sizeof(uint8_t *));
  for (int i = 0; i < 6; i++)
    for (int q = 0; q < x->NCH; q++)
      for (int kk = 0; kk < NWORD; kk++) {
        const int w = (i * x->NCH + q) * NWORD + kk, k = kk < 16 ? kk : 3 * (kk - 16);
        int np = 0;
        for (int p = 0; p < 4; p++)
          for (int u = 0; u < 4; u++)
            if (pos_cls[p][u] == k_cls[k]) x->w_pos[w][np++] = p;
        if (np == 1) x->w_pos[w][1] = x->w_pos[w][0];
        x->w_npos[w] = np;
        x->w_r0[w] = 4 * i + x->w_pos[w][0];
        x->w_r1[w] = 4 * i + x->w_pos[w][1];
        x->w_g[w] = (x->k_gm[k] * C + q * 32) * OC;
        x->w_s[w] = (i * x->NCH + q) * 16 + k;
        x->w_mix[w] = (k < 12 && k % 3 == 0) ? 0xFFFFFFFFu : 0u;
        x->w_op[w] = x->cls[k_cls[k]] + 25L * C * i + (long)k_slot[k] * C + 32L * q;
      }
  x->wd2 = (struct wcs_wd *)amalloc((size_t)NW * sizeof(struct wcs_wd));
  for (int w = 0; w < NW; w++) {
    struct wcs_wd *d = x->wd2 + w;
    d->op = x->w_op[w];
    d->gb2 = 2 * x->w_g[w];
    d->sidx = x->w_s[w];
    d->mix = x->w_mix[w];
    d->r0 = (int16_t)x->w_r0[w];
    d->r1 = (int16_t)x->w_r1[w];
    d->d1 = (int16_t)(x->w_npos[w] - 1);
  }
  x->cw = (uint32_t *)amalloc((size_t)NW * 4);
  x->sw = (uint32_t *)amalloc((size_t)6 * x->NCH * 16 * 4);
  x->wl = (uint16_t *)amalloc((size_t)(NW + 16) * 2);
  x->pl = (wcs_ent *)amalloc((size_t)12 * C * NWORD * sizeof(wcs_ent) + 64);
  x->nl = (wcs_ent *)amalloc((size_t)12 * C * NWORD * sizeof(wcs_ent) + 64);
  x->accp = (int32_t *)amalloc((size_t)x->GB * NCLS * 6 * 16 * 4);
  x->c16 = (int16_t *)amalloc((size_t)x->GB * 24 * OC * 2);
  x->c32 = (int32_t *)amalloc((size_t)x->GB * 24 * OC * 4);
  x->nslow = (long *)amalloc(sizeof(long));
}

/* scalar reference: same tile grid, independent re-grid and direct 3 x 3 sums */
static void wcs_ref(const wcs_t *x, int32_t *ref) {
  const int C = x->C, OC = x->OC, H = x->H, W = x->W;
  const int S = x->S, PR = x->PR, PW = x->PW;
  uint8_t *pc = (uint8_t *)amalloc((size_t)WCS_PR * WCS_PW * C);
  for (int rp = 0; rp < x->NRP; rp++)
    for (int t = 0; t < x->TPR; t++) {
      const int ih0 = 2 * S * rp - 1, iw0 = 6 * S * t - 1;
      float DT = 0.0f;
      for (int r = 0; r < PR; r++)
        for (int j = 0; j < PW; j++) {
          const int ih = ih0 + r, iw = iw0 + j;
          if (ih >= 0 && ih < H && iw >= 0 && iw < W && x->D[(long)ih * W + iw] > DT) DT = x->D[(long)ih * W + iw];
        }
      if (!(DT > 0.0f)) DT = 1.0f;
      const float inv = 1.0f / DT, k15 = inv * 32768.0f;
      int upad = (int)lrintf(-x->L * inv);
      upad = upad < 0 ? 0 : (upad > 255 ? 255 : upad);
      for (int r = 0; r < PR; r++)
        for (int j = 0; j < PW; j++) {
          const int ih = ih0 + r, iw = iw0 + j;
          uint8_t *d = pc + ((long)r * PW + j) * C;
          if (ih >= 0 && ih < H && iw >= 0 && iw < W) {
            const volatile float prod = x->D[(long)ih * W + iw] * k15;
            long M = lrintf(prod);
            if (M > 32767) M = 32767;
            for (int c = 0; c < C; c++) d[c] = (uint8_t)(((long)x->U[((long)ih * W + iw) * C + c] * M + 16384) >> 15);
          } else {
            memset(d, upad, (size_t)C);
          }
        }
      for (int orow = 0; orow < 2; orow++)
        for (int i = 0; i < 6; i++)
          for (int oc = 0; oc < OC; oc++) {
            int32_t s = 0;
            for (int kh = 0; kh < 3; kh++)
              for (int kw = 0; kw < 3; kw++) {
                const uint8_t *a = pc + ((long)(S * orow + kh) * PW + S * i + kw) * C;
                const int8_t *w = x->Wt + (long)oc * C * 9 + kh * 3 + kw;
                for (int c = 0; c < C; c++) s += (int32_t)a[c] * w[c * 9];
              }
            ref[((long)(2 * rp + orow) * x->OWp + 6 * t + i) * OC + oc] = s;
          }
    }
}

/* ------------------------------------------------------------------------------------------ main */
static double now_s(void) {
  LARGE_INTEGER f, c;
  QueryPerformanceFrequency(&f);
  QueryPerformanceCounter(&c);
  return (double)c.QuadPart / (double)f.QuadPart;
}
static int cmp_u64(const void *a, const void *b) {
  const uint64_t x = *(const uint64_t *)a, y = *(const uint64_t *)b;
  return x < y ? -1 : x > y;
}
static void sort_desc(const long *key, int n, int *idx) { /* stable: by key descending, then index */
  for (int i = 0; i < n; i++) idx[i] = i;
  for (int i = 1; i < n; i++) {
    const int v = idx[i];
    int j = i - 1;
    while (j >= 0 && key[idx[j]] < key[v]) {
      idx[j + 1] = idx[j];
      j--;
    }
    idx[j + 1] = v;
  }
}

#define NV 10
static const char *vname[NV] = {"direct",        "wino P+B",        "wino P+L",     "wino I+B",       "wino I+L",
                                 "wino no-resid", "wino P+B no-carry", "direct no-fill", "wino P+B no-fill",
                                 "wino fill+xform"};
/* winograd configurations: residual layout P (8-channel pieces paired, second loop) or I (16-channel pieces inline in
 * K order); carries B (row buckets summed in registers) or L (entry lists added to the int16 rows in memory) */
static const int cfg_flags[4] = {WCS_PAIRED, WCS_PAIRED | WCS_OLDCARRY, WCS_INLINE, WCS_INLINE | WCS_OLDCARRY};
/* -f MB (cold mode): before every timed run, sweep an MB-sized buffer (read-modify-write per line, so it evicts the
 * L3 = 36 MB on this part), then re-read the layer input (codes and grids), which the previous layer of a network
 * leaves warm: weights, winograd tables and carry rows then start where a network run finds them */
static uint8_t *g_fbuf;
static size_t g_fsz;
static volatile uint32_t g_sink;
static void wcs_cold(const wcs_t *x) {
  if (!g_fsz) return;
  for (size_t i = 0; i < g_fsz; i += 64) g_fbuf[i]++;
  uint32_t s = 0;
  const size_t nu = (size_t)x->H * x->W * x->C, nd = (size_t)x->H * x->W * 4;
  for (size_t i = 0; i < nu; i += 64) s += x->U[i];
  for (size_t i = 0; i < nd; i += 64) s += ((const uint8_t *)x->D)[i];
  g_sink = s;
}

static uint64_t run_variant(const wcs_t *x, int v, int32_t *od, int32_t *ow) {
  wcs_cold(x);
  const uint64_t t0 = __rdtsc();
  switch (v) {
  case 0: run_direct(x, od, NULL, 0); break;
  case 1: case 2: case 3: case 4: run_wino(x, ow, NULL, cfg_flags[v - 1]); break;
  case 5: run_wino(x, ow, NULL, WCS_NORES); break;
  case 6: run_wino(x, ow, NULL, WCS_PAIRED | WCS_NOCARRY); break;
  case 7: run_direct(x, od, NULL, WCS_NOFILL); break;
  case 8: run_wino(x, ow, NULL, WCS_PAIRED | WCS_NOFILL); break;
  case 9: run_wino(x, ow, NULL, WCS_PAIRED | WCS_XONLY); break;
  }
  return __rdtsc() - t0;
}

int main(int argc, char **argv) {
  int reps = 60, cpu = 11, sort = 3, nf = 0, gb = 0;
  /* -o bytes: patch buffer offset */
  const char *files[64];
  for (int a = 1; a < argc; a++) {
    if (!strcmp(argv[a], "-r") && a + 1 < argc) reps = atoi(argv[++a]);
    else if (!strcmp(argv[a], "-c") && a + 1 < argc) cpu = atoi(argv[++a]);
    else if (!strcmp(argv[a], "-s") && a + 1 < argc) sort = atoi(argv[++a]);
    else if (!strcmp(argv[a], "-o") && a + 1 < argc) g_poff = atoi(argv[++a]);
    else if (!strcmp(argv[a], "-g") && a + 1 < argc) gb = atoi(argv[++a]);
    else if (!strcmp(argv[a], "-f") && a + 1 < argc) g_fsz = (size_t)atoi(argv[++a]) << 20;
    else if (nf < 64) files[nf++] = argv[a];
  }
  if (g_fsz) {
    g_fbuf = (uint8_t *)amalloc(g_fsz);
    memset(g_fbuf, 1, g_fsz);
  }
  if (!nf) {
    fprintf(stderr, "usage: wcs_bench [-r reps] [-c cpu] [-s sort 0..3, default 3] [-g groups per weight pass, default "
                    "auto] [-f MB: cold mode, sweep MB before each timed run] [-o patch offset] wcs_<layer>_<image>.bin ...\n"
                    "  sort: 0 none, 1 channels by overflow count, 2 + halves alternated, 3 + best half split per panel\n");
    return 1;
  }
  for (int v = 0; v < 256; v++) {
    int n = 0;
    for (int b = 0; b < 8; b++)
      if (v >> b & 1) nzlut[v][n++] = (uint8_t)b;
  }
  SetThreadAffinityMask(GetCurrentThread(), 1ull << cpu);
  SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST);
  const unsigned long long c0 = __rdtsc();
  const double q0 = now_s();
  while (now_s() - q0 < 0.05) {
  }
  const double ghz = (double)(__rdtsc() - c0) / (now_s() - q0) / 1e9;
  printf("cpu %d, tsc %.3f GHz, reps %d, channel sort %d, groups per weight pass %s, %s\n", cpu, ghz, reps, sort,
         gb > 0 ? "fixed (-g)" : "auto", g_fsz ? "COLD (cache sweep + input re-read before every timed run)" : "warm");
  double sp_min_sum = 0, sp_med_sum = 0;
  for (int f = 0; f < nf; f++) {
    FILE *fp = fopen(files[f], "rb");
    char mg[4];
    int32_t hd[5];
    float L;
    if (!fp || fread(mg, 1, 4, fp) != 4 || memcmp(mg, "WCS1", 4) || fread(hd, 4, 5, fp) != 5 || fread(&L, 4, 1, fp) != 1) {
      fprintf(stderr, "%s: not a WCS1 file\n", files[f]);
      return 1;
    }
    const int H = hd[0], W = hd[1], C = hd[2], OC = hd[3], S = hd[4];
    if (S != 2 && S != 1) {
      fprintf(stderr, "%s: stride %d (this bench implements strides 1 and 2)\n", files[f], S);
      return 1;
    }
    wcs_set_taps(S);
    uint8_t *U0 = (uint8_t *)amalloc((size_t)H * W * C);
    float *D = (float *)amalloc((size_t)H * W * 4);
    int8_t *W0 = (int8_t *)amalloc((size_t)OC * C * 9);
    if (fread(U0, 1, (size_t)H * W * C, fp) != (size_t)H * W * C || fread(D, 4, (size_t)H * W, fp) != (size_t)H * W ||
        fread(W0, 1, (size_t)OC * C * 9, fp) != (size_t)OC * C * 9) {
      fprintf(stderr, "%s: short file\n", files[f]);
      return 1;
    }
    fclose(fp);
    /* channel relabelling: input and output channels sorted by transformed-weight overflow counts (descending) */
    int *pi = (int *)amalloc((size_t)C * 4), *po = (int *)amalloc((size_t)OC * 4);
    {
      wcs_t tmp;
      memset(&tmp, 0, sizeof(tmp));
      tmp.C = C, tmp.Wt = W0;
      long *ec = (long *)amalloc((size_t)C * sizeof(long)), *eo = (long *)amalloc((size_t)OC * sizeof(long));
      if (sort >= 1 && sort <= 3) /* 4: no sort (stable sort of zero keys = identity), half split only */
        for (int X = 4; X < NCLS; X++)
          for (int s = 0; s < ncl_slots[X]; s++)
            for (int oc = 0; oc < OC; oc++)
              for (int c = 0; c < C; c++) {
                const int G = gsum(&tmp, cl_taps[X][s], oc, c);
                if (G > 127 || G < -128) ec[c]++, eo[oc]++;
              }
      sort_desc(ec, C, pi);
      sort_desc(eo, OC, po);
      if (sort == 2) /* within each 16-channel panel, alternate the sorted channels between the two 8-channel halves */
        for (int pn = 0; pn < OC / 16; pn++) {
          int t16[16];
          for (int j = 0; j < 16; j++) t16[(j & 1) ? 8 + j / 2 : j / 2] = po[16 * pn + j];
          memcpy(po + 16 * pn, t16, sizeof(t16));
        }
    }
    uint8_t *U = (uint8_t *)amalloc((size_t)H * W * C);
    int8_t *Wt = (int8_t *)amalloc((size_t)OC * C * 9);
    for (long p = 0; p < (long)H * W; p++)
      for (int c = 0; c < C; c++) U[p * C + c] = U0[p * C + pi[c]];
    for (int oc = 0; oc < OC; oc++)
      for (int c = 0; c < C; c++)
        for (int k = 0; k < 9; k++) Wt[((long)oc * C + c) * 9 + k] = W0[((long)po[oc] * C + pi[c]) * 9 + k];
    if (sort == 3 || sort == 4) { /* within each panel the split into two halves of 8 that minimizes the paired
                      * residual steps (exhaustive over the 6435 splits) */
      wcs_t tmp;
      memset(&tmp, 0, sizeof(tmp));
      tmp.C = C, tmp.Wt = Wt;
      const int nk = 2 * C / 4 * 4 + C / 4; /* K4 groups of the S classes: 4 x (2C / 4) + C / 4 */
      uint8_t *pc = (uint8_t *)amalloc((size_t)16 * nk);
      for (int pn = 0; pn < OC / 16; pn++) {
        for (int o = 0; o < 16; o++) {
          int col = 0;
          for (int X = 4; X < NCLS; X++)
            for (int k4 = 0; k4 < ncl_slots[X] * C / 4; k4++, col++) {
              int mx = 0;
              for (int b = 0; b < 4; b++) {
                const int k = 4 * k4 + b, sl = k / C, c = k % C;
                int rem = gsum(&tmp, cl_taps[X][sl], 16 * pn + o, c), n = 0;
                rem -= clamp8(rem);
                while (rem) rem -= clamp8(rem), n++;
                mx = n > mx ? n : mx;
              }
              pc[o * nk + col] = (uint8_t)mx;
            }
        }
        long best = -1;
        unsigned bm = 0;
        for (unsigned m = 0; m < 65536; m++) {
          if (__builtin_popcount(m) != 8 || !(m & 1)) continue;
          long cost = 0;
          int col = 0;
          for (int X = 4; X < NCLS; X++) {
            int n0 = 0, n1 = 0;
            for (int k4 = 0; k4 < ncl_slots[X] * C / 4; k4++, col++) {
              int m0 = 0, m1 = 0;
              for (int o = 0; o < 16; o++) {
                const int v = pc[o * nk + col];
                if (m >> o & 1) m0 = v > m0 ? v : m0;
                else
                  m1 = v > m1 ? v : m1;
              }
              n0 += m0, n1 += m1;
            }
            cost += n0 > n1 ? n0 : n1;
          }
          if (best < 0 || cost < best) best = cost, bm = m;
        }
        int t16[16], a = 0, b2 = 8;
        for (int o = 0; o < 16; o++) t16[(bm >> o & 1) ? a++ : b2++] = po[16 * pn + o];
        memcpy(po + 16 * pn, t16, sizeof(t16));
      }
      for (int oc = 0; oc < OC; oc++)
        for (int c = 0; c < C; c++)
          for (int k = 0; k < 9; k++) Wt[((long)oc * C + c) * 9 + k] = W0[((long)po[oc] * C + pi[c]) * 9 + k];
    }
    wcs_t *x = (wcs_t *)amalloc(sizeof(wcs_t));
    x->H = H, x->W = W, x->C = C, x->OC = OC, x->L = L, x->U = U, x->D = D, x->Wt = Wt, x->S = S;
    /* auto: one group per weight pass while the transformed weights fit in L2 (25 C OC <= 1.5 MB), else 4 */
    x->GB = gb > 0 ? (gb > WCS_MAXGB ? WCS_MAXGB : gb) : (25L * C * OC <= 1572864 ? 1 : 4);
    wcs_setup(x);
    const size_t nout = (size_t)2 * x->NRP * x->OWp * OC;
    int32_t *ref = (int32_t *)amalloc(nout * 4), *od = (int32_t *)amalloc(nout * 4), *ow = (int32_t *)amalloc(nout * 4);
    wcs_ref(x, ref);
    run_direct(x, od, NULL, 0);
    /* every winograd configuration that is timed, plus the 16-channel residual list after the main steps */
    long dd = 0, dw = 0, first = -1;
    for (int oh = 0; oh < x->OH; oh++)
      for (int owi = 0; owi < x->OW; owi++)
        for (int oc = 0; oc < OC; oc++) {
          const long e = ((long)oh * x->OWp + owi) * OC + oc;
          dd += od[e] != ref[e];
        }
    for (int cf = 0; cf < 5; cf++) {
      memset(ow, 0x5A, nout * 4);
      run_wino(x, ow, NULL, cf < 4 ? cfg_flags[cf] : 0);
      for (int oh = 0; oh < x->OH; oh++)
        for (int owi = 0; owi < x->OW; owi++)
          for (int oc = 0; oc < OC; oc++) {
            const long e = ((long)oh * x->OWp + owi) * OC + oc;
            if (ow[e] != ref[e]) {
              if (first < 0) first = e;
              dw++;
            }
          }
    }
    const char *nm = files[f];
    for (const char *p = files[f]; *p; p++)
      if (*p == '/' || *p == '\\') nm = p + 1;
    printf("\n== %s: %dx%dx%d -> %d, stride %d, out %dx%d, %ld tiles (%d per row pair), %ld groups of 6 blocks, %d per "
           "weight pass\n", nm, C, H, W, OC, S, x->OH, x->OW, x->ntiles, x->TPR, x->ngroups, x->GB);
    printf("exactness over %d outputs: direct vs ref %ld diffs, winograd (5 configurations) vs ref %ld diffs -> %s\n",
           x->OH * x->OW * OC, dd, dw, (dd == 0 && dw == 0) ? "EXACT" : "MISMATCH (kill)");
    if (first >= 0)
      printf("  first mismatch at out[%ld][%ld][%ld]: ref %d wino %d direct %d\n", first / OC / x->OWp, first / OC % x->OWp,
             first % OC, ref[first], ow[first], od[first]);
    /* static VNNI counts */
    const double vd = (double)x->ntiles * 2 * x->npn * (9.0 * C / 4) * 12;
    const double vm = (double)x->ngroups * x->npn * (25.0 * C / 4) * 12, vr = (double)x->ngroups * x->nres_tot * 12;
    const double v8 = (double)x->ngroups * x->nres8 * 6;
    printf("VNNI per layer: direct %.3f M; winograd class GEMMs %.3f M (%.3f of direct) + residual steps %.3f M (+%.2f%% "
           "of the class GEMMs; %ld 16-channel steps over %d panels; 8-channel granularity would need %.3f M) = %.3f of "
           "direct\n",
           vd / 1e6, vm / 1e6, vm / vd, vr / 1e6, 100 * vr / vm, x->nres_tot, x->npn, v8 / 1e6, (vm + vr) / vd);
    const double vp = (double)x->ngroups * x->nres_pair * 12;
    printf("  paired 8-channel residual layout (P): %ld steps, %.3f M VNNI (+%.2f%%) = %.3f of direct; inline 16-channel "
           "(I): %.3f M = %.3f of direct\n",
           x->nres_pair, vp / 1e6, 100 * vp / vm, (vm + vp) / vd, vr / 1e6, (vm + vr) / vd);
    /* carry statistics */
    double cnt[NWORD];
    wcs_stats(x, cnt);
    const double nbc = (double)x->ngroups * 6 * C;
    double cv = 0, ce = 0, cmx = 0, c1a = 0, c1s = 0;
    for (int k = 0; k < NWORD; k++) {
      ce += cnt[k];
      if (k < 16) cv += cnt[k];
      if (k < 12 && k % 3 == 0) cmx += cnt[k];
      else if (k < 12) c1a += cnt[k];
      else if (k < 16) c1s += cnt[k];
    }
    printf("carries per (block, channel): %.4f nonzero h (%.4f entries, |h| = 2 counted twice) of 16 differences; rate per "
           "value: mixed 2-D %.4f, 1-D (A classes) %.4f, 1-D (S classes) %.4f; |h| = 2: %.5f per mixed value\n",
           cv / nbc, ce / nbc, cmx / (4 * nbc), c1a / (8 * nbc), c1s / (4 * nbc),
           (cnt[16] + cnt[17] + cnt[18] + cnt[19]) / (4 * nbc));
    /* interleaved timing */
    uint64_t *cyc = (uint64_t *)amalloc((size_t)NV * reps * 8);
    for (int w = 0; w < 2; w++)
      for (int v = 0; v < NV; v++) run_variant(x, v, od, ow);
    for (int r = 0; r < reps; r++)
      for (int v = 0; v < NV; v++) cyc[v * reps + r] = run_variant(x, v, od, ow);
    double mn[NV], md[NV];
    for (int v = 0; v < NV; v++) {
      qsort(cyc + (long)v * reps, (size_t)reps, 8, cmp_u64);
      mn[v] = cyc[(long)v * reps] / (ghz * 1e3);
      md[v] = cyc[(long)v * reps + reps / 2] / (ghz * 1e3);
    }
    printf("time per layer (us, min / median of %d interleaved reps):\n", reps);
    for (int v = 0; v < NV; v++) printf("  %-18s %9.1f / %9.1f\n", vname[v], mn[v], md[v]);
    int best = 1;
    for (int v = 2; v <= 4; v++)
      if (mn[v] < mn[best]) best = v;
    printf("speedup direct / winograd: P+B %.3f, P+L %.3f, I+B %.3f, I+L %.3f (min); best %s %.3fx (min), %.3fx (median)\n",
           mn[0] / mn[1], mn[0] / mn[2], mn[0] / mn[3], mn[0] / mn[4], vname[best], mn[0] / mn[best], md[0] / md[best]);
    printf("  median differences vs P+B: residual VNNIs %.1f us, carries %.1f us, fill + transform %.1f us (direct fill "
           "%.1f us)\n",
           md[1] - md[5], md[1] - md[6], md[1] - md[8], md[0] - md[7]);
    sp_min_sum += mn[0] / mn[best];
    sp_med_sum += md[0] / md[best];
    /* instrumented split */
    uint64_t pd[8] = {0}, pw[8] = {0};
    const int PR = 10;
    long carr = 0;
    for (int r = 0; r < PR; r++) {
      wcs_cold(x);
      run_direct(x, od, pd, 0);
      wcs_cold(x);
      carr = run_wino(x, ow, pw, cfg_flags[best - 1]);
    }
    const double us = 1.0 / (ghz * 1e3 * PR);
    printf("split (rdtsc-instrumented, us per layer): direct fill %.1f, GEMM %.1f (sum %.1f)\n", pd[0] * us, pd[1] * us,
           (pd[0] + pd[1]) * us);
    printf("  winograd (%s) fill %.1f, transform %.1f, class GEMMs + residual %.1f, carry decode %.1f, carry apply %.1f, "
           "output transform %.1f (sum %.1f); %ld carry entries per layer\n", vname[best],
           pw[0] * us, pw[1] * us, pw[2] * us, pw[3] * us, pw[4] * us, pw[5] * us,
           (pw[0] + pw[1] + pw[2] + pw[3] + pw[4] + pw[5]) * us, carr);
    printf("  int16 carry rows: cap %d entries per row; groups that took the int32 fallback: %ld over all runs\n", x->c16cap,
           x->nslow[0]);
  }
  printf("\nmean speedup over %d files: %.3fx (min), %.3fx (median)\n", nf, sp_min_sum / nf, sp_med_sum / nf);
  return 0;
}
