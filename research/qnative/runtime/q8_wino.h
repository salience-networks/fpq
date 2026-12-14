/* q8_wino.h: carry-sparse nested F(2,2) Winograd body for 3 x 3 pad-1 int8 convs (stride 1 or 2) that read
 * quantize-once codes. A drop-in alternative to q8_kernels.h's two-phase K x K body (q8_kxk_body2s) for wide layers.
 * Include after q8_kernels.h (pt2n_runtime.h includes that at its end).
 *
 * What differs from q8_kxk_body2s: output rows are taken in PAIRS. A 2-row tile is 2 output rows x 6 output columns
 * (3 blocks of 2 x 2 outputs); its input codes are re-gridded to ONE tile step D_T = max producer step over the
 * receptive field of both rows' valid outputs (q8_kxk_body2s: one D_T per row). Everything else is the same code
 * path: the same re-grid arithmetic, the same integer accumulators (exact, see below), the same epilogue
 * (z = D_T sw acc + bq, residual, q8_act_ps, running max, fp32 row) and the same quantize-once flush (q8_qo_flush),
 * so for the same int32 accumulators the outputs are bit-identical (wcs_q8w_test.c: dmode 1 is the direct 2-row
 * reference with this fill and epilogue; dmode 2 the 1-row grids, bit-identical to q8_conv).
 *
 * The integer math (research/kernels/wcs_bench.c; tables: research/qnative/wino_prep.py). Per 2 x 2 output block
 * and input channel the 3 x 3 conv is 25 products in 9 accumulator classes instead of 36 (direct):
 *   A00 A01 A10 A11 (4 slots each), S01 S10 S12 S21 (2 slots), S11 (1 slot); y00 = A00 + S01 + S10 + S11,
 *   y01 = A01 + S01 + S12 + S11, y10 = A10 + S10 + S21 + S11, y11 = A11 + S12 + S21 + S11.
 * A slot's weight is the sum of the taps in its mask (|G| <= 508), split into an s8 main part and s8 residual pieces
 * (paired residual steps: 8-channel halves of a 16-channel panel share a step). A slot's activation is a raw u8 code
 * or a difference of codes t = a - b (2-D: (a - b) - (c - d)), fed to vpdpbusd as the byte o = (t + 128) mod 256,
 * t = o - 128 + 256 h. The -128 sum G terms are the static bias obias; the carries h (rare: |t| > 127) are found by
 * the transform as bit masks per 32 channels and added as 256 h G from int16 rows (c16; a group whose carry row
 * could exceed int16 takes the exact int32 fallback q8w_slow32). The class sums plus obias plus the carries equal
 * the direct int32 accumulator exactly (no rounding anywhere).
 *
 * Interface (code generator, stage B): a layer that satisfies q8w_ok() runs as
 *     { q8w_conv_t c = {.c = {<the q8_conv_t fields codegen emits for q8_conv>}, .wt = g_weights + <blob offset>,
 *                       .task = <Q8W_SPEC_TASK name>}; q8w_conv(&c); }
 * with Q8W_SPEC_TASK(name, g_weights + <blob offset>, <the same q8_conv_t fields>) among the task functions.
 * .wt: wino_prep.wino_tables(Q, stride) added to the weight blob (64-byte aligned). .c.w (the direct packed weights)
 * is only read by the reference modes (dmode 1, 2) and may be NULL. The input must be per-pixel quantize-once codes
 * (qi, one segment); the output is anything q8_kxk_body2s supports (qo codes + steps, y_store, residual).
 * Scratch: one buffer per thread (q8w_acquire), allocated on first use and kept (about 1.4 MB for 512 -> 512 with
 * 4 groups per weight pass).
 * Threads: tasks are contiguous ranges of 2-row tiles (row pair, column tile) of the image; each tile's arithmetic
 * is independent of the grouping, so the results do not depend on the thread count (q8w_plan).
 * Multi-thread (stage C): the class weights are ~2.8x the direct weights, and at 8 / 16 threads every core fills
 * its L2 with them at the start of the layer, from L3 or DRAM (the tables of YOLO26m do not stay in L3 between
 * images). The tables are therefore stored panel-major, in the order a pass reads them, and the microkernel
 * prefetches Q8W_PFD bytes ahead (q8w_ukr); see q8w_plan for the task sizes. */
#ifndef Q8_WINO_H
#define Q8_WINO_H

#define Q8W_MAGIC 0x31534357 /* 'WCS1' */
#define Q8W_NCLS 9
#define Q8W_NWORD 20  /* carry words per (block, 32-channel chunk): 16 carry masks + 4 |h| = 2 masks */
#define Q8W_MAXGB 16  /* groups (2 tiles = 6 blocks) per weight pass */
#define Q8W_DIRGB 4   /* tests: groups per batch of the direct reference modes */
#ifndef Q8W_PASS_BYTES /* L2 budget of one pass's data (blocks, carry rows, fp32 rows, accumulators) */
#define Q8W_PASS_BYTES (1536L * 1024)
#endif
/* equal task shares of tile pairs when the threads fit on the fastest cores, as the other int8 layers (Q8_TBAL and
   q8_tbal_on in q8_kernels.h); the tuning build and the test harness's kernel snapshot keep tpt */
#if Q8_TBAL && !defined(Q8W_TUNE)
#define Q8W_TBAL 1
#else
#define Q8W_TBAL 0
#endif

typedef struct { /* wino_prep.py header (int32[64]) */
  int32_t magic, version, C, OC, S, npn, NCH, ngm, c16cap, gb, cmode, NW, off_obias, off_g16, off_wd, off_steps, gmax,
      total, nres;
} q8w_hdr_t;
typedef struct { /* carry word record: operand bytes, G16 row, sign word, carry rows fed */
  int32_t opo, gb2, sidx;
  uint32_t mix;
  int16_t r0, r1, d1, pad;
} q8w_rec_t;
typedef struct {
  int32_t acc, g; /* carry row offset (row * OC), G16 offset */
} q8w_ent_t;

typedef struct {
  q8_conv_t c;         /* the layer, exactly as the code generator emits it for q8_conv */
  const uint8_t *wt;   /* wino_prep.wino_tables blob */
  int dmode;           /* 0 Winograd; tests: 1 direct on the 2-row grid, 2 direct on 1-row grids, 3 Winograd with
                          every group through the int32 carry fallback */
  int32_t *dbg_acc;    /* tests: the final int32 accumulators [pixel][OC] */
  pt2n_task_fn task;   /* per-layer task (Q8W_SPEC_TASK) or NULL */
  long tpt, ntasks;    /* derived by q8w_conv (q8w_plan): 2-row tiles per task, tasks */
  int gb;              /* derived by q8w_plan: groups (2 tiles) per weight pass */
  const char *tag;     /* node name (Q8W_CHECK reports) */
} q8w_conv_t;

/* the shapes the body supports (the code generator's selection adds the measured-speedup rule, wcs_select.py).
 * Receptive-field row windows (RFW, q8_kernels.h round 13, which defines Q8_RFW_RP): the body reads per-pixel codes
 * and writes per-pixel codes, so neither its input nor its output may be stored as windows. */
PT2N_INLINE int q8w_ok(const q8_conv_t *c) {
  return c->KH == 3 && c->KW == 3 && c->SH == c->SW && (c->SH == 1 || c->SH == 2) && c->PH == 1 && c->PW == 1 &&
         c->IC % 32 == 0 && c->IC <= 1024 && c->OC % 16 == 0 && c->OC <= 1024 && c->qi && c->qi_nseg == 1 &&
#ifdef Q8_RFW_RP
         !c->rfw_in && !c->rfw_out &&
#endif
         !c->taps && !c->img && c->OH == (c->IH - 1) / c->SH + 1 && c->OW == (c->IW - 1) / c->SW + 1;
}

/* ------------------------------------------------------------------------------------------ scratch */
/* one buffer per thread, grown on demand and kept: every task a thread runs reuses it, so a task's blocks, carry rows
 * and fp32 rows stay in that core's L2 (a shared pool of buffers let a task pick up one whose lines sat modified in
 * another core's L2) */
typedef struct {
  void *raw;
  uint8_t *p;
  size_t n;
} q8w_buf_t;
static _Thread_local q8w_buf_t q8w_tls;
static uint8_t *q8w_grow(q8w_buf_t *s, size_t n) {
  if (s->n < n) {
    free(s->raw);
    s->raw = malloc(n + 64);
    if (!s->raw) abort();
    s->p = (uint8_t *)(((uintptr_t)s->raw + 63) & ~(uintptr_t)63);
    s->n = n;
  }
  return s->p;
}
#ifdef Q8W_TUNE /* experiments (wcs_q8w_test.c): overrides of the plan, the old shared buffer pool */
static int q8w_tune_gb, q8w_tune_gpt, q8w_tune_pool;
#define Q8W_NSLOT 64
typedef struct {
  _Alignas(64) _Atomic int busy;
  q8w_buf_t b;
} q8w_slot_t;
static q8w_slot_t q8w_slots[Q8W_NSLOT];
static uint8_t *q8w_acquire(size_t n, int *slot) {
  if (!q8w_tune_pool) {
    *slot = -1;
    return q8w_grow(&q8w_tls, n);
  }
  for (;;) {
    for (int i = 0; i < Q8W_NSLOT; i++) {
      q8w_slot_t *s = &q8w_slots[i];
      int z = 0;
      if (atomic_load_explicit(&s->busy, memory_order_relaxed) == 0 &&
          atomic_compare_exchange_strong_explicit(&s->busy, &z, 1, memory_order_acquire, memory_order_relaxed)) {
        *slot = i;
        return q8w_grow(&s->b, n);
      }
    }
    _mm_pause();
  }
}
static void q8w_release(int slot) {
  if (slot >= 0) atomic_store_explicit(&q8w_slots[slot].busy, 0, memory_order_release);
}
#else
PT2N_INLINE uint8_t *q8w_acquire(size_t n, int *slot) {
  *slot = -1;
  return q8w_grow(&q8w_tls, n);
}
PT2N_INLINE void q8w_release(int slot) { (void)slot; }
#endif
#ifdef Q8W_STATS /* tests: groups run, groups that needed the int32 carry fallback */
static _Atomic long q8w_stat_groups, q8w_stat_slow;
#endif
PT2N_INLINE size_t q8w_al(size_t n) { return (n + 63) & ~(size_t)63; }
PT2N_INLINE int32_t q8w_ld32(const uint8_t *p) {
  int32_t v;
  memcpy(&v, p, 4);
  return v;
}

/* ------------------------------------------------------------------------------------------ 2-row patch */
/* PR x PW pixels of C codes at input (ih0, iw0), re-gridded to the tile step D_T = max producer step over patch rows
 * [0, rv) x columns [0, jv) inside the image (the receptive field of the tile's valid outputs); every other patch pixel
 * holds the padding code (the code of the value 0 on the tile grid). The arithmetic of q8_kxk_fill / q8_fill3 /
 * q8_kxk_interior: M = min(2^15 - 1, rne(s (1 / D_T) 2^15)), code' = (code M + 2^14) >> 15. Returns D_T. */
PT2N_INLINE void q8w_rg_pix(const uint8_t *src, uint8_t *dst, const int C, const __m256i m) {
  for (int ch = 0; ch < C; ch += 32)
    _mm256_storeu_si256((__m256i *)(dst + ch), q8_rg32(_mm256_loadu_si256((const __m256i *)(src + ch)), m, m));
}
PT2N_INLINE float q8w_fill(const q8_conv_t *c, const int C, const long n, const long ih0, const long iw0, const int PR,
                           const int PW, const int rv, const int jv, uint8_t *patch) {
  const long IH = c->IH, IW = c->IW, qp = c->qi_pix, sp = c->qi_spix;
  const uint8_t *qb = c->qi + n * IH * IW * qp;
  const float *sb = c->qi_step + c->seg_slot[0] + n * IH * IW * sp;
  const int ra = ih0 < 0 ? (int)-ih0 : 0, rb = (int)PT2N_MIN((long)rv, IH - ih0); /* valid patch rows [ra, rb) */
  const int ja = iw0 < 0 ? (int)-iw0 : 0, jb = (int)PT2N_MIN((long)jv, IW - iw0); /* valid columns [ja, jb) */
  __m256 s0[5], s1[5];
  if (ra == 0 && rb == PR && ja == 0 && jb == PW && sp == 1) {
    const __m256i mh = _mm256_cmpgt_epi32(_mm256_set1_epi32(PW - 8), _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7));
    for (int r = 0; r < PR; r++) {
      const float *s = sb + (ih0 + r) * IW + iw0;
      s0[r] = _mm256_loadu_ps(s);
      s1[r] = _mm256_maskload_ps(s + 8, mh);
    }
  } else {
    for (int r = 0; r < PR; r++) {
      _Alignas(32) float st[16];
      for (int j = 0; j < 16; j++)
        st[j] = (r >= ra && r < rb && j >= ja && j < jb) ? sb[((ih0 + r) * IW + iw0 + j) * sp] : 0.0f;
      s0[r] = _mm256_load_ps(st);
      s1[r] = _mm256_load_ps(st + 8);
    }
  }
  __m256 vdt = _mm256_max_ps(s0[0], s1[0]);
  for (int r = 1; r < PR; r++) vdt = _mm256_max_ps(vdt, _mm256_max_ps(s0[r], s1[r]));
  float DT = q8_hmax(vdt);
  if (!(DT > 0.0f)) DT = 1.0f;
  const float inv = 1.0f / DT;
  int upad = (int)lrintf(-c->qi_floor * inv); /* code of the value 0 on the tile grid */
  upad = upad < 0 ? 0 : (upad > 255 ? 255 : upad);
  const __m256 k15 = _mm256_set1_ps(inv * 32768.0f);
  const __m256i lim = _mm256_set1_epi32(32767);
  for (int r = 0; r < PR; r++) {
    const __m256i M0 = _mm256_min_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(s0[r], k15)), lim);
    const __m256i M1 = _mm256_min_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(s1[r], k15)), lim);
    const __m256i MM0 = _mm256_or_si256(M0, _mm256_slli_epi32(M0, 16)), MM1 = _mm256_or_si256(M1, _mm256_slli_epi32(M1, 16));
    uint8_t *dst = patch + (long)r * PW * C;
    const int rvalid = r >= ra && r < rb;
    const uint8_t *src = rvalid ? qb + ((ih0 + r) * IW + iw0) * qp : NULL;
    for (int j = 0; j < PW; j++) {
      if (rvalid && j >= ja && j < jb)
        q8w_rg_pix(src + j * qp, dst + (long)j * C, C, q8_sel(j < 8 ? MM0 : MM1, j & 7, j & 7));
      else
        memset(dst + (long)j * C, upad, (size_t)C);
    }
  }
  return DT;
}

/* ------------------------------------------------------------------------------------------ transform */
/* one 2 x 2 output block (patch columns from cb): its 25 values per channel into the 9 class rows of B (class X at
 * B + cl_off[X] C, slot s at + s C); per 32-channel chunk q the carry masks (h != 0) and sign masks (h < 0) of the
 * 16 difference slots and the |h| = 2 masks of the 4 mixed (2-D) ones. Patch coordinates are stride-2 coordinates,
 * mapped by q8w_pm for stride 1. */
static const int q8w_cl_off[Q8W_NCLS] = {0, 4, 8, 12, 16, 18, 20, 22, 24};
PT2N_INLINE int q8w_pm(const int S, const int v) { return S == 2 ? v : (v == 1 || v == 4 ? 2 : (v == 2 ? 1 : v)); }
PT2N_INLINE void q8w_xform(const int S, const uint8_t *P, const int C, const int NCH, const int cb, uint8_t *const B,
                           uint32_t *cw, uint32_t *sw) {
  const int PW = S == 2 ? 13 : 8;
  const __m256i x80 = _mm256_set1_epi8((char)0x80), z = _mm256_setzero_si256();
  const __m256i c128 = _mm256_set1_epi16(128), cff = _mm256_set1_epi16(0xFF), two = _mm256_set1_epi8(2);
  uint8_t *const r0 = B, *const r1 = B + 4 * C, *const r2 = B + 8 * C, *const r3 = B + 12 * C, *const r4 = B + 16 * C;
  uint8_t *const r5 = B + 18 * C, *const r6 = B + 20 * C, *const r7 = B + 22 * C, *const r8 = B + 24 * C;
  Q8_NOUNROLL
  for (int q = 0; q < NCH; q++) {
    const long ch = 32L * q;
    uint32_t *cwq = cw + q * Q8W_NWORD, *swq = sw + q * 16;
#define LD(r, c) _mm256_loadu_si256((const __m256i *)(P + ((long)q8w_pm(S, r) * PW + cb + q8w_pm(S, c)) * C + ch))
#define ST(R, s, v) _mm256_storeu_si256((__m256i *)((R) + (long)(s) * C + ch), v)
    ST(r0, 3, LD(1, 1)); /* raw codes */
    ST(r1, 3, LD(1, 3));
    ST(r2, 3, LD(3, 1));
    ST(r3, 3, LD(3, 3));
    ST(r4, 1, LD(1, 2));
    ST(r5, 1, LD(2, 1));
    ST(r6, 1, LD(2, 3));
    ST(r7, 1, LD(3, 2));
    ST(r8, 0, LD(2, 2));
    /* 1-D differences a - b: byte (a - b) mod 256 ^ 0x80; carry iff a - b leaves [-128, 127] (saturation differs);
     * its sign is the operand's top bit (h = -1 iff operand >= 128) */
#define D1(R, s, k, EA, EB)                                                                                          \
  {                                                                                                                  \
    const __m256i _a = EA, _b = EB;                                                                                  \
    const __m256i wr = _mm256_sub_epi8(_a, _b);                                                                      \
    const __m256i sat = _mm256_subs_epi8(_mm256_xor_si256(_a, x80), _mm256_xor_si256(_b, x80));                      \
    ST(R, s, _mm256_xor_si256(wr, x80));                                                                             \
    cwq[k] = ~(uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(wr, sat));                                            \
  }
    D1(r0, 1, 1, LD(0, 1), LD(2, 1))
    D1(r0, 2, 2, LD(1, 0), LD(1, 2))
    D1(r1, 1, 4, LD(0, 3), LD(2, 3))
    D1(r1, 2, 5, LD(1, 4), LD(1, 2))
    D1(r2, 1, 7, LD(4, 1), LD(2, 1))
    D1(r2, 2, 8, LD(3, 0), LD(3, 2))
    D1(r3, 1, 10, LD(4, 3), LD(2, 3))
    D1(r3, 2, 11, LD(3, 4), LD(3, 2))
    D1(r4, 0, 12, LD(0, 2), LD(2, 2))
    D1(r5, 0, 13, LD(2, 0), LD(2, 2))
    D1(r6, 0, 14, LD(2, 4), LD(2, 2))
    D1(r7, 0, 15, LD(4, 2), LD(2, 2))
#undef D1
    /* 2-D mixed differences, exact in 16 bits: byte (t + 128) & 255, h = (t + 128) >> 8 in {-2..2} */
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
      W16(ml, mh, LD(0, 2), LD(2, 2))
      W16(nl, nh, LD(0, 0), LD(2, 0))
      DM(r0, 0, _mm256_sub_epi16(nl, ml), _mm256_sub_epi16(nh, mh))
      W16(nl, nh, LD(0, 4), LD(2, 4))
      DM(r1, 3, _mm256_sub_epi16(nl, ml), _mm256_sub_epi16(nh, mh))
      W16(ml, mh, LD(4, 2), LD(2, 2))
      W16(nl, nh, LD(4, 0), LD(2, 0))
      DM(r2, 6, _mm256_sub_epi16(nl, ml), _mm256_sub_epi16(nh, mh))
      W16(nl, nh, LD(4, 4), LD(2, 4))
      DM(r3, 9, _mm256_sub_epi16(nl, ml), _mm256_sub_epi16(nh, mh))
    }
#undef W16
#undef DM
#undef LD
#undef ST
  }
}
/* the transform with C a compile-time constant for the common widths (folds in a per-layer task) */
PT2N_INLINE void q8w_xform_any(const int S, const uint8_t *P, const int C, const int cb, uint8_t *B, uint32_t *cw,
                               uint32_t *sw) {
#define Q8W_XC(S_)                                                                                                   \
  switch (C) {                                                                                                       \
  case 64: q8w_xform(S_, P, 64, 2, cb, B, cw, sw); break;                                                            \
  case 128: q8w_xform(S_, P, 128, 4, cb, B, cw, sw); break;                                                          \
  case 256: q8w_xform(S_, P, 256, 8, cb, B, cw, sw); break;                                                          \
  case 512: q8w_xform(S_, P, 512, 16, cb, B, cw, sw); break;                                                         \
  default: q8w_xform(S_, P, C, C / 32, cb, B, cw, sw);                                                               \
  }
  if (S == 2) {
    Q8W_XC(2)
  } else {
    Q8W_XC(1)
  }
#undef Q8W_XC
}

/* ------------------------------------------------------------------------------------------ class GEMM */
/* 6 blocks x 16 channels of one class: nm main K4 steps (activation offset 4 s, one broadcast per row), then nr
 * paired residual steps (activation offsets kA for channels 0..7, kB for 8..15) on the same 12 accumulators */
#define Q8W_ROW(i)                                                                                                   \
  a = _mm256_set1_epi32(q8w_ld32(a##i + k));                                                                       \
  c##i##0 = _mm256_dpbusd_avx_epi32(c##i##0, a, b0);                                                               \
  c##i##1 = _mm256_dpbusd_avx_epi32(c##i##1, a, b1);
#define Q8W_ROW2(i)                                                                                                  \
  a = _mm256_set1_epi32(q8w_ld32(a##i + kA));                                                                      \
  c##i##0 = _mm256_dpbusd_avx_epi32(c##i##0, a, b0);                                                               \
  a = _mm256_set1_epi32(q8w_ld32(a##i + kB));                                                                      \
  c##i##1 = _mm256_dpbusd_avx_epi32(c##i##1, a, b1);
/* software prefetch of the class weights Q8W_PFD bytes ahead into L2. The tables are panel-major (wino_prep: a pass
 * reads them front to back), so this runs into the next panels. Cores filling their L2 with the same table from L3 /
 * DRAM at the start of a layer otherwise stall on it (wcs_q8w_test.c -T, caches cold, minimum times, m 512 -> 512
 * s2 at 40 x 40: 8 threads 2.06 ms with stage B's class-major tables and no prefetch, 1.38 ms with both, direct
 * 1.73 ms; 16 threads 1.63 / 1.05 / 1.27 ms; 1 thread 10.75 / 10.08 / 12.50 ms). Prefetches never fault. */
#ifndef Q8W_PFD
#define Q8W_PFD 16384
#endif
#ifdef Q8W_TUNE /* experiments: q8w_tune_pfd >= 0 replaces Q8W_PFD (0: none) */
static long q8w_tune_pfd = -1;
#define Q8W_PF(w)                                                                                                    \
  {                                                                                                                  \
    const long d_ = q8w_tune_pfd < 0 ? (long)Q8W_PFD : q8w_tune_pfd;                                                 \
    if (d_) _mm_prefetch((const char *)(w) + d_, _MM_HINT_T1);                                                       \
  }
#elif Q8W_PFD > 0
#define Q8W_PF(w) _mm_prefetch((const char *)(w) + Q8W_PFD, _MM_HINT_T1);
#else
#define Q8W_PF(w)
#endif
PT2N_INLINE void q8w_ukr(long nm, long nr, const int32_t *ko, const uint8_t *const *ind, const int8_t *w,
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
    Q8W_PF(w)
    w += 64;
    __m256i a;
    Q8W_ROW(0) Q8W_ROW(1) Q8W_ROW(2) Q8W_ROW(3) Q8W_ROW(4) Q8W_ROW(5)
  }
  Q8_NOUNROLL
  for (long s = 0; s < nr; s++) {
    const long kA = ko[2 * s], kB = ko[2 * s + 1];
    const __m256i b0 = _mm256_load_si256((const __m256i *)w), b1 = _mm256_load_si256((const __m256i *)(w + 32));
    Q8W_PF(w)
    w += 64;
    __m256i a;
    Q8W_ROW2(0) Q8W_ROW2(1) Q8W_ROW2(2) Q8W_ROW2(3) Q8W_ROW2(4) Q8W_ROW2(5)
  }
  acc[0] = c00, acc[1] = c01, acc[2] = c10, acc[3] = c11, acc[4] = c20, acc[5] = c21;
  acc[6] = c30, acc[7] = c31, acc[8] = c40, acc[9] = c41, acc[10] = c50, acc[11] = c51;
}
#undef Q8W_ROW
#undef Q8W_ROW2

/* ------------------------------------------------------------------------------------------ carries */
/* the nonzero carry words of a group (branch-free compaction), word indices ascending */
PT2N_INLINE int q8w_compact(const uint32_t *cw, const int NW, uint16_t *wl) {
  const __m256i z = _mm256_setzero_si256();
  int nw = 0;
  for (int w0 = 0; w0 < NW; w0 += 8) {
    const unsigned nz = 0xFFu & ~(unsigned)_mm256_movemask_ps(
                                    _mm256_castsi256_ps(_mm256_cmpeq_epi32(_mm256_loadu_si256((const __m256i *)(cw + w0)), z)));
#ifdef __BMI2__
    const uint64_t idx = _pext_u64(0x0706050403020100ULL, _pdep_u64(nz, 0x0101010101010101ULL) * 0xFF);
    _mm_storeu_si128((__m128i *)(wl + nw),
                     _mm_add_epi16(_mm_cvtepu8_epi16(_mm_cvtsi64_si128((long long)idx)), _mm_set1_epi16((short)w0)));
    nw += __builtin_popcount(nz);
#else
    for (unsigned m = nz; m; m &= m - 1) wl[nw++] = (uint16_t)(w0 + __builtin_ctz(m));
#endif
  }
  return nw;
}
/* the sign of carry bit b of a word: the sign word for the mixed slots, else the operand's top bit */
#define Q8W_NEG(s, op, mix, b) ((int)((((s) >> (b)) & 1) | (((op)[b] >> 7) & ~(mix) & 1)))

/* lists (OC >= 256): carry entries (row, G16 row) for h = +1 and h = -1 (|h| = 2 lanes appear twice). Returns 1 when
 * the group needs the int32 fallback: a carry row with more than c16cap entries (int16 could overflow), or full. */
PT2N_INLINE int q8w_lists(const q8w_rec_t *rec, const uint32_t *cw, const uint32_t *sw, const uint8_t *blk,
                          const uint16_t *wl, const int nw, const int OC, const int lcap, const int c16cap,
                          q8w_ent_t *pl, q8w_ent_t *nl, int *np_, int *nn_) {
  int np = 0, nn = 0, over = 0, cnt[24] = {0};
  for (int j = 0; j < nw; j++) {
    if (np + nn > lcap) {
      over = 1;
      break;
    }
    const int w = wl[j];
    uint32_t m = cw[w];
    const q8w_rec_t *d = rec + w;
    const uint32_t mix = d->mix, s = sw[d->sidx] & mix;
    const uint8_t *op = blk + d->opo;
    const int r0 = d->r0, r1 = d->r1, npos = d->d1 + 1;
    const int32_t o0 = r0 * OC, o1 = r1 * OC, gb = d->gb2 >> 1;
    do {
      const int b = __builtin_ctz(m);
      m &= m - 1;
      const int neg = Q8W_NEG(s, op, mix, b);
      const int32_t g = gb + b * OC;
      const q8w_ent_t e0 = {o0, g}, e1 = {o1, g};
      pl[np] = e0, pl[np + 1] = e1;
      nl[nn] = e0, nl[nn + 1] = e1;
      const int dn = npos * neg; /* arithmetic, not a branch: the sign is unpredictable */
      np += npos - dn;
      nn += dn;
      cnt[r0] += 1;
      cnt[r1] += npos - 1;
    } while (m);
  }
  int mx = 0;
  for (int r = 0; r < 24; r++) mx = cnt[r] > mx ? cnt[r] : mx;
  *np_ = np;
  *nn_ = nn;
  return over || mx > c16cap;
}
PT2N_INLINE void q8w_apply_lists(int16_t *c16, const int16_t *G, const q8w_ent_t *pl, const int np,
                                 const q8w_ent_t *nl, const int nn, const int OC) {
  Q8_NOUNROLL
  for (int e = 0; e < np; e++) {
    int16_t *c = c16 + pl[e].acc;
    const int16_t *g = G + pl[e].g;
    for (int v = 0; v < OC; v += 16)
      _mm256_store_si256((__m256i *)(c + v), _mm256_add_epi16(_mm256_load_si256((const __m256i *)(c + v)),
                                                              _mm256_load_si256((const __m256i *)(g + v))));
  }
  Q8_NOUNROLL
  for (int e = 0; e < nn; e++) {
    int16_t *c = c16 + nl[e].acc;
    const int16_t *g = G + nl[e].g;
    for (int v = 0; v < OC; v += 16)
      _mm256_store_si256((__m256i *)(c + v), _mm256_sub_epi16(_mm256_load_si256((const __m256i *)(c + v)),
                                                              _mm256_load_si256((const __m256i *)(g + v))));
  }
}
/* buckets (OC <= 128): entries 2 x (G16 offset) + (h < 0) per carry row; same fallback rule */
PT2N_INLINE int q8w_buckets(const q8w_rec_t *rec, const uint32_t *cw, const uint32_t *sw, const uint8_t *blk,
                            const uint16_t *wl, const int nw, const int OC, const int capr, const int bcap,
                            const int c16cap, int32_t *bk, int32_t *bn) {
  int over = 0;
  for (int r = 0; r < 24; r++) bn[r] = 0;
  for (int j = 0; j < nw; j++) {
    const int w = wl[j];
    const q8w_rec_t *d = rec + w;
    const int r0 = d->r0, r1 = d->r1, d1 = d->d1;
    if (bn[r0] > capr || bn[r1] > capr) {
      over = 1;
      break;
    }
    uint32_t m = cw[w];
    const uint32_t mix = d->mix, s = sw[d->sidx] & mix;
    const uint8_t *op = blk + d->opo;
    int32_t *b0 = bk + r0 * bcap, *b1 = bk + r1 * bcap;
    const int32_t gb2 = d->gb2;
    do {
      const int b = __builtin_ctz(m);
      m &= m - 1;
      const int32_t e = gb2 + 2 * b * OC + Q8W_NEG(s, op, mix, b);
      b0[bn[r0]++] = e;
      b1[bn[r1]] = e;
      bn[r1] += d1;
    } while (m);
  }
  int mx = 0;
  for (int r = 0; r < 24; r++) mx = bn[r] > mx ? bn[r] : mx;
  return over || mx > c16cap;
}
/* every carry row from its bucket, summed in registers */
PT2N_INLINE void q8w_apply_rows(int16_t *c16, const int16_t *G, const int32_t *bk, const int32_t *bn, const int bcap,
                                const int OC) {
#define Q8W_AG(A, k) A = _mm256_add_epi16(A, _mm256_sign_epi16(_mm256_load_si256((const __m256i *)(g + 16 * (k))), sg))
  for (int r = 0; r < 24; r++) {
    const int32_t *b = bk + r * bcap;
    const int n = bn[r];
    int16_t *c = c16 + (long)r * OC;
    int o0 = 0;
    for (; o0 + 128 <= OC; o0 += 128) {
      __m256i a0 = _mm256_setzero_si256(), a1 = _mm256_setzero_si256(), a2 = _mm256_setzero_si256();
      __m256i a3 = _mm256_setzero_si256(), a4 = _mm256_setzero_si256(), a5 = _mm256_setzero_si256();
      __m256i a6 = _mm256_setzero_si256(), a7 = _mm256_setzero_si256();
      Q8_NOUNROLL
      for (int j = 0; j < n; j++) {
        const int32_t e = b[j];
        const int16_t *g = G + (e >> 1) + o0;
        const __m256i sg = _mm256_set1_epi16((short)(1 - 2 * (e & 1)));
        Q8W_AG(a0, 0); Q8W_AG(a1, 1); Q8W_AG(a2, 2); Q8W_AG(a3, 3);
        Q8W_AG(a4, 4); Q8W_AG(a5, 5); Q8W_AG(a6, 6); Q8W_AG(a7, 7);
      }
      __m256i *o = (__m256i *)(c + o0);
      _mm256_store_si256(o, a0), _mm256_store_si256(o + 1, a1), _mm256_store_si256(o + 2, a2);
      _mm256_store_si256(o + 3, a3), _mm256_store_si256(o + 4, a4), _mm256_store_si256(o + 5, a5);
      _mm256_store_si256(o + 6, a6), _mm256_store_si256(o + 7, a7);
    }
    for (; o0 + 64 <= OC; o0 += 64) {
      __m256i a0 = _mm256_setzero_si256(), a1 = _mm256_setzero_si256();
      __m256i a2 = _mm256_setzero_si256(), a3 = _mm256_setzero_si256();
      Q8_NOUNROLL
      for (int j = 0; j < n; j++) {
        const int32_t e = b[j];
        const int16_t *g = G + (e >> 1) + o0;
        const __m256i sg = _mm256_set1_epi16((short)(1 - 2 * (e & 1)));
        Q8W_AG(a0, 0); Q8W_AG(a1, 1); Q8W_AG(a2, 2); Q8W_AG(a3, 3);
      }
      __m256i *o = (__m256i *)(c + o0);
      _mm256_store_si256(o, a0), _mm256_store_si256(o + 1, a1), _mm256_store_si256(o + 2, a2);
      _mm256_store_si256(o + 3, a3);
    }
    for (; o0 < OC; o0 += 16) {
      __m256i a0 = _mm256_setzero_si256();
      Q8_NOUNROLL
      for (int j = 0; j < n; j++) {
        const int32_t e = b[j];
        const int16_t *g = G + (e >> 1) + o0;
        const __m256i sg = _mm256_set1_epi16((short)(1 - 2 * (e & 1)));
        Q8W_AG(a0, 0);
      }
      _mm256_store_si256((__m256i *)(c + o0), a0);
    }
  }
#undef Q8W_AG
}
/* int32 fallback of a group: 256 h G of every carry straight from the words into c32 rows [24][OC] (natural channel
 * order; G16 holds pairs (G[j], G[j + 8]) per 16-channel panel) */
static void q8w_slow32(const q8w_rec_t *rec, const uint32_t *cw, const uint32_t *sw, const uint8_t *blk,
                       const uint16_t *wl, const int nw, const int16_t *G, const int OC, int32_t *c32) {
  memset(c32, 0, (size_t)24 * OC * 4);
  const __m256i mlo = _mm256_set1_epi32(256), mhi = _mm256_set1_epi32(256 << 16);
  for (int j = 0; j < nw; j++) {
    const int w = wl[j];
    uint32_t m = cw[w];
    const q8w_rec_t *d = rec + w;
    const uint32_t mix = d->mix, s = sw[d->sidx] & mix;
    const uint8_t *op = blk + d->opo;
    do {
      const int b = __builtin_ctz(m);
      m &= m - 1;
      const int neg = Q8W_NEG(s, op, mix, b);
      const int16_t *g = G + (d->gb2 >> 1) + b * OC;
      for (int k = 0; k <= d->d1; k++) {
        int32_t *o = c32 + (long)(k ? d->r1 : d->r0) * OC;
        for (int v = 0; v < OC; v += 16) {
          const __m256i gv = _mm256_load_si256((const __m256i *)(g + v));
          __m256i lo = _mm256_madd_epi16(gv, mlo), hi = _mm256_madd_epi16(gv, mhi);
          __m256i *p = (__m256i *)(o + v);
          if (neg) {
            _mm256_store_si256(p, _mm256_sub_epi32(_mm256_load_si256(p), lo));
            _mm256_store_si256(p + 1, _mm256_sub_epi32(_mm256_load_si256(p + 1), hi));
          } else {
            _mm256_store_si256(p, _mm256_add_epi32(_mm256_load_si256(p), lo));
            _mm256_store_si256(p + 1, _mm256_add_epi32(_mm256_load_si256(p + 1), hi));
          }
        }
      }
    } while (m);
  }
}

/* ------------------------------------------------------------------------------------------ epilogue */
typedef struct { /* one output pixel of a batch: fp32 row (NULL: not a valid output), residual row, index, step */
  float *yr;
  const float *rr;
  long pix;
  float dt;
} q8w_px_t;
/* q8_kxk_body2s's phase-2 epilogue of one pixel and one 16-channel panel (OC % 16 == 0: no half panel) */
PT2N_INLINE void q8w_epi(const q8_conv_t *c, const __m256i a0, const __m256i a1, const __m256 d, const long pn,
                         float *yr, const float *rr, __m256 *mx, const int act, const int res) {
  const float *const swp = c->sw, *const bp = c->b;
  const int res_pre = c->res_pre;
  const __m256 us0 = _mm256_mul_ps(d, _mm256_loadu_ps(swp + pn * 16));
  const __m256 us1 = _mm256_mul_ps(d, _mm256_loadu_ps(swp + pn * 16 + 8));
  __m256 v0 = _mm256_fmadd_ps(q8_i2f(a0, act), us0, _mm256_loadu_ps(bp + pn * 16));
  __m256 v1 = _mm256_fmadd_ps(q8_i2f(a1, act), us1, _mm256_loadu_ps(bp + pn * 16 + 8));
  __m256 r0 = _mm256_setzero_ps(), r1 = _mm256_setzero_ps();
  if (res) {
    pt2n_load16(rr + pn * 16, &r0, &r1, 16);
    if (res_pre) {
      v0 = _mm256_add_ps(v0, r0);
      v1 = _mm256_add_ps(v1, r1);
    }
  }
  v0 = q8_act_ps(v0, act);
  if (res && !res_pre) v0 = _mm256_add_ps(v0, r0);
  v1 = q8_act_ps(v1, act);
  if (res && !res_pre) v1 = _mm256_add_ps(v1, r1);
  *mx = _mm256_max_ps(*mx, _mm256_max_ps(v0, v1));
  pt2n_store16(yr + pn * 16, v0, v1, 16);
}
/* output transform of one panel for a group's 6 blocks (class accumulators [9][6 blocks][16]) + static bias +
 * 256 x the int16 carry rows (pairs (G[j], G[j + 8]) -> vpmaddwd with (256, 0) / (0, 256)) [+ the int32 fallback
 * rows], then the epilogue of each valid pixel (slot 12 hh + 6 r + j: tile hh, row r, column j) */
PT2N_INLINE void q8w_out_epi(const q8_conv_t *c, const int32_t *accg, const int32_t *obias, const int16_t *c16g,
                             const int32_t *c32g, const int OC, const long pn, const q8w_px_t *px, __m256 *mxv,
                             int32_t *dbg, const int act, const int res) {
  const __m256i mlo = _mm256_set1_epi32(256), mhi = _mm256_set1_epi32(256 << 16);
  const int oc = (int)pn * 16;
  for (int i = 0; i < 6; i++) {
    const int s0 = (i / 3) * 12 + 2 * (i % 3); /* slot of the block's y00 */
    if (!px[s0].yr) continue;                  /* y00 invalid: the whole block is */
    __m256i y[4][2];
    for (int hf = 0; hf < 2; hf++) {
      const int32_t *a = accg + i * 16 + hf * 8;
      const int16_t *cr = c16g + (long)i * 4 * OC + oc;
      const __m256i mul = hf ? mhi : mlo;
      const int32_t *ob = obias + oc + hf * 8;
#define AC(X) _mm256_load_si256((const __m256i *)(a + (X) * 96))
#define CV(p) _mm256_madd_epi16(_mm256_load_si256((const __m256i *)(cr + (p) * OC)), mul)
#define OB(p) _mm256_loadu_si256((const __m256i *)(ob + (p) * OC))
      const __m256i s11 = AC(8), s01 = AC(4), s10 = AC(5), s12 = AC(6), s21 = AC(7);
      const __m256i u0 = _mm256_add_epi32(s01, s11), u1 = _mm256_add_epi32(s21, s11);
      y[0][hf] = _mm256_add_epi32(_mm256_add_epi32(_mm256_add_epi32(AC(0), OB(0)), CV(0)), _mm256_add_epi32(u0, s10));
      y[1][hf] = _mm256_add_epi32(_mm256_add_epi32(_mm256_add_epi32(AC(1), OB(1)), CV(1)), _mm256_add_epi32(u0, s12));
      y[2][hf] = _mm256_add_epi32(_mm256_add_epi32(_mm256_add_epi32(AC(2), OB(2)), CV(2)), _mm256_add_epi32(u1, s10));
      y[3][hf] = _mm256_add_epi32(_mm256_add_epi32(_mm256_add_epi32(AC(3), OB(3)), CV(3)), _mm256_add_epi32(u1, s12));
#undef AC
#undef CV
#undef OB
      if (c32g)
        for (int p = 0; p < 4; p++)
          y[p][hf] = _mm256_add_epi32(y[p][hf], _mm256_load_si256((const __m256i *)(c32g + (long)(4 * i + p) * OC + oc + hf * 8)));
    }
    for (int p = 0; p < 4; p++) {
      const int s = s0 + (p >> 1) * 6 + (p & 1);
      if (!px[s].yr) continue;
      if (dbg) {
        _mm256_storeu_si256((__m256i *)(dbg + px[s].pix * OC + oc), y[p][0]);
        _mm256_storeu_si256((__m256i *)(dbg + px[s].pix * OC + oc + 8), y[p][1]);
      }
      q8w_epi(c, y[p][0], y[p][1], _mm256_set1_ps(px[s].dt), pn, px[s].yr, px[s].rr, mxv + s, act, res);
    }
  }
}

/* ------------------------------------------------------------------------------------------ body */
/* one task: 2-row tiles [task tpt, (task + 1) tpt) of the image(s), in batches of up to 2 GB tiles (GB groups of 2):
 * phase 1 per group: patch fill (2-row grid) + transform of its 6 blocks, carries; phase 2 per panel: the 9 class
 * GEMMs of the batch (each class's weights reused across the groups), output transform + epilogue; phase 3: the
 * quantize-once flush. dmode 1 / 2 (tests): direct GEMMs (q8_ukr_6x16) on the 2-row grid / on 1-row grids, same
 * fill, epilogue and flush. */
PT2N_INLINE void q8w_run(const q8w_conv_t *w, const long task, const int act, const int res) {
  const q8_conv_t *c = &w->c;
  const int dmode = w->dmode, wino = dmode == 0 || dmode == 3;
  const int C = c->IC, OC = c->OC, S = c->SH, OH = c->OH, OW = c->OW;
  const int NCH = C / 32, npn = OC / 16, NW = 6 * NCH * Q8W_NWORD;
  const int PR = S == 2 ? 5 : 4, PW = S == 2 ? 13 : 8;
  const long TPR = (OW + 5) / 6, per_img = (long)((OH + 1) / 2) * TPR;
  long T0, T1;
#if Q8W_TBAL
  if (!w->tpt) { /* equal shares of tile pairs (q8_share, tpt = 0): a task starts on an even tile */
    const long L = Q8_TLO(c), H = Q8_THI(c, (long)c->N * per_img);
    long p0, p1;
    q8_share(0, (H - L + 1) / 2, task, w->ntasks, &p0, &p1);
    T0 = L + 2 * p0, T1 = PT2N_MIN(H, L + 2 * p1);
  } else
#endif
    T0 = Q8_TLO(c) + task * w->tpt, T1 = PT2N_MIN(Q8_THI(c, (long)c->N * per_img), T0 + w->tpt);
  if (T0 >= T1) return;
  const uint8_t *wt = w->wt;
  const q8w_hdr_t *h = (const q8w_hdr_t *)wt;
  const int GB = wino ? PT2N_MAX(1, PT2N_MIN(Q8W_MAXGB, w->gb > 0 ? w->gb : h->gb)) : Q8W_DIRGB;
  const int lists = wino && h->cmode == 1;
  const int c16cap = wino ? h->c16cap : 0;
  const int capr = PT2N_MIN(c16cap, 6 * C), lcap = 24 * capr, bcap = capr + 33;
  const long BS = 150L * C; /* class rows of one group: 6 blocks x 25 slots x C */
  /* scratch */
  size_t o = 0;
  const size_t o_patch = o;
  o += q8w_al((size_t)2 * PR * PW * C);
  const size_t o_px = o;
  o += q8w_al(sizeof(q8w_px_t) * 24 * GB);
  const size_t o_mx = o;
  o += q8w_al(sizeof(__m256) * 24 * GB);
  const size_t o_yb = o;
  o += c->y_store ? 0 : q8w_al((size_t)4 * 24 * GB * OC);
  size_t o_blk = 0, o_cw = 0, o_sw = 0, o_wl = 0, o_pl = 0, o_nl = 0, o_bk = 0, o_bn = 0, o_c16 = 0, o_c32 = 0;
  size_t o_accp = 0, o_a32 = 0;
  if (wino) {
    o_blk = o, o += q8w_al((size_t)GB * BS);
    o_cw = o, o += q8w_al((size_t)4 * NW);
    o_sw = o, o += q8w_al((size_t)4 * 6 * NCH * 16);
    o_wl = o, o += q8w_al((size_t)2 * (NW + 16));
    if (lists) {
      o_pl = o, o += q8w_al(sizeof(q8w_ent_t) * ((size_t)lcap + 72));
      o_nl = o, o += q8w_al(sizeof(q8w_ent_t) * ((size_t)lcap + 72));
    } else {
      o_bk = o, o += q8w_al((size_t)4 * 24 * bcap);
      o_bn = o, o += 128;
    }
    o_c16 = o, o += q8w_al((size_t)2 * GB * 24 * OC);
    o_c32 = o, o += q8w_al((size_t)4 * GB * 24 * OC);
    o_accp = o, o += q8w_al((size_t)4 * GB * Q8W_NCLS * 96);
  } else {
    o_a32 = o, o += q8w_al((size_t)4 * GB * 24 * OC);
  }
  int slot;
  uint8_t *const scr = q8w_acquire(o, &slot);
  uint8_t *const patch = scr + o_patch;
  q8w_px_t *const px = (q8w_px_t *)(scr + o_px);
  __m256 *const mxv = (__m256 *)(scr + o_mx);
  float *const ybuf = (float *)(scr + o_yb);
  uint8_t *const blk = scr + o_blk;
  uint32_t *const cw = (uint32_t *)(scr + o_cw), *const sw = (uint32_t *)(scr + o_sw);
  uint16_t *const wl = (uint16_t *)(scr + o_wl);
  q8w_ent_t *const pl = (q8w_ent_t *)(scr + o_pl), *const nl = (q8w_ent_t *)(scr + o_nl);
  int32_t *const bk = (int32_t *)(scr + o_bk), *const bn = (int32_t *)(scr + o_bn);
  int16_t *const c16 = (int16_t *)(scr + o_c16);
  int32_t *const c32 = (int32_t *)(scr + o_c32), *const accp = (int32_t *)(scr + o_accp);
  int32_t *const a32 = (int32_t *)(scr + o_a32);
  const q8w_rec_t *const rec = wino ? (const q8w_rec_t *)(wt + h->off_wd) : NULL;
  const int16_t *const G16 = wino ? (const int16_t *)(wt + h->off_g16) : NULL;
  const int32_t *const obias = wino ? (const int32_t *)(wt + h->off_obias) : NULL;
  const int32_t *const steps = wino ? (const int32_t *)(wt + h->off_steps) : NULL;
  int32_t *const dbg = w->dbg_acc;
  _Alignas(32) float qmx[Q8_QCAP + 8];
  long qpix[Q8_QCAP];
  float *qrow[Q8_QCAP];
  for (int i = 0; i < Q8_QCAP + 8; i += 8) _mm256_store_ps(qmx + i, _mm256_setzero_ps());
  for (long Tb = T0; Tb < T1; Tb += 2L * GB) {
    const int ntb = (int)PT2N_MIN(2L * GB, T1 - Tb), gn = (ntb + 1) / 2;
    long tn[2 * Q8W_MAXGB], trp[2 * Q8W_MAXGB], tt[2 * Q8W_MAXGB];
    int tnt[2 * Q8W_MAXGB], tnr[2 * Q8W_MAXGB];
    int slow[Q8W_MAXGB];
    for (int k = 0; k < 2 * gn; k++) { /* the batch's pixels */
      q8w_px_t *p = px + 12 * k;
      for (int s = 0; s < 12; s++) mxv[12 * k + s] = _mm256_setzero_ps();
      if (k >= ntb) {
        for (int s = 0; s < 12; s++) p[s].yr = NULL;
        continue;
      }
      const long T = Tb + k, n = T / per_img, rem = T % per_img, rp = rem / TPR, t = rem % TPR;
      tn[k] = n, trp[k] = rp, tt[k] = t;
      tnr[k] = (int)PT2N_MIN(2L, OH - 2 * rp);
      tnt[k] = (int)PT2N_MIN(6L, OW - 6 * t);
      float *yb = c->y + n * c->yn;
      const float *rb = res ? c->r + n * c->rn : NULL;
      for (int r = 0; r < 2; r++)
        for (int j = 0; j < 6; j++) {
          const int s = 6 * r + j, valid = r < tnr[k] && j < tnt[k];
          const long oh = 2 * rp + r, ow = 6 * t + j;
          p[s].yr = !valid ? NULL : (c->y_store ? yb + oh * c->yh + ow * c->yw : ybuf + (long)(12 * k + s) * OC);
          p[s].rr = valid && res ? rb + (oh >> c->rup) * c->rh + (ow >> c->rup) * c->rw : NULL;
          p[s].pix = (n * OH + oh) * OW + ow;
        }
    }
    /* phase 1 */
    for (int gi = 0; gi < gn; gi++) {
      for (int hh = 0; hh < 2; hh++) {
        const int k = 2 * gi + hh;
        if (k >= ntb) { /* odd tile count: no second tile, no carries in its blocks */
          if (wino) memset(cw + 3 * NCH * Q8W_NWORD, 0, (size_t)4 * 3 * NCH * Q8W_NWORD);
          continue;
        }
        const long ih0 = 2L * S * trp[k] - 1, iw0 = 6L * S * tt[k] - 1;
        const int jv = PT2N_MIN(PW, (tnt[k] - 1) * S + 3);
        float DT0, DT1;
        if (dmode == 2) {
          DT0 = q8w_fill(c, C, tn[k], ih0, iw0, 3, PW, 3, jv, patch);
          DT1 = tnr[k] == 2 ? q8w_fill(c, C, tn[k], ih0 + S, iw0, 3, PW, 3, jv, patch + (long)PR * PW * C) : DT0;
        } else {
          DT0 = DT1 = q8w_fill(c, C, tn[k], ih0, iw0, PR, PW, tnr[k] == 2 ? PR : 3, jv, patch);
        }
        for (int j = 0; j < 6; j++) px[12 * k + j].dt = DT0, px[12 * k + 6 + j].dt = DT1;
        if (wino) {
          for (int j = 0; j < 3; j++) {
            const int i = 3 * hh + j;
            q8w_xform_any(S, patch, C, (S == 2 ? 4 : 2) * j, blk + gi * BS + 25L * C * i, cw + i * NCH * Q8W_NWORD,
                          sw + i * NCH * 16);
          }
        } else { /* direct reference: rows 0 and 1 from the patch(es) */
          const uint8_t *P1 = dmode == 2 ? patch + (long)PR * PW * C : patch;
          const int o1 = dmode == 2 ? 0 : S;
          const uint8_t *ind0[18], *ind1[18];
          for (int kh = 0; kh < 3; kh++)
            for (int i = 0; i < 6; i++) {
              ind0[kh * 6 + i] = patch + ((long)kh * PW + S * i) * C;
              ind1[kh * 6 + i] = P1 + ((long)(o1 + kh) * PW + S * i) * C;
            }
          int32_t *a = a32 + (long)12 * k * OC;
          for (long pn = 0; pn < npn; pn++) {
            __m256i acc[12];
            q8_ukr_6x16(3, 3L * C, ind0, c->w + pn * c->K4 * 64, acc);
            for (int i = 0; i < 6; i++) {
              _mm256_store_si256((__m256i *)(a + (long)i * OC + pn * 16), acc[2 * i]);
              _mm256_store_si256((__m256i *)(a + (long)i * OC + pn * 16 + 8), acc[2 * i + 1]);
            }
            if (tnr[k] == 2) {
              q8_ukr_6x16(3, 3L * C, ind1, c->w + pn * c->K4 * 64, acc);
              for (int i = 0; i < 6; i++) {
                _mm256_store_si256((__m256i *)(a + (long)(6 + i) * OC + pn * 16), acc[2 * i]);
                _mm256_store_si256((__m256i *)(a + (long)(6 + i) * OC + pn * 16 + 8), acc[2 * i + 1]);
              }
            }
          }
        }
      }
      if (!wino) continue;
      /* carries of the group: known from the transform alone */
      const uint8_t *bg = blk + gi * BS;
      int16_t *c16g = c16 + (long)gi * 24 * OC;
      const int nw = q8w_compact(cw, NW, wl);
      int sl;
      if (lists) {
        int np = 0, nn = 0;
        sl = q8w_lists(rec, cw, sw, bg, wl, nw, OC, lcap, c16cap, pl, nl, &np, &nn);
        memset(c16g, 0, (size_t)24 * OC * 2);
        if (!sl && dmode != 3) q8w_apply_lists(c16g, G16, pl, np, nl, nn, OC);
      } else {
        sl = q8w_buckets(rec, cw, sw, bg, wl, nw, OC, capr, bcap, c16cap, bk, bn);
        if (sl || dmode == 3) memset(c16g, 0, (size_t)24 * OC * 2);
        else q8w_apply_rows(c16g, G16, bk, bn, bcap, OC);
      }
      slow[gi] = sl || dmode == 3;
#ifdef Q8W_STATS
      atomic_fetch_add_explicit(&q8w_stat_groups, 1, memory_order_relaxed);
      if (sl) atomic_fetch_add_explicit(&q8w_stat_slow, 1, memory_order_relaxed);
#endif
      if (slow[gi]) q8w_slow32(rec, cw, sw, bg, wl, nw, G16, OC, c32 + (long)gi * 24 * OC);
    }
    /* phase 2 */
    for (long pn = 0; pn < npn; pn++) {
      if (wino) {
        Q8_NOUNROLL
        for (int X = 0; X < Q8W_NCLS; X++) {
          const int32_t *st = steps + ((long)X * npn + pn) * 4;
          const int8_t *wx = (const int8_t *)(wt + st[0]);
          const int32_t *ko = (const int32_t *)(wt + st[3]);
          const long nm = st[1], nr = st[2];
          for (int gi = 0; gi < gn; gi++) {
            const uint8_t *base = blk + gi * BS + (long)q8w_cl_off[X] * C;
            const uint8_t *ind[6];
            for (int i = 0; i < 6; i++) ind[i] = base + 25L * C * i;
            __m256i acc[12];
            q8w_ukr(nm, nr, ko, ind, wx, acc);
            int32_t *d = accp + (gi * Q8W_NCLS + X) * 96;
            for (int i = 0; i < 6; i++) {
              _mm256_store_si256((__m256i *)(d + i * 16), acc[2 * i]);
              _mm256_store_si256((__m256i *)(d + i * 16 + 8), acc[2 * i + 1]);
            }
          }
        }
        for (int gi = 0; gi < gn; gi++)
          q8w_out_epi(c, accp + gi * Q8W_NCLS * 96, obias, c16 + (long)gi * 24 * OC,
                      slow[gi] ? c32 + (long)gi * 24 * OC : NULL, OC, pn, px + 24 * gi, mxv + 24 * gi, dbg, act, res);
      } else {
        for (int s = 0; s < 24 * gn; s++) {
          if (!px[s].yr) continue;
          const int32_t *a = a32 + (long)s * OC + pn * 16;
          const __m256i v0 = _mm256_load_si256((const __m256i *)a), v1 = _mm256_load_si256((const __m256i *)(a + 8));
          if (dbg) {
            _mm256_storeu_si256((__m256i *)(dbg + px[s].pix * OC + pn * 16), v0);
            _mm256_storeu_si256((__m256i *)(dbg + px[s].pix * OC + pn * 16 + 8), v1);
          }
          q8w_epi(c, v0, v1, _mm256_set1_ps(px[s].dt), pn, px[s].yr, px[s].rr, mxv + s, act, res);
        }
      }
    }
    /* phase 3: quantize-once flush, <= Q8_QCAP pixels at a time */
    if (c->qo) {
      int qn = 0;
      for (int s = 0; s < 24 * gn; s++) {
        if (!px[s].yr) continue;
        qmx[qn] = q8_hmax(mxv[s]);
        qpix[qn] = px[s].pix;
        qrow[qn] = px[s].yr;
        if (++qn == Q8_QCAP) {
          q8_qo_flush(c, qmx, qpix, qrow, qn, (act & Q8_X2) != 0);
          qn = 0;
        }
      }
      if (qn) q8_qo_flush(c, qmx, qpix, qrow, qn, (act & Q8_X2) != 0);
    }
  }
  q8w_release(slot);
}

/* the shared task (no per-layer specialization): SiLU at compile time, any other activation at run time */
__attribute__((noinline)) static void q8w_run_silu(const q8w_conv_t *w, long task, int res) {
  if (res) q8w_run(w, task, PT2N_ACT_SILU, 1);
  else q8w_run(w, task, PT2N_ACT_SILU, 0);
}
__attribute__((noinline)) static void q8w_run_any(const q8w_conv_t *w, long task, int act, int res) {
  if (res) q8w_run(w, task, act, 1);
  else q8w_run(w, task, act, 0);
}
static void q8w_task(void *ctx, long task) {
  const q8w_conv_t *w = (const q8w_conv_t *)ctx;
  const int act = q8_conv_actflags(&w->c);
  if (act == PT2N_ACT_SILU) q8w_run_silu(w, task, w->c.r != NULL);
  else q8w_run_any(w, task, act, w->c.r != NULL);
}
/* per-layer task, emitted by the code generator with the layer's own initializer (every field a compile-time
 * constant but the thread split): the derivation and the body fold to this one layer */
#define Q8W_SPEC_TASK(name, WT, ...)                                                                                 \
  static void name(void *ctx, long task) {                                                                           \
    q8w_conv_t s = {.c = {__VA_ARGS__}, .wt = (WT)};                                                                 \
    q8_conv_derive(&s.c);                                                                                            \
    s.tpt = ((const q8w_conv_t *)ctx)->tpt;                                                                          \
    s.ntasks = ((const q8w_conv_t *)ctx)->ntasks;                                                                    \
    Q8_BAND_COPY(s.c, &((const q8w_conv_t *)ctx)->c);                                                                \
    s.gb = ((const q8w_conv_t *)ctx)->gb;                                                                            \
    q8w_run(&s, task, q8_conv_actflags(&s.c), s.c.r != NULL);                                                        \
  }

/* bytes of one group's pass data: class rows, int16 carry rows, fp32 rows (no y_store), accumulators, pixels */
PT2N_INLINE long q8w_group_bytes(const q8_conv_t *c) {
  return 150L * c->IC + 48L * c->OC + (c->y_store ? 0 : 96L * c->OC) + 4L * Q8W_NCLS * 96 +
         24L * (long)(sizeof(q8w_px_t) + sizeof(__m256));
}
/* tasks and weight passes. A task is a contiguous range of 2-row tiles (whole groups) and makes passes over the class
 * weights, each for up to gb groups (the table's choice, capped so a pass's data stays within Q8W_PASS_BYTES of L2);
 * every tile's arithmetic is independent of this split, so the outputs do not depend on the thread count. Tasks as
 * q8_conv sizes them: ~4 per thread, >= ~100k direct MACs each. Measured (stage C, wcs_q8w_test.c -T, caches cold):
 * with the prefetched panel-major tables the passes cost little, and fewer, larger tasks (one pass per thread) lose
 * more to imbalance than they save: m 512 -> 512 at 16 threads (8 E-cores) 1.36 ms with 14 tasks, 1.00 ms with 24. */
static void q8w_plan(q8w_conv_t *w) {
  const q8_conv_t *c = &w->c;
  const q8w_hdr_t *h = (const q8w_hdr_t *)w->wt;
#if !defined(Q8_BAND) && !defined(Q8_SPARSE)
  const long tiles = (long)c->N * PT2N_CDIV(c->OH, 2) * PT2N_CDIV(c->OW, 6);
#else
  long tiles = (long)c->N * PT2N_CDIV(c->OH, 2) * PT2N_CDIV(c->OW, 6);
  w->c.t_lo = 0, w->c.t_hi = tiles;
#ifdef Q8_BAND
  if (c->band) { /* band reuse (q8_band.h, N = 1): the 2-row tiles of rows [band_r0, band_r1) (the plan keeps them on
                    row pairs), widened to even tiles at both ends, so the groups of 2 tiles are those of a full run (a
                    widened tile lies in a pure row pair, which q8b_after overwrites where a later layer reads it) */
    const long tpr = PT2N_CDIV(c->OW, 6);
    w->c.t_lo = ((long)c->band_r0 / 2 * tpr) & ~1L;
    w->c.t_hi = PT2N_MIN(tiles, (PT2N_CDIV((long)c->band_r1, 2) * tpr + 1) & ~1L);
    tiles = w->c.t_hi - w->c.t_lo;
  }
#endif
#endif
  const long T = pt2n_pool.nthreads;
  const long gbmax = PT2N_MAX(1L, PT2N_MIN((long)Q8W_MAXGB, Q8W_PASS_BYTES / q8w_group_bytes(c)));
  long gb = PT2N_MAX(1L, PT2N_MIN(gbmax, (long)h->gb)), tpt;
  const long long macs = 12LL * 9 * c->IC * c->OC;
  long want = T > 1 ? T * Q8_TPT_MULT : 1;
  const long long by_work = PT2N_MAX(1LL, (long long)tiles * macs / 100000);
  if (want > by_work) want = (long)by_work;
  if (want > tiles) want = tiles;
  tpt = PT2N_CDIV(tiles, want);
  tpt += tpt & 1;
#ifdef Q8W_TUNE
  if (q8w_tune_gpt) tpt = 2L * q8w_tune_gpt;
  if (q8w_tune_gb) gb = q8w_tune_gb;
#endif
  w->gb = (int)PT2N_MAX(1L, PT2N_MIN((long)Q8W_MAXGB, gb));
  w->tpt = tpt;
  w->ntasks = PT2N_CDIV(tiles, tpt);
#if Q8W_TBAL
  if (q8_tbal_on(T)) { /* equal shares of tile pairs (q8w_run) */
    const long pairs = (tiles + 1) / 2;
    w->ntasks = q8_bal_count(PT2N_MIN(want, pairs), T, pairs);
    w->tpt = 0;
  }
#endif
}

/* run a layer */
static void q8w_conv_run(q8w_conv_t *w) {
  q8_conv_t *c = &w->c;
  if (!q8w_ok(c) || ((const q8w_hdr_t *)w->wt)->magic != Q8W_MAGIC || ((const q8w_hdr_t *)w->wt)->C != c->IC ||
      ((const q8w_hdr_t *)w->wt)->OC != c->OC || ((const q8w_hdr_t *)w->wt)->S != c->SH)
    __builtin_trap(); /* a layer the body does not support, or tables of another layer */
#ifdef Q8_BAND
  if (c->band && c->band_r1 <= c->band_r0) return; /* every output row is the reference's (q8_band.h) */
#endif
  q8_conv_derive(c);
  q8w_plan(w);
  pt2n_parallel(w->task ? w->task : q8w_task, w, w->ntasks);
}

#ifndef Q8W_CHECK
static void q8w_conv(q8w_conv_t *w) { q8w_conv_run(w); }
#else
/* debug builds (-DQ8W_CHECK; codegen then keeps the direct packed weights .c.w): every Winograd layer first runs,
 * into private output buffers (so a residual stored in place is still intact when the layer itself runs),
 *   A  the 2-row direct reference (dmode 1) with its int32 accumulators,
 *   B  the Winograd body through the shared task (dmode 0) with its accumulators,
 *   C  the direct mode on 1-row grids (dmode 2),   D  production q8_conv (1-row grids),
 * then the layer itself (its per-layer task, the real outputs). Bit-for-bit checks: the real outputs (fp32 rows when
 * y_store, codes, steps) == A; B accumulators == A accumulators (every pixel); A accumulators == an independent
 * scalar evaluation from the raw codes and the direct weights (its own 2-row grid, re-grid and padding code; the
 * corners + 96 sampled pixels, half on the border); C outputs == D outputs. Results: q8w_check_stats(i) (0 layers,
 * 1 layers with a mismatch, 2 scalar pixels, 3 mismatches) and q8w_check_log(buf, cap) (one line per layer). */
#include <stdio.h>
static long long q8w_ck[4];
static char q8w_cklog[1 << 17];
static size_t q8w_cklen;
PT2N_API long long q8w_check_stats(int i) { return i >= 0 && i < 4 ? q8w_ck[i] : -1; }
PT2N_API int q8w_check_log(char *buf, int cap) {
  const size_t n = PT2N_MIN(q8w_cklen, (size_t)(cap > 0 ? cap - 1 : 0));
  if (buf && cap > 0) {
    memcpy(buf, q8w_cklog, n);
    buf[n] = 0;
  }
  return (int)q8w_cklen;
}
typedef struct {
  float *y, *st;
  uint8_t *q;
  void *raw[3];
} q8w_ckbuf_t;
static void *q8w_ck_mem(size_t n, int fill, void **raw) {
  *raw = malloc(n + 64);
  if (!*raw) __builtin_trap();
  void *p = (void *)(((uintptr_t)*raw + 63) & ~(uintptr_t)63);
  memset(p, fill, n);
  return p;
}
static void q8w_ck_alloc(const q8_conv_t *c, q8w_ckbuf_t *b) { /* the output extents, poisoned */
  const long P = (long)c->N * c->OH * c->OW;
  const size_t ny = (size_t)((c->N - 1) * c->yn + (c->OH - 1) * c->yh + (c->OW - 1) * c->yw + c->OC) + 64;
  const size_t nq = c->qo ? (size_t)((P - 1) * c->qo_pix + c->OC) + 128 : 64;
  const size_t ns = c->qo ? (size_t)((P - 1) * c->qo_spix + 1) + 64 : 64;
  b->y = (float *)q8w_ck_mem(ny * 4, 0xFF, &b->raw[0]);
  b->q = (uint8_t *)q8w_ck_mem(nq, 0xCD, &b->raw[1]);
  b->st = (float *)q8w_ck_mem(ns * 4, 0xFF, &b->raw[2]);
}
static void q8w_ck_free(q8w_ckbuf_t *b) {
  for (int i = 0; i < 3; i++) free(b->raw[i]);
}
static void q8w_ck_run(const q8w_conv_t *w, int dmode, const q8w_ckbuf_t *b, int32_t *acc) {
  q8w_conv_t v = *w;
  v.c.y = b->y;
  if (v.c.qo) v.c.qo = b->q, v.c.qo_step = b->st;
  v.dmode = dmode, v.dbg_acc = acc, v.task = NULL;
  q8w_conv_run(&v);
}
static void q8w_ck_prod(const q8w_conv_t *w, const q8w_ckbuf_t *b) {
  q8_conv_t c = w->c;
  c.y = b->y;
  if (c.qo) c.qo = b->q, c.qo_step = b->st;
  c.task = NULL;
  q8_conv(&c);
}
/* touched outputs that differ (pixels x {fp32 row, codes, step}); *first: the first such pixel */
static long q8w_ck_cmp(const q8_conv_t *c, const float *ya, const uint8_t *qa, const float *sa, const float *yb,
                       const uint8_t *qb, const float *sb, long *first) {
  long d = 0;
  *first = -1;
  for (long n = 0; n < c->N; n++)
    for (long oh = 0; oh < c->OH; oh++)
      for (long ow = 0; ow < c->OW; ow++) {
        const long p = (n * c->OH + oh) * c->OW + ow;
        long e = 0;
        if (c->y_store) {
          const long o = n * c->yn + oh * c->yh + ow * c->yw;
          e += memcmp(ya + o, yb + o, (size_t)c->OC * 4) != 0;
        }
        if (c->qo) {
          e += memcmp(qa + p * c->qo_pix, qb + p * c->qo_pix, (size_t)c->OC) != 0;
          e += memcmp(sa + p * c->qo_spix, sb + p * c->qo_spix, 4) != 0;
        }
        if (e && *first < 0) *first = p;
        d += e;
      }
  return d;
}
/* independent scalar accumulators of output pixel (n, oh, ow) on its 2-row tile grid (as wcs_q8w_test.c) */
static void q8w_ck_scalar(const q8_conv_t *c, long n, long oh, long ow, int32_t *acc) {
  const int S = c->SH, C = c->IC, OC = c->OC;
  const long IH = c->IH, IW = c->IW, OH = c->OH, OW = c->OW, qp = c->qi_pix, sp = c->qi_spix, K4 = 9L * C / 4;
  const uint8_t *qb = c->qi + n * IH * IW * qp;
  const float *sb = c->qi_step + c->seg_slot[0] + n * IH * IW * sp;
  const long PR = S == 2 ? 5 : 4, rp = oh / 2, t = ow / 6;
  const long nrow = PT2N_MIN(2L, OH - 2 * rp), nt = PT2N_MIN(6L, OW - 6 * t);
  const long ih0 = 2L * S * rp - 1, iw0 = 6L * S * t - 1, nr = nrow == 2 ? PR : 3, ncol = (nt - 1) * S + 3;
  float DT = 0.0f;
  for (long r = 0; r < nr; r++)
    for (long j = 0; j < ncol; j++) {
      const long ih = ih0 + r, iw = iw0 + j;
      if (ih >= 0 && ih < IH && iw >= 0 && iw < IW && sb[(ih * IW + iw) * sp] > DT) DT = sb[(ih * IW + iw) * sp];
    }
  if (!(DT > 0.0f)) DT = 1.0f;
  const float inv = 1.0f / DT, k15 = inv * 32768.0f;
  int upad = (int)lrintf(-c->qi_floor * inv);
  upad = upad < 0 ? 0 : (upad > 255 ? 255 : upad);
  for (int o = 0; o < OC; o++) acc[o] = 0;
  for (int kh = 0; kh < 3; kh++)
    for (int kw = 0; kw < 3; kw++) {
      const long ih = S * oh - 1 + kh, iw = S * ow - 1 + kw;
      const int in = ih >= 0 && ih < IH && iw >= 0 && iw < IW;
      int M = 0;
      if (in) {
        const long m = lrintf(sb[(ih * IW + iw) * sp] * k15);
        M = m > 32767 ? 32767 : (int)m;
      }
      for (int ic = 0; ic < C; ic++) {
        const int u = in ? (qb[(ih * IW + iw) * qp + ic] * M + 16384) >> 15 : upad;
        const long k = (long)(kh * 3 + kw) * C + ic;
        const int8_t *wk = c->w + (k >> 2) * 64 + (k & 3);
        for (int o = 0; o < OC; o++) acc[o] += u * wk[(long)(o >> 4) * K4 * 64 + (o & 15) * 4];
      }
    }
}
static void q8w_conv(q8w_conv_t *w) {
  const q8_conv_t *c = &w->c;
  if (!c->w) __builtin_trap(); /* the references need the direct packed weights (codegen keeps them with Q8W_CHECK) */
  const long P = (long)c->N * c->OH * c->OW, OC = c->OC;
  q8w_ckbuf_t A, B, Cb, D;
  void *ra, *rb;
  int32_t *aA = (int32_t *)q8w_ck_mem((size_t)P * OC * 4, 0xCD, &ra);
  int32_t *aB = (int32_t *)q8w_ck_mem((size_t)P * OC * 4, 0xAB, &rb);
  q8w_ck_alloc(c, &A), q8w_ck_alloc(c, &B), q8w_ck_alloc(c, &Cb), q8w_ck_alloc(c, &D);
  q8w_ck_run(w, 1, &A, aA);
  q8w_ck_run(w, 0, &B, aB);
  q8w_ck_run(w, 2, &Cb, NULL);
  q8w_ck_prod(w, &D);
  q8w_conv_run(w); /* the layer itself */
  long f1, f2, f3;
  const long d_real = q8w_ck_cmp(c, c->y, c->qo, c->qo_step, A.y, A.q, A.st, &f1);
  const long d_cd = q8w_ck_cmp(c, Cb.y, Cb.q, Cb.st, D.y, D.q, D.st, &f2);
  const long d_grid = q8w_ck_cmp(c, A.y, A.q, A.st, Cb.y, Cb.q, Cb.st, &f3); /* control: the grids differ */
  long d_acc = 0;
  for (long i = 0; i < P * OC; i++) d_acc += aA[i] != aB[i];
  /* scalar: the 4 corners of each image + 96 pixels (48 on the border, 48 anywhere) */
  long d_sc = 0, nsc = 0;
  int32_t *ref = (int32_t *)malloc((size_t)OC * 4);
  uint32_t rng = 2463534242u ^ (uint32_t)(q8w_ck[0] * 2654435761u);
  for (long n = 0; n < c->N; n++)
    for (int k = 0; k < 100; k++) {
      long oh, ow;
      rng ^= rng << 13, rng ^= rng >> 17, rng ^= rng << 5;
      if (k < 4) {
        oh = (k & 1) ? c->OH - 1 : 0, ow = (k & 2) ? c->OW - 1 : 0;
      } else if (k < 52) { /* border */
        const long side = rng & 3, v = (rng >> 2) % (side < 2 ? c->OW : c->OH);
        oh = side == 0 ? 0 : side == 1 ? c->OH - 1 : v, ow = side < 2 ? v : (side == 2 ? 0 : c->OW - 1);
      } else {
        oh = (rng >> 2) % c->OH, ow = (rng >> 18) % c->OW;
      }
      q8w_ck_scalar(c, n, oh, ow, ref);
      nsc++;
      d_sc += memcmp(ref, aA + ((n * c->OH + oh) * c->OW + ow) * OC, (size_t)OC * 4) != 0;
    }
  free(ref);
  const int bad = d_real || d_cd || d_acc || d_sc;
  q8w_ck[0]++, q8w_ck[1] += bad, q8w_ck[2] += nsc, q8w_ck[3] += d_real + d_cd + d_acc + d_sc;
  char line[400];
  const int ln = snprintf(line, sizeof line,
                          "%-10s %4d -> %4d s%d %3ldx%-3ld res %d y_store %d qo_pix %ld qo_spix %ld qi_pix %ld "
                          "qi_spix %ld: real vs 2-row direct %ld, acc %ld, scalar %ld/%ld px, 1-row vs q8_conv %ld "
                          "(control: 2-row vs 1-row grid %ld of %ld px)%s\n",
                          w->tag ? w->tag : "?", c->IC, c->OC, c->SH, (long)c->OH, (long)c->OW, c->r != NULL, c->y_store,
                          c->qo ? c->qo_pix : 0L, c->qo ? c->qo_spix : 0L, c->qi_pix, c->qi_spix, d_real, d_acc,
                          d_sc, nsc, d_cd, d_grid, P, bad ? "  MISMATCH" : "");
  if (ln > 0 && q8w_cklen + (size_t)ln < sizeof q8w_cklog) memcpy(q8w_cklog + q8w_cklen, line, (size_t)ln + 1),
                                                             q8w_cklen += (size_t)ln;
  if (bad) {
    fprintf(stderr, "Q8W_CHECK: %s", line);
    fprintf(stderr, "  first differing pixel: real %ld, 1-row %ld\n", f1, f2);
  }
  q8w_ck_free(&A), q8w_ck_free(&B), q8w_ck_free(&Cb), q8w_ck_free(&D);
  free(ra), free(rb);
}
#endif /* Q8W_CHECK */

#endif /* Q8_WINO_H */
