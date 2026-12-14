/* wcs_q8w_test.c: bit-exactness and timing of the production Winograd body (research/qnative/runtime/q8_wino.h) on
 * dumped real layers (wcs_dump2.py: real COCO activation codes, GPTQ weights, scales, bias, residual) with tables from
 * research/qnative/wino_prep.py.
 *
 *   T1  q8w dmode 2 (direct GEMMs on 1-row grids, q8_wino's fill / epilogue / flush) == production q8_conv
 *       (q8_kxk_body2s, r12 snapshot): fp32 outputs (y_store layers), output codes and output steps, bit for bit
 *   T2  q8w dmode 1 (direct on the 2-row grid) int32 accumulators == a scalar reference (2-row tile step, re-grid,
 *       padding code) on every border pixel and 256 random pixels
 *   T3  Winograd (dmode 0) == dmode 1: int32 accumulators, fp32 outputs, output codes and steps, bit for bit; also
 *       every group through the int32 carry fallback (dmode 3), groups per weight pass 1 / 2 / 4, and both carry
 *       modes (lists / buckets)
 *   T4  Winograd at several thread counts == 1 thread (outputs, codes, steps); per-layer tasks == shared tasks
 *   T5  a batch of two images (the dump twice): each image's outputs == the 1-image run
 *   timing: production q8_conv (1-row grids) vs the Winograd body, shared and per-layer (Q8_SPEC_TASK /
 *       Q8W_SPEC_TASK) tasks, one thread pinned to a CPU, interleaved repetitions, min and median; -f MB evicts the
 *       caches before every timed run (writes a buffer of MB megabytes)
 *   -T 1,8,16: multi-thread timing instead: q8_conv vs Winograd plan variants (-V, comma-separated: o the stage-B
 *       plan, n the current one, gN N groups per pass, kN N groups per task, s the old shared scratch pool, x proxy
 *       weights: every panel of a class reads one panel's weights, the same instructions with L2-resident weights,
 *       h the shared task instead of the per-layer one, d the direct 2-row body (dmode 1, shared task)),
 *       per-layer tasks, both orders interleaved; CPUs as qbench.py pins them (1 thread: CPU 10, up to 8: the P-cores,
 *       more: unpinned) or -A cpu,cpu,...; with -f every pool thread also writes 4 MB before each run
 *
 * build (from the repository root):
 *   toolchain\py\Scripts\python.exe -m ziglang cc -O3 -march=native -std=gnu11 -fno-math-errno -DQ8W_STATS
 *     -DQ8W_TUNE -I research/qnative/runtime -I research/kernels research/kernels/wcs_q8w_test.c
 *     -o <scratch>/wcs_q8w_test.exe
 * run:
 *   wcs_q8w_test.exe [-r reps] [-c cpu] [-f MB] [-t 2,5,8] [-x] [-n] [-T 1,8,16 [-A cpus] [-V o,n,x]]
 *       <dump.bin> <tables.wt> [<dump> <tables> ...]       (-x exactness only, -n timing only)
 */
#define Q8_KERNELS_H /* pt2n_runtime.h ends with #include "q8_kernels.h": take the round-12 snapshot instead */
#include "pt2n_runtime.h"
#undef Q8_KERNELS_H
#include "wcs_q8_kernels_r12.h"
#include "q8_wino.h"

#include <stdio.h>
#include <x86intrin.h>

/* ------------------------------------------------------------------------------------------ layer */
typedef struct {
  int H, W, C, OC, S, OH, OW, act, res_pre, has_res, rup, needs, has_q8o, nseg;
  float Lin, Lout;
  uint8_t *U;
  float *D;
  int8_t *Wq; /* [OC][C][3][3] */
  float *sw, *bias, *R;
  int8_t *wpk; /* [npn][K4][16][4] */
  float *bq, *cs;
  int acc22;
  uint8_t *wt;
  size_t wtn;
} layer_t;

static void *amalloc(size_t n) { /* 64-byte aligned, zeroed, 64 bytes of slack after; afree releases it */
  uint8_t *p = (uint8_t *)malloc(n + 192);
  if (!p) {
    fprintf(stderr, "out of memory\n");
    exit(1);
  }
  memset(p, 0, n + 192);
  uint8_t *a = (uint8_t *)(((uintptr_t)p + 127) & ~(uintptr_t)63);
  memcpy(a - sizeof p, &p, sizeof p);
  return a;
}
static void afree(void *a) {
  if (!a) return;
  void *p;
  memcpy(&p, (uint8_t *)a - sizeof p, sizeof p);
  free(p);
}
static void rd(FILE *f, void *p, size_t n, const char *what) {
  if (fread(p, 1, n, f) != n) {
    fprintf(stderr, "short read: %s\n", what);
    exit(1);
  }
}
static void load_layer(layer_t *L, const char *dump, const char *tables) {
  FILE *f = fopen(dump, "rb");
  if (!f) {
    fprintf(stderr, "cannot open %s\n", dump);
    exit(1);
  }
  char mg[4];
  int32_t hd[16];
  rd(f, mg, 4, "magic");
  if (memcmp(mg, "WCS2", 4)) {
    fprintf(stderr, "%s: not a WCS2 dump\n", dump);
    exit(1);
  }
  rd(f, hd, 64, "header");
  L->H = hd[0], L->W = hd[1], L->C = hd[2], L->OC = hd[3], L->S = hd[4], L->OH = hd[5], L->OW = hd[6];
  L->act = hd[7], L->res_pre = hd[8], L->has_res = hd[9], L->rup = hd[10], L->needs = hd[11], L->has_q8o = hd[12];
  L->nseg = hd[13];
  float fl[2];
  rd(f, fl, 8, "floors");
  L->Lin = fl[0], L->Lout = fl[1];
  const size_t HW = (size_t)L->H * L->W, C = L->C, OC = L->OC;
  L->U = (uint8_t *)amalloc(HW * C);
  rd(f, L->U, HW * C, "U");
  L->D = (float *)amalloc(HW * 4);
  rd(f, L->D, HW * 4, "D");
  L->Wq = (int8_t *)amalloc(OC * C * 9);
  rd(f, L->Wq, OC * C * 9, "W");
  L->sw = (float *)amalloc(OC * 4);
  rd(f, L->sw, OC * 4, "sw");
  L->bias = (float *)amalloc(OC * 4);
  rd(f, L->bias, OC * 4, "bias");
  L->R = NULL;
  if (L->has_res) {
    const size_t RHW = (size_t)(L->OH >> L->rup) * (L->OW >> L->rup);
    L->R = (float *)amalloc(RHW * OC * 4);
    rd(f, L->R, RHW * OC * 4, "R");
  }
  fclose(f);
  /* direct packed weights, folded bias (as codegen._q8conv: float64 sum, one rounding) */
  const int npn = (int)(OC + 15) / 16;
  const long K = 9L * C, K4 = K / 4;
  L->wpk = (int8_t *)amalloc((size_t)npn * K * 16);
  L->bq = (float *)amalloc((size_t)npn * 16 * 4);
  L->cs = (float *)amalloc((size_t)npn * 16 * 4);
  long long accb = 0;
  for (int o = 0; o < (int)OC; o++) {
    long long ws = 0, pos = 0, neg = 0;
    for (int kh = 0; kh < 3; kh++)
      for (int kw = 0; kw < 3; kw++)
        for (int c = 0; c < (int)C; c++) {
          const int v = L->Wq[((size_t)o * C + c) * 9 + kh * 3 + kw];
          const long k = (long)(kh * 3 + kw) * C + c;
          L->wpk[(((size_t)(o / 16) * K4 + k / 4) * 16 + o % 16) * 4 + k % 4] = (int8_t)v;
          ws += v;
          if (v > 0) pos += v;
          else neg -= v;
        }
    L->bq[o] = (float)((double)L->bias[o] + (double)L->Lin * (double)L->sw[o] * (double)ws);
    L->cs[o] = (float)((double)L->sw[o] * (double)ws);
    const long long m = 255 * (pos > neg ? pos : neg);
    accb = m > accb ? m : accb;
  }
  L->acc22 = accb < (1 << 22);
  /* Winograd tables */
  f = fopen(tables, "rb");
  if (!f) {
    fprintf(stderr, "cannot open %s\n", tables);
    exit(1);
  }
  fseek(f, 0, SEEK_END);
  L->wtn = (size_t)ftell(f);
  fseek(f, 0, SEEK_SET);
  L->wt = (uint8_t *)amalloc(L->wtn);
  rd(f, L->wt, L->wtn, "tables");
  fclose(f);
  const q8w_hdr_t *h = (const q8w_hdr_t *)L->wt;
  if (h->magic != Q8W_MAGIC || h->C != L->C || h->OC != L->OC || h->S != L->S || (size_t)h->total != L->wtn) {
    fprintf(stderr, "%s does not match %s\n", tables, dump);
    exit(1);
  }
}

/* outputs of one run */
typedef struct {
  float *y;
  uint8_t *q;
  float *st;
  int32_t *acc;
} out_t;
static void out_alloc(out_t *o, const layer_t *L, int with_acc) {
  const size_t P = (size_t)L->OH * L->OW;
  o->y = (float *)amalloc(P * L->OC * 4);
  o->q = (uint8_t *)amalloc(P * L->OC);
  o->st = (float *)amalloc(P * 4);
  o->acc = with_acc ? (int32_t *)amalloc(P * L->OC * 4) : NULL;
}
static void out_poison(out_t *o, const layer_t *L) {
  const size_t P = (size_t)L->OH * L->OW;
  memset(o->y, 0xFF, P * L->OC * 4); /* NaN */
  memset(o->q, 0xCD, P * L->OC);
  memset(o->st, 0xFF, P * 4);
  if (o->acc) memset(o->acc, 0xCD, P * L->OC * 4);
}

static q8_conv_t layer_conv(const layer_t *L, out_t *o) {
  const long C = L->C, OC = L->OC;
  q8_conv_t c = {0};
  c.x = L->D; /* not read by the quantize-once K x K bodies */
  c.xn = (long)L->H * L->W * C, c.xh = (long)L->W * C, c.xw = C;
  c.N = 1, c.IH = L->H, c.IW = L->W, c.IC = (int)C;
  c.y = o->y, c.yn = (long)L->OH * L->OW * OC, c.yh = (long)L->OW * OC, c.yw = OC;
  c.OH = L->OH, c.OW = L->OW, c.OC = (int)OC;
  if (L->has_res) {
    c.r = L->R, c.rn = (long)(L->OH >> L->rup) * (L->OW >> L->rup) * OC, c.rh = (long)(L->OW >> L->rup) * OC;
    c.rw = OC, c.rup = L->rup;
  }
  c.w = L->wpk, c.sw = L->sw, c.b = L->bq, c.cs = L->cs;
  c.KH = 3, c.KW = 3, c.SH = L->S, c.SW = L->S, c.PH = 1, c.PW = 1;
  c.act = L->act, c.res_pre = L->res_pre, c.acc22 = L->acc22;
  c.qo = o->q, c.qo_pix = OC, c.qo_step = o->st, c.qo_spix = 1, c.qo_floor = L->Lout, c.y_store = L->needs;
  c.qi = L->U, c.qi_pix = C, c.qi_step = L->D, c.qi_spix = 1, c.qi_floor = L->Lin, c.qi_nseg = 1;
  c.seg_k0[0] = 0, c.seg_k1[0] = (int)C, c.seg_slot[0] = 0;
  return c;
}

/* ------------------------------------------------------------------------------------------ per-layer tasks */
static q8_conv_t g_t; /* the layer's run-time fields (pointers, floors) for the per-layer tasks */
static const uint8_t *g_wt;
#define HF(IC_, OC_, S_, IH_, IW_, OH_, OW_, YS_, RES_)                                                              \
  .x = g_t.x, .xn = g_t.xn, .xh = g_t.xh, .xw = g_t.xw, .N = 1, .IH = IH_, .IW = IW_, .IC = IC_, .y = g_t.y,          \
  .yn = g_t.yn, .yh = g_t.yh, .yw = g_t.yw, .OH = OH_, .OW = OW_, .OC = OC_, .w = g_t.w, .sw = g_t.sw, .b = g_t.b,     \
  .cs = g_t.cs, .KH = 3, .KW = 3, .SH = S_, .SW = S_, .PH = 1, .PW = 1, .act = PT2N_ACT_SILU,                         \
  .res_pre = g_t.res_pre, .acc22 = g_t.acc22, .r = (RES_) ? g_t.r : NULL, .rn = g_t.rn, .rh = g_t.rh, .rw = g_t.rw,   \
  .rup = g_t.rup, .qo = g_t.qo, .qo_pix = OC_, .qo_step = g_t.qo_step, .qo_spix = 1, .qo_floor = g_t.qo_floor,       \
  .y_store = YS_, .qi = g_t.qi, .qi_pix = IC_, .qi_step = g_t.qi_step, .qi_spix = 1, .qi_floor = g_t.qi_floor,       \
  .qi_nseg = 1, .seg_k0 = {0}, .seg_k1 = {IC_}, .seg_slot = {0}
/* the dumped shapes of YOLO26m / YOLO26s (name: first layer of that shape; IC, OC, stride, IH, IW, OH, OW, y_store,
 * residual) */
#define SPEC_LIST(X)                                                                                                 \
  X(m21, 512, 512, 2, 80, 80, 40, 40, 0, 0)                                                                          \
  X(m11, 256, 256, 2, 160, 160, 80, 80, 0, 0)                                                                        \
  X(m79, 256, 64, 1, 80, 80, 80, 80, 0, 0)                                                                           \
  X(m24, 128, 128, 1, 40, 40, 40, 40, 0, 0)                                                                          \
  X(ma4, 128, 128, 1, 40, 40, 40, 40, 1, 1)                                                                          \
  X(s21, 256, 512, 2, 40, 40, 20, 20, 0, 0)                                                                          \
  X(s11, 256, 256, 2, 80, 80, 40, 40, 0, 0)                                                                          \
  X(m1, 64, 128, 2, 320, 320, 160, 160, 0, 0)                                                                        \
  X(m4, 32, 32, 1, 160, 160, 160, 160, 0, 0)                                                                         \
  X(m14, 64, 64, 1, 80, 80, 80, 80, 0, 0)                                                                            \
  X(ma2, 64, 64, 1, 80, 80, 80, 80, 1, 1)                                                                            \
  X(m31, 512, 512, 2, 40, 40, 20, 20, 0, 0)                                                                          \
  X(m34, 128, 128, 1, 20, 20, 20, 20, 0, 0)                                                                          \
  X(ma6, 128, 128, 1, 20, 20, 20, 20, 1, 1)                                                                          \
  X(m75, 256, 128, 1, 20, 20, 20, 20, 0, 0)                                                                          \
  X(ma18, 128, 256, 1, 20, 20, 20, 20, 1, 1)                                                                         \
  X(m81, 512, 64, 1, 40, 40, 40, 40, 0, 0)                                                                           \
  X(m83, 512, 64, 1, 20, 20, 20, 20, 0, 0)                                                                           \
  X(m84, 64, 64, 1, 20, 20, 20, 20, 0, 0)                                                                            \
  X(s1, 32, 64, 2, 320, 320, 160, 160, 0, 0)                                                                         \
  X(s6, 128, 128, 2, 160, 160, 80, 80, 0, 0)                                                                         \
  X(s8, 64, 32, 1, 80, 80, 80, 80, 0, 0)                                                                             \
  X(sa1, 32, 64, 1, 80, 80, 80, 80, 1, 1)                                                                            \
  X(s14, 64, 64, 1, 40, 40, 40, 40, 0, 0)                                                                            \
  X(sa2, 64, 64, 1, 40, 40, 40, 40, 1, 1)                                                                            \
  X(s46, 32, 32, 1, 80, 80, 80, 80, 0, 0)                                                                            \
  X(s53, 128, 128, 2, 80, 80, 40, 40, 0, 0)                                                                          \
  X(s63, 256, 256, 2, 40, 40, 20, 20, 0, 0)                                                                          \
  X(s69, 128, 32, 1, 80, 80, 80, 80, 0, 0)                                                                           \
  X(s71, 256, 32, 1, 40, 40, 40, 40, 0, 0)                                                                           \
  X(s73, 512, 32, 1, 20, 20, 20, 20, 0, 0)
#define SPEC_DEF(nm, IC_, OC_, S_, IH_, IW_, OH_, OW_, YS_, RES_)                                                    \
  Q8_SPEC_TASK(nm##_d, HF(IC_, OC_, S_, IH_, IW_, OH_, OW_, YS_, RES_))                                              \
  Q8W_SPEC_TASK(nm##_w, g_wt, HF(IC_, OC_, S_, IH_, IW_, OH_, OW_, YS_, RES_))
SPEC_LIST(SPEC_DEF)
#define SPEC_ROW(nm, IC_, OC_, S_, IH_, IW_, OH_, OW_, YS_, RES_) {IC_, OC_, S_, IH_, IW_, OH_, OW_, YS_, RES_, nm##_d, nm##_w},
static const struct {
  int IC, OC, S, IH, IW, OH, OW, ys, res;
  pt2n_task_fn d, w;
} g_specs[] = {SPEC_LIST(SPEC_ROW)};
static int find_spec(const layer_t *L) {
  for (int i = 0; i < (int)(sizeof(g_specs) / sizeof(g_specs[0])); i++)
    if (g_specs[i].IC == L->C && g_specs[i].OC == L->OC && g_specs[i].S == L->S && g_specs[i].IH == L->H &&
        g_specs[i].IW == L->W && g_specs[i].OH == L->OH && g_specs[i].OW == L->OW && g_specs[i].ys == L->needs &&
        g_specs[i].res == L->has_res && L->act == PT2N_ACT_SILU && (!L->has_res || L->rup == 0))
      return i;
  return -1;
}

/* ------------------------------------------------------------------------------------------ runs */
static void run_prod(const layer_t *L, out_t *o, pt2n_task_fn task) {
  q8_conv_t c = layer_conv(L, o);
  c.task = task;
  q8_conv(&c);
}
static void run_q8w(const layer_t *L, out_t *o, int dmode, const uint8_t *wt, pt2n_task_fn task) {
  q8w_conv_t w = {0};
  w.c = layer_conv(L, o);
  w.wt = wt;
  w.dmode = dmode;
  w.dbg_acc = o->acc;
  w.task = task;
  q8w_conv(&w);
}

static long cmp_bytes(const void *a, const void *b, size_t n, size_t *first) {
  const uint8_t *x = (const uint8_t *)a, *y = (const uint8_t *)b;
  long d = 0;
  *first = (size_t)-1;
  for (size_t i = 0; i < n; i++)
    if (x[i] != y[i]) {
      if (!d) *first = i;
      d++;
    }
  return d;
}
static int g_fail = 0;
/* compare two runs: codes + steps always, fp32 rows when y_store, int32 accumulators when both have them */
static void check(const char *what, const layer_t *L, const out_t *a, const out_t *b) {
  const size_t P = (size_t)L->OH * L->OW, OC = L->OC;
  size_t f1, f2, f3, f4;
  const long dq = cmp_bytes(a->q, b->q, P * OC, &f1), ds = cmp_bytes(a->st, b->st, P * 4, &f2);
  const long dy = L->needs ? cmp_bytes(a->y, b->y, P * OC * 4, &f3) : 0;
  const long da = (a->acc && b->acc) ? cmp_bytes(a->acc, b->acc, P * OC * 4, &f4) : 0;
  const int ok = !dq && !ds && !dy && !da;
  printf("  %-58s %s", what, ok ? "EXACT" : "MISMATCH");
  if (!ok) {
    g_fail = 1;
    printf(" (codes %ld bytes, steps %ld, fp32 %ld, acc %ld", dq, ds, dy, da);
    if (dq) printf("; first code byte %zu: pixel %zu ch %zu: %u vs %u", f1, f1 / OC, f1 % OC, a->q[f1], b->q[f1]);
    if (da) {
      const size_t e = f4 / 4;
      printf("; first acc: pixel %zu (oh %zu ow %zu) ch %zu: %d vs %d", e / OC, e / OC / L->OW, e / OC % L->OW, e % OC,
             a->acc[e], b->acc[e]);
    }
    printf(")");
  }
  printf("\n");
}

/* T2: scalar int32 accumulators of output (oh, ow) on the 2-row tile grid */
static void scalar_acc(const layer_t *L, int oh, int ow, int32_t *acc) {
  const int S = L->S, C = L->C, OC = L->OC, H = L->H, W = L->W;
  const int PR = S == 2 ? 5 : 4, rp = oh / 2, t = ow / 6;
  const int nrow = L->OH - 2 * rp < 2 ? L->OH - 2 * rp : 2, nt = L->OW - 6 * t < 6 ? L->OW - 6 * t : 6;
  const int ih0 = 2 * S * rp - 1, iw0 = 6 * S * t - 1, nr = nrow == 2 ? PR : 3, ncol = (nt - 1) * S + 3;
  float DT = 0.0f;
  for (int r = 0; r < nr; r++)
    for (int j = 0; j < ncol; j++) {
      const int ih = ih0 + r, iw = iw0 + j;
      if (ih >= 0 && ih < H && iw >= 0 && iw < W && L->D[(long)ih * W + iw] > DT) DT = L->D[(long)ih * W + iw];
    }
  if (!(DT > 0.0f)) DT = 1.0f;
  const float inv = 1.0f / DT, k15 = inv * 32768.0f;
  int upad = (int)lrintf(-L->Lin * inv);
  upad = upad < 0 ? 0 : (upad > 255 ? 255 : upad);
  for (int o = 0; o < OC; o++) acc[o] = 0;
  for (int kh = 0; kh < 3; kh++)
    for (int kw = 0; kw < 3; kw++) {
      const int ih = S * oh - 1 + kh, iw = S * ow - 1 + kw;
      const int in = ih >= 0 && ih < H && iw >= 0 && iw < W;
      int M = 0;
      if (in) {
        const long m = lrintf(L->D[(long)ih * W + iw] * k15);
        M = m > 32767 ? 32767 : (int)m;
      }
      for (int c = 0; c < C; c++) {
        const int u = in ? (L->U[((long)ih * W + iw) * C + c] * M + 16384) >> 15 : upad;
        for (int o = 0; o < OC; o++) acc[o] += u * L->Wq[((long)o * C + c) * 9 + kh * 3 + kw];
      }
    }
}

/* ------------------------------------------------------------------------------------------ timing */
static double qpc_us(void) {
  LARGE_INTEGER f, t;
  QueryPerformanceFrequency(&f);
  QueryPerformanceCounter(&t);
  return (double)t.QuadPart * 1e6 / (double)f.QuadPart;
}
static uint8_t *g_fbuf;
static size_t g_fsz;
static volatile uint32_t g_sink;
static void cold(const layer_t *L) {
  if (!g_fsz) return;
  uint32_t s = 0;
  for (size_t i = 0; i < g_fsz; i += 64) s += ++g_fbuf[i];
  g_sink += s;
  (void)L;
}
static int cmpd(const void *a, const void *b) {
  const double x = *(const double *)a, y = *(const double *)b;
  return x < y ? -1 : x > y;
}

/* ------------------------------------------------------------------------------------------ multi-thread timing */
/* the proxy table: every panel of a class points at the weights and residual offsets of the class's panel with the
 * most residual steps (a prefix of them for the others), so the body runs exactly the same instructions while the
 * class weights it touches shrink to one panel per class (L2-resident). Outputs are wrong; timing only. */
static uint8_t *proxy_table(const layer_t *L) {
  uint8_t *p = (uint8_t *)amalloc(L->wtn);
  memcpy(p, L->wt, L->wtn);
  const q8w_hdr_t *h = (const q8w_hdr_t *)p;
  int32_t *st = (int32_t *)(p + h->off_steps);
  for (int X = 0; X < Q8W_NCLS; X++) {
    int best = 0;
    for (int pn = 1; pn < h->npn; pn++)
      if (st[(X * h->npn + pn) * 4 + 2] > st[(X * h->npn + best) * 4 + 2]) best = pn;
    for (int pn = 0; pn < h->npn; pn++) {
      st[(X * h->npn + pn) * 4 + 0] = st[(X * h->npn + best) * 4 + 0];
      st[(X * h->npn + pn) * 4 + 3] = st[(X * h->npn + best) * 4 + 3];
    }
  }
  return p;
}
/* the class sections re-laid out panel-major (for pn, for X: the loop order, wino_prep's order since stage C, so a pass
 * reads the class weights front to back) or class-major (for X, for pn: stage B's order); the same bytes, only the
 * step offsets change */
static uint8_t *relayout(const layer_t *L, int panel_major) {
  const q8w_hdr_t *h = (const q8w_hdr_t *)L->wt;
  uint8_t *p = (uint8_t *)amalloc(L->wtn);
  memcpy(p, L->wt, L->wtn);
  int32_t *st = (int32_t *)(p + h->off_steps);
  const int32_t *s0 = (const int32_t *)(L->wt + h->off_steps);
  size_t off = q8w_al((size_t)h->off_steps + (size_t)Q8W_NCLS * h->npn * 16);
  for (int a = 0; a < (panel_major ? h->npn : Q8W_NCLS); a++)
    for (int b = 0; b < (panel_major ? Q8W_NCLS : h->npn); b++) {
      const int X = panel_major ? b : a, pn = panel_major ? a : b;
      const int i = (X * h->npn + pn) * 4;
      const size_t wb = (size_t)(s0[i + 1] + s0[i + 2]) * 64, ob = (size_t)s0[i + 2] * 8;
      memcpy(p + off, L->wt + s0[i], wb);
      st[i] = (int32_t)off;
      off = q8w_al(off + wb);
      memcpy(p + off, L->wt + s0[i + 3], ob);
      st[i + 3] = (int32_t)off;
      off = q8w_al(off + ob);
    }
  if (off != (size_t)h->off_obias) {
    fprintf(stderr, "relayout: %zu != %d\n", off, h->off_obias);
    exit(1);
  }
  return p;
}
typedef struct { /* a Winograd variant: plan overrides (Q8W_TUNE) and the weights */
  char name[24];
  int pool, proxy, lay, gb, gpt, pfd; /* lay: 0 the table as given, 1 panel-major, 2 class-major; pfd -1: Q8W_PFD */
  int dm, shared;                     /* dm 1: the direct 2-row body (dmode 1); shared: the shared task, not per-layer */
} wvar_t;
static int parse_vars(const char *s, wvar_t *v, int cap) {
  int n = 0;
  while (*s && n < cap) {
    wvar_t w = {{0}, 0, 0, 0, 0, 0, -1, 0, 0};
    int k = 0;
    while (*s && *s != ',') {
      if (k < 23) w.name[k++] = *s;
      if (*s == 's') w.pool = 1, s++;
      else if (*s == 'd') w.dm = 1, w.shared = 1, s++; /* Q8W_SPEC_TASK does not forward dmode */
      else if (*s == 'h') w.shared = 1, s++;
      else if (*s == 'x') w.proxy = 1, s++;
      else if (*s == 'l') w.lay = 1, s++;
      else if (*s == 'c') w.lay = 2, s++;
      else if (*s == 'n') s++;
      else if (*s == 'g' || *s == 'k' || *s == 'p') {
        const char t = *s++;
        char *e;
        const long val = strtol(s, &e, 10);
        for (const char *q = s; q < e && k < 23; q++) w.name[k++] = *q;
        s = e;
        if (t == 'g') w.gb = (int)val;
        else if (t == 'p') w.pfd = (int)val;
        else w.gpt = (int)val;
      } else {
        fprintf(stderr, "bad variant token %c\n", *s);
        exit(2);
      }
    }
    v[n++] = w;
    if (*s == ',') s++;
  }
  return n;
}
static const int P_CORES[8] = {1, 10, 11, 12, 13, 22, 23, 0}; /* qbench.py's order: CPU 0 (interrupts) last */
static uint8_t *g_ebuf; /* -f: per-thread L2 eviction (4 MB per thread) and L3 eviction (g_fsz), both by reads: clean
                           lines, no write-backs running into the timed layer */
static void evict_task(void *ctx, long t) {
  (void)ctx;
  const uint8_t *b = g_ebuf + (size_t)t * (4u << 20);
  uint32_t s = 0;
  for (size_t i = 0; i < (4u << 20); i += 64) s += b[i];
  g_sink += s;
}
static void evict_l3(void) {
  uint32_t s = 0;
  for (size_t i = 0; i < g_fsz; i += 64) s += g_fbuf[i];
  g_sink += s;
}
static void set_cpus(const int *cpus, int n) {
  DWORD_PTR pm = 0, sm = 0;
  GetProcessAffinityMask(GetCurrentProcess(), &pm, &sm);
  DWORD_PTR m = 0;
  for (int i = 0; i < n; i++) m |= (DWORD_PTR)1 << cpus[i];
  if (!n) m = sm; /* unpinned: every CPU */
  SetProcessAffinityMask(GetCurrentProcess(), m);
  SetThreadAffinityMask(GetCurrentThread(), m);
}
/* direct (per-layer task) vs the Winograd variants at each thread count; interleaved, the order reversed on every
 * other repetition; -f: before every run each pool thread writes 4 MB (its L2) and the main thread g_fsz (L3) */
static void mt_timing(const layer_t *L, out_t *tmp, int sp, const int *tl, int ntl, const int *acpu, int nacpu,
                      const wvar_t *vars, int nv, int reps) {
  uint8_t *px = NULL, *lx[3] = {L->wt, NULL, NULL};
  for (int v = 0; v < nv; v++) {
    if (vars[v].proxy && !px) px = proxy_table(L);
    if (vars[v].lay && !lx[vars[v].lay]) lx[vars[v].lay] = relayout(L, vars[v].lay == 1);
  }
  const int nall = nv + 1;
  double *tv = (double *)calloc((size_t)reps * nall, sizeof(double));
  for (int ti = 0; ti < ntl; ti++) {
    const int T = tl[ti];
    int cpus[64], nc = 0;
    if (nacpu) {
      for (int i = 0; i < T && i < nacpu; i++) cpus[nc++] = acpu[i];
    } else if (T == 1) {
      cpus[nc++] = P_CORES[1];
    } else if (T <= 8) {
      for (int i = 0; i < T; i++) cpus[nc++] = P_CORES[i];
    }
    set_cpus(cpus, nc);
    pt2n_pool_init(T, -1);
    if (g_fsz && !g_ebuf) {
      g_ebuf = (uint8_t *)amalloc((size_t)64 << 22);
      memset(g_ebuf, 1, (size_t)64 << 22);
      memset(g_fbuf, 1, g_fsz);
    }
    g_t = layer_conv(L, tmp);
    for (int rr = -2; rr < reps; rr++)
      for (int k = 0; k < nall; k++) {
        const int vi = (rr & 1) ? nall - 1 - k : k; /* both orders */
        if (g_fsz) {
          pt2n_parallel(evict_task, NULL, T);
          evict_l3();
        }
        double t0, t1;
        if (vi == 0) {
          t0 = qpc_us();
          run_prod(L, tmp, sp >= 0 ? g_specs[sp].d : NULL);
          t1 = qpc_us();
        } else {
          const wvar_t *w = &vars[vi - 1];
          q8w_tune_pool = w->pool, q8w_tune_gb = w->gb, q8w_tune_gpt = w->gpt;
          q8w_tune_pfd = w->pfd;
          const uint8_t *wt = w->proxy ? px : lx[w->lay];
          g_wt = wt;
          q8w_conv_t q = {0};
          q.c = layer_conv(L, tmp);
          q.wt = wt;
          q.dmode = w->dm;
          q.task = sp >= 0 && !w->shared ? g_specs[sp].w : NULL;
          t0 = qpc_us();
          q8w_conv(&q);
          t1 = qpc_us();
          if (rr == 0) printf("    [%s: %ld tasks of %ld tiles, %d groups per pass]\n", w->name[0] ? w->name : "n",
                              q.ntasks, q.tpt, q.gb);
          q8w_tune_pool = q8w_tune_gb = q8w_tune_gpt = 0;
          q8w_tune_pfd = -1;
        }
        if (rr >= 0) tv[(size_t)vi * reps + rr] = t1 - t0;
      }
    double mn0 = 0, md0 = 0;
    printf("  %d thread%s (%s%s):\n", T, T > 1 ? "s" : "", nc ? "pinned" : "unpinned",
           g_fsz ? ", L2s + L3 evicted before each run" : "");
    for (int vi = 0; vi < nall; vi++) {
      double *t = tv + (size_t)vi * reps;
      qsort(t, (size_t)reps, sizeof(double), cmpd);
      const double mn = t[0], md = t[reps / 2];
      if (vi == 0) mn0 = mn, md0 = md;
      char nm[64];
      if (vi == 0) snprintf(nm, sizeof nm, "q8_conv (1-row grids)");
      else snprintf(nm, sizeof nm, "%s %s%s%s", vars[vi - 1].dm ? "direct 2-row" : "Winograd",
                    vars[vi - 1].name[0] ? vars[vi - 1].name : "n", vars[vi - 1].proxy ? " (proxy weights)" : "",
                    vars[vi - 1].shared ? " (shared task)" : "");
      printf("    %-40s min %9.1f us  median %9.1f us   direct/this: min %.3f median %.3f\n", nm, mn, md, mn0 / mn,
             md0 / md);
    }
    pt2n_pool_shutdown();
  }
  set_cpus(NULL, 0);
  free(tv);
  afree(px), afree(lx[1]), afree(lx[2]);
}

int main(int argc, char **argv) {
  int reps = 11, cpu = 11, only_x = 0, only_t = 0, nthr = 0, thr[16], nT = 0, Tl[16], nA = 0, Al[64], nv = 0;
  wvar_t vars[16];
  double fmb = 0;
  int ai = 1;
  for (; ai < argc && argv[ai][0] == '-'; ai++) {
    if (!strcmp(argv[ai], "-r")) reps = atoi(argv[++ai]);
    else if (!strcmp(argv[ai], "-c")) cpu = atoi(argv[++ai]);
    else if (!strcmp(argv[ai], "-f")) fmb = atof(argv[++ai]);
    else if (!strcmp(argv[ai], "-x")) only_x = 1;
    else if (!strcmp(argv[ai], "-n")) only_t = 1;
    else if (!strcmp(argv[ai], "-V")) nv = parse_vars(argv[++ai], vars, 16);
    else if (!strcmp(argv[ai], "-t") || !strcmp(argv[ai], "-T") || !strcmp(argv[ai], "-A")) {
      int *dst = argv[ai][1] == 't' ? thr : argv[ai][1] == 'T' ? Tl : Al;
      int *cnt = argv[ai][1] == 't' ? &nthr : argv[ai][1] == 'T' ? &nT : &nA;
      const int cap = argv[ai][1] == 'A' ? 64 : 16;
      char *s = argv[++ai];
      while (*s && *cnt < cap) {
        dst[(*cnt)++] = (int)strtol(s, &s, 10);
        if (*s == ',') s++;
      }
    }
  }
  if (nT && !nv) nv = parse_vars("csp0,n", vars, 16); /* stage B (class-major, shared pool, no prefetch) vs now */
  if (!nthr) thr[nthr++] = 2, thr[nthr++] = 5, thr[nthr++] = 8;
  if ((argc - ai) < 2 || (argc - ai) % 2) {
    fprintf(stderr, "usage: wcs_q8w_test [-r reps] [-c cpu] [-f MB] [-t 2,5,8] [-x] [-n] [-T 1,8,16 [-A cpus] "
                    "[-V o,n,x,g8k9,s]] <dump> <tables> ...\n");
    return 2;
  }
  SetThreadAffinityMask(GetCurrentThread(), (DWORD_PTR)1 << cpu);
  if (fmb > 0) {
    g_fsz = (size_t)(fmb * 1048576.0);
    g_fbuf = (uint8_t *)amalloc(g_fsz);
  }
  for (; ai + 1 < argc; ai += 2) {
    layer_t L;
    load_layer(&L, argv[ai], argv[ai + 1]);
    const q8w_hdr_t *h = (const q8w_hdr_t *)L.wt;
    const int sp = find_spec(&L);
    printf("%s\n  %dx%dx%d -> %dx%dx%d stride %d, res %d, y_store %d; tables %.2f MiB, %d groups per pass, %s, "
           "c16cap %d%s\n",
           argv[ai], L.C, L.H, L.W, L.OC, L.OH, L.OW, L.S, L.has_res, L.needs, L.wtn / 1048576.0, h->gb,
           h->cmode ? "lists" : "buckets", h->c16cap, sp >= 0 ? ", per-layer tasks" : "");
    out_t prod, d2, d1, w0, tmp;
    out_alloc(&prod, &L, 0), out_alloc(&d2, &L, 0), out_alloc(&d1, &L, 1), out_alloc(&w0, &L, 1);
    out_alloc(&tmp, &L, 1);
    if (!only_t) {
      /* T1 */
      out_poison(&prod, &L), out_poison(&d2, &L);
      run_prod(&L, &prod, NULL);
      run_q8w(&L, &d2, 2, L.wt, NULL);
      check("T1 1-row grids: q8w direct (dmode 2) vs q8_conv", &L, &prod, &d2);
      /* T2 */
      out_poison(&d1, &L);
      run_q8w(&L, &d1, 1, L.wt, NULL);
      {
        int32_t *ref = (int32_t *)amalloc((size_t)L.OC * 4);
        long npx = 0, bad = 0;
        uint32_t rng = 12345;
        for (int oh = 0; oh < L.OH; oh++)
          for (int ow = 0; ow < L.OW; ow++) {
            const int border = oh == 0 || ow == 0 || oh == L.OH - 1 || ow == L.OW - 1;
            rng = rng * 1664525u + 1013904223u;
            if (!border && (rng >> 8) % (uint32_t)(L.OH * L.OW) >= 256u) continue;
            scalar_acc(&L, oh, ow, ref);
            npx++;
            if (memcmp(ref, d1.acc + ((long)oh * L.OW + ow) * L.OC, (size_t)L.OC * 4)) bad++;
          }
        printf("  %-58s %s (%ld pixels, %ld differ)\n", "T2 2-row grid: q8w direct (dmode 1) acc vs scalar", bad ? "MISMATCH" : "EXACT",
               npx, bad);
        if (bad) g_fail = 1;
      }
      { /* information: what the 2-row grid changes against q8_conv's 1-row grids (not a check) */
        const size_t P = (size_t)L.OH * L.OW, n = P * L.OC;
        long dq = 0, ds = 0;
        int mxd = 0;
        double sd = 0;
        for (size_t i = 0; i < n; i++) {
          const int d = (int)prod.q[i] - (int)d1.q[i];
          if (d) dq++, sd += d < 0 ? -d : d;
          if ((d < 0 ? -d : d) > mxd) mxd = d < 0 ? -d : d;
        }
        for (size_t i = 0; i < P; i++) ds += prod.st[i] != d1.st[i];
        printf("     2-row vs 1-row grids: %.2f%% of output codes differ (max |d| %d, mean |d| %.2f), %.2f%% of steps\n",
               100.0 * dq / n, mxd, dq ? sd / dq : 0.0, 100.0 * ds / P);
      }
      /* T3 */
#ifdef Q8W_STATS
      q8w_stat_groups = 0, q8w_stat_slow = 0;
#endif
      out_poison(&w0, &L);
      run_q8w(&L, &w0, 0, L.wt, NULL);
      check("T3 Winograd (dmode 0) vs direct 2-row (dmode 1)", &L, &d1, &w0);
#ifdef Q8W_STATS
      printf("     groups through the int32 carry fallback: %ld of %ld\n", (long)q8w_stat_slow, (long)q8w_stat_groups);
#endif
      out_poison(&tmp, &L);
      run_q8w(&L, &tmp, 3, L.wt, NULL);
      check("T3 Winograd, every group via the int32 fallback (dmode 3)", &L, &d1, &tmp);
      uint8_t *wt2 = (uint8_t *)amalloc(L.wtn);
      { /* groups per pass (forced through the plan override) x carry modes; groups per task 3 / 7 (passes that do
           not divide the tasks) */
        static const int gbs[] = {1, 2, 3, 4, 5, 8, 16}, gpts[] = {0, 3, 7};
        for (int cm = 0; cm < 2; cm++)
          for (int gi = 0; gi < (int)(sizeof gbs / sizeof gbs[0]); gi++)
            for (int ki = 0; ki < 3; ki++) {
              if (ki && gbs[gi] != 4) continue;
              memcpy(wt2, L.wt, L.wtn);
              q8w_hdr_t *h2 = (q8w_hdr_t *)wt2;
              h2->cmode = cm;
              q8w_tune_gb = gbs[gi], q8w_tune_gpt = gpts[ki];
              char nm[96];
              snprintf(nm, sizeof nm, "T3 Winograd, %s, %d groups per pass%s%.0d", cm ? "lists" : "buckets", gbs[gi],
                       ki ? ", groups per task " : "", gpts[ki]);
              out_poison(&tmp, &L);
              run_q8w(&L, &tmp, 0, wt2, NULL);
              q8w_tune_gb = q8w_tune_gpt = 0;
              check(nm, &L, &d1, &tmp);
            }
        for (int lay = 1; lay <= 2; lay++) { /* both section orders, without and with (another) prefetch distance */
          uint8_t *lx = relayout(&L, lay == 1);
          for (int pf = 0; pf < 2; pf++) {
            q8w_tune_pfd = pf ? 4096 : 0;
            out_poison(&tmp, &L);
            run_q8w(&L, &tmp, 0, lx, NULL);
            q8w_tune_pfd = -1;
            char nm[96];
            snprintf(nm, sizeof nm, "T3 Winograd, %s sections, prefetch %s", lay == 1 ? "panel-major" : "class-major",
                     pf ? "4 KB" : "off");
            check(nm, &L, &d1, &tmp);
          }
          afree(lx);
        }
      }
      afree(wt2);
      /* T4: threads, per-layer tasks */
      for (int k = 0; k < nthr; k++) {
        pt2n_pool_init(thr[k], 0);
        out_poison(&tmp, &L);
        run_q8w(&L, &tmp, 0, L.wt, NULL);
        pt2n_pool_shutdown();
        char nm[96];
        snprintf(nm, sizeof nm, "T4 Winograd at %d threads vs 1 thread", thr[k]);
        out_t a = w0, b = tmp;
        a.acc = b.acc = NULL;
        check(nm, &L, &a, &b);
      }
      SetThreadAffinityMask(GetCurrentThread(), (DWORD_PTR)1 << cpu);
      { /* T5: a batch of two images (the same one twice): each image's outputs == the 1-image run (batches of
           tiles then span the two images whenever the tiles per image are not a multiple of 2 x groups per pass) */
        const size_t HWC = (size_t)L.H * L.W * L.C, HW = (size_t)L.H * L.W, P = (size_t)L.OH * L.OW;
        const size_t RS = L.has_res ? (size_t)(L.OH >> L.rup) * (L.OW >> L.rup) * L.OC : 0;
        layer_t L2 = L;
        L2.U = (uint8_t *)amalloc(2 * HWC), L2.D = (float *)amalloc(2 * HW * 4);
        memcpy(L2.U, L.U, HWC), memcpy(L2.U + HWC, L.U, HWC);
        memcpy(L2.D, L.D, HW * 4), memcpy(L2.D + HW, L.D, HW * 4);
        if (RS) {
          L2.R = (float *)amalloc(2 * RS * 4);
          memcpy(L2.R, L.R, RS * 4), memcpy(L2.R + RS, L.R, RS * 4);
        }
        out_t b2;
        b2.y = (float *)amalloc(2 * P * L.OC * 4), b2.q = (uint8_t *)amalloc(2 * P * L.OC);
        b2.st = (float *)amalloc(2 * P * 4), b2.acc = NULL;
        memset(b2.y, 0xFF, 2 * P * L.OC * 4), memset(b2.q, 0xCD, 2 * P * L.OC), memset(b2.st, 0xFF, 2 * P * 4);
        q8w_conv_t w = {0};
        w.c = layer_conv(&L2, &b2);
        w.c.N = 2;
        w.wt = L.wt;
        q8w_conv(&w);
        for (int im = 0; im < 2; im++) {
          out_t a = w0, b = {b2.y + im * P * L.OC, b2.q + im * P * L.OC, b2.st + im * P, NULL};
          a.acc = NULL;
          char nm[96];
          snprintf(nm, sizeof nm, "T5 Winograd, batch of 2, image %d vs 1-image run", im);
          check(nm, &L, &a, &b);
        }
      }
      if (sp >= 0) {
        g_t = layer_conv(&L, &tmp);
        g_wt = L.wt;
        out_poison(&tmp, &L);
        run_q8w(&L, &tmp, 0, L.wt, g_specs[sp].w);
        out_t a = w0, b = tmp;
        a.acc = b.acc = NULL;
        check("T4 Winograd per-layer task vs shared task", &L, &a, &b);
        out_poison(&tmp, &L);
        g_t = layer_conv(&L, &tmp);
        run_prod(&L, &tmp, g_specs[sp].d);
        a = prod, b = tmp;
        check("T4 q8_conv per-layer task vs shared task", &L, &a, &b);
      }
    }
    if (!only_x && nT) {
      mt_timing(&L, &tmp, sp, Tl, nT, Al, nA, vars, nv, reps);
      SetThreadAffinityMask(GetCurrentThread(), (DWORD_PTR)1 << cpu);
    } else if (!only_x) {
      /* timing: 0 q8_conv shared, 1 q8_conv per-layer, 2 q8w shared, 3 q8w per-layer */
      const char *vn[4] = {"q8_conv (1-row grids), shared task", "q8_conv (1-row grids), per-layer task",
                           "Winograd (2-row grid), shared task", "Winograd (2-row grid), per-layer task"};
      const int nv = sp >= 0 ? 4 : 3;
      const int vlist[4] = {0, 2, 1, 3};
      double *tv[4];
      for (int v = 0; v < 4; v++) tv[v] = (double *)calloc((size_t)reps, sizeof(double));
      g_t = layer_conv(&L, &tmp);
      g_wt = L.wt;
      for (int rr = -1; rr < reps; rr++) /* rr = -1: warm-up (allocates the scratch slot) */
        for (int vi = 0; vi < 4; vi++) {
          const int v = vlist[vi];
          if (v == 1 && nv < 4) continue;
          if (v == 3 && nv < 4) continue;
          cold(&L);
          const double t0 = qpc_us();
          if (v == 0) run_prod(&L, &tmp, NULL);
          else if (v == 1) run_prod(&L, &tmp, g_specs[sp].d);
          else if (v == 2) run_q8w(&L, &tmp, 0, L.wt, NULL);
          else run_q8w(&L, &tmp, 0, L.wt, g_specs[sp].w);
          const double t1 = qpc_us();
          if (rr >= 0) tv[v][rr] = t1 - t0;
        }
      double mn[4] = {0}, md[4] = {0};
      printf("  timing (%d reps, CPU %d%s):\n", reps, cpu, g_fsz ? ", caches evicted before each run" : "");
      for (int v = 0; v < 4; v++) {
        if ((v == 1 || v == 3) && nv < 4) continue;
        qsort(tv[v], (size_t)reps, sizeof(double), cmpd);
        mn[v] = tv[v][0], md[v] = tv[v][reps / 2];
        printf("    %-42s min %9.1f us  median %9.1f us\n", vn[v], mn[v], md[v]);
      }
      printf("    speedup shared: min %.3f median %.3f", mn[0] / mn[2], md[0] / md[2]);
      if (nv == 4) printf("; per-layer: min %.3f median %.3f", mn[1] / mn[3], md[1] / md[3]);
      printf("\n");
      for (int v = 0; v < 4; v++) free(tv[v]);
    }
    fflush(stdout);
  }
  printf(g_fail ? "SOME CHECKS FAILED\n" : "all checks exact\n");
  return g_fail;
}
