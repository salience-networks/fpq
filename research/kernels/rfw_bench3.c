/* The engine's RFW bodies on the Phase B edge (n510 -> n514 shapes, 16 -> 16 @80, data from rfw_prep.py) through
 * the network's per-layer task paths, single thread, interleaved (round 13):
 *   sa_ / se_     Q8_SPEC_TASK (q8_conv_derive + q8_conv_body_x(spec = 1)): baseline and RFW layers,
 *   sr_ / sk_     the RFW body through q8_rfw_body / called directly,
 *   sq_           as Q8_RFW_TASK (q8_rfw_task_kxk): what the code generator emits for RFW layers,
 *   a_ / b_       the Phase B bench bodies (rfw_bench.c), and a 16 -> 16 pointwise producer (timing only).
 * Measured: the RFW producer through q8_conv_body_x took 104.2 us (its window flush's quantization loops left
 * generic, with spills) vs 91.9 us called directly; Q8_RFW_TASK plus the 2- / 4-slot flush stores: 90.5-91.0 us
 * (baseline 90.9); consumer 75.6-76.0 us (baseline 92.0). Checks every variant's windows and consumer outputs
 * against the bench's bit for bit.
 *   zig cc -O3 -march=native -std=gnu11 -fno-math-errno -fno-trapping-math -Wno-initializer-overrides
 *       -I research/qnative/runtime -I research/kernels research/kernels/rfw_bench3.c -o rfw_bench3.exe
 *   rfw_bench3.exe <rfw_data.bin> [reps] [cpu]
 */
#define main rfw_bench_main
#include "rfw_bench.c"
#undef main

static float rfw_btab[8][16] __attribute__((aligned(32)));

#define SPEC_TASK(name, ...)                                                                                         \
  __attribute__((noinline)) static void name(void) {                                                               \
    q8_conv_t s = {__VA_ARGS__};                                                                                     \
    q8_conv_derive(&s);                                                                                              \
    s.tpt = s.ntiles * s.N;                                                                                          \
    q8_conv_body_x(&s, 0, q8_conv_actflags(&s), 1);                                                                  \
  }
RFW_TASK(e_prod_t, q8_kxk_body2r(c, 0, c->ntiles, q8_conv_actflags(c), 0), F_PROD, .y_store = 0,
         .qo = (uint8_t *)(RA + OFF_W1Q), .qo_step = (float *)(RA + OFF_W1S), .rfw_out = 1, .rfw_wtpr = 14)
#define SPEC_RFW_TASK(name, ...)                                                                                     \
  __attribute__((noinline)) static void name(void) {                                                               \
    q8_conv_t s = {__VA_ARGS__};                                                                                     \
    q8_conv_derive(&s);                                                                                              \
    s.tpt = s.ntiles * s.N;                                                                                          \
    q8_rfw_body(&s, 0, q8_conv_actflags(&s));                                                                        \
  }
SPEC_RFW_TASK(sr_prod, F_PROD, .y_store = 0, .qo = (uint8_t *)(RA + OFF_W1Q), .qo_step = (float *)(RA + OFF_W1S),
              .rfw_out = 1, .rfw_wtpr = 14)
SPEC_RFW_TASK(sr_cons, F_CONS(OFF_OB, OFF_ZBQ, OFF_ZBS, OFF_W1Q, OFF_W1S), .rfw_in = 1, .rfw_bias = &rfw_btab[0][0])
#define SPEC_KXK_TASK(name, ...)                                                                                     \
  __attribute__((noinline)) static void name(void) {                                                               \
    q8_conv_t s = {__VA_ARGS__};                                                                                     \
    q8_conv_derive(&s);                                                                                              \
    s.tpt = s.ntiles * s.N;                                                                                          \
    const q8_conv_t *c = &s;                                                                                         \
    const long task = 0, t0 = task * c->tpt, t1 = PT2N_MIN(c->ntiles * c->N, t0 + c->tpt);                          \
    q8_kxk_body2r(c, t0, t1, q8_conv_actflags(c), c->r != NULL);                                                     \
  }
SPEC_KXK_TASK(sk_prod, F_PROD, .y_store = 0, .qo = (uint8_t *)(RA + OFF_W1Q), .qo_step = (float *)(RA + OFF_W1S),
              .rfw_out = 1, .rfw_wtpr = 14)
/* as the network's Q8_RFW_TASK(name, q8_rfw_task_kxk, ...) with one task */
#define RFW_KXK_TASK(name, ...)                                                                                      \
  __attribute__((noinline)) static void name(void) {                                                               \
    q8_conv_t s = {__VA_ARGS__};                                                                                     \
    q8_conv_derive(&s);                                                                                              \
    s.tpt = s.ntiles * s.N;                                                                                          \
    if (s.dbg & (1 << 20)) return;                                                                                   \
    q8_rfw_task_kxk(&s, 0, q8_conv_actflags(&s));                                                                    \
  }
RFW_KXK_TASK(sq_prod, F_PROD, .y_store = 0, .qo = (uint8_t *)(RA + OFF_W1Q), .qo_step = (float *)(RA + OFF_W1S),
             .rfw_out = 1, .rfw_wtpr = 14)
RFW_KXK_TASK(sq_cons, F_CONS(OFF_OB, OFF_ZBQ, OFF_ZBS, OFF_W1Q, OFF_W1S), .rfw_in = 1, .rfw_bias = &rfw_btab[0][0])
/* a pointwise 16 -> 16 @80 producer on the edge's input codes (timing only: the weights are the first 256 bytes of
 * the 3 x 3 blob), baseline (q8_pw_body2s via Q8_SPEC_TASK) vs window output (q8_rfw_task_pw), with and without the
 * fp32 output */
#define F_PW(QO, QS)                                                                                                \
  .N = 1, .IH = 80, .IW = 80, .IC = 16, .OH = 80, .OW = 80, .OC = 16, .KH = 1, .KW = 1, .SH = 1, .SW = 1, .PH = 0,  \
  .PW = 0, .res_pre = 0, .acc22 = 1, .qi_pix = 16, .qi_spix = 1, .qi_floor = -0.28f, .qi_nseg = 1, .seg_k0 = {0},  \
  .seg_k1 = {16}, .seg_slot = {0}, .act = PT2N_ACT_SILU, .x = (const float *)(RA + OFF_XF), .xn = 102400,         \
  .xh = 1280, .xw = 16, .y = (float *)(RA + OFF_Y1F), .yn = 102400, .yh = 1280, .yw = 16,                         \
  .w = (const int8_t *)(WBL + 1571968), .sw = (const float *)(WBL + 1574272), .cs = (const float *)(WBL + 1574400), \
  .b = (const float *)(WBL + 1574464), .qi = (const uint8_t *)(RA + OFF_XQ), .qi_step = (const float *)(RA + OFF_XS), \
  .qo = (uint8_t *)(RA + QO), .qo_step = (float *)(RA + QS), .qo_spix = 1, .qo_floor = -0.28f, .qo_pix = 16
#define RFW_PW_TASK(name, ...)                                                                                       \
  __attribute__((noinline)) static void name(void) {                                                               \
    q8_conv_t s = {__VA_ARGS__};                                                                                     \
    q8_conv_derive(&s);                                                                                              \
    s.tpt = s.N * s.OH;                                                                                              \
    if (s.dbg & (1 << 20)) return;                                                                                   \
    q8_rfw_task_pw(&s, 0, q8_conv_actflags(&s));                                                                     \
  }
SPEC_TASK(pa_pw1, F_PW(OFF_Y1Q, OFF_Y1S), .y_store = 1)
SPEC_TASK(pa_pw0, F_PW(OFF_Y1Q, OFF_Y1S), .y_store = 0)
RFW_PW_TASK(pr_pw1, F_PW(OFF_W1Q, OFF_W1S), .y_store = 1, .rfw_out = 1, .rfw_wtpr = 14)
RFW_PW_TASK(pr_pw0, F_PW(OFF_W1Q, OFF_W1S), .y_store = 0, .rfw_out = 1, .rfw_wtpr = 14)
SPEC_TASK(sa_prod, F_PROD, .y_store = 0)
SPEC_TASK(se_prod, F_PROD, .y_store = 0, .qo = (uint8_t *)(RA + OFF_W1Q), .qo_step = (float *)(RA + OFF_W1S),
          .rfw_out = 1, .rfw_wtpr = 14)
SPEC_TASK(sa_cons, F_CONS(OFF_OA, OFF_ZAQ, OFF_ZAS, OFF_Y1Q, OFF_Y1S))
SPEC_TASK(se_cons, F_CONS(OFF_OB, OFF_ZBQ, OFF_ZBS, OFF_W1Q, OFF_W1S), .rfw_in = 1, .rfw_bias = &rfw_btab[0][0])

int main(int argc, char **argv) {
  if (argc < 2) return fprintf(stderr, "usage: %s rfw_data.bin [reps] [cpu]\n", argv[0]), 1;
  const int reps = argc > 2 ? atoi(argv[2]) : 1000, cpu = argc > 3 ? atoi(argv[3]) : 12;
  SetThreadAffinityMask(GetCurrentThread(), 1ull << cpu);
  FILE *fd = fopen(argv[1], "rb");
  if (!fd) return fprintf(stderr, "cannot open %s\n", argv[1]), 1;
  int hdr[4];
  if (fread(hdr, 4, 4, fd) != 4 || hdr[1] != 80 || hdr[2] != 80 || hdr[3] != 16) return fprintf(stderr, "bad data\n"), 1;
  float *xs = (float *)malloc(sizeof(float) * 102400);
  if (fread(xs, sizeof(float), 102400L, fd) != 102400UL) return fprintf(stderr, "short data\n"), 1;
  fclose(fd);
  init_bpad();
  const float *bq = (const float *)(WBL + 1577024);
  for (int m = 0; m < 8; m++)
    for (int o = 0; o < 16; o++) rfw_btab[m][o] = m == 1 ? rfw_bpad[0][o] : m == 4 ? rfw_bpad[2][o] : bq[o];
  memcpy(RA + OFF_XF, xs, 409600);
  quant_input();
  static uint8_t wb[143360], zb[102400];
  static float sb[4480], ob[102400], zs[6400];
  b_prod_c();
  memcpy(wb, RA + OFF_W1Q, sizeof wb), memcpy(sb, RA + OFF_W1S, sizeof sb);
  b_cons_t();
  memcpy(ob, RA + OFF_OB, sizeof ob), memcpy(zb, RA + OFF_ZBQ, sizeof zb), memcpy(zs, RA + OFF_ZBS, sizeof zs);
  typedef void (*fn_t)(void);
  fn_t prods[3] = {se_prod, sk_prod, sq_prod}, conss[2] = {se_cons, sq_cons};
  for (int v = 0; v < 3; v++) {
    memset(RA + OFF_W1Q, 0xEE, sizeof wb), memset(RA + OFF_W1S, 0, sizeof sb);
    prods[v]();
    int wsame = 1;
    for (long w = 0; w < 80 * 14; w++) {
      const int t = (int)(w % 14), nslot = t == 13 ? 4 : 8;
      wsame &= !memcmp(wb + w * 128, RA + OFF_W1Q + w * 128, (size_t)nslot * 16) &&
               sb[w] == ((const float *)(RA + OFF_W1S))[w];
    }
    printf("producer variant %d windows == bench B: %s\n", v, wsame ? "yes" : "NO");
  }
  for (int v = 0; v < 2; v++) {
    memset(RA + OFF_OB, 0, sizeof ob), memset(RA + OFF_ZBQ, 0, sizeof zb), memset(RA + OFF_ZBS, 0, sizeof zs);
    conss[v]();
    const int csame = !memcmp(ob, RA + OFF_OB, sizeof ob) && !memcmp(zb, RA + OFF_ZBQ, sizeof zb) &&
                      !memcmp(zs, RA + OFF_ZBS, sizeof zs);
    printf("consumer variant %d == bench B consumer: %s\n", v, csame ? "yes" : "NO");
  }
  enum { NV = 11 };
  fn_t fns[NV] = {sa_prod, sq_prod, b_prod_t, a_prod_t, sa_cons, sq_cons, b_cons_t, pa_pw1, pr_pw1, pa_pw0, pr_pw0};
  const char *names[NV] = {"spec baseline producer", "RFW task producer", "bench B producer", "bench A producer",
                           "spec baseline consumer", "RFW task consumer", "bench B consumer",
                           "pw baseline, +fp32", "pw RFW task, +fp32", "pw baseline, codes only",
                           "pw RFW task, codes only"};
  const unsigned long long c0 = __rdtsc();
  LARGE_INTEGER qf, qa, qb;
  QueryPerformanceFrequency(&qf);
  QueryPerformanceCounter(&qa);
  do QueryPerformanceCounter(&qb); while ((double)(qb.QuadPart - qa.QuadPart) / qf.QuadPart < 0.05);
  const double tsc_ghz = (double)(__rdtsc() - c0) / ((double)(qb.QuadPart - qa.QuadPart) / qf.QuadPart) / 1e9;
  for (int w = 0; w < 30; w++)
    for (int v = 0; v < NV; v++) fns[v]();
  unsigned long long *cyc = (unsigned long long *)malloc(sizeof(unsigned long long) * NV * reps);
  for (int r = 0; r < reps; r++)
    for (int q = 0; q < NV; q++) {
      const int v = (r & 1) ? NV - 1 - q : q;
      const unsigned long long t0 = __rdtsc();
      fns[v]();
      cyc[(long)v * reps + r] = __rdtsc() - t0;
    }
  printf("%d interleaved repetitions on CPU %d (TSC %.3f GHz); microseconds\n", reps, cpu, tsc_ghz);
  for (int v = 0; v < NV; v++) {
    qsort(cyc + (long)v * reps, reps, sizeof(unsigned long long), cmp_u64);
    printf("  %-26s min %7.2f  median %7.2f\n", names[v], cyc[(long)v * reps] / tsc_ghz / 1e3,
           cyc[(long)v * reps + reps / 2] / tsc_ghz / 1e3);
  }
  return 0;
}
