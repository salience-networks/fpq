/* Fork-join cost of the qnative thread pool: time per pt2n_parallel region with empty tasks, and with a fixed
 * amount of work split into tasks (to see the per-region cost on top of the work).
 * Usage: pool_overhead <threads> <ntasks> <work_ns_total> [iters]
 * Pin the process (e.g. psutil cpu_affinity) and set PT2N_PIN=1 to pin workers, as the benches do. */
#include <stdio.h>
#include "pt2n_runtime.h"

typedef struct {
  long spin_per_task;
} ctx_t;

static volatile long g_sink;

static void task_fn(void *ctx, long t) {
  const ctx_t *c = (const ctx_t *)ctx;
  long s = 0;
  for (long i = 0; i < c->spin_per_task; i++) s += (i ^ t) * 3;
  if (s == 42) g_sink = s;
}

static double run_regions(int iters, long ntasks, ctx_t *c) {
  long long t0 = pt2n_now_ns();
  for (int i = 0; i < iters; i++) pt2n_parallel(task_fn, c, ntasks);
  return (double)(pt2n_now_ns() - t0) / iters;
}

int main(int argc, char **argv) {
  if (argc < 4) {
    fprintf(stderr, "usage: %s threads ntasks work_ns_total [iters]\n", argv[0]);
    return 1;
  }
  const int T = atoi(argv[1]);
  const long ntasks = atol(argv[2]);
  const double work_ns = atof(argv[3]);
  const int iters = argc > 4 ? atoi(argv[4]) : 20000;
  pt2n_pool_init(T, -1);
  /* calibrate the spin loop on one thread: ns per inner iteration */
  ctx_t cal = {.spin_per_task = 2000000};
  long long a = pt2n_now_ns();
  for (int r = 0; r < 5; r++) task_fn(&cal, r);
  const double ns_per_it = (double)(pt2n_now_ns() - a) / (5.0 * cal.spin_per_task);
  ctx_t c = {.spin_per_task = (long)(work_ns / ntasks / ns_per_it)};
  /* serial reference for the same work */
  long long s0 = pt2n_now_ns();
  for (int i = 0; i < 200; i++)
    for (long t = 0; t < ntasks; t++) task_fn(&c, t);
  const double serial = (double)(pt2n_now_ns() - s0) / 200;
  run_regions(iters / 10 + 1, ntasks, &c); /* warm */
  double best = 1e30, sum = 0;
  for (int rep = 0; rep < 5; rep++) {
    const double v = run_regions(iters, ntasks, &c);
    sum += v;
    if (v < best) best = v;
  }
  printf("T=%d ntasks=%ld work=%.0f ns (serial %.0f ns, %.3f ns/it): region %.2f us best, %.2f us mean; "
         "ideal %.2f us; overhead %.2f us\n",
         pt2n_pool.nthreads, ntasks, work_ns, serial, ns_per_it, best / 1e3, sum / 5 / 1e3, serial / T / 1e3,
         (best - serial / T) / 1e3);
  pt2n_pool_shutdown();
  return 0;
}
