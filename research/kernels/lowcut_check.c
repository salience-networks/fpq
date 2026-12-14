/* Exhaustive check of pt2n_sigmoid_lowcut (pt2n_kernels.h): for each test threshold tau, every finite float z below
 * zlo = pt2n_sigmoid_lowcut(tau) has key(pt2n_sigmoid_ps(z)) < key(tau), and (finite zlo) sigmoid(zlo) >= tau.
 * Independent of the monotonicity argument: one walk over all finite floats in increasing order keeps the running
 * maximum key of the sigmoid, checked at each zlo.   lowcut_check.exe [extra tau ...] */
#include "pt2n_runtime.h"
#include "pt2n_kernels.h"

#include <stdio.h>

#define NT_MAX 1024

typedef struct {
  float tau, zlo;
  uint32_t kz; /* key of zlo; checked before processing that key */
} tc_t;

static int cmp_tc(const void *a, const void *b) {
  const uint32_t x = ((const tc_t *)a)->kz, y = ((const tc_t *)b)->kz;
  return x < y ? -1 : x > y;
}

int main(int argc, char **argv) {
  static tc_t t[NT_MAX];
  int n = 0;
  /* log-spaced thresholds over the sigmoid's whole range, the sigmoid of every 1/16 logit in [-90, 2], and extras */
  for (int i = 0; i <= 600; i++) t[n++].tau = powf(10.0f, -38.5f + 38.4f * (float)i / 600.0f);
  for (int i = 0; i <= 64 * 23 / 4 && n < NT_MAX - 64; i += 4) t[n++].tau = pt2n_sigmoid_ps1(-90.0f + (float)i / 16.0f);
  t[n++].tau = pt2n_sigmoid_ps1(-0x1.fffffep127f);
  t[n++].tau = pt2n_sigmoid_ps1(-87.0f);
  t[n++].tau = pt2n_sigmoid_ps1(0x1p-5f);
  t[n++].tau = pt2n_sigmoid_ps1(nextafterf(0x1p-5f, 0.0f));
  t[n++].tau = 0.5f;
  t[n++].tau = 0.9f;
  for (int a = 1; a < argc && n < NT_MAX; a++) t[n++].tau = strtof(argv[a], NULL);
  int nfin = 0;
  for (int i = 0; i < n; i++) {
    t[i].zlo = pt2n_sigmoid_lowcut(t[i].tau);
    t[i].kz = isinf(t[i].zlo) ? 0u : pt2n_fkey(t[i].zlo);
    nfin += !isinf(t[i].zlo);
  }
  qsort(t, (size_t)n, sizeof(tc_t), cmp_tc);
  int bad = 0, ci = 0;
  while (ci < n && t[ci].kz == 0u) ci++; /* -inf: no cut, nothing to check */
  const uint32_t k0 = pt2n_fkey(-0x1.fffffep127f), k1 = pt2n_fkey(0x1.fffffep127f);
  uint32_t run = 0; /* running max key of sigmoid over all keys < k */
  for (uint64_t k = k0; k <= k1; k += 8) {
    const uint32_t kb = (uint32_t)k;
    _Alignas(32) float z[8], s[8];
    for (int j = 0; j < 8; j++) z[j] = pt2n_fkey_inv(kb + (uint32_t)j > k1 ? k1 : kb + (uint32_t)j);
    _mm256_store_ps(s, pt2n_sigmoid_ps(_mm256_load_ps(z)));
    for (int j = 0; j < 8 && kb + (uint64_t)j <= k1; j++) {
      const uint32_t kk = kb + (uint32_t)j;
      while (ci < n && t[ci].kz == kk) {
        if (run >= pt2n_fkey(t[ci].tau)) {
          if (bad < 10) printf("FAIL tau %.9g zlo %.9g: a smaller input reaches tau\n", t[ci].tau, t[ci].zlo);
          bad++;
        }
        if (pt2n_fkey(s[j]) < pt2n_fkey(t[ci].tau)) {
          if (bad < 10) printf("FAIL tau %.9g zlo %.9g: sigmoid(zlo) %.9g < tau\n", t[ci].tau, t[ci].zlo, s[j]);
          bad++;
        }
        ci++;
      }
      const uint32_t ks = pt2n_fkey(s[j]);
      if (ks > run) run = ks;
    }
  }
  if (ci != n) printf("FAIL: %d cut-offs not reached\n", n - ci), bad++;
  printf("%d thresholds (%d with a finite cut-off), all finite floats walked: %s\n", n, nfin, bad ? "FAIL" : "PASS");
  return bad != 0;
}
