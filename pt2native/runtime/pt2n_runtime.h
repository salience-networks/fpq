/* pt2native runtime: thread pool + AVX2/FMA kernels used by generated model code.
 *
 * Everything is header-only and static so that each generated model is a single self-contained
 * translation unit (one DLL/.so/.obj, no runtime dependencies besides the OS thread API).
 */
#ifndef PT2N_RUNTIME_H
#define PT2N_RUNTIME_H

#include <immintrin.h>
#include <math.h>
#include <stdatomic.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#define PT2N_API __declspec(dllexport)
#else
#include <pthread.h>
#include <time.h>
#include <unistd.h>
#define PT2N_API __attribute__((visibility("default")))
#endif

#define PT2N_INLINE static inline __attribute__((always_inline))
#define PT2N_NOINLINE static __attribute__((noinline))
#define PT2N_MIN(a, b) ((a) < (b) ? (a) : (b))
#define PT2N_MAX(a, b) ((a) > (b) ? (a) : (b))
#define PT2N_CDIV(a, b) (((a) + (b)-1) / (b))

#ifndef PT2N_ZERO_LEN
#define PT2N_ZERO_LEN 4096
#endif
static const float pt2n_zeros[PT2N_ZERO_LEN] __attribute__((aligned(64)));

/* ============================================================================ thread pool */
typedef void (*pt2n_task_fn)(void *ctx, long task);
#define PT2N_MAX_THREADS 256

typedef struct {
  pt2n_task_fn fn;
  void *ctx;
  long ntasks;
  _Atomic long done;
  char pad[32];
} pt2n_job_t;

typedef struct {
  _Alignas(64) _Atomic uint64_t state; /* gen << 32 | next task */
  _Alignas(64) pt2n_job_t job[2];
  _Alignas(64) _Atomic int nsleep;
  _Atomic int stop;
  int nthreads;
  uint32_t gen;
  long long spin_ns;
#if defined(_WIN32)
  HANDLE th[PT2N_MAX_THREADS];
  SRWLOCK lock;
  CONDITION_VARIABLE cv;
#else
  pthread_t th[PT2N_MAX_THREADS];
  pthread_mutex_t lock;
  pthread_cond_t cv;
#endif
} pt2n_pool_t;

static pt2n_pool_t pt2n_pool = {.nthreads = 1};

static long long pt2n_now_ns(void) {
#if defined(_WIN32)
  static LARGE_INTEGER freq;
  LARGE_INTEGER c;
  if (!freq.QuadPart) QueryPerformanceFrequency(&freq);
  QueryPerformanceCounter(&c);
  return (long long)((double)c.QuadPart * 1e9 / (double)freq.QuadPart);
#else
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (long long)ts.tv_sec * 1000000000LL + ts.tv_nsec;
#endif
}

static inline long pt2n_claim(pt2n_pool_t *p, uint32_t gen, long n) {
  uint64_t s = atomic_load_explicit(&p->state, memory_order_acquire);
  for (;;) {
    if ((uint32_t)(s >> 32) != gen) return -1;
    long t = (long)(uint32_t)s;
    if (t >= n) return -1;
    if (atomic_compare_exchange_weak_explicit(&p->state, &s, s + 1, memory_order_acq_rel, memory_order_acquire))
      return t;
  }
}

static void pt2n_run_job(pt2n_pool_t *p, uint32_t g) {
  pt2n_job_t *j = &p->job[g & 1];
  pt2n_task_fn fn = j->fn;
  void *ctx = j->ctx;
  long n = j->ntasks;
  long t;
  while ((t = pt2n_claim(p, g, n)) >= 0) {
    fn(ctx, t);
    atomic_fetch_add_explicit(&j->done, 1, memory_order_release);
  }
}

static void pt2n_pool_lock(pt2n_pool_t *p) {
#if defined(_WIN32)
  AcquireSRWLockExclusive(&p->lock);
#else
  pthread_mutex_lock(&p->lock);
#endif
}
static void pt2n_pool_unlock(pt2n_pool_t *p) {
#if defined(_WIN32)
  ReleaseSRWLockExclusive(&p->lock);
#else
  pthread_mutex_unlock(&p->lock);
#endif
}
static void pt2n_pool_wait(pt2n_pool_t *p) {
#if defined(_WIN32)
  SleepConditionVariableSRW(&p->cv, &p->lock, INFINITE, 0);
#else
  pthread_cond_wait(&p->cv, &p->lock);
#endif
}
static void pt2n_pool_wake(pt2n_pool_t *p) {
#if defined(_WIN32)
  WakeAllConditionVariable(&p->cv);
#else
  pthread_cond_broadcast(&p->cv);
#endif
}

/* Flush-to-zero + denormals-are-zero: subnormal operands/results otherwise cost microcode assists
 * (tens to hundreds of cycles each). Only values below 1.2e-38 are affected. */
#define PT2N_MXCSR_FTZ_DAZ 0x8040u

static void pt2n_worker_loop(void) {
  pt2n_pool_t *p = &pt2n_pool;
  _mm_setcsr(_mm_getcsr() | PT2N_MXCSR_FTZ_DAZ);
  uint32_t seen = (uint32_t)(atomic_load(&p->state) >> 32);
  long long idle_since = pt2n_now_ns();
  unsigned spins = 0;
  for (;;) {
    uint64_t s = atomic_load_explicit(&p->state, memory_order_acquire);
    uint32_t g = (uint32_t)(s >> 32);
    if (g != seen) {
      seen = g;
      pt2n_run_job(p, g);
      idle_since = pt2n_now_ns();
      spins = 0;
      continue;
    }
    if (atomic_load_explicit(&p->stop, memory_order_relaxed)) break;
    _mm_pause();
    if ((++spins & 255) != 0) continue;
    if (pt2n_now_ns() - idle_since < p->spin_ns) continue;
    pt2n_pool_lock(p);
    atomic_fetch_add(&p->nsleep, 1);
    while ((uint32_t)(atomic_load(&p->state) >> 32) == seen && !atomic_load(&p->stop)) pt2n_pool_wait(p);
    atomic_fetch_sub(&p->nsleep, 1);
    pt2n_pool_unlock(p);
    idle_since = pt2n_now_ns();
    spins = 0;
  }
}

#if defined(_WIN32)
static DWORD WINAPI pt2n_worker_main(LPVOID arg) {
  (void)arg;
  pt2n_worker_loop();
  return 0;
}
#else
static void *pt2n_worker_main(void *arg) {
  (void)arg;
  pt2n_worker_loop();
  return NULL;
}
#endif

static void pt2n_pool_shutdown(void) {
  pt2n_pool_t *p = &pt2n_pool;
  if (p->nthreads <= 1) return;
  atomic_store(&p->stop, 1);
  pt2n_pool_lock(p);
  pt2n_pool_wake(p);
  pt2n_pool_unlock(p);
  for (int i = 0; i < p->nthreads - 1; i++) {
#if defined(_WIN32)
    WaitForSingleObject(p->th[i], INFINITE);
    CloseHandle(p->th[i]);
#else
    pthread_join(p->th[i], NULL);
#endif
  }
  p->nthreads = 1;
  atomic_store(&p->stop, 0);
}

static int pt2n_hw_threads(void) {
#if defined(_WIN32)
  SYSTEM_INFO si;
  GetSystemInfo(&si);
  return (int)si.dwNumberOfProcessors;
#else
  long n = sysconf(_SC_NPROCESSORS_ONLN);
  return n > 0 ? (int)n : 1;
#endif
}

static int pt2n_pool_init(int nthreads, long long spin_us) {
  pt2n_pool_t *p = &pt2n_pool;
  pt2n_pool_shutdown();
  if (nthreads <= 0) nthreads = pt2n_hw_threads();
  if (nthreads > PT2N_MAX_THREADS) nthreads = PT2N_MAX_THREADS;
  p->spin_ns = (spin_us < 0 ? 2000 : spin_us) * 1000LL;
#if defined(_WIN32)
  InitializeSRWLock(&p->lock);
  InitializeConditionVariable(&p->cv);
#else
  pthread_mutex_init(&p->lock, NULL);
  pthread_cond_init(&p->cv, NULL);
#endif
  atomic_store(&p->stop, 0);
  atomic_store(&p->nsleep, 0);
  p->nthreads = 1;
  for (int i = 0; i < nthreads - 1; i++) {
#if defined(_WIN32)
    p->th[i] = CreateThread(NULL, 8u << 20, pt2n_worker_main, NULL, 0, NULL);
    if (!p->th[i]) break;
#else
    pthread_attr_t attr;
    pthread_attr_init(&attr);
    pthread_attr_setstacksize(&attr, 8u << 20);
    int rc = pthread_create(&p->th[i], &attr, pt2n_worker_main, NULL);
    pthread_attr_destroy(&attr);
    if (rc) break;
#endif
    p->nthreads++;
  }
  return p->nthreads;
}

/* Run fn(ctx, 0..ntasks-1) on the pool; the calling thread participates. */
static void pt2n_parallel(pt2n_task_fn fn, void *ctx, long ntasks) {
  pt2n_pool_t *p = &pt2n_pool;
  if (ntasks <= 0) return;
  if (ntasks == 1 || p->nthreads <= 1) {
    for (long t = 0; t < ntasks; t++) fn(ctx, t);
    return;
  }
  uint32_t g = ++p->gen;
  pt2n_job_t *j = &p->job[g & 1];
  j->fn = fn;
  j->ctx = ctx;
  j->ntasks = ntasks;
  atomic_store_explicit(&j->done, 0, memory_order_relaxed);
  atomic_store_explicit(&p->state, (uint64_t)g << 32, memory_order_seq_cst);
  if (atomic_load_explicit(&p->nsleep, memory_order_seq_cst) > 0) {
    pt2n_pool_lock(p);
    pt2n_pool_wake(p);
    pt2n_pool_unlock(p);
  }
  long t;
  while ((t = pt2n_claim(p, g, ntasks)) >= 0) {
    fn(ctx, t);
    atomic_fetch_add_explicit(&j->done, 1, memory_order_release);
  }
  while (atomic_load_explicit(&j->done, memory_order_acquire) < ntasks) _mm_pause();
}

static inline long pt2n_ntasks(long work_items, long min_per_task, long per_thread) {
  long T = pt2n_pool.nthreads;
  long n = PT2N_CDIV(work_items, PT2N_MAX(1, min_per_task));
  long cap = T * per_thread;
  if (n > cap) n = cap;
  if (n > work_items) n = work_items;
  return n < 1 ? 1 : n;
}

/* ============================================================================ vector math */
PT2N_INLINE __m256 pt2n_exp_ps(__m256 x) {
  /* Cephes expf: max rel error ~2 ulp over the clamped range */
  x = _mm256_min_ps(_mm256_max_ps(x, _mm256_set1_ps(-87.3365478515625f)), _mm256_set1_ps(88.3762626647949f));
  __m256 fx = _mm256_fmadd_ps(x, _mm256_set1_ps(1.44269504088896341f), _mm256_set1_ps(0.5f));
  fx = _mm256_floor_ps(fx);
  x = _mm256_fnmadd_ps(fx, _mm256_set1_ps(0.693359375f), x);
  x = _mm256_fnmadd_ps(fx, _mm256_set1_ps(-2.12194440e-4f), x);
  __m256 y = _mm256_set1_ps(1.9875691500E-4f);
  y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(1.3981999507E-3f));
  y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(8.3334519073E-3f));
  y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(4.1665795894E-2f));
  y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(1.6666665459E-1f));
  y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(5.0000001201E-1f));
  __m256 xx = _mm256_mul_ps(x, x);
  y = _mm256_fmadd_ps(y, xx, _mm256_add_ps(x, _mm256_set1_ps(1.0f)));
  __m256i e = _mm256_add_epi32(_mm256_cvttps_epi32(fx), _mm256_set1_epi32(127));
  e = _mm256_slli_epi32(e, 23);
  return _mm256_mul_ps(y, _mm256_castsi256_ps(e));
}
/* 1/d via rcpps + one Newton-Raphson step (~1-2 ulp, no divider-port pressure).
 * d is always in [1, 1 + e^88]; rcpps flushes 1/d to 0 for d > 2^126, which is the right limit here. */
PT2N_INLINE __m256 pt2n_rcp_nr_ps(__m256 d) {
  const __m256 r = _mm256_rcp_ps(d);
  return _mm256_mul_ps(r, _mm256_fnmadd_ps(d, r, _mm256_set1_ps(2.0f)));
}
/* sigmoid(x) = 1 / (1 + exp(-x)), ~18 uops:
 *   exp(-x): magic-number rounding (n = round(-x*log2e) lands in the mantissa, 2^n by one shift), two-constant
 *   Cody-Waite reduction, degree-5 minimax polynomial; reciprocal via rcpps + one Newton-Raphson FMA step.
 * x is clamped to [-87, 87] so 2^n stays a normal float; max rel. error ~3e-7 over the range. */
PT2N_INLINE __m256 pt2n_sigmoid_ps(__m256 x) {
  const __m256 magic = _mm256_set1_ps(12583039.0f); /* 1.5*2^23 + 127 */
  const __m256 xc = _mm256_min_ps(_mm256_max_ps(x, _mm256_set1_ps(-87.0f)), _mm256_set1_ps(87.0f));
  const __m256 t = _mm256_fnmadd_ps(xc, _mm256_set1_ps(1.44269504088896341f), magic);
  const __m256 n = _mm256_sub_ps(t, magic);
  __m256 r = _mm256_fnmsub_ps(n, _mm256_set1_ps(0.693359375f), xc); /* -x - n*ln2_hi */
  r = _mm256_fnmadd_ps(n, _mm256_set1_ps(-2.12194440e-4f), r);
  const __m256 s = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_castps_si256(t), 23));
  __m256 p = _mm256_fmadd_ps(_mm256_set1_ps(0x1.0F9F9Cp-7f), r, _mm256_set1_ps(0x1.573A1Ap-5f));
  p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0x1.555A80p-3f));
  p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0x1.FFFDC6p-2f));
  p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0x1.FFFFF6p-1f));
  const __m256 e = _mm256_fmadd_ps(_mm256_mul_ps(r, s), p, s); /* exp(-x) */
  const __m256 one = _mm256_set1_ps(1.0f);
  const __m256 d = _mm256_add_ps(e, one);
  const __m256 v = _mm256_rcp_ps(d);
  return _mm256_fmadd_ps(_mm256_fnmadd_ps(v, d, one), v, v);
}
PT2N_INLINE __m256 pt2n_silu_ps(__m256 x) { return _mm256_mul_ps(x, pt2n_sigmoid_ps(x)); }

/* scalar twins (auto-vectorisable, same algorithm) */
PT2N_INLINE float pt2n_expf1(float x) {
  x = fminf(fmaxf(x, -87.3365478515625f), 88.3762626647949f);
  float fx = floorf(x * 1.44269504088896341f + 0.5f);
  x = x - fx * 0.693359375f;
  x = x - fx * -2.12194440e-4f;
  float y = 1.9875691500E-4f;
  y = y * x + 1.3981999507E-3f;
  y = y * x + 8.3334519073E-3f;
  y = y * x + 4.1665795894E-2f;
  y = y * x + 1.6666665459E-1f;
  y = y * x + 5.0000001201E-1f;
  y = y * (x * x) + (x + 1.0f);
  union {
    int32_t i;
    float f;
  } u;
  u.i = ((int32_t)fx + 127) << 23;
  return y * u.f;
}
PT2N_INLINE float pt2n_sigmoid1(float x) { return 1.0f / (1.0f + pt2n_expf1(-x)); }
PT2N_INLINE float pt2n_silu1(float x) { return x / (1.0f + pt2n_expf1(-x)); }
PT2N_INLINE float pt2n_relu1(float x) { return x > 0.0f ? x : 0.0f; }
PT2N_INLINE float pt2n_hardswish1(float x) { return x * fminf(fmaxf(x + 3.0f, 0.0f), 6.0f) * (1.0f / 6.0f); }
PT2N_INLINE float pt2n_gelu1(float x) { return 0.5f * x * (1.0f + erff(x * 0.70710678118654752f)); }
PT2N_INLINE int64_t pt2n_floordiv_i64(int64_t a, int64_t b) {
  int64_t q = a / b;
  return (q * b != a && ((a < 0) != (b < 0))) ? q - 1 : q;
}
PT2N_INLINE int64_t pt2n_mod_i64(int64_t a, int64_t b) {
  int64_t r = a % b;
  return (r != 0 && ((r < 0) != (b < 0))) ? r + b : r;
}
PT2N_INLINE float pt2n_fmod_floor(float a, float b) { return a - floorf(a / b) * b; }

enum {
  PT2N_ACT_NONE = 0,
  PT2N_ACT_RELU = 1,
  PT2N_ACT_SILU = 2,
  PT2N_ACT_SIGMOID = 3,
  PT2N_ACT_RELU6 = 4,
  PT2N_ACT_HARDSWISH = 5,
  PT2N_ACT_HARDSIGMOID = 6,
  PT2N_NACT = 7
};

PT2N_INLINE float pt2n_relu61(float x) { return fminf(fmaxf(x, 0.0f), 6.0f); }
PT2N_INLINE float pt2n_hardsigmoid1(float x) { return fminf(fmaxf(x * (1.0f / 6.0f) + 0.5f, 0.0f), 1.0f); }

PT2N_INLINE __m256 pt2n_hardsigmoid_ps(__m256 v) {
  const __m256 h = _mm256_fmadd_ps(v, _mm256_set1_ps(1.0f / 6.0f), _mm256_set1_ps(0.5f));
  return _mm256_min_ps(_mm256_max_ps(h, _mm256_setzero_ps()), _mm256_set1_ps(1.0f));
}

PT2N_INLINE __m256 pt2n_act_ps(__m256 v, int act) {
  switch (act) {
  case PT2N_ACT_RELU:
    return _mm256_max_ps(v, _mm256_setzero_ps());
  case PT2N_ACT_SILU:
    return pt2n_silu_ps(v);
  case PT2N_ACT_SIGMOID:
    return pt2n_sigmoid_ps(v);
  case PT2N_ACT_RELU6:
    return _mm256_min_ps(_mm256_max_ps(v, _mm256_setzero_ps()), _mm256_set1_ps(6.0f));
  case PT2N_ACT_HARDSWISH: /* x * relu6(x + 3) / 6, matching torch's operation order */
    return _mm256_mul_ps(
        _mm256_mul_ps(v, _mm256_min_ps(_mm256_max_ps(_mm256_add_ps(v, _mm256_set1_ps(3.0f)), _mm256_setzero_ps()),
                                       _mm256_set1_ps(6.0f))),
        _mm256_set1_ps(1.0f / 6.0f));
  case PT2N_ACT_HARDSIGMOID:
    return pt2n_hardsigmoid_ps(v);
  default:
    return v;
  }
}

/* One task function per activation (so `act` is a compile-time constant inside each), plus a table. */
#define PT2N_ACT_TASKS(PREFIX, BODY, CTYPE)                                                                           \
  static void PREFIX##_none(void *ctx, long task) { BODY((const CTYPE *)ctx, task, PT2N_ACT_NONE); }                  \
  static void PREFIX##_relu(void *ctx, long task) { BODY((const CTYPE *)ctx, task, PT2N_ACT_RELU); }                  \
  static void PREFIX##_silu(void *ctx, long task) { BODY((const CTYPE *)ctx, task, PT2N_ACT_SILU); }                  \
  static void PREFIX##_sigm(void *ctx, long task) { BODY((const CTYPE *)ctx, task, PT2N_ACT_SIGMOID); }               \
  static void PREFIX##_relu6(void *ctx, long task) { BODY((const CTYPE *)ctx, task, PT2N_ACT_RELU6); }                \
  static void PREFIX##_hswish(void *ctx, long task) { BODY((const CTYPE *)ctx, task, PT2N_ACT_HARDSWISH); }           \
  static void PREFIX##_hsigm(void *ctx, long task) { BODY((const CTYPE *)ctx, task, PT2N_ACT_HARDSIGMOID); }          \
  static const pt2n_task_fn PREFIX##_by_act[PT2N_NACT] = {PREFIX##_none,  PREFIX##_relu,   PREFIX##_silu,           \
                                                          PREFIX##_sigm,  PREFIX##_relu6,  PREFIX##_hswish,         \
                                                          PREFIX##_hsigm};

static const int32_t pt2n_mask_tab[16] = {-1, -1, -1, -1, -1, -1, -1, -1, 0, 0, 0, 0, 0, 0, 0, 0};
PT2N_INLINE __m256i pt2n_mask(int n) { /* first n lanes on, 0 <= n <= 8 */
  return _mm256_loadu_si256((const __m256i *)(pt2n_mask_tab + 8 - n));
}
PT2N_INLINE void pt2n_store16(float *p, __m256 v0, __m256 v1, int nr) {
  if (nr >= 16) {
    _mm256_storeu_ps(p, v0);
    _mm256_storeu_ps(p + 8, v1);
  } else if (nr > 8) {
    _mm256_storeu_ps(p, v0);
    _mm256_maskstore_ps(p + 8, pt2n_mask(nr - 8), v1);
  } else {
    _mm256_maskstore_ps(p, pt2n_mask(nr), v0);
  }
}
PT2N_INLINE void pt2n_load16(const float *p, __m256 *v0, __m256 *v1, int nr) {
  if (nr >= 16) {
    *v0 = _mm256_loadu_ps(p);
    *v1 = _mm256_loadu_ps(p + 8);
  } else if (nr > 8) {
    *v0 = _mm256_loadu_ps(p);
    *v1 = _mm256_maskload_ps(p + 8, pt2n_mask(nr - 8));
  } else {
    *v0 = _mm256_maskload_ps(p, pt2n_mask(nr));
    *v1 = _mm256_setzero_ps();
  }
}

#include "pt2n_kernels.h"

#endif /* PT2N_RUNTIME_H */
