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
  int stat; /* 1: static home ranges (pt2n_run_static) */
#ifdef PT2N_REGION_TRACE
  int trace_r; /* region index in pt2n_tr, or -1 */
  char pad[24];
#else
  char pad[28];
#endif
} pt2n_job_t;

#ifdef PT2N_REGION_TRACE
/* Region trace (diagnostics only): for every pt2n_parallel call of a run, the caller's publish and join times and,
 * per thread, when it saw the job, its first task start, last task end, busy time, task count and CPU number.
 * Times are TSC ticks. Read with pt2n_trace_get after pt2n_trace_reset + one run. */
#define PT2N_TR_MAXR 1024
#define PT2N_TR_MAXT 32
typedef struct {
  uint64_t seen, first, last, busy;
  long cnt;
  int cpu;
  int pad;
} pt2n_tr_thr_t;
typedef struct {
  uint64_t pub, join;
  long ntasks;
  int nthr;
  int pad;
  const char *label; /* node name set by the op before its region (pt2n_tr_label), or NULL */
  pt2n_tr_thr_t th[PT2N_TR_MAXT];
} pt2n_tr_reg_t;
static pt2n_tr_reg_t pt2n_tr[PT2N_TR_MAXR];
static int pt2n_tr_n;
static const char *pt2n_tr_label; /* consumed by the next pt2n_parallel */
static inline int pt2n_tr_cpu(void) {
#if defined(_WIN32)
  return (int)GetCurrentProcessorNumber();
#else
  return -1;
#endif
}
#endif

/* Static scheduling (PT2N_SCHED_STATIC, default on): thread i first runs its home range of tasks
 * [i n / T, (i + 1) n / T) front to back, then steals from the back of the other ranges. Consecutive layers split
 * the image into the same proportional bands, so a thread mostly reads rows that it produced itself (its own L2)
 * instead of rows another core produced; the claims are uncontended and `done` is updated once per thread.
 * A slot holds gen << 32 | front << 16 | back; the caller writes every slot before publishing the job, and a claim
 * succeeds only while the slot's gen is the job's gen, so a late worker of an older job can never take a task. */
typedef struct {
  _Alignas(64) _Atomic uint64_t w;
} pt2n_slot_t;
#ifndef PT2N_SCHED_STATIC
#define PT2N_SCHED_STATIC 1
#endif
/* PT2N_DONE_LINES (static jobs): each thread reports gen << 32 | tasks-run in its own cache line instead of adding to
 * the shared `done` counter; the caller waits until the counts reported for this gen sum to ntasks. A thread that ran
 * no task does not report. A late report of an older gen is ignored (its gen differs). */
#ifndef PT2N_DONE_LINES
#define PT2N_DONE_LINES 1
#endif

typedef struct {
  _Alignas(64) _Atomic uint64_t state; /* gen << 32 | next task */
  _Alignas(64) pt2n_job_t job[2];
  pt2n_slot_t slot[PT2N_MAX_THREADS];
  pt2n_slot_t fin[PT2N_MAX_THREADS];
  _Alignas(64) _Atomic int nsleep;
  _Atomic int stop;
  int nthreads;
  int nfast; /* logical CPUs of the fastest core type in the process affinity (pt2n_fast_cpus) */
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

static inline long pt2n_slot_claim(pt2n_pool_t *p, long s, uint32_t g, int front) {
  _Atomic uint64_t *w = &p->slot[s].w;
  uint64_t v = atomic_load_explicit(w, memory_order_acquire);
  for (;;) {
    if ((uint32_t)(v >> 32) != g) return -1;
    const long f = (long)((v >> 16) & 0xFFFF), b = (long)(v & 0xFFFF);
    if (f >= b) return -1;
    const uint64_t nv = front ? v + (1ull << 16) : v - 1;
    if (atomic_compare_exchange_weak_explicit(w, &v, nv, memory_order_acq_rel, memory_order_acquire))
      return front ? f : b - 1;
  }
}

/* Hybrid CPUs (PT2N_HYBRID, opt-in): a thread on an efficiency core (lowest EfficiencyClass when there are two) gets
 * a home band of PT2N_E_WEIGHT / 4 of a performance core's (by the core type it last ran on), leaves the last
 * PT2N_E_KEEP tasks of its band to the other threads, and steals one task at a time, only from bands with at least
 * PT2N_E_STEAL_MIN tasks left: the last tasks of a job then run on the faster cores. The caller (thread 0) never
 * leaves a task, so every task runs. Which thread runs a task never changes a result. */
#ifndef PT2N_HYBRID
#define PT2N_HYBRID 0
#endif
#ifndef PT2N_E_KEEP
#define PT2N_E_KEEP 1
#endif
#ifndef PT2N_E_STEAL_MIN
#define PT2N_E_STEAL_MIN 3
#endif
#ifndef PT2N_E_WEIGHT
#define PT2N_E_WEIGHT 4
#endif
#if PT2N_HYBRID
static uint64_t pt2n_ecore_mask;                   /* group-0 logical CPUs on efficiency cores */
static _Atomic int pt2n_thr_eco[PT2N_MAX_THREADS]; /* core type each thread last ran a job on (1 = efficiency) */
static inline int pt2n_on_ecore(void) {
#if defined(_WIN32)
  const unsigned c = GetCurrentProcessorNumber();
  return c < 64 && ((pt2n_ecore_mask >> c) & 1);
#else
  return 0;
#endif
}
static void pt2n_detect_ecores(void) {
#if defined(_WIN32)
  DWORD len = 0;
  GetLogicalProcessorInformationEx(RelationProcessorCore, NULL, &len);
  char *buf = len ? (char *)malloc(len) : NULL;
  if (!buf) return;
  if (GetLogicalProcessorInformationEx(RelationProcessorCore, (PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX)buf, &len)) {
    int maxc = 0;
    for (DWORD off = 0; off < len;) {
      const PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX e = (PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX)(buf + off);
      if (e->Processor.EfficiencyClass > maxc) maxc = e->Processor.EfficiencyClass;
      off += e->Size;
    }
    uint64_t m = 0;
    for (DWORD off = 0; off < len;) {
      const PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX e = (PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX)(buf + off);
      if (e->Processor.EfficiencyClass < maxc && e->Processor.GroupMask[0].Group == 0)
        m |= (uint64_t)e->Processor.GroupMask[0].Mask;
      off += e->Size;
    }
    pt2n_ecore_mask = m;
  }
  free(buf);
#endif
}
/* front claim that leaves `keep` tasks in the band */
static inline long pt2n_slot_claim_keep(pt2n_pool_t *p, long s, uint32_t g, long keep) {
  _Atomic uint64_t *w = &p->slot[s].w;
  uint64_t v = atomic_load_explicit(w, memory_order_acquire);
  for (;;) {
    if ((uint32_t)(v >> 32) != g) return -1;
    const long f = (long)((v >> 16) & 0xFFFF), b = (long)(v & 0xFFFF);
    if (b - f <= keep) return -1;
    if (atomic_compare_exchange_weak_explicit(w, &v, v + (1ull << 16), memory_order_acq_rel, memory_order_acquire))
      return f;
  }
}
#endif

static void pt2n_run_static(pt2n_pool_t *p, uint32_t g, pt2n_job_t *j, long tid) {
  const long T = p->nthreads;
  pt2n_task_fn fn = j->fn;
  void *ctx = j->ctx;
  long cnt = 0, t;
#if PT2N_HYBRID
  const int eco = pt2n_on_ecore();
  if (tid < PT2N_MAX_THREADS) atomic_store_explicit(&pt2n_thr_eco[tid], eco, memory_order_relaxed);
  const long keep = eco && tid != 0 ? PT2N_E_KEEP : 0, smin = eco && tid != 0 ? PT2N_E_STEAL_MIN : 1;
#endif
#ifdef PT2N_REGION_TRACE
  const int tr_r = j->trace_r;
  uint64_t tr_seen = __rdtsc(), tr_first = 0, tr_last = 0, tr_busy = 0;
#define PT2N_TR_RUN(tt)                                                                                                \
  do {                                                                                                                 \
    const uint64_t a_ = __rdtsc();                                                                                     \
    if (!tr_first) tr_first = a_;                                                                                      \
    fn(ctx, tt);                                                                                                       \
    const uint64_t b_ = __rdtsc();                                                                                     \
    tr_busy += b_ - a_, tr_last = b_;                                                                                  \
  } while (0)
#else
#define PT2N_TR_RUN(tt) fn(ctx, tt)
#endif
#if PT2N_HYBRID
  if (tid < T)
    while ((t = pt2n_slot_claim_keep(p, tid, g, keep)) >= 0) { PT2N_TR_RUN(t); cnt++; }
  for (;;) {
    long best = -1, most = smin - 1;
    for (long k = 1; k < T; k++) {
      const long s = tid + k < T ? tid + k : tid + k - T;
      const uint64_t w = atomic_load_explicit(&p->slot[s].w, memory_order_relaxed);
      const long rem = (long)(w & 0xFFFF) - (long)((w >> 16) & 0xFFFF);
      if ((uint32_t)(w >> 32) == g && rem > most) most = rem, best = s;
    }
    if (best < 0) break;
    if (smin > 1) { /* efficiency core: one task, then look again */
      if ((t = pt2n_slot_claim(p, best, g, 0)) >= 0) { PT2N_TR_RUN(t); cnt++; }
    } else
      while ((t = pt2n_slot_claim(p, best, g, 0)) >= 0) { PT2N_TR_RUN(t); cnt++; }
  }
#else
  if (tid < T)
    while ((t = pt2n_slot_claim(p, tid, g, 1)) >= 0) { PT2N_TR_RUN(t); cnt++; }
  /* steal: read every other slot with independent loads (the misses overlap), then take from the back of the one
   * with the most work left; repeat until no slot of this gen has work */
  for (;;) {
    long best = -1, most = 0;
    for (long k = 1; k < T; k++) {
      const long s = tid + k < T ? tid + k : tid + k - T;
      const uint64_t w = atomic_load_explicit(&p->slot[s].w, memory_order_relaxed);
      const long rem = (long)(w & 0xFFFF) - (long)((w >> 16) & 0xFFFF);
      if ((uint32_t)(w >> 32) == g && rem > most) most = rem, best = s;
    }
    if (best < 0) break;
    while ((t = pt2n_slot_claim(p, best, g, 0)) >= 0) { PT2N_TR_RUN(t); cnt++; }
  }
#endif
#undef PT2N_TR_RUN
#ifdef PT2N_REGION_TRACE
  if (tr_r >= 0 && tid < PT2N_TR_MAXT) { /* written before the completion report, so the caller sees it */
    pt2n_tr_thr_t *e = &pt2n_tr[tr_r].th[tid];
    e->seen = tr_seen, e->first = tr_first, e->last = tr_last, e->busy = tr_busy, e->cnt = cnt, e->cpu = pt2n_tr_cpu();
  }
#endif
  if (cnt) {
    if (PT2N_DONE_LINES)
      atomic_store_explicit(&p->fin[tid].w, ((uint64_t)g << 32) | (uint64_t)cnt, memory_order_release);
    else
      atomic_fetch_add_explicit(&j->done, cnt, memory_order_release);
  }
}

static void pt2n_run_job(pt2n_pool_t *p, uint32_t g, long tid) {
  pt2n_job_t *j = &p->job[g & 1];
  if (j->stat) {
    pt2n_run_static(p, g, j, tid);
    return;
  }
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

static void pt2n_worker_loop(long tid) {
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
      pt2n_run_job(p, g, tid);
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
  pt2n_worker_loop((long)(intptr_t)arg);
  return 0;
}
#else
static void *pt2n_worker_main(void *arg) {
  pt2n_worker_loop((long)(intptr_t)arg);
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

/* logical CPUs of the fastest core type (highest EfficiencyClass) among those the process may run on; on a CPU with
 * one core type, all of them. 0 if unknown. The int8 planners give every thread an equal share only when the threads
 * fit on these (q8_kernels.h, Q8_TBAL): on 8 P + 16 E cores equal shares gained 0.75% at 8 threads and lost at 24. */
static int pt2n_fast_cpus(void) {
#if defined(_WIN32)
  DWORD_PTR pm = 0, sm = 0;
  if (!GetProcessAffinityMask(GetCurrentProcess(), &pm, &sm)) return 0;
  DWORD len = 0;
  GetLogicalProcessorInformationEx(RelationProcessorCore, NULL, &len);
  char *buf = len ? (char *)malloc(len) : NULL;
  if (!buf) return 0;
  int n = 0;
  if (GetLogicalProcessorInformationEx(RelationProcessorCore, (PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX)buf, &len)) {
    int maxc = -1;
    for (DWORD off = 0; off < len;) {
      const PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX e = (PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX)(buf + off);
      if (e->Processor.GroupMask[0].Group == 0 && (e->Processor.GroupMask[0].Mask & pm) &&
          (int)e->Processor.EfficiencyClass > maxc)
        maxc = e->Processor.EfficiencyClass;
      off += e->Size;
    }
    for (DWORD off = 0; off < len;) {
      const PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX e = (PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX)(buf + off);
      if (e->Processor.GroupMask[0].Group == 0 && (int)e->Processor.EfficiencyClass == maxc)
        n += __builtin_popcountll((unsigned long long)(e->Processor.GroupMask[0].Mask & pm));
      off += e->Size;
    }
  }
  free(buf);
  return n;
#else
  return 0;
#endif
}

static int pt2n_pool_init(int nthreads, long long spin_us) {
  pt2n_pool_t *p = &pt2n_pool;
  pt2n_pool_shutdown();
  if (nthreads <= 0) nthreads = pt2n_hw_threads();
  if (nthreads > PT2N_MAX_THREADS) nthreads = PT2N_MAX_THREADS;
  p->spin_ns = (spin_us < 0 ? 2000 : spin_us) * 1000LL;
  p->nfast = pt2n_fast_cpus();
  if (p->nfast <= 0) p->nfast = PT2N_MAX_THREADS; /* unknown: treat the threads as equal */
#if defined(_WIN32)
  InitializeSRWLock(&p->lock);
  InitializeConditionVariable(&p->cv);
#else
  pthread_mutex_init(&p->lock, NULL);
  pthread_cond_init(&p->cv, NULL);
#endif
  atomic_store(&p->stop, 0);
  atomic_store(&p->nsleep, 0);
#if PT2N_HYBRID
  pt2n_detect_ecores();
  for (int i = 0; i < PT2N_MAX_THREADS; i++) atomic_store(&pt2n_thr_eco[i], 0);
#endif
  p->nthreads = 1;
  for (int i = 0; i < nthreads - 1; i++) {
#if defined(_WIN32)
    p->th[i] = CreateThread(NULL, 8u << 20, pt2n_worker_main, (LPVOID)(intptr_t)(i + 1), 0, NULL);
    if (!p->th[i]) break;
    {
      const char *pin = getenv("PT2N_PIN");
      DWORD_PTR pm = 0, sm = 0;
      if (pin && pin[0] == '1' && GetProcessAffinityMask(GetCurrentProcess(), &pm, &sm)) {
        int seen = 0;
        for (int b = 0; b < (int)(8 * sizeof(DWORD_PTR)); b++)
          if ((pm >> b) & 1) {
            if (seen == i + 1) {
              SetThreadAffinityMask(p->th[i], (DWORD_PTR)1 << b);
              break;
            }
            seen++;
          }
      }
    }
#else
    pthread_attr_t attr;
    pthread_attr_init(&attr);
    pthread_attr_setstacksize(&attr, 8u << 20);
    int rc = pthread_create(&p->th[i], &attr, pt2n_worker_main, (void *)(intptr_t)(i + 1));
    pthread_attr_destroy(&attr);
    if (rc) break;
#endif
    p->nthreads++;
  }
  return p->nthreads;
}

#ifdef PT2N_REGION_TRACE
static int pt2n_tr_next = -1; /* region index of the job being published */
#define PT2N_PAR_NAME pt2n_parallel_core
#else
#define PT2N_PAR_NAME pt2n_parallel
#endif

/* Run fn(ctx, 0..ntasks-1) on the pool; the calling thread participates. */
static void PT2N_PAR_NAME(pt2n_task_fn fn, void *ctx, long ntasks) {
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
  j->stat = PT2N_SCHED_STATIC && ntasks <= 0xFFFF;
#ifdef PT2N_REGION_TRACE
  j->trace_r = pt2n_tr_next;
#endif
  atomic_store_explicit(&j->done, 0, memory_order_relaxed);
  if (j->stat) {
    const long T = p->nthreads;
#if PT2N_HYBRID && PT2N_E_WEIGHT != 4
    /* home bands in proportion to core speed: weight 4 per performance core, PT2N_E_WEIGHT per efficiency core */
    unsigned char wt[PT2N_MAX_THREADS]; /* one snapshot: the flags change under us */
    long wsum = 0, acc = 0;
    for (long i = 0; i < T; i++)
      wt[i] = atomic_load_explicit(&pt2n_thr_eco[i], memory_order_relaxed) ? PT2N_E_WEIGHT : 4, wsum += wt[i];
    for (long i = 0; i < T; i++) {
      const uint64_t lo = (uint64_t)(acc * ntasks / wsum);
      acc += wt[i];
      const uint64_t hi = (uint64_t)(acc * ntasks / wsum);
      atomic_store_explicit(&p->slot[i].w, ((uint64_t)g << 32) | (lo << 16) | hi, memory_order_relaxed);
    }
#else
    for (long i = 0; i < T; i++) {
#ifdef PT2N_SCHED_ROTATE /* experiment: a different band per thread on every job (keeps the cheap claims, no locality) */
      const long bi = (i + (long)(g % (uint32_t)T)) % T;
#else
      const long bi = i;
#endif
      const uint64_t lo = (uint64_t)(bi * ntasks / T), hi = (uint64_t)((bi + 1) * ntasks / T);
      atomic_store_explicit(&p->slot[i].w, ((uint64_t)g << 32) | (lo << 16) | hi, memory_order_relaxed);
    }
#endif
  }
  atomic_store_explicit(&p->state, (uint64_t)g << 32, memory_order_seq_cst);
  if (atomic_load_explicit(&p->nsleep, memory_order_seq_cst) > 0) {
    pt2n_pool_lock(p);
    pt2n_pool_wake(p);
    pt2n_pool_unlock(p);
  }
  if (j->stat) {
    pt2n_run_static(p, g, j, 0);
    if (PT2N_DONE_LINES) {
      const long T = p->nthreads;
      for (;;) {
        long sum = 0;
        for (long i = 0; i < T; i++) {
          const uint64_t f = atomic_load_explicit(&p->fin[i].w, memory_order_acquire);
          if ((uint32_t)(f >> 32) == g) sum += (long)(uint32_t)f;
        }
        if (sum >= ntasks) return;
        _mm_pause();
      }
    }
  } else {
    long t;
    while ((t = pt2n_claim(p, g, ntasks)) >= 0) {
      fn(ctx, t);
      atomic_fetch_add_explicit(&j->done, 1, memory_order_release);
    }
  }
  while (atomic_load_explicit(&j->done, memory_order_acquire) < ntasks) _mm_pause();
}
#undef PT2N_PAR_NAME

#ifdef PT2N_REGION_TRACE
static void pt2n_parallel(pt2n_task_fn fn, void *ctx, long ntasks) {
  if (ntasks <= 0) return;
  const int r = pt2n_tr_n < PT2N_TR_MAXR ? pt2n_tr_n++ : -1;
  if (r >= 0) {
    memset(&pt2n_tr[r], 0, sizeof pt2n_tr[r]);
    pt2n_tr[r].ntasks = ntasks;
    pt2n_tr[r].nthr = pt2n_pool.nthreads;
    pt2n_tr[r].label = pt2n_tr_label;
    pt2n_tr[r].pub = __rdtsc();
  }
  if ((ntasks == 1 || pt2n_pool.nthreads <= 1) && r >= 0) { /* serial: the caller is thread 0 */
    pt2n_tr_thr_t *e = &pt2n_tr[r].th[0];
    e->seen = e->first = __rdtsc();
    for (long t = 0; t < ntasks; t++) fn(ctx, t);
    e->last = __rdtsc();
    e->busy = e->last - e->first, e->cnt = ntasks, e->cpu = pt2n_tr_cpu();
  } else {
    pt2n_tr_next = r;
    pt2n_parallel_core(fn, ctx, ntasks);
    pt2n_tr_next = -1;
  }
  if (r >= 0) pt2n_tr[r].join = __rdtsc();
}

PT2N_API void pt2n_trace_reset(void) { pt2n_tr_n = 0, pt2n_tr_label = NULL; }

PT2N_API const char *pt2n_trace_label(int r) {
  return r >= 0 && r < pt2n_tr_n && pt2n_tr[r].label ? pt2n_tr[r].label : "";
}

PT2N_API double pt2n_trace_tsc_hz(void) {
  const long long a = pt2n_now_ns();
  const uint64_t ta = __rdtsc();
  while (pt2n_now_ns() - a < 50000000LL) _mm_pause();
  const long long b = pt2n_now_ns();
  const uint64_t tb = __rdtsc();
  return (double)(tb - ta) * 1e9 / (double)(b - a);
}

/* out: per region 4 + 6 * PT2N_TR_MAXT doubles: pub, join, ntasks, nthr, then per thread seen, first, last, busy,
 * cnt, cpu (times in TSC ticks relative to the first region's pub; 0 where a thread did not record).
 * Returns the number of regions written. */
PT2N_API int pt2n_trace_get(double *out, int maxr) {
  const int n = pt2n_tr_n < maxr ? pt2n_tr_n : maxr;
  if (n <= 0) return 0;
  const uint64_t base = pt2n_tr[0].pub;
  for (int r = 0; r < n; r++) {
    const pt2n_tr_reg_t *g = &pt2n_tr[r];
    double *o = out + (size_t)r * (4 + 6 * PT2N_TR_MAXT);
    o[0] = (double)(int64_t)(g->pub - base), o[1] = (double)(int64_t)(g->join - base);
    o[2] = (double)g->ntasks, o[3] = (double)g->nthr;
    for (int i = 0; i < PT2N_TR_MAXT; i++) {
      const pt2n_tr_thr_t *e = &g->th[i];
      double *q = o + 4 + 6 * i;
      q[0] = e->seen ? (double)(int64_t)(e->seen - base) : -1;
      q[1] = e->first ? (double)(int64_t)(e->first - base) : -1;
      q[2] = e->last ? (double)(int64_t)(e->last - base) : -1;
      q[3] = (double)e->busy, q[4] = (double)e->cnt, q[5] = e->seen ? (double)e->cpu : -1;
    }
  }
  return n;
}
#endif

#ifndef PT2N_NTASKS_SCALE /* multiplies the per-thread task cap of pt2n_ntasks (elementwise, depthwise, pooling, ...) */
#define PT2N_NTASKS_SCALE 4 /* round 14 (multi-thread runs only); 1 = round 13 */
#endif
static inline long pt2n_ntasks(long work_items, long min_per_task, long per_thread) {
  long T = pt2n_pool.nthreads;
  long n = PT2N_CDIV(work_items, PT2N_MAX(1, min_per_task));
  long cap = T * per_thread * (T > 1 ? PT2N_NTASKS_SCALE : 1); /* one thread: as many tasks as before */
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
/* exact (erf) GELU, x * Phi(x) = x (1 + erf(x / sqrt 2)) / 2 (model-family study: ConvNeXt's nn.GELU()).
 * h = erfc(z) / 2 with z = |x| / sqrt 2 by the Chebyshev-fitted erfc of Numerical Recipes (erfcc: fractional
 * error < 1.2e-7 for all z >= 0), t = 1 / (1 + z / 2); then GELU = x (1 - h) for x >= 0 and x h for x < 0, so both
 * tails keep their relative accuracy (no 1 - erf cancellation for x < 0). exp's argument is clamped by pt2n_exp_ps
 * (|x| > ~13: h = 0 to fp32 precision, GELU = x or a tiny negative value). */
PT2N_INLINE __m256 pt2n_gelu_ps(__m256 x) {
  const __m256 z = _mm256_mul_ps(_mm256_andnot_ps(_mm256_set1_ps(-0.0f), x), _mm256_set1_ps(0.70710678118654752f));
  const __m256 t = _mm256_div_ps(_mm256_set1_ps(1.0f), _mm256_fmadd_ps(z, _mm256_set1_ps(0.5f), _mm256_set1_ps(1.0f)));
  __m256 p = _mm256_fmadd_ps(t, _mm256_set1_ps(0.17087277f), _mm256_set1_ps(-0.82215223f));
  p = _mm256_fmadd_ps(p, t, _mm256_set1_ps(1.48851587f));
  p = _mm256_fmadd_ps(p, t, _mm256_set1_ps(-1.13520398f));
  p = _mm256_fmadd_ps(p, t, _mm256_set1_ps(0.27886807f));
  p = _mm256_fmadd_ps(p, t, _mm256_set1_ps(-0.18628806f));
  p = _mm256_fmadd_ps(p, t, _mm256_set1_ps(0.09678418f));
  p = _mm256_fmadd_ps(p, t, _mm256_set1_ps(0.37409196f));
  p = _mm256_fmadd_ps(p, t, _mm256_set1_ps(1.00002368f));
  p = _mm256_fmadd_ps(p, t, _mm256_set1_ps(-1.26551223f));
  const __m256 h = _mm256_mul_ps(_mm256_mul_ps(t, _mm256_set1_ps(0.5f)),
                                 pt2n_exp_ps(_mm256_fnmadd_ps(z, z, p))); /* erfc(z) / 2 */
  const __m256 neg = _mm256_cmp_ps(x, _mm256_setzero_ps(), _CMP_LT_OQ);
  return _mm256_mul_ps(x, _mm256_blendv_ps(_mm256_sub_ps(_mm256_set1_ps(1.0f), h), h, neg));
}

/* Detection-head sigmoid after the class max (codegen: reduce_max with sig, passes.commute_sigmoid_head).
 * out[r * os] = max_c s(x[r * rs + c]) over c < L, with s = pt2n_sigmoid_ps (the conv-epilogue sigmoid), computed as
 * s(z*) with z* = max_c x_c. Bit-identical for finite x: the only inversions of this fp32 sigmoid (x < x' with
 * s(x) > s(x')) are x = pred(x') with x' in [2^-5, 2^-2), exhaustively over all finite inputs
 * (research/kernels/sig_inv.c), so s(pred(z*)) is needed only when z* lies there and pred(z*) occurs in the row
 * (proofs/Proofs/Head.lean: sup_image_inversions). */
static void pt2n_sigmax_rows(const float *x, long nr, long rs, long L, float *out, long os) {
  _Alignas(32) float zb[8], sb[8];
  for (long r0 = 0; r0 < nr; r0 += 8) {
    const int m = (int)PT2N_MIN(8, nr - r0);
    for (int i = 0; i < 8; i++) {
      if (i >= m) {
        zb[i] = 0.0f;
        continue;
      }
      const float *xr = x + (r0 + i) * rs;
      long k;
      float z;
      if (L >= 8) {
        __m256 mv = _mm256_loadu_ps(xr);
        for (k = 8; k + 8 <= L; k += 8) mv = _mm256_max_ps(_mm256_loadu_ps(xr + k), mv);
        __m128 h = _mm_max_ps(_mm256_castps256_ps128(mv), _mm256_extractf128_ps(mv, 1));
        h = _mm_max_ps(h, _mm_movehl_ps(h, h));
        h = _mm_max_ss(h, _mm_movehdup_ps(h));
        z = _mm_cvtss_f32(h);
      } else {
        z = xr[0];
        k = 1;
      }
      for (; k < L; k++) z = xr[k] > z ? xr[k] : z;
      zb[i] = z;
    }
    _mm256_store_ps(sb, pt2n_sigmoid_ps(_mm256_load_ps(zb)));
    for (int i = 0; i < m; i++) {
      const float z = zb[i];
      float sv = sb[i];
      if (z >= 0x1p-5f && z < 0x1p-2f) { /* the only inversion range: does pred(z*) occur in the row? */
        uint32_t u;
        memcpy(&u, &z, 4);
        u -= 1;
        float zp;
        memcpy(&zp, &u, 4);
        const float *xr = x + (r0 + i) * rs;
        int hit = 0;
        for (long k = 0; k < L; k++) hit |= xr[k] == zp;
        if (hit) {
          _Alignas(32) float t[8];
          _mm256_store_ps(t, pt2n_sigmoid_ps(_mm256_set1_ps(zp)));
          if (t[0] > sv) sv = t[0];
        }
      }
      out[(r0 + i) * os] = sv;
    }
  }
}

/* y[i] = pt2n_sigmoid_ps(x[i]) for n contiguous floats; the tail goes through a padded vector, so every value is
 * computed by the same instructions as in the conv epilogue */
static void pt2n_sigmoid_span(const float *x, float *y, long n) {
  long i = 0;
  for (; i + 8 <= n; i += 8) _mm256_storeu_ps(y + i, pt2n_sigmoid_ps(_mm256_loadu_ps(x + i)));
  if (i < n) {
    _Alignas(32) float t[8] = {0};
    for (long k = i; k < n; k++) t[k - i] = x[k];
    _mm256_store_ps(t, pt2n_sigmoid_ps(_mm256_load_ps(t)));
    for (long k = i; k < n; k++) y[k] = t[k - i];
  }
}
PT2N_INLINE float pt2n_sigmoid_ps1(float x) { return _mm256_cvtss_f32(pt2n_sigmoid_ps(_mm256_set1_ps(x))); }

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
  PT2N_ACT_GELU = 7, /* exact (erf) GELU: model-family study */
  PT2N_NACT = 8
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
  case PT2N_ACT_GELU:
    return pt2n_gelu_ps(v);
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
  static void PREFIX##_gelu(void *ctx, long task) { BODY((const CTYPE *)ctx, task, PT2N_ACT_GELU); }                  \
  static const pt2n_task_fn PREFIX##_by_act[PT2N_NACT] = {PREFIX##_none,  PREFIX##_relu,   PREFIX##_silu,           \
                                                          PREFIX##_sigm,  PREFIX##_relu6,  PREFIX##_hswish,         \
                                                          PREFIX##_hsigm, PREFIX##_gelu};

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
#include "q8_kernels.h"

#endif /* PT2N_RUNTIME_H */
