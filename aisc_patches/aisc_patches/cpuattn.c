// CPU attention of decode rows over the host copy of a request's FP8 (e4m3fn) KV blocks.
// Build: gcc -O3 -mavx2 -mfma -shared -fPIC -pthread -o libcpuattn.so cpuattn.c -lm
//
// A block is one KV-cache block of one layer exactly as it lies in the GPU cache: pages of PT tokens, every token
// with D bytes of K followed by D bytes of V per KV head; the position of (page, head, token) is given by three
// strides, so both FlashInfer layouts (HND, NHD) work. A request is a list of block pointers (its context from
// position 0, full pages except possibly at the end) and nt query rows of HQ = H * G heads. For every query row and
// head the kernel returns softmax(q K^T * scale) V over these tokens and log2 of the sum of the exponentials, so the
// caller can merge the result with attention over the rest of the context (FlashInfer's convention).
#define _GNU_SOURCE
#include <immintrin.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define D 256
#define NV (D / 8)
#define T 16
#define MAXQ 16
#define MAXH 8

typedef struct {
  const uint8_t *const *blocks; // nblocks pointers
  int nblocks;
  int ntok;       // tokens to attend to (<= nblocks * tokens per block)
  const float *q; // [nt][HQ][D]
  float *out;     // [nt][HQ][D]
  float *lse;     // [nt][HQ], log2
} ca_req;

typedef struct {
  float m[MAXQ], s[MAXQ];
  float o[MAXQ][D] __attribute__((aligned(32)));
  int used;
} __attribute__((aligned(64))) st_t;

static struct {
  int H, G, PT, PPB, hnd, nth;
  long sp, sh, st; // strides in bytes: page, head, token
} C;

static inline __m256 dec8(const uint8_t *p) { // 8 x e4m3fn -> float
  __m256i x = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)p));
  __m256i m = _mm256_and_si256(x, _mm256_set1_epi32(7));
  __m256i e = _mm256_and_si256(_mm256_srli_epi32(x, 3), _mm256_set1_epi32(15));
  __m256i s = _mm256_slli_epi32(_mm256_srli_epi32(x, 7), 31);
  __m256i nrm = _mm256_or_si256(_mm256_slli_epi32(_mm256_add_epi32(e, _mm256_set1_epi32(120)), 23), _mm256_slli_epi32(m, 20));
  __m256 sub = _mm256_mul_ps(_mm256_cvtepi32_ps(m), _mm256_set1_ps(1.0f / 512));
  __m256 isz = _mm256_castsi256_ps(_mm256_cmpeq_epi32(e, _mm256_setzero_si256()));
  __m256 v = _mm256_blendv_ps(_mm256_castsi256_ps(nrm), sub, isz);
  return _mm256_or_ps(v, _mm256_castsi256_ps(s));
}

static inline __m256 exp8(__m256 x) { // exp for x <= 0
  x = _mm256_max_ps(x, _mm256_set1_ps(-87.0f));
  __m256 fx = _mm256_round_ps(_mm256_mul_ps(x, _mm256_set1_ps(1.44269504088896341f)), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
  x = _mm256_fnmadd_ps(fx, _mm256_set1_ps(0.693359375f), x);
  x = _mm256_fnmadd_ps(fx, _mm256_set1_ps(-2.12194440e-4f), x);
  __m256 z = _mm256_mul_ps(x, x);
  __m256 y = _mm256_set1_ps(1.9875691500E-4f);
  y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(1.3981999507E-3f));
  y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(8.3334519073E-3f));
  y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(4.1665795894E-2f));
  y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(1.6666665459E-1f));
  y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(5.0000001201E-1f));
  y = _mm256_fmadd_ps(y, z, _mm256_add_ps(x, _mm256_set1_ps(1.0f)));
  __m256i n = _mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(fx), _mm256_set1_epi32(127)), 23);
  return _mm256_mul_ps(y, _mm256_castsi256_ps(n));
}

// tn <= T tokens of one KV head: token n has K at p + n * ts and V right after it
static inline __attribute__((always_inline)) void tile_impl(const uint8_t *p, long ts, int tn, const float *Q, const int nq, float scale, st_t *s) {
  float sc[MAXQ][T] __attribute__((aligned(32)));
  float pb[T][MAXQ][8] __attribute__((aligned(32)));
  for (int n = 0; n < tn; n++) {
    const uint8_t *k = p + n * ts;
    __m256 acc[MAXQ];
    for (int i = 0; i < nq; i++) acc[i] = _mm256_setzero_ps();
    for (int j = 0; j < NV; j++) {
      __m256 v = dec8(k + 8 * j);
      for (int i = 0; i < nq; i++) acc[i] = _mm256_fmadd_ps(v, _mm256_load_ps(Q + i * D + 8 * j), acc[i]);
    }
    for (int i = 0; i < nq; i++) {
      __m128 r = _mm_add_ps(_mm256_castps256_ps128(acc[i]), _mm256_extractf128_ps(acc[i], 1));
      r = _mm_hadd_ps(r, r);
      r = _mm_hadd_ps(r, r);
      sc[i][n] = _mm_cvtss_f32(r) * scale;
    }
  }
  for (int i = 0; i < nq; i++) {
    float mx = s->m[i];
    for (int n = 0; n < tn; n++)
      if (sc[i][n] > mx) mx = sc[i][n];
    if (mx > s->m[i]) {
      float r = expf(s->m[i] - mx); // 0 on first use (m = -inf)
      s->s[i] *= r;
      __m256 rv = _mm256_set1_ps(r);
      for (int j = 0; j < NV; j++) _mm256_store_ps(s->o[i] + 8 * j, _mm256_mul_ps(_mm256_load_ps(s->o[i] + 8 * j), rv));
      s->m[i] = mx;
    }
    for (int n = tn; n < T; n++) sc[i][n] = mx;
    float tmp[T] __attribute__((aligned(32)));
    __m256 mv = _mm256_set1_ps(mx);
    for (int n = 0; n < T; n += 8) _mm256_store_ps(tmp + n, exp8(_mm256_sub_ps(_mm256_load_ps(sc[i] + n), mv)));
    for (int n = 0; n < tn; n++) {
      s->s[i] += tmp[n];
      _mm256_store_ps(pb[n][i], _mm256_set1_ps(tmp[n]));
    }
  }
  for (int j = 0; j < NV; j++) {
    __m256 acc[MAXQ];
    for (int i = 0; i < nq; i++) acc[i] = _mm256_load_ps(s->o[i] + 8 * j);
    for (int n = 0; n < tn; n++) {
      __m256 v = dec8(p + n * ts + D + 8 * j);
      for (int i = 0; i < nq; i++) acc[i] = _mm256_fmadd_ps(v, _mm256_load_ps(pb[n][i]), acc[i]);
    }
    for (int i = 0; i < nq; i++) _mm256_store_ps(s->o[i] + 8 * j, acc[i]);
  }
}
#define SPEC(N) \
  static __attribute__((noinline)) void tile##N(const uint8_t *p, long ts, int tn, const float *Q, float scale, st_t *s) { tile_impl(p, ts, tn, Q, N, scale, s); }
SPEC(4) SPEC(8) SPEC(12) SPEC(16)
static __attribute__((noinline)) void tile_any(const uint8_t *p, long ts, int tn, const float *Q, int nq, float scale, st_t *s) { tile_impl(p, ts, tn, Q, nq, scale, s); }
static inline void tile(const uint8_t *p, long ts, int tn, const float *Q, int nq, float scale, st_t *s) {
  switch (nq) {
    case 4: tile4(p, ts, tn, Q, scale, s); break;
    case 8: tile8(p, ts, tn, Q, scale, s); break;
    case 12: tile12(p, ts, tn, Q, scale, s); break;
    case 16: tile16(p, ts, tn, Q, scale, s); break;
    default: tile_any(p, ts, tn, Q, nq, scale, s);
  }
}

// ---- one call -------------------------------------------------------------------------------------------------
typedef struct { int req, b0, b1; } job_t;
static struct {
  const ca_req *reqs;
  int nreq, nq, njobs;
  float scale;
  job_t *jobs;
  const float *qh; // [nreq][H][nq][D]
  st_t *st;        // [nth][nreq][H]
  atomic_int next;
} R;

static void work(int tid) {
  const int H = C.H, nq = R.nq, bt = C.PT * C.PPB;
  for (;;) {
    int j = atomic_fetch_add(&R.next, 1);
    if (j >= R.njobs) return;
    const job_t *jb = &R.jobs[j]; // pages [b0, b1) of the request, counted over its blocks
    const ca_req *rq = &R.reqs[jb->req];
    st_t *st = R.st + ((size_t)tid * R.nreq + jb->req) * H;
    const float *qh = R.qh + (size_t)jb->req * H * nq * D;
    if (!st[0].used)
      for (int h = 0; h < H; h++) {
        st[h].used = 1;
        for (int i = 0; i < nq; i++) { st[h].m[i] = -INFINITY; st[h].s[i] = 0; memset(st[h].o[i], 0, sizeof(st[h].o[i])); }
      }
    for (int gp = jb->b0; gp < jb->b1; gp++) {
      int b = gp / C.PPB, pg = gp % C.PPB;
      int left = rq->ntok - (b * bt + pg * C.PT);
      if (left <= 0) break;
      int pn = left < C.PT ? left : C.PT;
      const uint8_t *pp = rq->blocks[b] + pg * C.sp;
      if (C.hnd) {
        for (int h = 0; h < H; h++)
          for (int t0 = 0; t0 < pn; t0 += T)
            tile(pp + h * C.sh + t0 * C.st, C.st, pn - t0 < T ? pn - t0 : T, qh + (size_t)h * nq * D, nq, R.scale, &st[h]);
      } else {
        for (int t0 = 0; t0 < pn; t0 += T)
          for (int h = 0; h < H; h++)
            tile(pp + h * C.sh + t0 * C.st, C.st, pn - t0 < T ? pn - t0 : T, qh + (size_t)h * nq * D, nq, R.scale, &st[h]);
      }
    }
  }
}

// ---- thread pool ----------------------------------------------------------------------------------------------
static pthread_t *TH;
static pthread_mutex_t MU = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t CV_START = PTHREAD_COND_INITIALIZER, CV_DONE = PTHREAD_COND_INITIALIZER;
static int GEN = 0, ACTIVE = 0;
static atomic_int GEN_A;
static long SPIN = 0;
void ca_set_spin(long iters) { SPIN = iters; }

static void *thread_main(void *arg) {
  int tid = (int)(intptr_t)arg, mygen = 0;
  for (;;) {
    // the next layer's call comes a few ms after this one: spin for a while before sleeping
    for (long i = 0; i < SPIN && atomic_load_explicit(&GEN_A, memory_order_relaxed) == mygen; i++) _mm_pause();
    pthread_mutex_lock(&MU);
    while (GEN == mygen) pthread_cond_wait(&CV_START, &MU);
    mygen = GEN;
    pthread_mutex_unlock(&MU);
    work(tid);
    pthread_mutex_lock(&MU);
    if (--ACTIVE == 0) pthread_cond_signal(&CV_DONE);
    pthread_mutex_unlock(&MU);
  }
  return 0;
}

// kv heads, query heads per kv head, tokens per page, pages per block, strides (bytes), threads. 0 on success.
int ca_init(int H, int G, int PT, int PPB, long sp, long sh, long st, int nth) {
  if (!__builtin_cpu_supports("avx2") || !__builtin_cpu_supports("fma")) return -1;
  if (H > MAXH || H < 1 || G < 1 || nth < 1 || TH) return -2;
  C.H = H; C.G = G; C.PT = PT; C.PPB = PPB; C.sp = sp; C.sh = sh; C.st = st; C.nth = nth;
  C.hnd = sh > st; // tokens of one head are contiguous
  TH = calloc(nth, sizeof(pthread_t));
  for (int i = 1; i < nth; i++)
    if (pthread_create(&TH[i], 0, thread_main, (void *)(intptr_t)i)) return -3;
  return 0;
}

static void *SCR;
static size_t SCR_N;
// reqs[nreq], nt query rows per request. Returns 0, or < 0 on bad arguments (nothing written).
int ca_run(const ca_req *reqs, int nreq, int nt, float scale, int pages_per_job) {
  const int H = C.H, G = C.G, nq = nt * G, bt = C.PT * C.PPB;
  if (!TH || nq > MAXQ || nreq < 1 || pages_per_job < 1) return -1;
  int njobs = 0;
  for (int r = 0; r < nreq; r++) {
    if (reqs[r].ntok < 1 || reqs[r].ntok > (long)reqs[r].nblocks * bt) return -2;
    njobs += (reqs[r].nblocks * C.PPB + pages_per_job - 1) / pages_per_job;
  }
  size_t n_st = (size_t)C.nth * nreq * H, n_q = (size_t)nreq * H * nq * D;
  size_t need = n_st * sizeof(st_t) + n_q * sizeof(float) + (size_t)njobs * sizeof(job_t) + 256;
  if (need > SCR_N) {
    free(SCR);
    SCR_N = need * 2;
    SCR = aligned_alloc(64, (SCR_N + 63) / 64 * 64);
    if (!SCR) { SCR_N = 0; return -3; }
  }
  st_t *st = (st_t *)SCR;
  float *qh = (float *)(st + n_st);
  job_t *jobs = (job_t *)(((uintptr_t)(qh + n_q) + 63) / 64 * 64);
  for (size_t i = 0; i < n_st; i++) st[i].used = 0;
  int nj = 0;
  // longest requests first, interleaved, so the threads spread over them evenly
  for (int b0 = 0;; b0 += pages_per_job) {
    int any = 0;
    for (int r = 0; r < nreq; r++) {
      int np = (reqs[r].ntok + C.PT - 1) / C.PT;
      if (b0 < np) {
        int b1 = b0 + pages_per_job;
        jobs[nj++] = (job_t){r, b0, b1 < np ? b1 : np};
        any = 1;
      }
    }
    if (!any) break;
  }
  for (int r = 0; r < nreq; r++)
    for (int h = 0; h < H; h++)
      for (int t = 0; t < nt; t++)
        for (int g = 0; g < G; g++)
          memcpy(qh + (((size_t)r * H + h) * nq + t * G + g) * D, reqs[r].q + ((size_t)t * H * G + h * G + g) * D, sizeof(float) * D);
  R.reqs = reqs; R.nreq = nreq; R.nq = nq; R.njobs = nj; R.scale = scale; R.jobs = jobs; R.qh = qh; R.st = st;
  atomic_store(&R.next, 0);
  pthread_mutex_lock(&MU);
  ACTIVE = C.nth - 1;
  GEN++;
  atomic_store(&GEN_A, GEN);
  pthread_cond_broadcast(&CV_START);
  pthread_mutex_unlock(&MU);
  work(0);
  pthread_mutex_lock(&MU);
  while (ACTIVE > 0) pthread_cond_wait(&CV_DONE, &MU);
  pthread_mutex_unlock(&MU);
  for (int r = 0; r < nreq; r++)
    for (int h = 0; h < H; h++)
      for (int t = 0; t < nt; t++)
        for (int g = 0; g < G; g++) {
          int i = t * G + g;
          float mx = -INFINITY;
          double s = 0, o[D];
          for (int k = 0; k < C.nth; k++) {
            st_t *x = &st[((size_t)k * nreq + r) * H + h];
            if (x->used && x->m[i] > mx) mx = x->m[i];
          }
          memset(o, 0, sizeof(o));
          for (int k = 0; k < C.nth; k++) {
            st_t *x = &st[((size_t)k * nreq + r) * H + h];
            if (!x->used || x->s[i] == 0) continue;
            double w = exp((double)x->m[i] - mx);
            s += x->s[i] * w;
            for (int j = 0; j < D; j++) o[j] += x->o[i][j] * w;
          }
          float *out = reqs[r].out + ((size_t)t * H * G + h * G + g) * D;
          for (int j = 0; j < D; j++) out[j] = (float)(o[j] / s);
          reqs[r].lse[(size_t)t * H * G + h * G + g] = (float)((mx + log(s)) * 1.4426950408889634);
        }
  return 0;
}
