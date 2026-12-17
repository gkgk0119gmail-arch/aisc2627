// CPU attention for decode rows over an FP8 (e4m3fn) paged context. Prototype / microbenchmark.
// K, V: [ctx][H][D] bytes; Q: [nq][D] float32 per kv head (nq = tokens x q-heads-per-kv-head); out: [H][nq][D].
#include <immintrin.h>
#include <omp.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#define D 256
#define NV (D / 8)
#ifndef T
#define T 64
#endif
#define MAXQ 16
#ifdef HALF
#define ES 2
#else
#define ES 1
#endif

#ifdef HALF
static inline __m256 dec8(const uint8_t *p) { return _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)p)); }
#else
static inline __m256 dec8(const uint8_t *p) {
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
#endif
static float dec1(uint8_t x) {
  int m = x & 7, e = (x >> 3) & 15; float v = e ? ldexpf(1.0f + m / 8.0f, e - 7) : m / 512.0f; return (x >> 7) ? -v : v;
}
// exp for x <= 0 (Cephes-style polynomial)
static inline __m256 exp8(__m256 x) {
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
typedef struct { float m[MAXQ], s[MAXQ]; float o[MAXQ][D] __attribute__((aligned(32))); } st_t;

// one piece: keys [a, b), all kv heads in one sequential sweep. K, V: [ctx][H][D*ES]; Q: [H][nq][D]; st: [H]
#define MAXH 4
static inline __attribute__((always_inline)) void piece_impl(const uint8_t *K, const uint8_t *V, const int H, long a, long b, const float *Q, const int nq, float scale, st_t *st) {
  float sc[MAXH][MAXQ][T] __attribute__((aligned(32)));
  float pb[T][MAXQ][8] __attribute__((aligned(32)));
  const long ks = (long)H * D * ES;
  for (int h = 0; h < H; h++) for (int i = 0; i < nq; i++) { st[h].m[i] = -INFINITY; st[h].s[i] = 0; memset(st[h].o[i], 0, sizeof(st[h].o[i])); }
  for (long t0 = a; t0 < b; t0 += T) {
    int tn = (int)((b - t0) < T ? (b - t0) : T);
    for (long x = 0; x < tn * ks; x += 64) _mm_prefetch((const char *)(V + t0 * ks + x), _MM_HINT_T0);
    for (int n = 0; n < tn; n++) for (int h = 0; h < H; h++) {
      const uint8_t *k = K + (t0 + n) * ks + (long)h * D * ES; const float *q = Q + (long)h * nq * D;
      __m256 acc[MAXQ];
      for (int i = 0; i < nq; i++) acc[i] = _mm256_setzero_ps();
      for (int j = 0; j < NV; j++) {
        __m256 v = dec8(k + 8 * ES * j);
        for (int i = 0; i < nq; i++) acc[i] = _mm256_fmadd_ps(v, _mm256_load_ps(q + i * D + 8 * j), acc[i]);
      }
      for (int i = 0; i < nq; i++) {
        __m128 r = _mm_add_ps(_mm256_castps256_ps128(acc[i]), _mm256_extractf128_ps(acc[i], 1));
        r = _mm_hadd_ps(r, r); r = _mm_hadd_ps(r, r);
        sc[h][i][n] = _mm_cvtss_f32(r) * scale;
      }
    }
    for (int h = 0; h < H; h++) {
      st_t *s = &st[h];
      for (int i = 0; i < nq; i++) {
        float mx = s->m[i];
        for (int n = 0; n < tn; n++) if (sc[h][i][n] > mx) mx = sc[h][i][n];
        if (mx > s->m[i]) {
          float r = expf(s->m[i] - mx);
          s->s[i] *= r;
          __m256 rv = _mm256_set1_ps(r);
          for (int j = 0; j < NV; j++) _mm256_store_ps(s->o[i] + 8 * j, _mm256_mul_ps(_mm256_load_ps(s->o[i] + 8 * j), rv));
          s->m[i] = mx;
        }
        float tmp[T] __attribute__((aligned(32)));
        __m256 mv = _mm256_set1_ps(mx);
        for (int n = 0; n < T; n += 8) _mm256_store_ps(tmp + n, exp8(_mm256_sub_ps(_mm256_load_ps(sc[h][i] + n), mv)));
        for (int n = 0; n < tn; n++) { s->s[i] += tmp[n]; _mm256_store_ps(pb[n][i], _mm256_set1_ps(tmp[n])); }
      }
      for (int j = 0; j < NV; j++) {
        __m256 acc[MAXQ];
        for (int i = 0; i < nq; i++) acc[i] = _mm256_load_ps(s->o[i] + 8 * j);
        for (int n = 0; n < tn; n++) {
          __m256 v = dec8(V + (t0 + n) * ks + (long)h * D * ES + 8 * ES * j);
          for (int i = 0; i < nq; i++) acc[i] = _mm256_fmadd_ps(v, _mm256_load_ps(pb[n][i]), acc[i]);
        }
        for (int i = 0; i < nq; i++) _mm256_store_ps(s->o[i] + 8 * j, acc[i]);
      }
    }
  }
}
#define SPEC(N) static __attribute__((noinline)) void piece##N(const uint8_t *K, const uint8_t *V, long a, long b, const float *Q, float scale, st_t *st) { piece_impl(K, V, 4, a, b, Q, N, scale, st); }
SPEC(4) SPEC(8) SPEC(12)
static void piece(const uint8_t *K, const uint8_t *V, int H, long a, long b, const float *Q, int nq, float scale, st_t *st) {
  if (H == 4 && nq == 4) piece4(K, V, a, b, Q, scale, st); else if (H == 4 && nq == 8) piece8(K, V, a, b, Q, scale, st);
  else if (H == 4 && nq == 12) piece12(K, V, a, b, Q, scale, st); else piece_impl(K, V, H, a, b, Q, nq, scale, st);
}
// K, V: [ctx][H][D]; Q: [H][nq][D]; out: [H][nq][D]
void attn_cpu(const uint8_t *K, const uint8_t *V, long ctx, int H, const float *Q, int nq, float scale, float *out, int pieces) {
  st_t *st = aligned_alloc(64, sizeof(st_t) * (size_t)pieces * H);
  #pragma omp parallel for schedule(dynamic, 1)
  for (int p = 0; p < pieces; p++) {
    long a = ctx * p / pieces, b = ctx * (p + 1) / pieces;
    piece(K, V, H, a, b, Q, nq, scale, &st[p * H]);
  }
  for (int h = 0; h < H; h++)
    for (int i = 0; i < nq; i++) {
      float mx = -INFINITY; double s = 0;
      for (int p = 0; p < pieces; p++) if (st[p * H + h].m[i] > mx) mx = st[p * H + h].m[i];
      float *o = out + ((long)h * nq + i) * D; memset(o, 0, sizeof(float) * D);
      for (int p = 0; p < pieces; p++) {
        st_t *x = &st[p * H + h]; float r = expf(x->m[i] - mx); s += (double)x->s[i] * r;
        for (int j = 0; j < D; j++) o[j] += x->o[i][j] * r;
      }
      for (int j = 0; j < D; j++) o[j] = (float)(o[j] / s);
    }
  free(st);
}
static void ref(const uint8_t *K, const uint8_t *V, long ctx, int H, const float *Q, int nq, float scale, float *out) {
  double *s = malloc(sizeof(double) * ctx);
  for (int h = 0; h < H; h++) for (int i = 0; i < nq; i++) {
    const float *q = Q + ((long)h * nq + i) * D; double mx = -1e300;
    for (long n = 0; n < ctx; n++) { double a = 0; const uint8_t *k = K + (n * H + h) * D; for (int j = 0; j < D; j++) a += (double)q[j] * dec1(k[j]); s[n] = a * scale; if (s[n] > mx) mx = s[n]; }
    double z = 0, o[D] = {0};
    for (long n = 0; n < ctx; n++) { double p = exp(s[n] - mx); z += p; const uint8_t *v = V + (n * H + h) * D; for (int j = 0; j < D; j++) o[j] += p * dec1(v[j]); }
    for (int j = 0; j < D; j++) out[((long)h * nq + i) * D + j] = (float)(o[j] / z);
  }
  free(s);
}
static uint64_t rs = 88172645463325252ULL;
static inline uint64_t rnd(void) { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return rs; }
int main(int argc, char **argv) {
  long ctx = argc > 1 ? atol(argv[1]) : 136000; int nq = argc > 2 ? atoi(argv[2]) : 8; int layers = argc > 3 ? atoi(argv[3]) : 9;
  int decs = argc > 4 ? atoi(argv[4]) : 2; int reps = argc > 5 ? atoi(argv[5]) : 3; int H = 4;
  int thr = omp_get_max_threads(); int pieces = argc > 6 ? atoi(argv[6]) : thr * 4;
  size_t per = (size_t)ctx * H * D * ES;
#ifndef HALF
  { long c = 3001; uint8_t *k = malloc(c * H * D), *v = malloc(c * H * D); float *q = aligned_alloc(32, sizeof(float) * H * nq * D), *o1 = malloc(sizeof(float) * H * nq * D), *o2 = malloc(sizeof(float) * H * nq * D);
    for (long x = 0; x < c * H * D; x++) { uint8_t b = rnd() & 0xff; if ((b & 0x7f) == 0x7f) b = 0; k[x] = (b & 0x87) | ((((b >> 3) & 15) % 9 + 0) << 3); b = rnd() & 0xff; if ((b & 0x7f) == 0x7f) b = 0; v[x] = b; }
    for (int x = 0; x < H * nq * D; x++) q[x] = ((float)(rnd() % 2001) - 1000) / 500.0f;
    attn_cpu(k, v, c, H, q, nq, 1.0f / 16, o1, 7); ref(k, v, c, H, q, nq, 1.0f / 16, o2);
    double md = 0, mr = 0; for (int x = 0; x < H * nq * D; x++) { double d = fabs(o1[x] - o2[x]); if (d > md) md = d; if (fabs(o2[x]) > mr) mr = fabs(o2[x]); }
    printf("self-check: max abs diff %.3g (max |ref| %.3g)\n", md, mr); free(k); free(v); free(q); free(o1); free(o2); }
#endif
  size_t tot = per * 2 * layers * decs;
  printf("ctx %ld nq %d layers %d decoders %d threads %d pieces %d, context bytes %.2f GB\n", ctx, nq, layers, decs, thr, pieces, tot / 1e9);
  uint8_t *buf = aligned_alloc(4096, tot);
  #pragma omp parallel for schedule(static)
  for (size_t x = 0; x < tot / 8; x++) { uint64_t r = (x * 0x9E3779B97F4A7C15ULL) ^ (x >> 7) * 0xD6E8FEB86659FD93ULL; 
#ifdef HALF
 r &= 0xBBFFBBFFBBFFBBFFULL;
#else
 r &= 0xB7B7B7B7B7B7B7B7ULL;
#endif
 ((uint64_t *)buf)[x] = r; }
  float *q = aligned_alloc(32, sizeof(float) * H * nq * D), *o = malloc(sizeof(float) * H * nq * D);
  for (int x = 0; x < H * nq * D; x++) q[x] = ((float)(rnd() % 2001) - 1000) / 4000.0f;
  for (int r = 0; r < reps; r++) {
    double t0 = omp_get_wtime();
    for (int d = 0; d < decs; d++) for (int l = 0; l < layers; l++) {
      uint8_t *k = buf + ((size_t)d * layers + l) * 2 * per;
      attn_cpu(k, k + per, ctx, H, q, nq, 1.0f / 16, o, pieces);
    }
    double dt = omp_get_wtime() - t0;
    printf("rep %d: %.1f ms per decoder-step (%d layers), %.1f GB/s, %.2f core-s\n", r, dt * 1e3 / decs, layers, tot / 1e9 / dt, dt / decs * thr);
  }
  return 0;
}
