// Looped GIDD denoiser (sudoku/looped_gidd.py in sudoku-diffusive-uniform), inference only, two models side by side.
//   python3 -m ziglang cc -target wasm32-wasi -mcpu=generic+simd128 -O3 -ffast-math -mexec-model=reactor -Wl,--strip-all -o engine.wasm engine.c
#include <math.h>
#include <string.h>
#define L 81
#define D 128
#define FF 512
#define H 4
#define HD 32
#define NL 4
#define PAD(n) (((n) + 7) / 8 * 8)
#ifdef __wasm__
#define API(n) __attribute__((export_name(#n)))
#else
#define API(n)
#endif
typedef float v4 __attribute__((vector_size(16)));
typedef float v4u __attribute__((vector_size(16), aligned(4)));
typedef int i4 __attribute__((vector_size(16)));
#define LD(p) (*(const v4u *)(p))
#define ST(p, v) (*(v4u *)(p) = (v))
#define SP(x) ((v4){x, x, x, x})
#define AL __attribute__((aligned(16)))

// weights are stored in panels of 8 output columns so the matrix kernel reads memory in order
typedef struct { AL float w[D * PAD(11)], b[D]; } Enc;
typedef struct { AL float n1w[D], n1b[D], n2w[D], n2b[D], q[D * D], qb[D], k[D * D], kb[D], v[D * D], vb[D],
                 o[D * D], ob[D], l1[D * FF], l1b[FF], l2[FF * D], l2b[D]; } Layer;
typedef struct {
  AL float enc[10 * D + D], encb[D], t1[D * D], t1b[D], t2[D * D], t2b[D], fb[9 * D], fbb[D];
  Layer lay[NL];
  AL float out[D * 16], outb[16];
  AL float h[L * D], p[L * 9];
} Model;
static Model M[2];
static unsigned short raw[900000];
static int cells[L], given[L];
static AL float rc[L * HD / 2], rs[L * HD / 2];

API(raw_ptr) unsigned short *raw_ptr(void) { return raw; }
API(cells_ptr) int *cells_ptr(void) { return cells; }   // 0..8 = digit 1..9, 9 = blank
API(given_ptr) int *given_ptr(void) { return given; }
API(probs_ptr) float *probs_ptr(int m) { return M[m].p; }

static float half(unsigned short x) {
  int s = x >> 15, e = (x >> 10) & 31, f = x & 1023;
  float r = e ? ldexpf(1024 + f, e - 25) : ldexpf(f, -24);
  return s ? -r : r;
}
static const unsigned short *src;
static void vec(float *b, int n) { for (int i = 0; i < n; i++) b[i] = half(*src++); }
static void mat(float *w, int out, int in) {      // torch order [out][in] -> panels [out/8][in][8]
  for (int o = 0; o < out; o++) for (int i = 0; i < in; i++) w[(o / 8 * in + i) * 8 + o % 8] = half(*src++);
}
API(load) int load(int m) {
  Model *a = &M[m]; src = raw;
  mat(a->enc, D, 11); vec(a->encb, D); mat(a->t1, D, D); vec(a->t1b, D); mat(a->t2, D, D); vec(a->t2b, D);
  mat(a->fb, D, 9); vec(a->fbb, D);
  for (int i = 0; i < NL; i++) {
    Layer *y = &a->lay[i];
    vec(y->n1w, D); vec(y->n1b, D); vec(y->n2w, D); vec(y->n2b, D);
    mat(y->q, D, D); vec(y->qb, D); mat(y->k, D, D); vec(y->kb, D); mat(y->v, D, D); vec(y->vb, D);
    mat(y->o, D, D); vec(y->ob, D); mat(y->l1, FF, D); vec(y->l1b, FF); mat(y->l2, D, FF); vec(y->l2b, D);
  }
  memset(a->out, 0, sizeof a->out); mat(a->out, 9, D); vec(a->outb, 9);
  for (int i = 0; i < L; i++) for (int j = 0; j < 8; j++) {
    float f = powf(10.f, -j / 8.f), r = (i / 9) * f, c = (i % 9) * f;
    rc[i * 16 + j] = cosf(r); rs[i * 16 + j] = sinf(r); rc[i * 16 + 8 + j] = cosf(c); rs[i * 16 + 8 + j] = sinf(c);
  }
  return (int)(src - raw);
}

// y[n][out] = x[n][in] * w, w in panels; out is a multiple of 8
static void mm(const float *x, int n, int lx, const float *w, int in, int out, float *y, int ly) {
  for (int o = 0; o < out; o += 8) {
    const float *pw = w + o * in; int r = 0;
    for (; r + 4 <= n; r += 4) {
      const float *a = x + r * lx, *b = a + lx, *c = b + lx, *d = c + lx; const float *q = pw;
      v4 a0 = SP(0), a1 = a0, b0 = a0, b1 = a0, c0 = a0, c1 = a0, d0 = a0, d1 = a0;
      for (int i = 0; i < in; i++, q += 8) {
        v4 w0 = LD(q), w1 = LD(q + 4), s;
        s = SP(a[i]); a0 += s * w0; a1 += s * w1; s = SP(b[i]); b0 += s * w0; b1 += s * w1;
        s = SP(c[i]); c0 += s * w0; c1 += s * w1; s = SP(d[i]); d0 += s * w0; d1 += s * w1;
      }
      float *t = y + r * ly + o;
      ST(t, a0); ST(t + 4, a1); t += ly; ST(t, b0); ST(t + 4, b1); t += ly; ST(t, c0); ST(t + 4, c1); t += ly; ST(t, d0); ST(t + 4, d1);
    }
    for (; r < n; r++) {
      const float *a = x + r * lx, *q = pw; v4 a0 = SP(0), a1 = a0;
      for (int i = 0; i < in; i++, q += 8) { v4 s = SP(a[i]); a0 += s * LD(q); a1 += s * LD(q + 4); }
      ST(y + r * ly + o, a0); ST(y + r * ly + o + 4, a1);
    }
  }
}
static void bias(float *y, int n, int d, const float *b) { for (int i = 0; i < n; i++) for (int j = 0; j < d; j++) y[i * d + j] += b[j]; }
static v4 vexp(v4 x) {                             // x <= 0 here
  x = (v4)(((i4)x & (x > SP(-80.f))) | ((i4)SP(-80.f) & ~(x > SP(-80.f))));
  v4 z = x * SP(1.44269504f) - SP(0.5f); i4 n = __builtin_convertvector(z, i4); v4 f = x - __builtin_convertvector(n, v4) * SP(0.693147181f);
  v4 e = SP(1.f) + f * (SP(1.f) + f * (SP(.5f) + f * (SP(.166666667f) + f * (SP(.0416666667f) + f * (SP(.00833333333f) + f * SP(.00138888889f))))));
  return (v4)((i4)e + (n << 23));
}
static void norm(const float *x, float *y, const float *w, const float *b) {
  for (int i = 0; i < L; i++, x += D, y += D) {
    float m = 0, s = 0; for (int j = 0; j < D; j++) m += x[j]; m /= D;
    for (int j = 0; j < D; j++) s += (x[j] - m) * (x[j] - m);
    s = 1.f / sqrtf(s / D + 1e-5f); for (int j = 0; j < D; j++) y[j] = (x[j] - m) * s * w[j] + b[j];
  }
}
static void rope(float *x) {
  for (int i = 0; i < L; i++) for (int h = 0; h < H; h++) for (int j = 0; j < HD / 2; j++) {
    float *a = x + i * D + h * HD + 2 * j, c = rc[i * 16 + j], s = rs[i * 16 + j], u = a[0], v = a[1];
    a[0] = u * c - v * s; a[1] = u * s + v * c;
  }
}

API(start) void start(int m, float t) {
  Model *a = &M[m]; AL float x[L * 11], e[D], g[D]; memset(x, 0, sizeof x);
  for (int i = 0; i < L; i++) { x[i * 11 + cells[i]] = 1; x[i * 11 + 10] = given[i]; }
  mm(x, L, 11, a->enc, 11, D, a->h, D); bias(a->h, L, D, a->encb);
  for (int i = 0; i < D / 2; i++) { float r = t * 1000.f * expf(-logf(10000.f) * i / (D / 2)); e[i] = cosf(r); e[i + D / 2] = sinf(r); }
  mm(e, 1, D, a->t1, D, D, g, D); for (int j = 0; j < D; j++) { float u = g[j] + a->t1b[j]; g[j] = u / (1 + expf(-u)); }
  mm(g, 1, D, a->t2, D, D, e, D); for (int j = 0; j < D; j++) e[j] += a->t2b[j];
  bias(a->h, L, D, e); memset(a->p, 0, sizeof a->p);
}

API(step) void step(int m) {                       // one pass: feed the last probabilities back in, run the four layers, predict
  static AL float n[L * D], q[L * D], k[L * D], v[L * D], y[L * D], f[L * FF], kp[HD * 88], vp[L * HD], s[L * 88], lo[L * 16];
  Model *a = &M[m]; float *h = a->h;
  mm(a->p, L, 9, a->fb, 9, D, y, D); bias(y, L, D, a->fbb); for (int i = 0; i < L * D; i++) h[i] += y[i];
  for (int l = 0; l < NL; l++) {
    Layer *w = &a->lay[l];
    norm(h, n, w->n1w, w->n1b);
    mm(n, L, D, w->q, D, D, q, D); bias(q, L, D, w->qb); mm(n, L, D, w->k, D, D, k, D); bias(k, L, D, w->kb);
    mm(n, L, D, w->v, D, D, v, D); bias(v, L, D, w->vb); rope(q); rope(k);
    for (int hd = 0; hd < H; hd++) {
      memset(kp, 0, sizeof kp);
      for (int i = 0; i < L; i++) for (int j = 0; j < HD; j++) kp[(i / 8 * HD + j) * 8 + i % 8] = k[i * D + hd * HD + j];
      for (int i = 0; i < L; i++) for (int j = 0; j < HD; j++) vp[(j / 8 * L + i) * 8 + j % 8] = v[i * D + hd * HD + j];
      mm(q + hd * HD, L, D, kp, HD, 88, s, 88);
      for (int i = 0; i < L; i++) {
        float *r = s + i * 88, mx = -1e30f, sum = 0; for (int j = 0; j < L; j++) if (r[j] > mx) mx = r[j];
        for (int j = 0; j < 84; j += 4) ST(r + j, vexp((LD(r + j) - SP(mx)) * SP(0.176776695f)));
        for (int j = 0; j < L; j++) sum += r[j]; sum = 1 / sum; for (int j = 0; j < L; j++) r[j] *= sum;
      }
      mm(s, L, 88, vp, L, HD, y + hd * HD, D);
    }
    mm(y, L, D, w->o, D, D, n, D); bias(n, L, D, w->ob); for (int i = 0; i < L * D; i++) h[i] += n[i];
    norm(h, n, w->n2w, w->n2b); mm(n, L, D, w->l1, D, FF, f, FF); bias(f, L, FF, w->l1b);
    for (int i = 0; i < L * FF; i++) f[i] = f[i] > 0 ? f[i] : 0;
    mm(f, L, FF, w->l2, FF, D, n, D); bias(n, L, D, w->l2b); for (int i = 0; i < L * D; i++) h[i] += n[i];
  }
  mm(h, L, D, a->out, D, 16, lo, 16);
  for (int i = 0; i < L; i++) {
    float *r = lo + i * 16, mx = -1e30f, sum = 0; for (int j = 0; j < 9; j++) { r[j] += a->outb[j]; if (r[j] > mx) mx = r[j]; }
    for (int j = 0; j < 9; j++) sum += r[j] = expf(r[j] - mx); for (int j = 0; j < 9; j++) a->p[i * 9 + j] = r[j] / sum;
  }
}
