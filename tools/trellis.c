// Trellis-coded GPTQ for the encoder's matrices. Built and called by trellis.py.
//
// Each weight costs k bits, but its value is looked up with an L-bit window: its own k bits and the ones stored just
// before it (a "bitshift trellis", as in QTIP, arXiv 2406.11235). The encoder picks the whole column's bits at once with
// Viterbi, so neighbouring choices make up for each other. The trellis runs down a column (over the output rows),
// because GPTQ only passes errors from one column to the next: within a column every target is already known exactly.
#include <Accelerate/Accelerate.h>
#include <arm_neon.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

// Best path for x[n] with weight w2[n] (the squared scale). value[1<<L] is the codebook; states[n] gets each window.
static double viterbi(const float *x, const float *w2, int n, int k, int L, const float *vb, float *cur, float *nxt,
                      uint8_t *back, uint16_t *states) {
    const int B = 1 << k, Q = 1 << (L - k), S = 1 << L;
    for (int s = 0; s < S; s++) cur[s] = 1e30f;
    cur[0] = 0;  // the window before the first weight is all zeros
    float m[Q] __attribute__((aligned(64)));
    for (int i = 0; i < n; i++) {
        uint8_t *bk = back + (size_t)i * Q;
        for (int p = 0; p < Q; p += 4) {
            float32x4_t best = vld1q_f32(cur + p);
            uint32x4_t arg = vdupq_n_u32(0);
            for (int t = 1; t < B; t++) {
                float32x4_t c = vld1q_f32(cur + (size_t)t * Q + p);
                uint32x4_t lt = vcltq_f32(c, best);
                best = vbslq_f32(lt, c, best);
                arg = vbslq_u32(lt, vdupq_n_u32(t), arg);
            }
            vst1q_f32(m + p, best);
            uint16x4_t a16 = vmovn_u32(arg);
            uint8x8_t a8 = vmovn_u16(vcombine_u16(a16, a16));
            vst1_lane_u32((uint32_t *)(bk + p), vreinterpret_u32_u8(a8), 0);
        }
        const float32x4_t xi = vdupq_n_f32(x[i]), wi = vdupq_n_f32(w2[i]);
        if (B == 4) {
            for (int p = 0; p < Q; p += 4) {
                float32x4_t mp = vld1q_f32(m + p);
                float32x4x4_t o;
                for (int b = 0; b < 4; b++) {
                    float32x4_t d = vsubq_f32(xi, vld1q_f32(vb + (size_t)b * Q + p));
                    o.val[b] = vfmaq_f32(mp, vmulq_f32(d, d), wi);
                }
                vst4q_f32(nxt + 4 * p, o);
            }
        } else {
            for (int p = 0; p < Q; p++)
                for (int b = 0; b < B; b++) {
                    float d = x[i] - vb[(size_t)b * Q + p];
                    nxt[p * B + b] = m[p] + w2[i] * d * d;
                }
        }
        float *tmp = cur; cur = nxt; nxt = tmp;
    }
    int s = 0;
    for (int j = 1; j < S; j++) if (cur[j] < cur[s]) s = j;
    double cost = cur[s];
    for (int i = n - 1; i >= 0; i--) {
        states[i] = (uint16_t)s;
        int p = s >> k;
        s = ((int)back[(size_t)i * Q + p] << (L - k)) | p;
    }
    return cost;
}

static float *by_branch(const float *value, int k, int L) {  // value[(p << k) | b] -> vb[b][p]
    const int B = 1 << k, Q = 1 << (L - k);
    float *vb = aligned_alloc(64, sizeof(float) << L);
    for (int p = 0; p < Q; p++) for (int b = 0; b < B; b++) vb[(size_t)b * Q + p] = value[p * B + b];
    return vb;
}

// Fits the codebook to x (unit variance) by alternating Viterbi and per-window means. Returns the final mean squared error.
double trellis_fit(const float *x, int n, int k, int L, float *value, int iters) {
    const int S = 1 << L, seg = 4096;
    float *cur = aligned_alloc(64, 4 * S), *nxt = aligned_alloc(64, 4 * S), *w2 = malloc(4 * seg);
    uint8_t *back = malloc((size_t)seg << (L - k));
    uint16_t *st = malloc(2 * seg);
    double *sum = malloc(8 * S), *cnt = malloc(8 * S), mse = 0;
    for (int i = 0; i < seg; i++) w2[i] = 1;
    for (int it = 0; it < iters; it++) {
        float *vb = by_branch(value, k, L);
        memset(sum, 0, 8 * S); memset(cnt, 0, 8 * S); mse = 0;
        for (int o = 0; o + seg <= n; o += seg) {
            mse += viterbi(x + o, w2, seg, k, L, vb, cur, nxt, back, st);
            for (int i = 0; i < seg; i++) { sum[st[i]] += x[o + i]; cnt[st[i]]++; }
        }
        mse /= (n / seg) * seg;
        if (it + 1 < iters) for (int s = 0; s < S; s++) if (cnt[s] > 0) value[s] = (float)((sum[s] + 0.5 * value[s]) / (cnt[s] + 0.5));
        free(vb);
    }
    free(cur); free(nxt); free(w2); free(back); free(st); free(sum); free(cnt);
    return mse;
}

// GPTQ over W [N, K] (row-major, already rotated; overwritten with the result). U is upper triangular with U'U = inv(H).
// Scales are one per row and group of g columns, 2^(code/step), code stored as a signed byte. states: [K, N].
void trellis_gptq(float *W, int N, int K, const float *U, int k, int L, const float *value, int g, float step, float gain,
                  int8_t *scale_codes, uint16_t *states) {
    const int S = 1 << L;
    float *vb = by_branch(value, k, L);
    float *cur = aligned_alloc(64, 4 * S), *nxt = aligned_alloc(64, 4 * S);
    uint8_t *back = malloc((size_t)N << (L - k));
    float *Wt = malloc(4ul * N * K), *Err = calloc((size_t)N * K, 4), *x = malloc(4 * N), *w2 = malloc(4 * N), *sc = malloc(4 * N);
    vDSP_mtrans(W, 1, Wt, 1, K, N);  // [K, N]
    for (int g0 = 0; g0 < K; g0 += g) {
        if (g0) cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans, g, N, g0, -1, U + g0, K, Err, N, 1, Wt + (size_t)g0 * N, N);
        for (int r = 0; r < N; r++) {
            double e = 0;
            for (int c = g0; c < g0 + g; c++) { float v = Wt[(size_t)c * N + r]; e += (double)v * v; }
            int code = (int)lrint(step * log2(fmax(sqrt(e / g) * gain, 1e-12)));
            code = code < -128 ? -128 : code > 127 ? 127 : code;
            scale_codes[(size_t)r * (K / g) + g0 / g] = (int8_t)code;
            sc[r] = exp2f(code / step);
            w2[r] = sc[r] * sc[r];
        }
        for (int j = g0; j < g0 + g; j++) {
            float *w = Wt + (size_t)j * N, *e = Err + (size_t)j * N;
            uint16_t *st = states + (size_t)j * N;
            for (int r = 0; r < N; r++) x[r] = w[r] / sc[r];
            viterbi(x, w2, N, k, L, vb, cur, nxt, back, st);
            const float d = 1 / U[(size_t)j * K + j];
            for (int r = 0; r < N; r++) { float q = sc[r] * value[st[r]]; e[r] = (w[r] - q) * d; w[r] = q; }
            for (int c = j + 1; c < g0 + g; c++) cblas_saxpy(N, -U[(size_t)j * K + c], e, 1, Wt + (size_t)c * N, 1);
        }
    }
    vDSP_mtrans(Wt, 1, W, 1, N, K);
    free(vb); free(cur); free(nxt); free(back); free(Wt); free(Err); free(x); free(w2); free(sc);
}
