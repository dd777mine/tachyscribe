// [tachyscribe] Silero VAD v5 на GPU, всё на mma fp16: окно 512 + 64 настоящих предыдущих отсчёта, отражение 64 только справа
// (vad.rs).
// k_vfft  — 4 кадра по 256 -> модули спектра [окно][4][160]; k_fgemm — свёртки и входные гейты LSTM; k_vlstm — рекуррентная часть по 16
// сегментов с прогревом.
// Каналы везде лежат группами по 32: [группа][c][4 шага][пара] — так нить читает и пишет 16 байт подряд, а порядок весов остаётся
// естественным.
#pragma once
#include "fbank.cuh"

struct VadW {
    uint4 *c0, *c1, *c2, *c3, *ih, *hh;
    __half *b0, *b1, *b2, *b3, *bg;
    float *win, *wf;
    float bf;
    __half * hhr = nullptr;  // Vega: W_hh как в модели [512][128] (src/hip/vvad.h)
};

// блок = 4 окна = 8 комплексных БПФ 256 (пара кадров в одном), БПФ = 16 нитей
__global__ void __launch_bounds__(128)
        k_vfft(const short * pcm, long long n, long long c0, const float * win, const float2 * tw, __half * S) {
    __shared__ float2 X[8][272];
    const int tid = threadIdx.x, q = tid >> 4, t = tid & 15, c = q >> 1, f0 = (q & 1) * 2;
    const long long w0 = (c0 + blockIdx.x * 4 + c) * 512 - 64;
    float2 v[16];
    auto at = [&](int f, int k) -> float {
        int j = f * 128 + k;
        if (j >= 576) j = 1150 - j;
        const long long s = w0 + j;
        return s >= 0 && s < n ? pcm[s] * (1.f / 32768.f) : 0.f;
    };
#pragma unroll
    for (int r = 0; r < 16; ++r) {
        const int k = t + r * 16;
        const float w = __ldg(win + k);
        v[r] = make_float2(w * at(f0, k), w * at(f0 + 1, k));
    }
    fft16(v);
#pragma unroll
    for (int r = 0; r < 16; ++r) X[q][t * 17 + r] = v[r];
    __syncthreads();
#pragma unroll
    for (int r = 0; r < 16; ++r) {
        v[r] = X[q][r * 17 + t];
        if (r) v[r] = cmul(v[r], __ldg(tw + 2 * r * t));
    }
    fft16(v);
    __syncthreads();
#pragma unroll
    for (int r = 0; r < 16; ++r) X[q][r * 16 + t] = v[r];
    __syncthreads();
    const int g = t >> 2, cc = t & 3;
    __half * o = S + ((size_t)(blockIdx.x * 4 + c) * 4 + f0) * 160;
    uint4 u[2];
    __half2 * h[2] = {(__half2 *)&u[0], (__half2 *)&u[1]};
    auto mag = [&](int k) {  // разделение двух вещественных спектров
        const float2 a = X[q][k], b = X[q][(256 - k) & 255];
        const float ar = a.x + b.x, ai = a.y - b.y, br = a.y + b.y, bi = b.x - a.x;
        return __floats2half2_rn(0.5f * sqrtf(ar * ar + ai * ai), 0.5f * sqrtf(br * br + bi * bi));
    };
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        const __half2 a = mag(g * 32 + s * 8 + 2 * cc), b = mag(g * 32 + s * 8 + 2 * cc + 1);
        h[0][s] = __halves2half2(__low2half(a), __low2half(b));
        h[1][s] = __halves2half2(__high2half(a), __high2half(b));
    }
    *(uint4 *)(o + g * 32 + cc * 8) = u[0];
    *(uint4 *)(o + 160 + g * 32 + cc * 8) = u[1];
    if (g == 0) {
        u[0] = u[1] = make_uint4(0, 0, 0, 0);
        if (cc == 0) {
            const __half2 a = mag(128);
            const __half z = __float2half(0.f);
            h[0][0] = __halves2half2(__low2half(a), z);
            h[1][0] = __halves2half2(__high2half(a), z);
        }
        *(uint4 *)(o + 128 + cc * 8) = u[0];
        *(uint4 *)(o + 160 + 128 + cc * 8) = u[1];
    }
}

// y = act(W * x + b) на mma fp16. Свёртка по времени внутри окна: вход [окно][L][G*32], выход [окно][P][N], отводов T, шаг st, паддинг 1 (T
// = 1 — просто матрица)
struct FgArg {
    const __half * x;
    int L, G;
    const uint4 * W;
    const __half * b;
    int N, P, T, st, relu;
    __half * y;
};
__global__ void __launch_bounds__(128) k_fgemm(FgArg a) {
    const int lane = threadIdx.x & 31, r = lane >> 2, c = lane & 3, m0 = blockIdx.x * 128 + (threadIdx.x >> 5) * 32 + r, TG = a.T * a.G;
    for (int n = 0; n < a.N; n += 32) {
        float acc[2][4][4] = {};
        for (int i = 0; i < TG; ++i) {
            const int ta = i / a.G, g = i - ta * a.G;
            uint4 xa[4], w[4];
#pragma unroll
            for (int x = 0; x < 4; ++x) {
                const int m = m0 + 8 * x, wn = m / a.P, p = (m - wn * a.P) * a.st + ta - (a.T > 1);
                xa[x] = (unsigned)p < (unsigned)a.L ? *(const uint4 *)(a.x + (((size_t)wn * a.L + p) * a.G + g) * 32 + c * 8)
                                                    : make_uint4(0, 0, 0, 0);
            }
#pragma unroll
            for (int t = 0; t < 4; ++t) w[t] = __ldg(a.W + ((size_t)(n / 8 + t) * TG + i) * 32 + lane);
#pragma unroll
            for (int s = 0; s < 4; ++s)
#pragma unroll
                for (int t = 0; t < 4; ++t)
#pragma unroll
                    for (int x = 0; x < 2; ++x) mma_f16(acc[x][t], word(xa[2 * x], s), word(xa[2 * x + 1], s), word(w[t], s));
        }
#pragma unroll
        for (int x = 0; x < 4; ++x) {
            __half2 o[4];
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                const float *f = acc[x >> 1][t] + 2 * (x & 1), b0 = h2f(a.b[n + t * 8 + 2 * c]), b1 = h2f(a.b[n + t * 8 + 2 * c + 1]);
                o[t] = a.relu ? __floats2half2_rn(fmaxf(f[0] + b0, 0.f), fmaxf(f[1] + b1, 0.f)) : __floats2half2_rn(f[0] + b0, f[1] + b1);
            }
            *(uint4 *)(a.y + (size_t)(m0 + 8 * x) * a.N + n + c * 8) = *(const uint4 *)o;
        }
    }
}

// LSTM: 16 сегментов по SEG окон идут вместе, перед каждым WU окон прогрева. Варп w ведёт ячейки 8w..8w+7: у нити четыре плитки выходов —
// четыре гейта
// одних и тех же ячеек, веса W_hh всё время в регистрах. h — операнд A следующего шага
#define VAD_WU 128
#define VAD_SEG 256
__global__ void __launch_bounds__(512) k_vlstm(const __half * G, int n_loc, int out0, VadW w, float * probs) {
    __shared__ __align__(16) __half2 H[4][16][4][4];
    __shared__ float red[16][16];
    const int lane = threadIdx.x & 31, wp = threadIdx.x >> 5, r = lane >> 2, c = lane & 3;
    uint4 wr[4][4];
    float wf[2], cs[2][2] = {};
#pragma unroll
    for (int t = 0; t < 4; ++t)
#pragma unroll
        for (int g = 0; g < 4; ++g) wr[t][g] = __ldg(w.hh + ((wp * 4 + t) * 4 + g) * 32 + lane);
    wf[0] = w.wf[wp * 8 + 2 * c];
    wf[1] = w.wf[wp * 8 + 2 * c + 1];
    const int o0 = out0 + blockIdx.x * 16 * VAD_SEG;
    H[wp >> 2][r][c][wp & 3] = H[wp >> 2][r + 8][c][wp & 3] = h2(0.f);
    if (c == 0) red[r][wp] = red[r + 8][wp] = 0.f;
    __syncthreads();
    for (int k = 0; k <= VAD_WU + VAD_SEG; ++k) {
        const int b = o0 - VAD_WU + k;  // окно строки x: b + x * SEG
        if (wp == 0 && c == 0 && k > VAD_WU)
#pragma unroll
            for (int x = 0; x < 2; ++x) {  // вероятность прошлого шага
                const int q = b - 1 + (r + 8 * x) * VAD_SEG;
                float s = w.bf;
#pragma unroll
                for (int i = 0; i < 16; ++i) s += red[r + 8 * x][i];
                if (q < n_loc) probs[q - out0] = sigmoid_f(s);
            }
        if (k == VAD_WU + VAD_SEG) break;
        float acc[4][4] = {};
        uint4 gi[2];
        bool on[2];
#pragma unroll
        for (int x = 0; x < 2; ++x) {
            const int q = b + (r + 8 * x) * VAD_SEG;
            on[x] = (unsigned)q < (unsigned)n_loc;
            gi[x] = on[x] ? *(const uint4 *)(G + (size_t)q * 512 + (wp * 4 + c) * 8) : make_uint4(0, 0, 0, 0);
        }
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const uint4 a0 = *(const uint4 *)H[g][r][c], a1 = *(const uint4 *)H[g][r + 8][c];
#pragma unroll
            for (int s = 0; s < 4; ++s)
#pragma unroll
                for (int t = 0; t < 4; ++t) mma_f16(acc[t], word(a0, s), word(a1, s), word(wr[t][g], s));
        }
        float p[2] = {}, hv[2][2];
#pragma unroll
        for (int x = 0; x < 2; ++x) {
            const __half2 * gg = (const __half2 *)&gi[x];
            float2 g[4];
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                const float2 u = __half22float2(gg[t]);
                g[t] = make_float2(u.x + acc[t][2 * x], u.y + acc[t][2 * x + 1]);
            }
            const float s0 = sigmoid_f(g[1].x) * cs[x][0] + sigmoid_f(g[0].x) * tanh_f(g[2].x),
                        s1 = sigmoid_f(g[1].y) * cs[x][1] + sigmoid_f(g[0].y) * tanh_f(g[2].y);
            cs[x][0] = on[x] ? s0 : 0.f;
            cs[x][1] = on[x] ? s1 : 0.f;
            hv[x][0] = on[x] ? sigmoid_f(g[3].x) * tanh_f(s0) : 0.f;
            hv[x][1] = on[x] ? sigmoid_f(g[3].y) * tanh_f(s1) : 0.f;
            p[x] = wf[0] * fmaxf(hv[x][0], 0.f) + wf[1] * fmaxf(hv[x][1], 0.f);
            p[x] += __shfl_xor_sync(0xffffffffu, p[x], 1);
            p[x] += __shfl_xor_sync(0xffffffffu, p[x], 2);
        }
        __syncthreads();
#pragma unroll
        for (int x = 0; x < 2; ++x) {
            H[wp >> 2][r + 8 * x][c][wp & 3] = __floats2half2_rn(hv[x][0], hv[x][1]);
            if (c == 0) red[r + 8 * x][wp] = p[x];
        }
        __syncthreads();
    }
}
