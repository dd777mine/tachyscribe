// [tachyscribe] Vega 8: LSTM Silero VAD без mma. Как k_vlstm (kernels/vad.cuh): 16 сегментов по VAD_SEG окон вместе, перед каждым
// VAD_WU окон прогрева. Нить n ведёт строку n весов W_hh (порядок torch: гейты i, f, g, o по 128) — 64 half2 в регистрах; h всех
// 16 сегментов — в LDS, читается широковещательно. Суммы — fp16 по 64 слагаемых (две половины K), затем fp32.
// Второй проход: нить — 4 ячейки одного сегмента (32 нити на сегмент), состояние c в регистрах, вероятность — сумма по 32 нитям.
#pragma once
#include "../kernels/vad.cuh"

__global__ void __launch_bounds__(512) k_vlstm_h(const __half * __restrict__ G, int n_loc, int out0, VadW w, float * __restrict__ probs) {
    __shared__ __align__(16) uint4 H[16][16];  // [сегмент][128 ячеек h по 8 half]
    __shared__ float P[16][512];  // гейты до активации
    const int n = threadIdx.x, t = n >> 7, j = n & 127, s = n >> 5, j0 = (n & 31) * 4;
    __half2 wr[64];
    const uint4 * wp = (const uint4 *)w.hhr + n * 16;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        const uint4 v = wp[i];
        __builtin_memcpy(&wr[4 * i], &v, 16);
    }
    float cs[4] = {}, wf[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) wf[i] = w.wf[j0 + i];
    const int go = (j >> 1) * 8 + 2 * t + (j & 1);  // место гейта в G: раскладка выхода «VAD гейты» (как читает k_vlstm)
    const int o0 = out0 + blockIdx.x * 16 * VAD_SEG;
    if (n < 256) (&H[0][0])[n] = make_uint4(0, 0, 0, 0);
    __syncthreads();
    for (int k = 0; k < VAD_WU + VAD_SEG; ++k) {
        const int b = o0 - VAD_WU + k;  // окно сегмента x: b + x * SEG
        // сегмент снаружи: суммы одного сегмента сразу уходят в P — в регистрах только веса (без сброса в память)
#pragma unroll 2
        for (int x = 0; x < 16; ++x) {
            __half2 a0 = h2(0.f), a1 = h2(0.f);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint4 ua = H[x][i], uc = H[x][i + 8];
                __half2 ha[4], hc[4];
                __builtin_memcpy(ha, &ua, 16);
                __builtin_memcpy(hc, &uc, 16);
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    a0 = __hfma2(wr[4 * i + e], ha[e], a0);
                    a1 = __hfma2(wr[32 + 4 * i + e], hc[e], a1);
                }
            }
            const int q = b + x * VAD_SEG;
            const float gi = (unsigned)q < (unsigned)n_loc ? __half2float(G[(size_t)q * 512 + go]) : 0.f;
            const float2 f0 = __half22float2(a0), f1 = __half22float2(a1);
            P[x][n] = gi + (f0.x + f0.y) + (f1.x + f1.y);
        }
        __syncthreads();
        {
            const int q = b + s * VAD_SEG;
            const bool on = (unsigned)q < (unsigned)n_loc;
            float h[4], p = 0.f;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int c = j0 + i;
                const float ig = P[s][c], fg = P[s][128 + c], gg = P[s][256 + c], og = P[s][384 + c];
                const float cn = sigmoid_f(fg) * cs[i] + sigmoid_f(ig) * tanh_f(gg);
                cs[i] = on ? cn : 0.f;
                h[i] = on ? sigmoid_f(og) * tanh_f(cn) : 0.f;
                p += wf[i] * fmaxf(h[i], 0.f);
            }
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) p += __shfl_xor(p, o, 32);
            __half2 * hs = (__half2 *)&H[s][0];
            hs[j0 / 2] = __floats2half2_rn(h[0], h[1]);
            hs[j0 / 2 + 1] = __floats2half2_rn(h[2], h[3]);
            if ((n & 31) == 0 && k >= VAD_WU && on) probs[q - out0] = sigmoid_f(w.bf + p);
        }
        __syncthreads();
    }
}
