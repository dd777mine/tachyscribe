// [tachyscribe] GEMM на INT4-тензорных ядрах Turing (mma m8n8k32.s4): вход и выход fp16, квантование внутри блока.
//   k_lin  — один слой: K <= 512, N любое; поворот на всю ширину K, один масштаб на строку, эпилоги (GLU, остаток, SwooshR);
//   слитный FF и широкий вход — в ff.cuh.
// Плоскости: PA = 1 -> A4, 2 -> A8; PW = 1 -> W4, 2 -> W8. Блок: 8 варпов (2 по строкам x 4 по выходам); 64 строки (128 медленнее: 242 мс
// против 222 — на SM остаётся один блок, задержки не прячутся).
#pragma once
#include "common.cuh"

enum { L_RAW = 0, L_TANH = 1, L_SIGM = 2, L_ADD = 3, L_SWR = 4, L_SWL = 5, L_PAIR = 6, L_ATT = 7 };
struct LinArg {
    const __half * x;
    int xs, K0;  // вход [M][xs], берутся K0 первых столбцов
    const uint4 * W;
    const ParH * P;
    int N, N32;
    __half * y;
    int ys;  // выход; L_ADD: y += результат
    int epi, NG, ng;  // L_SIGM: столбцы — пары (значение, затвор) -> v * sigmoid(g)
            // L_PAIR: V самовнимания (по 16 столбцов на голову) фрагментами B следующей mma: [M/8][H][нить][2 плитки], NG = H
            // L_ATT: q (H*32) -> y, k (H*32) -> y2 фрагментами B [M/8][H][нить][4 шага], pq (H*4) -> y после q; NG = H
            // L_TANH: первые NG столбцов — пары, v * tanh(g) -> y фрагментами [M/8][ng][нить][4 плитки], z -> y2 [M][ys]
    __half * y2;
    int conv;  // 1: вход — изображение [строка][39][32], K = 9 * 32, 19 столбцов на строку
    int ny;  // на сколько блоков поделены выходы (мало строк — иначе часть SM стоит)
};

template <int PA>
__host__ __device__ constexpr int lin_rows() {
    return 64;
}
template <int PA, int PW, int KB, int EPI>
__global__ void __launch_bounds__(256) k_lin(LinArg a) {
    constexpr int R = lin_rows<PA>(), MI = R / 16;  // плиток m8 на варп
    __shared__ __align__(16) uint4 As[PA][KB][R][4];
    __shared__ float sA[R];
#ifdef NOX
    const int m0 = blockIdx.x % 16 * R,
#else
    const int m0 = blockIdx.x * R,
#endif
              lane = threadIdx.x & 31, warp = threadIdx.x >> 5, wm = warp & 1, wn = warp >> 1;
    const int r = lane >> 2, c = lane & 3;
    auto ld = [&](int row, int G) -> uint4 {
        const int k = G * 8, m = m0 + row;
        if (k >= a.K0) return make_uint4(0, 0, 0, 0);
        if (!a.conv) return *(const uint4 *)(a.x + (size_t)m * a.xs + k);
        const int tr = m / 19, f = m - tr * 19, ta = k / 96, kb = k - ta * 96, tb = kb >> 5, ci = kb & 31;
        return *(const uint4 *)(a.x + ((size_t)(tr + ta) * 39 + 2 * f + tb) * 32 + ci);
    };
#pragma unroll 1
    for (int r0 = 0; r0 < R; r0 += 64) quant_rows<PA, KB, R>(As, sA, ld, r0);
    __syncthreads();
    const int mr = wm * (R / 2) + r, N8 = a.N32 / 8;
    float sa[MI];
#pragma unroll
    for (int i = 0; i < MI; ++i) sa[i] = sA[mr + i * 8];
    const int ng = (N8 + 15) / 16, te = min(ng * (int)(blockIdx.y + 1) / a.ny * 16, N8);
    for (int t0 = ng * (int)blockIdx.y / a.ny * 16 + wn * 4; t0 < te; t0 += 16) {
        int acc[MI][4][2] = {};
        planes<PA, PW>(
                [&](int pa, int pw) {
#pragma unroll
                    for (int b = 0; b < KB; ++b) {
                        uint4 fa[MI], fb[4];
#pragma unroll
                        for (int i = 0; i < 4; ++i) fb[i] = ldw(a.W + (((size_t)pw * N8 + t0 + i) * KB + b) * 32 + lane);
#pragma unroll
                        for (int i = 0; i < MI; ++i) fa[i] = As[pa][b][mr + i * 8][c];
#pragma unroll
                        for (int s = 0; s < 4; ++s)
#pragma unroll
                            for (int mi = 0; mi < MI; ++mi)
#pragma unroll
                                for (int ni = 0; ni < 4; ++ni) mma_s4(acc[mi][ni][0], acc[mi][ni][1], word(fa[mi], s), word(fb[ni], s));
                    }
                },
                [&] {
#pragma unroll
                    for (int mi = 0; mi < MI; ++mi)
#pragma unroll
                        for (int ni = 0; ni < 4; ++ni) {
                            acc[mi][ni][0] <<= 4;
                            acc[mi][ni][1] <<= 4;
                        }
                });
        if (t0 * 8 >= a.N) continue;
        // L_RAW, L_ADD, L_SWR, L_SIGM: столбцы весов переставлены при упаковке (perm) — четыре пары нити лежат в памяти подряд, 16 байт
        // одной командой
        const ParH & P = a.P[(size_t)(t0 >> 2) * 4 + c];
        const uint4 us = *(const uint4 *)P.s, ub = *(const uint4 *)P.b;
        const __half2 *ps = (const __half2 *)&us, *pb = (const __half2 *)&ub;
#pragma unroll
        for (int mi = 0; mi < MI; ++mi) {
            const int m = m0 + mr + mi * 8;
            __half * y = a.y + (size_t)m * a.ys;
            __half2 z[4];
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) z[ni] = acc2h<PA>(acc[mi][ni], sa[mi], ps[ni], pb[ni]);
            const int o = t0 * 8 + 8 * c;
            if (EPI == L_RAW || EPI == L_SWR) {
                if (EPI == L_SWR) {
                    z[0] = swoosh_r2(z[0]);
                    z[1] = swoosh_r2(z[1]);
                    z[2] = swoosh_r2(z[2]);
                    z[3] = swoosh_r2(z[3]);
                }
                *(uint4 *)(y + o) = *(const uint4 *)z;
            } else if (EPI == L_ADD) {
                const uint4 x = *(const uint4 *)(y + o);
                const __half2 * q = (const __half2 *)&x;
                __half2 w[4];
#pragma unroll
                for (int ni = 0; ni < 4; ++ni) w[ni] = __hadd2(z[ni], q[ni]);
                *(uint4 *)(y + o) = *(const uint4 *)w;
            } else if (EPI == L_SIGM) {
                __half2 w[2];
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    if (PA == 1) {
                        w[j] = gate2<0>(z[2 * j], z[2 * j + 1]);
                        continue;
                    }
                    const float2 f = __half22float2(z[2 * j]), g = __half22float2(z[2 * j + 1]);
                    w[j] = __floats2half2_rn(f.x * sigmoid_f(f.y), g.x * sigmoid_f(g.y));
                }
                *(uint2 *)(y + (o >> 1)) = *(const uint2 *)w;
            } else if (EPI == L_SWL) {
#pragma unroll
                for (int ni = 0; ni < 4; ++ni) *(__half2 *)(y + (t0 + ni) * 8 + 2 * c) = swoosh_l2(z[ni]);
            } else if (EPI == L_PAIR || (EPI == L_TANH && t0 * 8 < a.NG)) {
                // V фрагментами B: нити нужны пары (m, m+1) одного столбца, а у неё пара столбцов одной строки — обмен со строкой-соседкой
                if (EPI == L_TANH) {  // пары (значение, затвор) -> v * tanh(g)
#pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        if (PA == 1) {
                            z[j] = gate2<1>(z[2 * j], z[2 * j + 1]);
                            continue;
                        }
                        const float2 f = __half22float2(z[2 * j]), g = __half22float2(z[2 * j + 1]);
                        z[j] = __floats2half2_rn(f.x * tanh_f(f.y), g.x * tanh_f(g.y));
                    }
                }
                constexpr int NV = EPI == L_TANH ? 2 : 4;
                uint32_t v[4];
                const int odd = r & 1, l2 = (2 * c + odd) * 4 + (r >> 1);
#pragma unroll
                for (int j = 0; j < NV; ++j) {
                    const uint32_t x = *(const uint32_t *)&z[j], e = __shfl_xor_sync(0xffffffffu, x, 4);
                    v[j] = odd ? (e >> 16) | (x & 0xffff0000u) : (x & 0xffffu) | (e << 16);
                }
                if (EPI == L_PAIR) {  // группа 32 столбцов = две головы по 16
                    uint2 * p = (uint2 *)a.y + ((size_t)(m >> 3) * a.NG + (t0 >> 1)) * 32 + l2;
                    if (t0 * 8 < a.NG * 16) p[0] = make_uint2(v[0], v[1]);
                    if (t0 * 8 + 16 < a.NG * 16) p[32] = make_uint2(v[2], v[3]);
                } else {
                    const int G = t0 >> 2;
                    ((uint2 *)a.y)[(((size_t)(m >> 3) * a.ng + (G >> 1)) * 32 + l2) * 2 + (G & 1)] = make_uint2(v[0], v[1]);
                }
            } else if (EPI == L_TANH)
                *(uint4 *)(a.y2 + (size_t)m * a.ys + t0 * 8 - a.NG + 8 * c) = *(const uint4 *)z;
            else if (EPI == L_ATT) {
                const int h = t0 >> 2, H = a.NG;
                if (h < H)
                    *(uint4 *)(y + h * 32 + c * 8) = *(const uint4 *)z;
                else if (h < 2 * H)
                    ((uint4 *)a.y2)[((size_t)(m >> 3) * H + h - H) * 32 + lane] = *(const uint4 *)z;
                else
#pragma unroll
                    for (int ni = 0; ni < 4; ++ni) {
                        const int n = (t0 + ni) * 8 + 2 * c;
                        if (n < a.N) *(__half2 *)(y + n - H * 32) = z[ni];
                    }
            }
        }
    }
}
