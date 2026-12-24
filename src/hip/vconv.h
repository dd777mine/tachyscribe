// [tachyscribe] Vega 8: вход энкодера conv 3x3 1->8 -> SwooshR -> conv 3x3 8->32 шаг 2x2 -> SwooshR без mma (вместо k_conv01 из
// kernels/conv.cuh: там вторая свёртка — mma f16 с эмуляцией обменами, сброс регистров 1832 байт). Первая свёртка — как у RTX (те же
// нити, окно скользит по времени), вторая: нить = точка выхода (строка, частота) на все 32 канала, 16 сумм half2 (fp16, как mma_f16h RTX);
// веса одинаковы для всей волны — читаются скалярно (SGPR) из естественной раскладки wn [9 отводов][8 входов][16 пар выходов],
// её из фрагментов B RTX (w1) раскладывает k_vc01w перед каждым запуском (288 нитей). Выход — в раскладке RTX:
// [строка * 39 + частота][c][4 плитки][пара] — канал 8t + 2c + j лежит в c * 8 + 2t + j.
#pragma once
#include "../kernels/conv.cuh"

__global__ void __launch_bounds__(320) k_vc01w(const uint4 * __restrict__ w1, __half * __restrict__ wn) {
    const int tid = threadIdx.x;
    if (tid >= 9 * 32) return;
    const int tap = tid >> 5, lane = tid & 31, r = lane >> 2, c = lane & 3;
    const uint4 u = w1[tap * 32 + lane];
    const uint32_t ws[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
    for (int t = 0; t < 4; ++t) {
        __half2 h;
        __builtin_memcpy(&h, &ws[t], 4);
        const int co = 8 * t + r;
        wn[(tap * 8 + 2 * c) * 32 + co] = __low2half(h);
        wn[(tap * 8 + 2 * c + 1) * 32 + co] = __high2half(h);
    }
}

__global__ void __launch_bounds__(320) k_vconv01(C01Arg a, const __half2 * __restrict__ wn) {
    __shared__ __align__(16) uint4 S[17][2][40];  // чётные и нечётные частоты врозь (как у RTX)
    const int tid = threadIdx.x, i0 = blockIdx.x * 8;
    if (tid < 160) {  // первая свёртка — дословно k_conv01
        const int f = tid % 80, hf = tid / 80, t0 = hf * 9, t1 = hf ? 17 : 9;
        uint4 w[9];
        const uint4 b = *(const uint4 *)a.b0;
        __half2 m[3][3];
#pragma unroll
        for (int i = 0; i < 9; ++i) w[i] = __ldg(a.w0 + i);
        auto row = [&](__half2(&q)[3], int tr) {
            const __half * p = a.mel + (size_t)(i0 * 2 + tr) * 80 + f;
            q[0] = f > 0 ? __half2half2(p[-1]) : h2(0.f);
            q[1] = __half2half2(p[0]);
            q[2] = f < 79 ? __half2half2(p[1]) : h2(0.f);
        };
        row(m[0], t0);
        row(m[1], t0 + 1);
        for (int tr = t0; tr < t1; ++tr) {
            row(m[2], tr + 2);
            uint32_t o[4];
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const uint32_t q = word(b, c);
                __half2 s;
                __builtin_memcpy(&s, &q, 4);
#pragma unroll
                for (int i = 0; i < 9; ++i) {
                    const uint32_t u = word(w[i], c);
                    __half2 wh;
                    __builtin_memcpy(&wh, &u, 4);
                    s = __hfma2(wh, m[i / 3][i % 3], s);
                }
                s = swoosh_r2(s);
                __builtin_memcpy(&o[c], &s, 4);
            }
            S[tr][f & 1][f >> 1] = make_uint4(o[0], o[1], o[2], o[3]);
#pragma unroll
            for (int y = 0; y < 3; ++y) {
                m[0][y] = m[1][y];
                m[1][y] = m[2][y];
            }
        }
    }
    __syncthreads();
    if (tid >= 312) return;
    const int tr0 = tid / 39, f0 = tid - tr0 * 39;
    __half2 acc[16];
#pragma unroll
    for (int p = 0; p < 16; ++p) acc[p] = __ldg((const __half2 *)a.b1 + p);
#pragma unroll
    for (int x = 0; x < 3; ++x)
#pragma unroll
        for (int y = 0; y < 3; ++y) {
            const uint4 sv = S[2 * tr0 + x][y & 1][f0 + (y >> 1)];
            __half2 sh[4];
            __builtin_memcpy(sh, &sv, 16);
            const __half2 * wt = wn + (x * 3 + y) * 8 * 16;
#pragma unroll
            for (int ci = 0; ci < 8; ++ci) {
                const __half2 v = ci & 1 ? __high2half2(sh[ci >> 1]) : __low2half2(sh[ci >> 1]);
#pragma unroll
                for (int p = 0; p < 16; ++p) acc[p] = __hfma2(v, wt[ci * 16 + p], acc[p]);
            }
        }
    uint4 * y = (uint4 *)(a.y + ((size_t)i0 * 39 + tid) * 32);
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        __half2 o[4];
#pragma unroll
        for (int t = 0; t < 4; ++t) o[t] = swoosh_r2(acc[t * 4 + c]);
        uint4 u;
        __builtin_memcpy(&u, o, 16);
        y[c] = u;
    }
}
