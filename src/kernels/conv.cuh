// [tachyscribe] Свёртки и склейка стеков: depthwise слоя, вход (conv 1->8->32, depthwise 7x7), даунсэмплинг, апсэмплинг, сборка
// выхода.
#pragma once
#include "common.cuh"
#include "attn.cuh"

// w = kw + причинная, bs = kb + её смещение
struct DwArg {
    const Blk * blk;
    const __half * x;
    __half * y;
    int d;
    const __half *w, *bs, *kw, *kb, *sc;
};

// причинная (K/2+1) + центрированная (K) * (1 + поправка у краёв), SwooshR; нить = 2 канала (half2), блок = 32 строки, 128 каналов.
// Внутри куска поправки нет, и обе свёртки складываются в одну с весами w; блокам у краёв добавляется поправка * центрированная.
template <int K>
__global__ void __launch_bounds__(64) k_dw(DwArg a) {
    constexpr int LP = K / 2, NR = 32;
    const Blk b = a.blk[blockIdx.x];
    const int d = a.d, ch = blockIdx.y * 128 + threadIdx.x * 2;
    if (ch >= d) return;
    auto w2 = [&](const __half * p) {
        return __ldg((const __half2 *)(p + ch));
    };
    __half2 w[K], v[NR + 2 * LP];
    const __half2 bs = w2(a.bs), *x = (const __half2 *)(a.x + (size_t)(b.st + b.i0 - LP) * d + ch);
    __half2 * y = (__half2 *)(a.y + (size_t)(b.st + b.i0) * d + ch);
#pragma unroll
    for (int i = 0; i < K; ++i) w[i] = w2(a.w + i * d);
#pragma unroll
    for (int i = 0; i < NR + 2 * LP; ++i) {
        const int j = b.i0 + i - LP;
        v[i] = (unsigned)j < (unsigned)b.t ? *(const __half2 *)((const __half *)x + (size_t)i * d) : h2(0.f);
    }
    if (b.i0 >= K && b.i0 + NR <= b.t - K) {
#pragma unroll
        for (int i = 0; i < NR; ++i) {
            __half2 s = bs;
#pragma unroll
            for (int u = 0; u < K; ++u) s = __hfma2(w[u], v[i + u], s);
            *(__half2 *)((__half *)y + (size_t)i * d) = swoosh_r2(s);
        }
        return;
    }
    __half2 k[K];
    const __half2 kb = w2(a.kb);
#pragma unroll
    for (int i = 0; i < K; ++i) k[i] = w2(a.kw + i * d);
#pragma unroll
    for (int i = 0; i < NR; ++i) {
        const int row = b.i0 + i, l = b.t < K || row < K ? row : -1, rr = b.t < K ? K - b.t + row : row >= b.t - K ? row - (b.t - K) : -1;
        if (row >= b.t) return;
        __half2 s = bs, q = kb, e = h2(0.f);
#pragma unroll
        for (int u = 0; u < K; ++u) {
            s = __hfma2(w[u], v[i + u], s);
            q = __hfma2(k[u], v[i + u], q);
        }
        if (l >= 0) e = __hadd2(e, w2(a.sc + l * d));
        if (rr >= 0) e = __hadd2(e, w2(a.sc + (K + rr) * d));
        *(__half2 *)((__half *)y + (size_t)i * d) = swoosh_r2(__hfma2(q, e, s));
    }
}

struct C01Arg {
    const __half * mel;
    __half * y;
    const uint4 * w0;
    const __half * b0;
    const uint4 * w1;
    const __half * b1;
};
// conv 3x3 1->8 (дополнение по частоте 1) -> SwooshR -> conv 3x3 8->32 шаг 2x2 -> SwooshR; блок = 8 строк выхода, 5 варпов.
// Первая: нить = (частота, половина строк), 4 half2 выходов, окно скользит по времени. Вторая — mma fp16: 16 точек x 8 выходов x 8 каналов
// одного отвода.
// w0: [9 отводов][4 пары]; w1: фрагменты B [9 отводов][нить][4 плитки]; выход [строка * 39 + частота][c][4 плитки][пара]
__global__ void __launch_bounds__(160) k_conv01(C01Arg a) {
    __shared__ __align__(16) uint4 S[17][2][40];  // чётные и нечётные частоты врозь: чтение второй свёрткой без конфликтов банков
    const int tid = threadIdx.x, i0 = blockIdx.x * 8, lane = tid & 31, warp = tid >> 5;
    {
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
                __half2 s = *(const __half2 *)&q;
#pragma unroll
                for (int i = 0; i < 9; ++i) {
                    const uint32_t u = word(w[i], c);
                    s = __hfma2(*(const __half2 *)&u, m[i / 3][i % 3], s);
                }
                s = swoosh_r2(s);
                o[c] = *(const uint32_t *)&s;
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
    const int r = lane >> 2, c = lane & 3;
    uint4 w[9];
    uint32_t bb[4];
#pragma unroll
    for (int i = 0; i < 9; ++i) w[i] = __ldg(a.w1 + i * 32 + lane);
#pragma unroll
    for (int t = 0; t < 4; ++t) bb[t] = *(const uint32_t *)(a.b1 + t * 8 + 2 * c);
    for (int ti = warp; ti < 20; ti += 5) {
        const int e0 = ti * 16 + r, e1 = min(e0 + 8, 311), tr0 = e0 / 39, f0 = e0 - tr0 * 39, tr1 = e1 / 39, f1 = e1 - tr1 * 39;
        uint32_t s[4][2];
#pragma unroll
        for (int t = 0; t < 4; ++t) s[t][0] = s[t][1] = bb[t];
#pragma unroll
        for (int x = 0; x < 3; ++x)
#pragma unroll
            for (int y = 0; y < 3; ++y) {
                const uint32_t a0 = ((const uint32_t *)&S[2 * tr0 + x][y & 1][f0 + (y >> 1)])[c],
                               a1 = ((const uint32_t *)&S[2 * tr1 + x][y & 1][f1 + (y >> 1)])[c];
#pragma unroll
                for (int t = 0; t < 4; ++t) mma_f16h(s[t], a0, a1, word(w[x * 3 + y], t));
            }
#pragma unroll
        for (int q = 0; q < 2; ++q) {
            uint32_t o[4];
            const int e = ti * 16 + r + 8 * q;
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                const __half2 z = swoosh_r2(*(const __half2 *)&s[t][q]);
                o[t] = *(const uint32_t *)&z;
            }
            if (e < 312) *(uint4 *)(a.y + ((size_t)i0 * 39 + e) * 32 + c * 8) = make_uint4(o[0], o[1], o[2], o[3]);
        }
    }
}

struct Dw7Arg {
    const Blk * blk;
    const __half * x;
    __half * y;
    const __half *w, *b;
};
// depthwise 7x7 над [строка][19][128], нули за краями; нить = 2 канала, блок = 16 строк (i0 + blockIdx.y * 16 внутри 32)
__global__ void __launch_bounds__(64) k_dw7(Dw7Arg a) {
    constexpr int NR = 16;
    const Blk b = a.blk[blockIdx.x];
    const int ch = threadIdx.x * 2, i0 = b.i0 + blockIdx.y * NR;
    if (i0 >= b.t) return;
    __half2 w[7][7], v[NR + 6][7];
    const __half2 bs = *(const __half2 *)(a.b + ch);
#pragma unroll
    for (int i = 0; i < 49; ++i) w[i / 7][i % 7] = __ldg((const __half2 *)(a.w + i * 128 + ch));
    auto col = [&](int i, int f) -> __half2 {
        const int j = i0 + i - 3;
        return (unsigned)j < (unsigned)b.t ? *(const __half2 *)(a.x + ((size_t)(b.st + j) * 19 + f) * 128 + ch) : h2(0.f);
    };
#pragma unroll
    for (int i = 0; i < NR + 6; ++i) {
#pragma unroll
        for (int q = 0; q < 4; ++q) v[i][q] = h2(0.f);
#pragma unroll
        for (int f = 0; f < 3; ++f) v[i][4 + f] = col(i, f);
    }
    for (int f = 0; f < 19; ++f) {
#pragma unroll
        for (int i = 0; i < NR + 6; ++i) {
#pragma unroll
            for (int q = 0; q < 6; ++q) v[i][q] = v[i][q + 1];
            v[i][6] = f + 3 < 19 ? col(i, f + 3) : h2(0.f);
        }
#pragma unroll
        for (int r = 0; r < NR; ++r) {
            __half2 s = bs;
#pragma unroll
            for (int x = 0; x < 7; ++x)
#pragma unroll
                for (int y = 0; y < 7; ++y) s = __hfma2(w[x][y], v[r + x][y], s);
            if (i0 + r < b.t) *(__half2 *)(a.y + ((size_t)(b.st + i0 + r) * 19 + f) * 128 + ch) = s;
        }
    }
}

struct Seq {
    int st, t;
};  // начало и длина куска на 50 Гц
// Склейка стеков без раскладки на 50 Гц. Вход стека i — U[i-1], где U[i] = o + (повтор Y[i] - o) * comb[i], o = U[i-1] (каналы сверх его
// ширины — нули).
// Раскрыв рекурсию, получаем U[i] = сумма по j <= i от C[i][j][канал] * повтор(Y[j]), а даунсэмплинг повтора — это взвешенная сумма строк
// самого Y[j].
// Таблица C: [7 целей][6 источников][512]; цель 6 — выход энкодера: каналы 0..256 из U5 | 256..384 из U4 | 384..512 из U3.
struct MixCoef {
    const float * comb[6];
    int d[6];
    __half * C;
};
__global__ void k_mixcoef(MixCoef a) {
    const int c = blockIdx.x * 128 + threadIdx.x;
    float u[6][6] = {};
    for (int i = 0; i < 6; ++i) {
        if (c < a.d[i]) {
            const float sc = i ? a.comb[i][c] : 1.f;
            for (int j = 0; j < i; ++j) u[i][j] = c < a.d[i - 1] ? (1 - sc) * u[i - 1][j] : 0.f;
            u[i][i] = sc;
        }
        for (int j = 0; j < 6; ++j) a.C[(i * 6 + j) * 512 + c] = f2h(u[i][j]);
    }
    for (int j = 0; j < 6; ++j) a.C[(36 + j) * 512 + c] = f2h(u[c < 256 ? 5 : c < 384 ? 4 : 3][j]);
}
// n источников, dt — даунсэмплинг цели
struct MixArg {
    const __half * x[6];
    int d[6], ds[6], n;
    const __half * C;
    __half * y;
    int ys, dt;
    const int * grp;
    const Seq * seq;
    float w[8];
};
// нить держит 8 каналов (uint4), блок — 256 нитей подряд по [строка][ширина / 8]; за концом куска повторяется последняя строка
__global__ void k_mix(MixArg a) {
    const int w8 = a.ys >> 3, e = blockIdx.x * 256 + threadIdx.x, i = e / w8, c = (e - i * w8) * 8, g = a.grp[(i * a.dt) >> 3];
    __half2 s[4] = {h2(0.f), h2(0.f), h2(0.f), h2(0.f)};
    if (g >= 0) {
        const Seq q = a.seq[g];
        const int last = q.st + q.t - 1, r0 = i * a.dt;
        if (r0 <= last)
            for (int j = 0; j < a.n; ++j) {
                if (c >= a.d[j]) continue;
                const uint4 cu = __ldg((const uint4 *)(a.C + j * 512 + c));
                const int ds = a.ds[j], nr = max(a.dt / ds, 1), lr = last / ds;
                uint32_t m[4] = {0, 0, 0, 0};
                for (int k = 0; k < nr; ++k) {
                    float w = 0;
                    if (nr == 1)
                        w = 1;
                    else
                        for (int z = 0; z < ds; ++z) w += a.w[k * ds + z];
                    const uint4 u = *(const uint4 *)(a.x[j] + (size_t)min(r0 / ds + k, lr) * a.d[j] + c);
                    const __half2 wh = h2(w);
#pragma unroll
                    for (int z = 0; z < 4; ++z) {
                        const uint32_t p = word(u, z);
                        const __half2 t = __hfma2(wh, *(const __half2 *)&p, *(const __half2 *)&m[z]);
                        m[z] = *(const uint32_t *)&t;
                    }
                }
#pragma unroll
                for (int z = 0; z < 4; ++z) {
                    const uint32_t p = word(cu, z);
                    s[z] = __hfma2(*(const __half2 *)&p, *(const __half2 *)&m[z], s[z]);
                }
            }
    }
    ((uint4 *)a.y)[e] = make_uint4(*(const uint32_t *)&s[0], *(const uint32_t *)&s[1], *(const uint32_t *)&s[2], *(const uint32_t *)&s[3]);
}
