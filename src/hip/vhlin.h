// [tachyscribe] Vega 8: путь A8/W8 (декодер и прочие слои 8 бит) — веса fp16 без поворота и без квантования, суммы fp32.
// На RTX это mma s8 через две плоскости s4; на Веге без тензорных ядер целый путь A8 дорог (4 прохода W4A4), а слои декодера малы
// (M <= число кусков), их время — чтение весов. Точность не ниже A8/W8 RTX.
// Веса (Loader::lin, vg = 3): [Kp][Np] half, столбцы в порядке упаковки RTX (perm), строки k >= K — нули; ParH.s = 1.
// Раскладка нитей как у k_vgemm: волна — 8 строк x 128 столбцов (нить — пара), группа — 8 волн; эпилог общий (vtail).
#pragma once
#include "vlin.h"

DEV const __half * vrow(const LinArg & a, int m, int k) {  // 8 подряд идущих входов строки m с k (как ld в k_vq)
    if (!a.conv) return a.x + (size_t)m * a.xs + k;
    const int tr = m / 19, f = m - tr * 19, ta = k / 96, kb = k - ta * 96, tb = kb >> 5, ci = kb & 31;
    return a.x + ((size_t)(tr + ta) * 39 + 2 * f + tb) * 32 + ci;
}
DEV const __half * vrow(const FfArg & a, int m, int k) {
    return a.x + (size_t)m * a.xs + k;
}

// 8 входов строки -> float, сверх lim — нули. Распаковка через memcpy в __half2: чтение uint4 как (const __half *) ROCm 6.3 собирал
// неверно (строки 4..7 волны грузились одним ushort в общий регистр — порча кусков в dproj декодера, LOG 2026-12-07)
DEV void vunpack(const __half * p, int lim, float (&x)[8]) {
    const uint4 u = *(const uint4 *)p;
    __half2 h[4];
    __builtin_memcpy(h, &u, 16);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 f = __half22float2(h[i]);
        x[2 * i] = 2 * i < lim ? f.x : 0.f;
        x[2 * i + 1] = 2 * i + 1 < lim ? f.y : 0.f;
    }
}

template <int EPI, int NF, class Arg>
__global__ void __launch_bounds__(512) k_hgemm(Arg a, const __half2 * __restrict__ W, int N, int N32, const ParH * __restrict__ Pp, int Np,
                                               int M) {
    constexpr int RW = 8;
    const int lane = threadIdx.x & 63, wv = __builtin_amdgcn_readfirstlane(threadIdx.x >> 6), nt = blockIdx.x, blk = blockIdx.y * 8 + wv;
    if (blk * RW >= M) return;
    const int K0 = a.K0, NP2 = Np >> 1;
    const __half2 * w = W + nt * 64 + lane;
    float acc[RW][2] = {};
    for (int k = 0; k < K0; k += 8) {
        float2 wf[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) wf[j] = __half22float2(w[(size_t)(k + j) * NP2]);
        const int lim = K0 - k;  // хвост K: входы сверх K0 не читаются как числа (там может быть что угодно)
#pragma unroll
        for (int r = 0; r < RW; ++r) {
            float x[8];
            vunpack(vrow(a, blk * RW + r, k), lim, x);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                acc[r][0] = fmaf(x[j], wf[j].x, acc[r][0]);
                acc[r][1] = fmaf(x[j], wf[j].y, acc[r][1]);
            }
        }
    }
    const int T = nt * 16 + (lane >> 2), c = lane & 3;
    float2 s = make_float2(0.f, 0.f), b = s;
    if (T * 8 < N32) {
        const ParH & P = Pp[(size_t)(T >> 2) * 4 + c];
        s = __half22float2(P.s[T & 3]);
        b = __half22float2(P.b[T & 3]);
    }
    __half2 z[RW];
#pragma unroll
    for (int r = 0; r < RW; ++r) z[r] = __floats2half2_rn(acc[r][0] * s.x + b.x, acc[r][1] * s.y + b.y);
    vtail<EPI, NF>(a, Pp, N, T, blk, M, z);
}

// малые M (<= 8, шаг декодера): восемь волн группы делят K, суммы складываются через LDS — веса столбцов читают все волны разом
template <int EPI, int NF, class Arg>
__global__ void __launch_bounds__(512) k_hgemm_s(Arg a, const __half2 * __restrict__ W, int N, int N32, const ParH * __restrict__ Pp, int Np,
                                                 int M) {
    constexpr int RW = 8;
    __shared__ float red[8][RW][2][64];
    const int lane = threadIdx.x & 63, wv = __builtin_amdgcn_readfirstlane(threadIdx.x >> 6), nt = blockIdx.x;
    const int K0 = a.K0, NP2 = Np >> 1, ch = (K0 + 63) / 64 * 8, k0 = wv * ch, k1 = min(K0, k0 + ch);
    const __half2 * w = W + nt * 64 + lane;
    float acc[RW][2] = {};
    for (int k = k0; k < k1; k += 8) {
        float2 wf[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) wf[j] = __half22float2(w[(size_t)(k + j) * NP2]);
        const int lim = K0 - k;
#pragma unroll
        for (int r = 0; r < RW; ++r) {
            if (r >= M) break;
            float x[8];
            vunpack(vrow(a, r, k), lim, x);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                acc[r][0] = fmaf(x[j], wf[j].x, acc[r][0]);
                acc[r][1] = fmaf(x[j], wf[j].y, acc[r][1]);
            }
        }
    }
#pragma unroll
    for (int r = 0; r < RW; ++r) {
        red[wv][r][0][lane] = acc[r][0];
        red[wv][r][1][lane] = acc[r][1];
    }
    __syncthreads();
    if (wv != 0) return;
    const int T = nt * 16 + (lane >> 2), c = lane & 3;
    float2 s = make_float2(0.f, 0.f), b = s;
    if (T * 8 < N32) {
        const ParH & P = Pp[(size_t)(T >> 2) * 4 + c];
        s = __half22float2(P.s[T & 3]);
        b = __half22float2(P.b[T & 3]);
    }
    __half2 z[RW];
#pragma unroll
    for (int r = 0; r < RW; ++r) {
        float u0 = 0.f, u1 = 0.f;
#pragma unroll
        for (int q = 0; q < 8; ++q) {
            u0 += red[q][r][0][lane];
            u1 += red[q][r][1][lane];
        }
        z[r] = __floats2half2_rn(u0 * s.x + b.x, u1 * s.y + b.y);
    }
    vtail<EPI, NF>(a, Pp, N, T, 0, M, z);
}
