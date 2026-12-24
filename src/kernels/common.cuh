// [tachyscribe] Общее для ядер: mma, поворот Адамара, квантование строк в плоскости int4.
#pragma once
#if defined(__HIPCC__)
#include "../hip/cuda2hip.h"
#else
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#endif
#include <cstdint>
#include "../rot.h"

#ifndef A4_STEP  // шаг A4 в долях среднего |x| строки; для подбора собирать с XFLAGS=-DA4_STEP=0.45f и SUF
#define A4_STEP 0.48f  // [2026-12-04] решение пользователя: 0.48 вместо 0.42 (WER −0.42/−0.22 пп, скорость та же)
#endif

#ifdef CLKS  // диагностика: такты по фазам ядра (первый варп блока)
__device__ unsigned long long g_clk[16];
#define CLK0 long long ck_ = clock64()
#define CLK(i)                                                                                                                             \
    do {                                                                                                                                   \
        const long long n_ = clock64();                                                                                                    \
        if (threadIdx.x == 0) atomicAdd(&g_clk[i], (unsigned long long)(n_ - ck_));                                                        \
        ck_ = n_;                                                                                                                          \
    } while (0)
#else
#define CLK0
#define CLK(i)
#endif
#define BMR 64  // строк на блок GEMM
#define CK(x)                                                                                                                              \
    do {                                                                                                                                   \
        cudaError_t e_ = (x);                                                                                                              \
        if (e_ != cudaSuccess) {                                                                                                           \
            fprintf(stderr, "[tachyscribe] CUDA %s: %s (%s:%d)\n", #x, cudaGetErrorString(e_), __FILE__, __LINE__);                 \
            exit(1);                                                                                                                       \
        }                                                                                                                                  \
    } while (0)
#define DEV __device__ __forceinline__

// Параметры выходов GEMM: [группа 32 выходов][c] — всё, что нужно нити (r, c) для её четырёх пар (плитки 4g+0..3, столбцы 8t+2c, 8t+2c+1).
// s — масштаб весов, b — смещение, p0, p1 — параметры эпилога (bypass, BiasNorm)
struct ParH {
    __half2 s[4], b[4], p0[4], p1[4];
};

#ifdef NOW  // диагностика: веса не читаются
DEV uint4 ldw(const uint4 * p) {
    const uint32_t x = (uint32_t)(size_t)p;
    return make_uint4(x, x + 1, x + 2, x + 3);
}
#else
DEV uint4 ldw(const uint4 * p) {
    return __ldg(p);
}
#endif
DEV void mma_s4(int & c0, int & c1, uint32_t a, uint32_t b) {
#ifdef NOMMA
    c0 ^= a;
    c1 ^= b;
    return;
#endif
#ifdef TA_HIP
    ta_mma_s4(c0, c1, a, b);
#else
    asm volatile("mma.sync.aligned.m8n8k32.row.col.s32.s4.s4.s32 {%0,%1}, {%2}, {%3}, {%0,%1};\n" : "+r"(c0), "+r"(c1) : "r"(a), "r"(b));
#endif
}
// C[16][8] += A[16][8] (строки) * B[8][8] (столбцы), fp16 -> fp32
DEV void mma_f16(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t b) {
#ifdef TA_HIP
    float d[4];
    ta_mma16(d, a0, a1, b);
    for (int i = 0; i < 4; ++i) c[i] += d[i];
#else
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(b));
#endif
}
DEV float i2f_fast(int x) {
    return __int_as_float(x + 0x4B400000) - 12582912.f;
}  // |x| < 2^22
template <int PA>
DEV float i2f(int x) {
    return PA == 1 ? i2f_fast(x) : (float)x;
}  // A4: |сумма| < 2^22
DEV float h2f(__half h) {
    return __half2float(h);
}
DEV __half f2h(float f) {
    return __float2half_rn(f);
}
DEV float sigmoid_f(float x) {
    return 1.f / (1.f + exp2f(-1.44269504f * x));
}
DEV float tanh_f(float x) {
    return 2.f * sigmoid_f(2.f * x) - 1.f;
}
DEV __half2 h2(float a) {
    return __half2half2(__float2half_rn(a));
}
DEV __half2 hsat2(__half2 a, __half2 b, __half2 c) {  // clamp(a * b + c, 0, 1) одной командой
    uint32_t r;
#ifdef TA_HIP
    asm("v_pk_fma_f16 %0, %1, %2, %3 clamp" : "=v"(r) : "v"(*(uint32_t *)&a), "v"(*(uint32_t *)&b), "v"(*(uint32_t *)&c));
#else
    asm("fma.rn.sat.f16x2 %0, %1, %2, %3;" : "=r"(r) : "r"(*(uint32_t *)&a), "r"(*(uint32_t *)&b), "r"(*(uint32_t *)&c));
#endif
    return *(__half2 *)&r;
}
// Swoosh(x) = softplus(x - s) - 0.08 x - c = 0.42 x + 0.5 |x - s| + g(|x - s|) - 0.5 s - c, g(a) = ln(1 + e^-a) — полином от t = 1 - a/7
// (ошибка 0.0011)
DEV __half2 swoosh2(__half2 x, float s, float c) {
    const __half2 a = __habs2(__hsub2(x, h2(s))), t = hsat2(a, h2(-1.f / 7), h2(1.f));
    __half2 g = __hfma2(t, h2(0.847733f), h2(0.0128344f));
    g = __hfma2(g, t, h2(-0.358233f));
    g = __hfma2(g, t, h2(0.197702f));
    g = __hfma2(g, t, h2(-0.0057451f));
    g = __hfma2(g, t, h2(-0.5f * s - c));
    return __hfma2(x, h2(0.42f), __hfma2(a, h2(0.5f), g));
}
DEV __half2 swoosh_l2(__half2 x) {
    return swoosh2(x, 4.f, 0.035f);
}
DEV __half2 swoosh_r2(__half2 x) {
    return swoosh2(x, 1.f, 0.3132617f);
}
// s(a) = 1 / (1 + e^a), a >= 0: полином от t = 1 - a/7 (ошибка 0.0023); без перехода в fp32 и блока MUFU
DEV __half2 sig_tail(__half2 a) {
    const __half2 t = hsat2(a, h2(-1.f / 7), h2(1.f));
    __half2 g = __hfma2(t, h2(-1.603943f), h2(4.374717f));
    g = __hfma2(g, t, h2(-3.082269f));
    g = __hfma2(g, t, h2(0.8710301f));
    g = __hfma2(g, t, h2(-0.05720429f));
    return __hmul2(g, t);
}
DEV __half2 sgn2(__half2 x, __half2 g) {
    const uint32_t r = *(uint32_t *)&x ^ (*(uint32_t *)&g & 0x80008000u);
    return *(const __half2 *)&r;
}
// пары (значение, затвор) двух столбцов -> значение * sigmoid(затвор) или значение * tanh(затвор)
template <int TANH>
DEV __half2 gate2(__half2 z0, __half2 z1) {
    const uint32_t a = *(uint32_t *)&z0, b = *(uint32_t *)&z1, vu = (a & 0xffffu) | (b << 16), gu = (a >> 16) | (b & 0xffff0000u);
    const __half2 v = *(const __half2 *)&vu, g = *(const __half2 *)&gu;
    if (TANH) return __hmul2(v, sgn2(__hfma2(sig_tail(__hmul2(__habs2(g), h2(2.f))), h2(-2.f), h2(1.f)), g));
    return __hmul2(v, __hadd2(sgn2(__hsub2(h2(0.5f), sig_tail(__habs2(g))), g), h2(0.5f)));
}
DEV float swoosh_r(float x) {
    const float a = fabsf(x - 1.f), t = __saturatef(1.f - a * (1.f / 7));
    const float g = ((((0.847733f * t + 0.0128344f) * t - 0.358233f) * t + 0.197702f) * t - 0.0057451f) * t;
    return 0.42f * x + 0.5f * a + g - 0.8132617f;
}

// Квантование строк r0.. блока в плоскости int4 (8 варпов = 64 строки за вызов): варп берёт 8 строк, строка на 4 нити, у нити KB групп по
// 16 half2: бабочки внутри нити,
// затем H4 между четырьмя нитями строки; масштаб общий на строку. ld(строка, G) -> восьмёрка элементов fp16 номер G (0..16*KB-1).
// A4: шаг A4_STEP (0.48) * среднее |x| (= 0.38 sigma); A8: шаг max / 119. Раскладка: As[плоскость][блок][строка][16 слов], sA — шаг в
// исходном масштабе.
template <int PA, int KB, int R, class LD>
DEV void quant_rows(uint4 (*As)[KB][R][4], float * sA, LD ld, int r0 = 0) {
    const int lane = threadIdx.x & 31, q = lane & 3, row = r0 + (threadIdx.x >> 5) * 8 + (lane >> 2);
    if (row >= R) return;
#ifdef NOQ
    for (int c = 0; c < KB; ++c) As[0][c][row][q] = make_uint4(row, q, c, lane);
    sA[row] = 1.f;
    return;
#endif
    __half2 v[KB][16];
#pragma unroll
    for (int u = 0; u < KB; ++u)
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint4 x = ld(row, rot_src(KB, u, q, i));
            v[u][4 * i] = *(const __half2 *)&x.x;
            v[u][4 * i + 1] = *(const __half2 *)&x.y;
            v[u][4 * i + 2] = *(const __half2 *)&x.z;
            v[u][4 * i + 3] = *(const __half2 *)&x.w;
        }
#pragma unroll
    for (int u = 0; u < KB; ++u)
#pragma unroll
        for (int s = 0; s < 4; ++s)
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                const int h = 8 >> s;
                if (i & h) continue;
                const __half2 p = __hadd2(v[u][i], v[u][i + h]), r = __hsub2(v[u][i], v[u][i + h]);
                if (rot_swp(s, i)) {
                    v[u][i] = r;
                    v[u][i + h] = p;
                } else {
                    v[u][i] = p;
                    v[u][i + h] = r;
                }
            }
#pragma unroll
    for (int h = 1; h < 4; h <<= 1) {  // H4 между четырьмя нитями строки: все обмены ступени пачкой, потом сложения
        const __half2 sg = h2(q & h ? -1.f : 1.f);
        uint32_t o[KB][16];
#pragma unroll
        for (int u = 0; u < KB; ++u)
#pragma unroll
            for (int i = 0; i < 16; ++i) o[u][i] = __shfl_xor_sync(0xffffffffu, *(uint32_t *)&v[u][i], h);
#pragma unroll
        for (int u = 0; u < KB; ++u)
#pragma unroll
            for (int i = 0; i < 16; ++i) v[u][i] = __hfma2(v[u][i], sg, *(const __half2 *)&o[u][i]);
    }
    float st;
    if (PA == 1) {
        float s = 0;
#pragma unroll
        for (int u = 0; u < KB; ++u) {
            __half2 a = __habs2(v[u][0]);
#pragma unroll
            for (int i = 1; i < 16; ++i) a = __hadd2(a, __habs2(v[u][i]));
            const float2 f = __half22float2(a);
            s += f.x + f.y;
        }
        s += __shfl_xor_sync(0xffffffffu, s, 1);
        s += __shfl_xor_sync(0xffffffffu, s, 2);
        st = A4_STEP / (128 * KB) * s;
    } else {
        uint32_t m = 0;
#pragma unroll
        for (int u = 0; u < KB; ++u)
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                const uint32_t x = *(uint32_t *)&v[u][i];
                m = max(m, max(x & 0x7fffu, (x >> 16) & 0x7fffu));
            }
        m = max(m, __shfl_xor_sync(0xffffffffu, m, 1));
        m = max(m, __shfl_xor_sync(0xffffffffu, m, 2));
        const uint16_t mh = (uint16_t)m;
        st = h2f(*(const __half *)&mh) * (1.f / 119.f);
    }
    if (q == 0) sA[row] = st * ROT_NORM;
    const __half2 inv = h2(st > 1e-5f ? (PA == 1 ? 1.f / 15 : 1.f) / st : 0.f);
#pragma unroll
    for (int u = 0; u < KB; ++u) {
        uint32_t lo[4], hi[4];
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            uint32_t l = 0, h = 0;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                __half2 z;
                // зажим -8..7 через насыщение [0, 1]
                if (PA == 1)
                    z = __hfma2(hsat2(v[u][4 * w + i], inv, h2(8.f / 15)), h2(15.f), h2(1528.f));
                else
                    z = __hfma2(v[u][4 * w + i], inv, h2(1536.f));
                const uint32_t x = *(uint32_t *)&z;
                l |= (x & 0x000F000Fu) << (4 * i);
                if (PA == 2) h |= (((x + 0x00080008u) >> 4) & 0x000F000Fu) << (4 * i);
            }
            lo[w] = l;
            hi[w] = h;
        }
        As[0][u][row][q] = make_uint4(lo[0], lo[1], lo[2], lo[3]);
        if (PA == 2) As[PA - 1][u][row][q] = make_uint4(hi[0], hi[1], hi[2], hi[3]);
    }
}

DEV __half2 i2h2(int a, int b) {  // два int32 -> half2 (|x| < 65504): два I2F (отдельный блок, не мешают mma) и склейка
    uint16_t x, y;
#ifdef TA_HIP
    const __half hx = __float2half_rn((float)a), hy = __float2half_rn((float)b);
    __builtin_memcpy(&x, &hx, 2);
    __builtin_memcpy(&y, &hy, 2);
#else
    asm("cvt.rn.f16.s32 %0, %1;" : "=h"(x) : "r"(a));
    asm("cvt.rn.f16.s32 %0, %1;" : "=h"(y) : "r"(b));
#endif
    const uint32_t r = (uint32_t)x | (uint32_t)y << 16;
    return *(const __half2 *)&r;
}
// сумма int4-ядер -> значение fp16: t * шаг строки * масштаб выхода + смещение
template <int PA>
DEV __half2 acc2h(const int (&t)[2], float sa, __half2 ps, __half2 pb) {
    if (PA == 1) return __hfma2(__hmul2(i2h2(t[0], t[1]), h2(sa)), ps, pb);
    const float2 s = __half22float2(ps), b = __half22float2(pb);
    return __floats2half2_rn((float)t[0] * sa * s.x + b.x, (float)t[1] * sa * s.y + b.y);
}
DEV void bfly16(__half2 (&v)[16]) {  // четыре ступени поворота внутри нити
#pragma unroll
    for (int s = 0; s < 4; ++s)
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const int h = 8 >> s;
            if (i & h) continue;
            const __half2 p = __hadd2(v[i], v[i + h]), r = __hsub2(v[i], v[i + h]);
            if (rot_swp(s, i)) {
                v[i] = r;
                v[i + h] = p;
            } else {
                v[i] = p;
                v[i + h] = r;
            }
        }
}

DEV uint32_t word(const uint4 & v, int s) {
    return s == 0 ? v.x : s == 1 ? v.y : s == 2 ? v.z : v.w;
}

// проходы по парам плоскостей (Горнер): между уровнями аккумулятор сдвигается на 4 бита
template <int PA, int PW, class P, class S>
DEV void planes(P pass, S shl4) {
    if (PA == 2 && PW == 2) {
        pass(1, 1);
        shl4();
        pass(1, 0);
        pass(0, 1);
        shl4();
        pass(0, 0);
    } else if (PA == 2) {
        pass(1, 0);
        shl4();
        pass(0, 0);
    } else if (PW == 2) {
        pass(0, 1);
        shl4();
        pass(0, 0);
    } else
        pass(0, 0);
}
