// [tachyscribe] Внимание без матрицы P в памяти: оценка s = Q*K^T + pq*Pos(j-i) считается в регистрах (mma fp16) прямо в раскладке
// операнда A следующей mma, поэтому P*V идёт сразу. Отдельный лёгкий проход k_lse даёт log2(сумма 2^s) на строку и голову.
// Все оценки — в единицах log2 (множитель 1/ln2 внесён в веса Q и таблицу Pos при загрузке). Блок строк одного куска — Blk.
#pragma once
#include "common.cuh"

// начало куска в строках стека, длина, первая строка блока (шаг 64 или 32), длина до кратного 8
struct Blk {
    int st, t, i0, tp;
};
struct AttArg {
    const __half * q;
    int qs, H;  // [R][H*32 (q: голова, c, 4 шага, пара) | H*4 (pq)]
    const uint4 * k;  // ключи фрагментами B: [R/8][H][нить][шаг] half2 (раскладку пишет эпилог L_ATT ядра k_lin)
    const __half * pos;
    int pmax;  // [H][2 чётности][pmax + 4][4][2]: пары (v, v+1), v = j - i + pmax
    const Blk * blk;
    float * lse;  // [R][H]
    // V фрагментами B: самовнимание [R/8][H][нить][2 плитки], нелинейное [R/8][ng][нить][4 плитки]
    const __half *v, *z;
    __half * o;
    // выход: самовнимание [R][H][c][2 плитки][пара], нелинейное (и z) [R][группа 32][c][4 плитки][пара]
    int os, ng;
};
// ключи идут плитками по 8 от начала, выровненного на 8 в общей нумерации строк стека; чужие ключи обнуляются маской

// накопление в fp16: c[0] — строка r, c[1] — строка r + 8, столбцы 2c, 2c+1
DEV void mma_f16h(uint32_t (&c)[2], uint32_t a0, uint32_t a1, uint32_t b) {
#ifdef TA_HIP
    float d[4];
    ta_mma16(d, a0, a1, b);
    const float2 u = tahip::h2f2(c[0]), v = tahip::h2f2(c[1]);
    const __half2 r0 = __floats2half2_rn(u.x + d[0], u.y + d[1]), r1 = __floats2half2_rn(v.x + d[2], v.y + d[3]);
    __builtin_memcpy(&c[0], &r0, 4);
    __builtin_memcpy(&c[1], &r1, 4);
#else
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3}, {%4}, {%0,%1};\n"
                 : "+r"(c[0]), "+r"(c[1])
                 : "r"(a0), "r"(a1), "r"(b));
#endif
}
DEV uint32_t exp2_h2(uint32_t x) {  // 2^x поэлементно
    uint32_t r;
#ifdef TA_HIP
    __half2 h;
    __builtin_memcpy(&h, &x, 4);
    h = h2exp2(h);
    __builtin_memcpy(&r, &h, 4);
#else
    asm("{ .reg .f16 l,h; mov.b32 {l,h}, %1; ex2.approx.f16 l, l; ex2.approx.f16 h, h; mov.b32 %0, {l,h}; }" : "=r"(r) : "r"(x));
#endif
    return r;
}

// оценки плитки 8X строк запросов x 8 ключей; row — общая строка стека. Позиционная строка зависит от j - i, поэтому строка i + 8 на шаге j
// + 8
// берёт то же, что строка i на шаге j: за шаг грузится одна четвёрка, остальные сдвигаются по регистрам
template <int X>
struct Scorer {
    uint4 qa[X], ph[X];
    __half2 pq[X][4];
    const uint4 * pt;
    const uint4 * k;
#if defined(TA_HIP) && !defined(TA_OLDATT)
    uint32_t ag[X / 2][4][2][4];  // Vega: строки Q (r, r + 8) по шагам t и парам k j — как их видит нить в mma
#endif
    DEV Scorer(const AttArg & a, int h, int row, int lane, int j0) {
        const int c = lane & 3, par = row & 1;  // v = j - row + pmax, j чётное
#pragma unroll
        for (int x = 0; x < X; ++x) {
            const __half * q = a.q + (size_t)(row + 8 * x) * a.qs;
            qa[x] = *(const uint4 *)(q + h * 32 + c * 8);
            const uint2 p = *(const uint2 *)(q + a.H * 32 + h * 4);
            const __half2 p0 = *(const __half2 *)&p.x, p1 = *(const __half2 *)&p.y;
            pq[x][0] = __half2half2(__low2half(p0));
            pq[x][1] = __half2half2(__high2half(p0));
            pq[x][2] = __half2half2(__low2half(p1));
            pq[x][3] = __half2half2(__high2half(p1));
        }
        pt = (const uint4 *)a.pos + (size_t)(h * 2 + par) * (a.pmax + 4) + ((2 * c - row + a.pmax - par) >> 1);
#pragma unroll
        for (int x = 0; x < X - 1; ++x) ph[x] = __ldg(pt + ((j0 - 8 - 8 * x) >> 1));
#if defined(TA_HIP) && !defined(TA_OLDATT)
        {
            const int g = lane >> 2;
#pragma unroll
            for (int x = 0; x < X / 2; ++x)
#pragma unroll
                for (int t = 0; t < 4; ++t)
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        ag[x][t][0][j] = tahip::sh(word(qa[2 * x], t), g * 4 + j);
                        ag[x][t][1][j] = tahip::sh(word(qa[2 * x + 1], t), g * 4 + j);
                    }
        }
        k = a.k + h * 32 + 8 * c;  // нити 8c..8c+7: столбцы 2c (пары k 0..3) и 2c + 1
#else
        k = a.k + h * 32 + lane;
#endif
    }
    // j0 — первый ключ плитки (кратно 8), c0 — минус lse
    DEV void tile(uint32_t (&s)[X / 2][2], int j0, int H, const __half2 (&c0)[X]) {
#if defined(TA_HIP) && !defined(TA_OLDATT)
        uint4 kq[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) kq[i] = __ldg(k + (size_t)(j0 >> 3) * H * 32 + i);
#else
        const uint4 kb = __ldg(k + (size_t)(j0 >> 3) * H * 32);
#endif
#pragma unroll
        for (int x = X - 1; x > 0; --x) ph[x] = ph[x - 1];
        ph[0] = __ldg(pt + (j0 >> 1));
#pragma unroll
        for (int x = 0; x < X; ++x) {
            __half2 z = __hfma2(*(const __half2 *)&ph[x].x, pq[x][0], c0[x]);
            z = __hfma2(*(const __half2 *)&ph[x].y, pq[x][1], z);
            z = __hfma2(*(const __half2 *)&ph[x].z, pq[x][2], z);
            z = __hfma2(*(const __half2 *)&ph[x].w, pq[x][3], z);
            s[x / 2][x & 1] = *(const uint32_t *)&z;
        }
#if defined(TA_HIP) && !defined(TA_OLDATT)
#pragma unroll
        for (int x = 0; x < X / 2; ++x) {
            float d[4] = {};
#pragma unroll
            for (int t = 0; t < 4; ++t)
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const uint32_t b0 = word(kq[j], t), b1 = word(kq[4 + j], t);
                    d[0] += tahip::dot2h(ag[x][t][0][j], b0);
                    d[1] += tahip::dot2h(ag[x][t][0][j], b1);
                    d[2] += tahip::dot2h(ag[x][t][1][j], b0);
                    d[3] += tahip::dot2h(ag[x][t][1][j], b1);
                }
            const float2 u = tahip::h2f2(s[x][0]), v = tahip::h2f2(s[x][1]);
            const __half2 r0 = __floats2half2_rn(u.x + d[0], u.y + d[1]), r1 = __floats2half2_rn(v.x + d[2], v.y + d[3]);
            __builtin_memcpy(&s[x][0], &r0, 4);
            __builtin_memcpy(&s[x][1], &r1, 4);
        }
#else
#pragma unroll
        for (int t = 0; t < 4; ++t)
#pragma unroll
            for (int x = 0; x < X; x += 2) mma_f16h(s[x / 2], word(qa[x], t), word(qa[x + 1], t), word(kb, t));
#endif
    }
};

// варп = 32 строки запросов одной головы, блок = 64 строки
__global__ void __launch_bounds__(64) k_lse(AttArg a) {
    const Blk b = a.blk[blockIdx.x];
    const int h = blockIdx.y, lane = threadIdx.x & 31, w = threadIdx.x >> 5, r = lane >> 2, c = lane & 3;
    if (b.i0 + w * 32 >= b.t) return;
    const int row = b.st + b.i0 + w * 32 + r, j1 = b.st + b.t, j0 = b.st & ~7;
    Scorer<4> sc(a, h, row, lane, j0);
    float e[4] = {};
    const __half2 c0[4] = {h2(0.f), h2(0.f), h2(0.f), h2(0.f)};
    for (int j = j0; j < j1; j += 8) {
        uint32_t s[2][2];
        sc.tile(s, j, a.H, c0);
        const bool m0 = (unsigned)(j + 2 * c - b.st) < (unsigned)b.t, m1 = (unsigned)(j + 2 * c + 1 - b.st) < (unsigned)b.t;
#pragma unroll
        for (int x = 0; x < 4; ++x) {
            const float2 f = __half22float2(*(const __half2 *)&s[x / 2][x & 1]);
            const float u = exp2f(f.x), v = exp2f(f.y);
            e[x] += (m0 ? u : 0.f) + (m1 ? v : 0.f);
        }
    }
#pragma unroll
    for (int x = 0; x < 4; ++x) {
        e[x] += __shfl_xor_sync(0xffffffffu, e[x], 1);
        e[x] += __shfl_xor_sync(0xffffffffu, e[x], 2);
        if (c == 0 && row + 8 * x < j1) a.lse[(size_t)(row + 8 * x) * a.H + h] = log2f(e[x]);
    }
}

// NT плиток по 8 столбцов на варп, 8X строк. NT = 2: самовнимание, голова = blockIdx.y, по 16 столбцов на голову;
// NT > 2: нелинейное внимание (голова 0), столбцы blockIdx.y * 8 * NT .., результат умножается на z
template <int NT, int X>
__global__ void __launch_bounds__(256 / X) k_pv(AttArg a) {
    const Blk b = a.blk[blockIdx.x];
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, r = lane >> 2, c = lane & 3;
    if (b.i0 + w * 8 * X >= b.t) return;
    const int h = NT > 2 ? 0 : blockIdx.y, row = b.st + b.i0 + w * 8 * X + r, j1 = b.st + b.t, j0 = b.st & ~7;
    Scorer<X> sc(a, h, row, lane, j0);
    float acc[X / 2][NT][4] = {};
    __half2 l[X];
#pragma unroll
    for (int x = 0; x < X; ++x) l[x] = h2(-a.lse[(size_t)min(row + 8 * x, j1 - 1) * a.H + h]);
    for (int j = j0; j < j1; j += 8) {
        uint32_t s[X / 2][2];
        sc.tile(s, j, a.H, l);
#if defined(TA_HIP) && !defined(TA_OLDATT)
        {
            const uint32_t m = ((unsigned)(j + 2 * c - b.st) < (unsigned)b.t ? 0xffffu : 0u) |
                               ((unsigned)(j + 2 * c + 1 - b.st) < (unsigned)b.t ? 0xffff0000u : 0u);
            uint32_t pa[X / 2][2][4];
#pragma unroll
            for (int x = 0; x < X / 2; ++x) {
                const uint32_t p0 = exp2_h2(s[x][0]) & m, p1 = exp2_h2(s[x][1]) & m;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    pa[x][0][i] = tahip::sh(p0, r * 4 + i);
                    pa[x][1][i] = tahip::sh(p1, r * 4 + i);
                }
            }
            auto mac = [&](int x, int t, const uint32_t (&b0)[4], const uint32_t (&b1)[4]) {
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    acc[x][t][0] += tahip::dot2h(pa[x][0][i], b0[i]);
                    acc[x][t][1] += tahip::dot2h(pa[x][0][i], b1[i]);
                    acc[x][t][2] += tahip::dot2h(pa[x][1][i], b0[i]);
                    acc[x][t][3] += tahip::dot2h(pa[x][1][i], b1[i]);
                }
            };
            if (NT == 2) {
                const uint2 * vp = (const uint2 *)a.v + ((size_t)(j >> 3) * a.H + h) * 32 + 8 * c;
                uint2 vq[8];
#pragma unroll
                for (int i = 0; i < 8; ++i) vq[i] = __ldg(vp + i);
#pragma unroll
                for (int x = 0; x < X / 2; ++x) {
                    const uint32_t b00[4] = {vq[0].x, vq[1].x, vq[2].x, vq[3].x}, b01[4] = {vq[4].x, vq[5].x, vq[6].x, vq[7].x};
                    const uint32_t b10[4] = {vq[0].y, vq[1].y, vq[2].y, vq[3].y}, b11[4] = {vq[4].y, vq[5].y, vq[6].y, vq[7].y};
                    mac(x, 0, b00, b01);
                    mac(x, 1 % NT, b10, b11);
                }
            } else
#pragma unroll
                for (int g = 0; g < NT / 4; ++g) {
                    const uint4 * vp = (const uint4 *)a.v + ((size_t)(j >> 3) * a.ng + blockIdx.y * (NT / 4) + g) * 32 + 8 * c;
                    uint4 vq[8];
#pragma unroll
                    for (int i = 0; i < 8; ++i) vq[i] = __ldg(vp + i);
#pragma unroll
                    for (int tt = 0; tt < 4; ++tt) {
                        uint32_t b0[4], b1[4];
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            b0[i] = word(vq[i], tt);
                            b1[i] = word(vq[4 + i], tt);
                        }
#pragma unroll
                        for (int x = 0; x < X / 2; ++x) mac(x, 4 * g + tt, b0, b1);
                    }
                }
            continue;
        }
#endif
        uint32_t fb[NT];
        if (NT == 2) {
            const uint2 v = __ldg((const uint2 *)a.v + ((size_t)(j >> 3) * a.H + h) * 32 + lane);
            fb[0] = v.x;
            fb[1] = v.y;
        } else
#pragma unroll
            for (int g = 0; g < NT / 4; ++g) {
                const uint4 v = __ldg((const uint4 *)a.v + ((size_t)(j >> 3) * a.ng + blockIdx.y * (NT / 4) + g) * 32 + lane);
                fb[4 * g] = v.x;
                fb[4 * g + 1] = v.y;
                fb[4 * g + 2] = v.z;
                fb[4 * g + 3] = v.w;
            }
        const uint32_t m = ((unsigned)(j + 2 * c - b.st) < (unsigned)b.t ? 0xffffu : 0u) |
                           ((unsigned)(j + 2 * c + 1 - b.st) < (unsigned)b.t ? 0xffff0000u : 0u);
#pragma unroll
        for (int x = 0; x < X / 2; ++x) {
            const uint32_t p0 = exp2_h2(s[x][0]) & m, p1 = exp2_h2(s[x][1]) & m;
#pragma unroll
            for (int t = 0; t < NT; ++t) mma_f16(acc[x][t], p0, p1, fb[t]);
        }
    }
#pragma unroll
    for (int x = 0; x < X; ++x) {
        if (row + 8 * x >= j1) continue;
        __half * o = a.o + (size_t)(row + 8 * x) * a.os;
        __half2 y[NT];
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            const float * f = acc[x / 2][t] + 2 * (x & 1);
            y[t] = __floats2half2_rn(f[0], f[1]);
        }
        if (NT == 2)
            *(uint2 *)(o + h * 16 + c * 4) = *(const uint2 *)y;
        else
#pragma unroll
            for (int g = 0; g < NT / 4; ++g) {
                const int G = blockIdx.y * (NT / 4) + g;
                if (G * 32 >= a.os) continue;
                const uint4 z = *(const uint4 *)(a.z + (size_t)(row + 8 * x) * a.os + G * 32 + c * 8);
                const __half2 * zz = (const __half2 *)&z;
#pragma unroll
                for (int t = 0; t < 4; ++t) y[4 * g + t] = __hmul2(y[4 * g + t], zz[t]);
                *(uint4 *)(o + G * 32 + c * 8) = *(const uint4 *)(y + 4 * g);
            }
    }
}
