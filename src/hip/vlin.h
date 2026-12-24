// [tachyscribe] Vega 8 (gfx90c): k_lin и широкий вход FF (k_wide) для A4/W4 без тензорных ядер.
//   k_vq    — квантование строк A4 с поворотом той же функцией quant_rows, что на RTX (её 32-битные слова уже в раскладке V0:
//             пара (k 2q, 2q+1) в битах (4q, 16+4q)); код +8, сумма кодов строки, шаг строки;
//   k_vqw   — то же для широкого входа: блоки по 128 (quant_block RTX), шаг блока — целое кратное m/64 шага первого блока;
//   k_vgemm — целый GEMM плана B (scripts/polygon/vega/gemm_v0.cpp: строки через SGPR, веса в LDS, v_pk_mad_u16); эпилоги RTX дословно:
//             нить ведёт одну пару столбцов, четыре плитки группы собираются обменом, и нить ni = 0 пишет как нить (r, c) RTX;
//   k_vnorm — BiasNorm после широкого входа (E_NORM, E_EMBED): у RTX внутри k_wide, здесь отдельным проходом.
// Веса (Loader::lin при TA_HIP, pw = 1): [N/128][KT][8 kq][64 нити] слов (пара столбцов, k 4kq+kk в битах 4kk, 16+4kk, код +8), затем
// суммы кодов столбца Sb [Np] (k_lin) или [KB][Np] (по блокам, широкий вход); столбцы в порядке упаковки RTX (perm), ParH — как у RTX.
#pragma once
#include "vk.h"

template <int KB>
__global__ void __launch_bounds__(256) k_vq(LinArg a, uint32_t * __restrict__ Ag, int * __restrict__ Sa, float * __restrict__ sAg) {
    constexpr int R = 64;
    __shared__ __align__(16) uint4 As[1][KB][R][4];
    __shared__ float sA[R];
    const int m0 = blockIdx.x * R;
    auto ld = [&](int row, int G) -> uint4 {  // как в k_lin (gemm.cuh)
        const int k = G * 8, m = m0 + row;
        if (k >= a.K0) return make_uint4(0, 0, 0, 0);
        if (!a.conv) return *(const uint4 *)(a.x + (size_t)m * a.xs + k);
        const int tr = m / 19, f = m - tr * 19, ta = k / 96, kb = k - ta * 96, tb = kb >> 5, ci = kb & 31;
        return *(const uint4 *)(a.x + ((size_t)(tr + ta) * 39 + 2 * f + tb) * 32 + ci);
    };
    quant_rows<1, KB, R>(As, sA, ld, 0);
    __syncthreads();
    constexpr int KT = KB * 4;
    // слово (строка, u, q, w) -> A[(блок 8 строк)][kt = 4u + q][d = w][строка % 8]
    // порядок нитей = порядок адресов: строка % 8 быстрее всего, затем слово w, q, u — волна пишет 256 байт подряд
    for (int i = threadIdx.x; i < R * KB * 16; i += 256) {
        const int w = (i >> 3) & 3, q = (i >> 5) & 3, u = (i >> 7) % KB, row = (i >> 7) / KB * 8 + (i & 7), m = m0 + row;
        const uint4 v = As[0][u][row][q];
        const uint32_t x = (w == 0 ? v.x : w == 1 ? v.y : w == 2 ? v.z : v.w) ^ 0x88888888u;
        Ag[(((size_t)(m >> 3) * KT + 4 * u + q) * 4 + w) * 8 + (m & 7)] = x;
    }
    if (threadIdx.x < R) {
        const int row = threadIdx.x;
        int s = 0;
        for (int u = 0; u < KB; ++u)
            for (int q = 0; q < 4; ++q) {
                const uint4 v = As[0][u][row][q];
                const uint32_t ws[4] = {v.x, v.y, v.z, v.w};
                for (int w = 0; w < 4; ++w) {
                    const uint32_t x = ws[w] ^ 0x88888888u, e = (x & 0x0f0f0f0fu) + ((x >> 4) & 0x0f0f0f0fu);
                    s += (int)((e * 0x01010101u) >> 24);
                }
            }
        Sa[m0 + row] = s;
        sAg[m0 + row] = sA[row];
    }
}

// широкий вход: блоки по 128; Sa и множители m — [блок 8 строк][блок k][строка % 8], шаг первого блока — sAg[строка]
template <int Z>  // шаблон — чтобы ядро жило в той единице сборки, что его запускает
__global__ void __launch_bounds__(256) k_vqw(FfArg a, int KBT, uint32_t * __restrict__ Ag, int * __restrict__ Sa, int * __restrict__ Mb,
                                            float * __restrict__ sAg) {
    constexpr int R = 64;
    __shared__ __align__(16) uint4 A2[1][R][4];
    __shared__ float s2[R];
    __shared__ int sm[R];
    const int m0 = blockIdx.x * R, KT = KBT * 4;
    for (int b = 0; b < KBT; ++b) {
        __syncthreads();
        quant_block<1, R, 1>(A2, s2, sm, b == 0, [&](int row, int G) -> uint4 {
            const int kk = b * 128 + G * 8;
            return kk < a.K0 ? *(const uint4 *)(a.x + (size_t)(m0 + row) * a.xs + kk) : make_uint4(0, 0, 0, 0);
        });
        __syncthreads();
        for (int i = threadIdx.x; i < R * 16; i += 256) {  // строка % 8 быстрее всего — запись подряд
            const int w = (i >> 3) & 3, q = (i >> 5) & 3, row = (i >> 7) * 8 + (i & 7), m = m0 + row;
            const uint4 v = A2[0][row][q];
            const uint32_t x = (w == 0 ? v.x : w == 1 ? v.y : w == 2 ? v.z : v.w) ^ 0x88888888u;
            Ag[(((size_t)(m >> 3) * KT + 4 * b + q) * 4 + w) * 8 + (m & 7)] = x;
        }
        if (threadIdx.x < R) {
            const int row = threadIdx.x, m = m0 + row;
            int s = 0;
            for (int q = 0; q < 4; ++q) {
                const uint4 v = A2[0][row][q];
                const uint32_t ws[4] = {v.x, v.y, v.z, v.w};
                for (int w = 0; w < 4; ++w) {
                    const uint32_t x = ws[w] ^ 0x88888888u, e = (x & 0x0f0f0f0fu) + ((x >> 4) & 0x0f0f0f0fu);
                    s += (int)((e * 0x01010101u) >> 24);
                }
            }
            const size_t o = ((size_t)(m >> 3) * KBT + b) * 8 + (m & 7);
            Sa[o] = s;
            Mb[o] = sm[row];
            if (b == 0) sAg[m] = s2[row];
        }
    }
}

DEV uint32_t h2u(__half2 h) {
    uint32_t u;
    __builtin_memcpy(&u, &h, 4);
    return u;
}
DEV __half2 u2h(uint32_t u) {
    __half2 h;
    __builtin_memcpy(&h, &u, 4);
    return h;
}

// общий счёт: 8 строк волны x пара столбцов нити. WIDE: сброс поблочно (128 k) с поправкой блока и множителем m, начальное 32 (как RTX)
template <bool WIDE>
DEV void vcore(uint32_t (*lds)[8][64][4], const uint32_t * W, int Np, int Kp, const uint32_t * A, const int * Sa, const int * Mb, int blk,
               int nt, int (&s32)[8][2]) {
    constexpr int RW = 8;
    const int t = threadIdx.x, lane = t & 63, KT = Kp / 32, KBT = Kp / 128, n = 2 * (nt * 64 + lane);
    const int * Sb = (const int *)(W + (size_t)Np * Kp / 8);
    const uint64_t * Ap = (const uint64_t *)(A + (size_t)blk * KT * RW * 4);
    const uint32_t * Wp = W + (size_t)nt * KT * 512 + t;
    uint32_t acc[RW] = {};
#pragma unroll
    for (int r = 0; r < RW; ++r) s32[r][0] = s32[r][1] = WIDE ? 32 : 0;
    auto unpack = [&](int buf, uint32_t w) {
        const int kq = t >> 6;
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) lds[buf][kq][lane][kk] = (w >> (4 * kk)) & 0x000f000fu;
    };
    uint32_t wn = Wp[0];
    unpack(0, wn);
    __syncthreads();
    for (int kt = 0; kt < KT; ++kt) {
        const int buf = kt & 1;
        if (kt + 1 < KT) wn = Wp[(size_t)(kt + 1) * 512];
        const uint64_t * ap = Ap + (size_t)kt * RW * 2;
#pragma unroll
        for (int kq = 0; kq < 8; ++kq) {
            uint32_t b[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) b[i] = lds[buf][kq][lane][i];
#pragma unroll
            for (int r2 = 0; r2 < RW / 2; ++r2) {
                const uint64_t ad = ap[(kq >> 1) * (RW / 2) + r2];
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const uint64_t sp = (ad >> (4 * (2 * (kq & 1) + h))) & 0x000f000f000f000full;
#pragma unroll
                    for (int e = 0; e < 2; ++e) {
                        const uint32_t s = (uint32_t)(sp >> (32 * e));
                        const int r = 2 * r2 + e;
                        asm("v_pk_mad_u16 %0, %1, %2, %0 op_sel_hi:[0,1,1]" : "+v"(acc[r]) : "s"(s), "v"(b[2 * h]));
                        asm("v_pk_mad_u16 %0, %1, %2, %0 op_sel:[1,0,0] op_sel_hi:[1,1,1]" : "+v"(acc[r]) : "s"(s), "v"(b[2 * h + 1]));
                    }
                }
            }
        }
        if (WIDE) {
            if ((kt & 3) == 3) {
                const int bk = kt >> 2, b0 = Sb[(size_t)bk * Np + n], b1 = Sb[(size_t)bk * Np + n + 1];
#pragma unroll
                for (int r = 0; r < RW; ++r) {
                    const size_t o = ((size_t)blk * KBT + bk) * 8 + r;
                    const int sa = Sa[o], mb = Mb[o];
                    s32[r][0] += ((int)(acc[r] & 0xffffu) - 8 * (sa + b0) + 8192) * mb;
                    s32[r][1] += ((int)(acc[r] >> 16) - 8 * (sa + b1) + 8192) * mb;
                    acc[r] = 0;
                }
            }
        } else if ((kt & 7) == 7 || kt == KT - 1) {
#pragma unroll
            for (int r = 0; r < RW; ++r) {
                s32[r][0] += acc[r] & 0xffffu;
                s32[r][1] += acc[r] >> 16;
                acc[r] = 0;
            }
        }
        if (kt + 1 < KT) unpack(buf ^ 1, wn);
        __syncthreads();
    }
    if (!WIDE) {
        const int K64 = 64 * Kp, b0 = Sb[n], b1 = Sb[n + 1];
#pragma unroll
        for (int r = 0; r < RW; ++r) {
            const int sa = Sa[blk * RW + r];
            s32[r][0] += K64 - 8 * (sa + b0);
            s32[r][1] += K64 - 8 * (sa + b1);
        }
    }
}

// эпилог RTX (gemm.cuh) для строки m: z — четыре плитки t0..t0+3 столбцов 8t + 2c, zo — те же у строки m ^ 1
template <int EPI>
DEV void vepi(const LinArg & a, int m, int t0, int c, __half2 (&z)[4], __half2 (&zo)[4]) {
    __half * y = a.y + (size_t)m * a.ys;
    const int o = t0 * 8 + 8 * c, r = m & 7, lane = r * 4 + c;
    if (EPI == L_RAW || EPI == L_SWR) {
        if (EPI == L_SWR)
            for (int ni = 0; ni < 4; ++ni) z[ni] = swoosh_r2(z[ni]);
        *(uint4 *)(y + o) = *(const uint4 *)z;
    } else if (EPI == L_ADD) {
        const uint4 x = *(const uint4 *)(y + o);
        const __half2 * q = (const __half2 *)&x;
        __half2 w[4];
        for (int ni = 0; ni < 4; ++ni) w[ni] = __hadd2(z[ni], q[ni]);
        *(uint4 *)(y + o) = *(const uint4 *)w;
    } else if (EPI == L_SIGM) {
        __half2 w[2];
        for (int j = 0; j < 2; ++j) w[j] = gate2<0>(z[2 * j], z[2 * j + 1]);
        *(uint2 *)(y + (o >> 1)) = *(const uint2 *)w;
    } else if (EPI == L_SWL) {
        for (int ni = 0; ni < 4; ++ni) *(__half2 *)(y + (t0 + ni) * 8 + 2 * c) = swoosh_l2(z[ni]);
#ifdef TA_VATT
    } else if (EPI == L_PAIR) {  // V самовнимания построчно: [M][H*16], столбец 8T + 2c
        for (int ni = 0; ni < 4; ++ni)
            if ((t0 + ni) * 8 < a.NG * 16) *(__half2 *)(a.y + (size_t)m * (a.NG * 16) + (t0 + ni) * 8 + 2 * c) = z[ni];
    } else if (EPI == L_TANH && t0 * 8 < a.NG) {  // v * tanh(g) построчно: [M][ng*32], столбец G'*32 + t*8 + 2c
        const int G = t0 >> 2, base = (G >> 1) * 32 + (G & 1) * 16 + 2 * c;
        __half * yy = a.y + (size_t)m * (a.ng * 32);
        *(__half2 *)(yy + base) = gate2<1>(z[0], z[1]);
        *(__half2 *)(yy + base + 8) = gate2<1>(z[2], z[3]);
#endif
    } else if (EPI == L_PAIR || (EPI == L_TANH && t0 * 8 < a.NG)) {
        if (EPI == L_TANH)
            for (int j = 0; j < 2; ++j) {
                z[j] = gate2<1>(z[2 * j], z[2 * j + 1]);
                zo[j] = gate2<1>(zo[2 * j], zo[2 * j + 1]);
            }
        constexpr int NV = EPI == L_TANH ? 2 : 4;
        uint32_t v[4];
        const int odd = r & 1, l2 = (2 * c + odd) * 4 + (r >> 1);
        for (int j = 0; j < NV; ++j) {
            const uint32_t x = h2u(z[j]), e = h2u(zo[j]);
            v[j] = odd ? (e >> 16) | (x & 0xffff0000u) : (x & 0xffffu) | (e << 16);
        }
        if (EPI == L_PAIR) {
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
            for (int ni = 0; ni < 4; ++ni) {
                const int n = (t0 + ni) * 8 + 2 * c;
                if (n < a.N) *(__half2 *)(y + n - H * 32) = z[ni];
            }
    }
}

// эпилог второго слоя FF (Stage2::epilogue RTX) без нормы: для E_NORM, E_EMBED пишет h до нормы (её делает k_vnorm)
template <int EPI>
DEV void vepi_ff(const FfArg & a, const ParH & P, int m, int t0, int c, __half2 (&z)[4]) {
    const size_t o = (size_t)m * a.ys + t0 * 8 + c * 8;
    uint4 xr, xo;
    if (EPI != E_PLAIN && EPI != E_EMBED) xr = *(const uint4 *)(a.res + o);
    if (EPI == E_MID) xo = *(const uint4 *)(a.orig + o);
    const __half2 *r_ = (const __half2 *)&xr, *o_ = (const __half2 *)&xo;
#pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
        __half2 h = z[ni];
        if (EPI != E_PLAIN && EPI != E_EMBED) h = __hadd2(h, r_[ni]);
        if (EPI == E_MID) h = __hfma2(__hsub2(h, o_[ni]), P.p0[ni], o_[ni]);
        z[ni] = h;
    }
    *(uint4 *)(a.y + o) = *(const uint4 *)z;
}

template <int EPI, int NF, class Arg>
DEV void vtail(Arg & a, const ParH * Pp, int N, int T, int blk, int M, __half2 (&z)[8]);

// LinArg (k_lin) или FfArg (широкий вход): NF — номер эпилога FF, иначе -1
template <int EPI, int NF, class Arg>
__global__ void __launch_bounds__(512) k_vgemm(Arg a, const uint32_t * __restrict__ W, int N, int N32, const ParH * __restrict__ Pp,
                                               const uint32_t * __restrict__ A, const int * __restrict__ Sa, const int * __restrict__ Mb,
                                               const float * __restrict__ sAg, int Kp, int Np, int M) {
    constexpr bool WIDE = NF >= 0;
    constexpr int RW = 8;
    __shared__ __attribute__((aligned(16))) uint32_t lds[2][8][64][4];
    const int lane = threadIdx.x & 63, wv = __builtin_amdgcn_readfirstlane(threadIdx.x >> 6), nt = blockIdx.x, blk = blockIdx.y * 8 + wv;
    int s32[RW][2];
    vcore<WIDE>(lds, W, Np, Kp, A, Sa, Mb, blk, nt, s32);
    // столбцы пары: 8T + 2c, +1; ParH той же раскладки, что у RTX
    const int T = nt * 16 + (lane >> 2), c = lane & 3;
    const bool live = T * 8 < N32;
    __half2 ps = __float2half2_rn(0.f), pb = ps;
    if (live) {
        const ParH & P = Pp[(size_t)(T >> 2) * 4 + c];
        ps = P.s[T & 3];
        pb = P.b[T & 3];
    }
    __half2 z[RW];
#pragma unroll
    for (int r = 0; r < RW; ++r) {
        const int m = blk * RW + r;
        if (WIDE) {
            const int tt[2] = {s32[r][0] >> 6, s32[r][1] >> 6};
            z[r] = acc2h<1>(tt, sAg[m] * ROT_NORM, ps, pb);
        } else
            z[r] = acc2h<1>(s32[r], sAg[m], ps, pb);
    }
    vtail<EPI, NF>(a, Pp, N, T, blk, M, z);
}

// хвост эпилога: z — пара столбцов (8T + 2c, +1) у 8 строк волны; четыре плитки группы собираются к нити ni = 0, она пишет как RTX
template <int EPI, int NF, class Arg>
DEV void vtail(Arg & a, const ParH * Pp, int N, int T, int blk, int M, __half2 (&z)[8]) {
    constexpr bool WIDE = NF >= 0;
    constexpr int RW = 8;
    const int lane = threadIdx.x & 63, c = lane & 3, ni = (lane >> 2) & 3, t0 = T - ni;
    __half2 g[RW][4];  // четыре плитки группы — к нити ni = 0
#pragma unroll
    for (int r = 0; r < RW; ++r)
#pragma unroll
        for (int j = 0; j < 4; ++j) g[r][j] = u2h((uint32_t)__shfl((int)h2u(z[r]), (lane & ~12) | (j << 2), 64));
    if (ni != 0 || t0 * 8 >= N) return;
#pragma unroll
    for (int r = 0; r < RW; ++r) {
        const int m = blk * RW + r;
        if (m >= M) break;
        __half2 zz[4], zo[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            zz[j] = g[r][j];
            zo[j] = g[r ^ 1][j];
        }
        if constexpr (WIDE)
            vepi_ff<NF>(a, Pp[(size_t)(t0 >> 2) * 4 + c], m, t0, c, zz);
        else
            vepi<EPI>(a, m, t0, c, zz, zo);
    }
}

// BiasNorm строки (Stage2::epilogue RTX, вторая часть): нить — группа 8 выходов (G, c), волна — строка (D <= 512)
template <int EPI>
__global__ void __launch_bounds__(256) k_vnorm(FfArg a, int D, int M) {
    const int lane = threadIdx.x & 63, m = blockIdx.x * 4 + (threadIdx.x >> 6);
    if (m >= M) return;
    const bool on = lane * 8 < D;
    const int G = lane >> 2, c = lane & 3;
    const size_t o = (size_t)m * a.ys + lane * 8;
    __half2 y[4], p0[4], p1[4];
    float s = 0.f;
    if (on) {
        const ParH & P = a.P2[G * 4 + c];
        *(uint4 *)y = *(const uint4 *)(a.y + o);
        for (int i = 0; i < 4; ++i) {
            p0[i] = P.p0[i];
            p1[i] = P.p1[i];
            const float2 d = __half22float2(__hsub2(y[i], p1[i]));
            s += d.x * d.x + d.y * d.y;
        }
    }
    for (int k = 32; k > 0; k >>= 1) s += __shfl_xor(s, k, 64);
    if (!on) return;
    const __half2 sc = h2(s > 0 ? a.lscale / sqrtf(s * (1.f / D)) : 0.f);
    __half2 z[4];
    uint4 xo;
    if (EPI == E_NORM) xo = *(const uint4 *)(a.orig + o);
    const __half2 * o_ = (const __half2 *)&xo;
    for (int i = 0; i < 4; ++i) z[i] = EPI == E_NORM ? __hfma2(__hfma2(y[i], sc, __hneg2(o_[i])), p0[i], o_[i]) : __hfma2(y[i], sc, p0[i]);
    *(uint4 *)(a.y + o) = *(const uint4 *)z;
}
