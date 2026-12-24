// [tachyscribe] Слитный FF на INT4-тензорных ядрах Turing.
//   k_ff   — два слоя: in_proj -> SwooshL -> out_proj + остаток (+ bypass / BiasNorm), промежуточное не выходит в DRAM;
//   k_wide — широкий вход потоком блоков 128, N = D (embed.out, проекции декодера).
// Что чего стоит на SM (такты на варп): mma ~1.2; LDS/STS/SHFL 2 на 32 бита (общий блок); I2F/F2F 2 (свой блок); ALU half2 ~0.6
// (складывается с mma); LDG 128 из L2 ~54.
#pragma once
#include "gemm.cuh"

enum { E_ADD = 0, E_MID = 1, E_NORM = 2, E_PLAIN = 3, E_EMBED = 4 };
struct FfArg {
    const __half * x;
    int xs, K0;  // вход первого слоя (k_ff) или широкий вход (k_wide)
    const uint4 * W1;
    const ParH * P1;
    int N1;  // первый слой (N1 кратно 128); k_wide: N1 = KB * 128
    const uint4 * W2;
    const ParH * P2;  // второй слой: D выходов
    const __half * res;
    const __half * orig;
    __half * y;
    int ys;  // остаток, вход слоя (для bypass), выход
    int epi;
    float lscale;  // BiasNorm: exp(log_scale)
};

// Квантование блока 128 внутри FF: строка на 4 нити, у нити 16 half2. H4 между нитями: XQ = 1 — обменами (k_wide), 0 — уже сделан первым
// слоем.
// A4: шаг — целая доля m/64 от шага первого блока s0[строка], второй слой копит суммы в целых: acc += t * m. A8: шаг max/119, суммы в fp32.
template <int PA, int R, int XQ, class LD>
DEV void quant_block(uint4 (*As)[R][4], float * sA, int * sm, bool first, LD ld) {
    const int lane = threadIdx.x & 31, q = lane & 3, row = (threadIdx.x >> 5) * 8 + (lane >> 2);
    if (row >= R) return;
    __half2 v[16];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint4 x = ld(row, i * 4 + q);
        v[4 * i] = *(const __half2 *)&x.x;
        v[4 * i + 1] = *(const __half2 *)&x.y;
        v[4 * i + 2] = *(const __half2 *)&x.z;
        v[4 * i + 3] = *(const __half2 *)&x.w;
    }
    bfly16(v);
    if (XQ)
#pragma unroll
        for (int h = 1; h < 4; h <<= 1) {
            const __half2 sg = h2(q & h ? -1.f : 1.f);
            uint32_t o[16];
#pragma unroll
            for (int i = 0; i < 16; ++i) o[i] = __shfl_xor_sync(0xffffffffu, *(uint32_t *)&v[i], h);
#pragma unroll
            for (int i = 0; i < 16; ++i) v[i] = __hfma2(v[i], sg, *(const __half2 *)&o[i]);
        }
    float st;
    if (PA == 1) {
        __half2 a = __habs2(v[0]);
#pragma unroll
        for (int i = 1; i < 16; ++i) a = __hadd2(a, __habs2(v[i]));
        const float2 f = __half22float2(a);
        float s = f.x + f.y;
        s += __shfl_xor_sync(0xffffffffu, s, 1);
        s += __shfl_xor_sync(0xffffffffu, s, 2);
        st = A4_STEP / 128 * s;
        int m = 64;
        if (first) {
            st = fmaxf(st, 1e-3f);
            if (q == 0) sA[row] = st;
        } else {
            const float s0 = sA[row];
            m = min(max(__float2int_rn(st * 64.f / s0), 1), 4095);
            st = m * s0 * (1.f / 64);
        }
        if (q == 0) sm[row] = m;
    } else {
        uint32_t m = 0;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const uint32_t x = *(uint32_t *)&v[i];
            m = max(m, max(x & 0x7fffu, (x >> 16) & 0x7fffu));
        }
        m = max(m, __shfl_xor_sync(0xffffffffu, m, 1));
        m = max(m, __shfl_xor_sync(0xffffffffu, m, 2));
        const uint16_t mh = (uint16_t)m;
        st = h2f(*(const __half *)&mh) * (1.f / 119.f);
        if (q == 0) sA[row] = st * ROT_NORM;
    }
    const __half2 inv = h2(st > 1e-5f ? (PA == 1 ? 1.f / 15 : 1.f) / st : 0.f);
    uint32_t lo[4], hi[4];
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        uint32_t l = 0, h = 0;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            __half2 z;
            if (PA == 1)
                z = __hfma2(hsat2(v[4 * w + i], inv, h2(8.f / 15)), h2(15.f), h2(1528.f));
            else
                z = __hfma2(v[4 * w + i], inv, h2(1536.f));
            const uint32_t x = *(uint32_t *)&z;
            l |= (x & 0x000F000Fu) << (4 * i);
            if (PA == 2) h |= (((x + 0x00080008u) >> 4) & 0x000F000Fu) << (4 * i);
        }
        lo[w] = l;
        hi[w] = h;
    }
    As[0][row][q] = make_uint4(lo[0], lo[1], lo[2], lo[3]);
    if (PA == 2) As[PA - 1][row][q] = make_uint4(hi[0], hi[1], hi[2], hi[3]);
}

// второй слой: 2 варпа по строкам x NW/2 по выходам, накопление в регистрах
template <int PA, int PW, int D, int EPI, int R, int NW>
struct Stage2 {
    static constexpr int WN = NW / 2, NT = D / 8 / WN, MI = R / 16;  // плиток n8 и m8 на варп
    static_assert(NT * 8 * WN == D && MI * 16 == R && NT % 4 == 0, "layout");
    union U {
        int i;
        float f;
    } acc[MI][NT][2];
    int lane, wm, wn, r, c, mr;
    DEV Stage2() {
        lane = threadIdx.x & 31;
        const int w = threadIdx.x >> 5;
        wm = w & 1;
        wn = w >> 1;
        r = lane >> 2;
        c = lane & 3;
        mr = wm * (R / 2) + r;
#pragma unroll
        for (int i = 0; i < MI; ++i)
#pragma unroll
            for (int j = 0; j < NT; ++j) {
                acc[i][j][0].i = PA == 1 ? 32 : 0;
                acc[i][j][1].i = PA == 1 ? 32 : 0;
            }
    }
    DEV void block(const uint4 (*As)[R][4], const float * sA, const int * sm, const uint4 * W, int KBT, int b) {
        uint4 fa[PA][MI];
        float sa[MI];
        int ma[MI];
#pragma unroll
        for (int p = 0; p < PA; ++p)
#pragma unroll
            for (int i = 0; i < MI; ++i) fa[p][i] = As[p][mr + i * 8][c];
#pragma unroll
        for (int i = 0; i < MI; ++i)
            if (PA == 1)
                ma[i] = sm[mr + i * 8];
            else
                sa[i] = sA[mr + i * 8];
#pragma unroll
        for (int ni = 0; ni < NT; ++ni) {
            uint4 fb[PW];
#pragma unroll
            for (int p = 0; p < PW; ++p) fb[p] = ldw(W + (((size_t)p * (D / 8) + wn * NT + ni) * KBT + b) * 32 + lane);
            int t[MI][2] = {};
            planes<PA, PW>(
                    [&](int pa, int pw) {
#pragma unroll
                        for (int s = 0; s < 4; ++s)
#pragma unroll
                            for (int mi = 0; mi < MI; ++mi) mma_s4(t[mi][0], t[mi][1], word(fa[pa][mi], s), word(fb[pw], s));
                    },
                    [&] {
#pragma unroll
                        for (int mi = 0; mi < MI; ++mi) {
                            t[mi][0] <<= 4;
                            t[mi][1] <<= 4;
                        }
                    });
#pragma unroll
            for (int mi = 0; mi < MI; ++mi)
#pragma unroll
                for (int j = 0; j < 2; ++j)
                    if (PA == 1)
                        acc[mi][ni][j].i += t[mi][j] * ma[mi];
                    else
                        acc[mi][ni][j].f += i2f_fast(t[mi][j]) * sa[mi];
        }
    }
    // столбцы W2 переставлены при упаковке: четыре пары нити (плитки 4g..4g+3) — это 16 байт подряд
    DEV void epilogue(const FfArg & a, int m0, const float * sA, float (*sums)[WN]) {
        constexpr bool norm = EPI == E_NORM || EPI == E_EMBED;
        constexpr int NG = NT / 4;
        float sq[MI] = {}, sa[MI];
        __half2 y[MI][NT];
#pragma unroll
        for (int i = 0; i < MI; ++i) sa[i] = PA == 1 ? sA[mr + i * 8] * ROT_NORM : 1.f;
#pragma unroll
        for (int g = 0; g < NG; ++g) {
            const int G = wn * NG + g;
            const ParH & P = a.P2[G * 4 + c];
            const uint4 us = *(const uint4 *)P.s, ub = *(const uint4 *)P.b, u0 = *(const uint4 *)P.p0, u1 = *(const uint4 *)P.p1;
            const __half2 *ps = (const __half2 *)&us, *pb = (const __half2 *)&ub, *p0 = (const __half2 *)&u0, *p1 = (const __half2 *)&u1;
#pragma unroll
            for (int mi = 0; mi < MI; ++mi) {
                const size_t o = (size_t)(m0 + mr + mi * 8) * a.ys + G * 32 + c * 8;
                uint4 xr, xo;
                __half2 * z = &y[mi][g * 4];
                if (EPI != E_PLAIN && EPI != E_EMBED) xr = *(const uint4 *)(a.res + o);
                if (EPI == E_MID) xo = *(const uint4 *)(a.orig + o);
                const __half2 *r_ = (const __half2 *)&xr, *o_ = (const __half2 *)&xo;
#pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    const U * t = acc[mi][g * 4 + ni];
                    __half2 h;
                    if (PA == 1)
                        h = __hfma2(__hmul2(i2h2(t[0].i >> 6, t[1].i >> 6), h2(sa[mi])), ps[ni], pb[ni]);
                    else {
                        const float2 s = __half22float2(ps[ni]), b = __half22float2(pb[ni]);
                        h = __floats2half2_rn(t[0].f * s.x + b.x, t[1].f * s.y + b.y);
                    }
                    if (EPI != E_PLAIN && EPI != E_EMBED) h = __hadd2(h, r_[ni]);
                    if (EPI == E_MID) h = __hfma2(__hsub2(h, o_[ni]), p0[ni], o_[ni]);
                    if (norm) {
                        const float2 d = __half22float2(__hsub2(h, p1[ni]));
                        sq[mi] += d.x * d.x + d.y * d.y;
                    }
                    z[ni] = h;
                }
                if (!norm) *(uint4 *)(a.y + o) = *(const uint4 *)z;
            }
        }
        if (!norm) return;
#pragma unroll
        for (int mi = 0; mi < MI; ++mi) {
            float s = sq[mi];
            s += __shfl_xor_sync(0xffffffffu, s, 1);
            s += __shfl_xor_sync(0xffffffffu, s, 2);
            if (c == 0) sums[mr + mi * 8][wn] = s;
        }
        __syncthreads();
#pragma unroll
        for (int mi = 0; mi < MI; ++mi) {
            const float * q = sums[mr + mi * 8];
            float s = 0;
#pragma unroll
            for (int i = 0; i < WN; ++i) s += q[i];
            const __half2 sc = h2(s > 0 ? a.lscale / sqrtf(s * (1.f / D)) : 0.f);
#pragma unroll
            for (int g = 0; g < NG; ++g) {
                const int G = wn * NG + g;
                const uint4 u0 = *(const uint4 *)a.P2[G * 4 + c].p0;
                const __half2 * p0 = (const __half2 *)&u0;
                const size_t o = (size_t)(m0 + mr + mi * 8) * a.ys + G * 32 + c * 8;
                __half2 z[4];
                uint4 xo;
                if (EPI == E_NORM) xo = *(const uint4 *)(a.orig + o);
                const __half2 * o_ = (const __half2 *)&xo;
#pragma unroll
                for (int ni = 0; ni < 4; ++ni)
                    z[ni] = EPI == E_NORM ? __hfma2(__hfma2(y[mi][g * 4 + ni], sc, __hneg2(o_[ni])), p0[ni], o_[ni])
                                          : __hfma2(y[mi][g * 4 + ni], sc, p0[ni]);
                *(uint4 *)(a.y + o) = *(const uint4 *)z;
            }
        }
    }
};

// первый слой: NW/4 варпов по строкам x 4 по выходам, у варпа 4 плитки n8 — поперёк них H4 поворота второго слоя прямо в регистрах.
// T[плитка][строка][8]: запись и чтение без конфликтов банков
template <int PA, int PW, int D, int EPI, int NW>
__global__ void __launch_bounds__(NW * 32, 1) k_ff(FfArg a) {
    constexpr int R = BMR, KB = (D + 127) / 128, WM = NW < 16 ? 2 : 4, MI = R / 8 / WM;
    __shared__ __align__(16) uint4 As[PA][KB][R][4];
    __shared__ __align__(16) uint4 A2[PA][R][4];
    __shared__ __align__(16) __half T[16][R][8];
    __shared__ float sA[R], s2[R], sums[R][NW / 2];
    __shared__ int sm[R];

#ifdef NOX
    const int m0 = blockIdx.x % 16 * R,
#else
    const int m0 = blockIdx.x * R,
#endif
              lane = threadIdx.x & 31, warp = threadIdx.x >> 5, w1 = warp >> 2, n1 = warp & 3, r = lane >> 2, c = lane & 3,
              mr = w1 * (R / WM) + r, N8 = a.N1 / 8;
    if (warp < R / 8)
        quant_rows<PA, KB, R>(As, sA, [&](int row, int G) -> uint4 {
            const int k = G * 8;
            return k < a.K0 ? *(const uint4 *)(a.x + (size_t)(m0 + row) * a.xs + k) : make_uint4(0, 0, 0, 0);
        });
    __syncthreads();
    float sa[MI];
#pragma unroll
    for (int i = 0; i < MI; ++i) sa[i] = warp < 4 * WM ? sA[mr + i * 8] : 0.f;
    Stage2<PA, PW, D, EPI, R, NW> st;
    for (int nb = 0; nb < a.N1 / 128; ++nb) {
        if (warp < 4 * WM) {
            const int t0 = nb * 16 + n1 * 4;
            int acc[MI][4][2] = {};
            planes<PA, PW>(
                    [&](int pa, int pw) {
#pragma unroll
                        for (int b = 0; b < KB; ++b) {
                            uint4 fa[MI], fb[4];
#pragma unroll
                            for (int i = 0; i < 4; ++i) fb[i] = ldw(a.W1 + (((size_t)pw * N8 + t0 + i) * KB + b) * 32 + lane);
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
            __half2 y[MI][4];
            const ParH & P = a.P1[(size_t)(t0 >> 2) * 4 + c];
            const uint4 us = *(const uint4 *)P.s, ub = *(const uint4 *)P.b;
#pragma unroll
            for (int ni = 0; ni < 4; ++ni)
#pragma unroll
                for (int mi = 0; mi < MI; ++mi)
                    y[mi][ni] = swoosh_l2(acc2h<PA>(acc[mi][ni], sa[mi], ((const __half2 *)&us)[ni], ((const __half2 *)&ub)[ni]));
#pragma unroll
            for (int mi = 0; mi < MI; ++mi) {
                __half2 * v = y[mi];
                const __half2 a0 = __hadd2(v[0], v[1]), a1 = __hsub2(v[0], v[1]), a2 = __hadd2(v[2], v[3]), a3 = __hsub2(v[2], v[3]);
                const __half2 o[4] = {__hadd2(a0, a2), __hadd2(a1, a3), __hsub2(a0, a2), __hsub2(a1, a3)};
#pragma unroll
                for (int ni = 0; ni < 4; ++ni) *(__half2 *)&T[n1 * 4 + ni][mr + mi * 8][2 * c] = o[ni];
            }
        }
        __syncthreads();
        quant_block<PA, R, 0>(A2, s2, sm, nb == 0, [&](int row, int G) -> uint4 { return *(const uint4 *)T[G][row]; });
        __syncthreads();
        st.block(A2, s2, sm, a.W2, a.N1 / 128, nb);
    }
    st.epilogue(a, m0, s2, sums);
}

template <int PA, int PW, int D, int EPI, int NW>
__global__ void __launch_bounds__(NW * 32) k_wide(FfArg a) {
    constexpr int R = BMR;
    __shared__ __align__(16) uint4 A2[PA][R][4];
    __shared__ float s2[R], sums[R][NW / 2];
    __shared__ int sm[R];
    const int m0 = blockIdx.x * R, KBT = a.N1 / 128;
    Stage2<PA, PW, D, EPI, R, NW> st;
    for (int b = 0; b < KBT; ++b) {
        __syncthreads();
        quant_block<PA, R, 1>(A2, s2, sm, b == 0, [&](int row, int G) -> uint4 {
            const int kk = b * 128 + G * 8;
            return kk < a.K0 ? *(const uint4 *)(a.x + (size_t)(m0 + row) * a.xs + kk) : make_uint4(0, 0, 0, 0);
        });
        __syncthreads();
        st.block(A2, s2, sm, a.W2, KBT, b);
    }
    st.epilogue(a, m0, s2, sums);
}
