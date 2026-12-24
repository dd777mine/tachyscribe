// [tachyscribe] Ядра определителя языка (tinylid: энкодер whisper-tiny + пулинг вниманием). Устройство сети — по описанию формата
// tinylid (github.com/dkaraush/tinylid), код свой. Все окна одной длины идут одной пачкой; матрицы — fp16 на тензорных ядрах, накопление во
// float.
#pragma once
#if defined(__HIPCC__)
#include "../hip/cuda2hip.h"
#else
#include <cuda_fp16.h>
#include <mma.h>
#endif

// C = A * B^T (+ эпилог): A [M][K] и B [N][K] построчно, K и ld кратны 8. Пачка: blockIdx.z = z1 * H + z2, сдвиги s*1 и s*2
struct GArg {
    const __half * A;
    const __half * B;
    void * C;
    int lda, ldb, ldc, M, N, K, H = 1;
    long long sA1 = 0, sA2 = 0, sB1 = 0, sB2 = 0, sC1 = 0, sC2 = 0;
    const float * bias = nullptr;  // [N]
    const float * add = nullptr;
    int addmod = 1;  // + add[(r % addmod) * N + c] (позиции окна)
    int gelu = 0, f32 = 0, res = 0;  // gelu — до add; f32 — C во float; res — прибавить прежнее C (остаток слоя)
};

__device__ __forceinline__ float lid_gelu(float x) {
    return 0.5f * x * (1.f + erff(x * 0.70710678f));
}

#ifdef TA_HIP
// Vega: без матричных ядер — плитка 64x64, шаг K 32: A и B в LDS во float (по k), нить считает 4x8 выходов в регистрах.
// Прежняя заглушка (цикл по K из глобальной памяти на каждый выход) давала ~0.8 с на окно — 4.9 с на файл (LOG 2026-12-07).
// half распаковываются через memcpy в __half2: каламбур (const __half*)&uint4 ROCm 6.3.4 собирает неверно (LOG 2026-12-07, k_hgemm).
__device__ __forceinline__ void lid_unpack(uint4 u, float (&x)[8]) {
    __half2 h[4];
    __builtin_memcpy(h, &u, 16);
    for (int i = 0; i < 4; ++i) {
        const float2 f = __half22float2(h[i]);
        x[2 * i] = f.x;
        x[2 * i + 1] = f.y;
    }
}
__global__ void __launch_bounds__(128) k_hgemm(GArg g) {
    constexpr int BM = 64, BN = 64, BK = 32;
    __shared__ float sa[BK][BM + 4], sb[BK][BN + 4];
    __shared__ float sc[BM * (BN + 4)];
    const int z1 = blockIdx.z / g.H, z2 = blockIdx.z % g.H, m0 = blockIdx.y * BM, n0 = blockIdx.x * BN, t = threadIdx.x;
    const int tx = t & 7, ty = t >> 3;  // строки ty + 16i, столбцы tx + 8j
    const __half *A = g.A + z1 * g.sA1 + z2 * g.sA2, *B = g.B + z1 * g.sB1 + z2 * g.sB2;
    float acc[4][8] = {};
    for (int k0 = 0; k0 < g.K; k0 += BK) {
        for (int q = t; q < BM * BK / 8; q += 128) {  // по 8 half; K и ld кратны 8
            const int r = q / (BK / 8), c = q % (BK / 8) * 8;
            uint4 va = make_uint4(0, 0, 0, 0), vb = va;
            if (m0 + r < g.M && k0 + c < g.K) va = *(const uint4 *)(A + (size_t)(m0 + r) * g.lda + k0 + c);
            if (n0 + r < g.N && k0 + c < g.K) vb = *(const uint4 *)(B + (size_t)(n0 + r) * g.ldb + k0 + c);
            float xa[8], xb[8];
            lid_unpack(va, xa);
            lid_unpack(vb, xb);
            for (int e = 0; e < 8; ++e) {
                sa[c + e][r] = xa[e];
                sb[c + e][r] = xb[e];
            }
        }
        __syncthreads();
#pragma unroll 4
        for (int kk = 0; kk < BK; ++kk) {
            float a[4], b[8];
            for (int i = 0; i < 4; ++i) a[i] = sa[kk][ty + 16 * i];
            for (int j = 0; j < 8; ++j) b[j] = sb[kk][tx + 8 * j];
            for (int i = 0; i < 4; ++i)
                for (int j = 0; j < 8; ++j) acc[i][j] = fmaf(a[i], b[j], acc[i][j]);
        }
        __syncthreads();
    }
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 8; ++j) sc[(ty + 16 * i) * (BN + 4) + tx + 8 * j] = acc[i][j];
    __syncthreads();
#else
__global__ void __launch_bounds__(128) k_hgemm(GArg g) {
    using namespace nvcuda;
    constexpr int BM = 64, BN = 64, BK = 32, LD = BK + 8;
    __shared__ __align__(16) __half sa[BM * LD], sb[BN * LD];
    __shared__ __align__(16) float sc[BM * (BN + 4)];
    const int z1 = blockIdx.z / g.H, z2 = blockIdx.z % g.H, m0 = blockIdx.y * BM, n0 = blockIdx.x * BN, t = threadIdx.x, w = t >> 5;
    const __half *A = g.A + z1 * g.sA1 + z2 * g.sA2, *B = g.B + z1 * g.sB1 + z2 * g.sB2;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[2][2];
    for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 2; ++j) wmma::fill_fragment(acc[i][j], 0.f);
    for (int k0 = 0; k0 < g.K; k0 += BK) {
        for (int q = t; q < BM * BK / 8; q += 128) {  // по 8 half
            const int r = q / (BK / 8), c = q % (BK / 8) * 8;
            uint4 va = make_uint4(0, 0, 0, 0), vb = va;
            if (m0 + r < g.M && k0 + c < g.K) va = *(const uint4 *)(A + (size_t)(m0 + r) * g.lda + k0 + c);
            if (n0 + r < g.N && k0 + c < g.K) vb = *(const uint4 *)(B + (size_t)(n0 + r) * g.ldb + k0 + c);
            *(uint4 *)(sa + r * LD + c) = va;
            *(uint4 *)(sb + r * LD + c) = vb;
        }
        __syncthreads();
        for (int kk = 0; kk < BK; kk += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa[2];
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb[2];
            for (int i = 0; i < 2; ++i) wmma::load_matrix_sync(fa[i], sa + ((w >> 1) * 32 + i * 16) * LD + kk, LD);
            for (int j = 0; j < 2; ++j) wmma::load_matrix_sync(fb[j], sb + ((w & 1) * 32 + j * 16) * LD + kk, LD);
            for (int i = 0; i < 2; ++i)
                for (int j = 0; j < 2; ++j) wmma::mma_sync(acc[i][j], fa[i], fb[j], acc[i][j]);
        }
        __syncthreads();
    }
    for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 2; ++j)
            wmma::store_matrix_sync(sc + ((w >> 1) * 32 + i * 16) * (BN + 4) + (w & 1) * 32 + j * 16, acc[i][j], BN + 4,
                                    wmma::mem_row_major);
    __syncthreads();
#endif
    char * C = (char *)g.C + (z1 * g.sC1 + z2 * g.sC2) * (g.f32 ? 4 : 2);
    for (int q = t; q < BM * BN; q += 128) {
        const int r = q / BN, c = q % BN, gr = m0 + r, gc = n0 + c;
        if (gr >= g.M || gc >= g.N) continue;
        float v = sc[r * (BN + 4) + c];
        if (g.bias) v += g.bias[gc];
        if (g.gelu) v = lid_gelu(v);
        if (g.add) v += g.add[(size_t)(gr % g.addmod) * g.N + gc];
        const size_t o = (size_t)gr * g.ldc + gc;
        if (g.f32) {
            float * p = (float *)C + o;
            *p = g.res ? *p + v : v;
        } else {
            __half * p = (__half *)C + o;
            *p = __float2half(g.res ? __half2float(*p) + v : v);
        }
    }
}

// кадры STFT с отражением на краях окна: fr[w * F + f][j] = x(f * 160 + j - 200) окна w; звук окна — n отсчётов, дальше нули до L
__global__ void k_lid_frames(const short * pcm, const int * n, int L, int F, __half * fr) {
    const int wf = blockIdx.x, w = wf / F, f = wf % F, last = L - 1;
    for (int j = threadIdx.x; j < 400; j += blockDim.x) {
        int i = f * 160 + j - 200;
        if (i < 0) i = -i;
        if (i > last) i = 2 * last - i;
        i = max(0, min(i, last));
        fr[(size_t)wf * 400 + j] = __float2half(i < n[w] ? pcm[(size_t)w * L + i] / 32768.f : 0.f);
    }
}
// мощность спектра -> мел -> log10; spec [кадр][402] (cos, sin по полосам), mf [80][201]
__global__ void k_lid_mel(const float * spec, const float * mf, float * mel) {
    __shared__ float p[201];
    const int f = blockIdx.x;
    for (int k = threadIdx.x; k < 201; k += blockDim.x) {
        const float a = spec[(size_t)f * 402 + 2 * k], b = spec[(size_t)f * 402 + 2 * k + 1];
        p[k] = a * a + b * b;
    }
    __syncthreads();
    for (int m = threadIdx.x; m < 80; m += blockDim.x) {
        float s = 0;
        for (int k = 0; k < 201; ++k) s += mf[m * 201 + k] * p[k];
        mel[(size_t)f * 80 + m] = log10f(fmaxf(s, 1e-10f));
    }
}
// нормировка как у whisper — по максимуму окна: (max(v, mx - 8) + 4) / 4
__global__ void k_lid_norm(const float * mel, int F, __half * out) {
    __shared__ float r[256];
    const int w = blockIdx.x;
    const float * x = mel + (size_t)w * F * 80;
    float m = -1e30f;
    for (int i = threadIdx.x; i < F * 80; i += 256) m = fmaxf(m, x[i]);
    r[threadIdx.x] = m;
    __syncthreads();
    for (int s = 128; s; s >>= 1) {
        if (threadIdx.x < s) r[threadIdx.x] = fmaxf(r[threadIdx.x], r[threadIdx.x + s]);
        __syncthreads();
    }
    m = r[0];
    for (int i = threadIdx.x; i < F * 80; i += 256) out[(size_t)w * F * 80 + i] = __float2half((fmaxf(x[i], m - 8.f) + 4.f) / 4.f);
}
// свёртка k=3, pad 1 как матрица: col[w * To + t][c * 3 + j] = x[w * Ti + t * st + j - 1][c], вне окна — 0
__global__ void k_lid_im2col(const __half * x, int Ti, int To, int ch, int st, __half * col) {
    const int r = blockIdx.x, w = r / To, t = r % To;
    for (int q = threadIdx.x; q < ch * 3; q += blockDim.x) {
        const int c = q / 3, j = q % 3, s = t * st + j - 1;
        col[(size_t)r * ch * 3 + q] = s < 0 || s >= Ti ? __float2half(0.f) : x[((size_t)w * Ti + s) * ch + c];
    }
}
// LayerNorm по строкам ширины d (eps 1e-5)
__global__ void k_lid_ln(const __half * x, const float * gw, const float * gb, int d, __half * y) {
    __shared__ float r[2][128];
    const int row = blockIdx.x;
    const __half * p = x + (size_t)row * d;
    float s = 0, q = 0;
    for (int i = threadIdx.x; i < d; i += 128) {
        const float v = __half2float(p[i]);
        s += v;
        q += v * v;
    }
    r[0][threadIdx.x] = s;
    r[1][threadIdx.x] = q;
    __syncthreads();
    for (int k = 64; k; k >>= 1) {
        if (threadIdx.x < k) {
            r[0][threadIdx.x] += r[0][threadIdx.x + k];
            r[1][threadIdx.x] += r[1][threadIdx.x + k];
        }
        __syncthreads();
    }
    const float mu = r[0][0] / d, inv = rsqrtf(fmaxf(r[1][0] / d - mu * mu, 0.f) + 1e-5f);
    for (int i = threadIdx.x; i < d; i += 128) y[(size_t)row * d + i] = __float2half((__half2float(p[i]) - mu) * inv * gw[i] + gb[i]);
}
// softmax строк длины n на месте (fp16 хранение, счёт во float)
__global__ void k_lid_softmax(__half * s, int n) {
    __shared__ float r[128];
    __half * p = s + (size_t)blockIdx.x * n;
    float m = -1e30f;
    for (int i = threadIdx.x; i < n; i += 128) m = fmaxf(m, __half2float(p[i]));
    r[threadIdx.x] = m;
    __syncthreads();
    for (int k = 64; k; k >>= 1) {
        if (threadIdx.x < k) r[threadIdx.x] = fmaxf(r[threadIdx.x], r[threadIdx.x + k]);
        __syncthreads();
    }
    m = r[0];
    __syncthreads();
    float z = 0;
    for (int i = threadIdx.x; i < n; i += 128) z += __expf(__half2float(p[i]) - m);
    r[threadIdx.x] = z;
    __syncthreads();
    for (int k = 64; k; k >>= 1) {
        if (threadIdx.x < k) r[threadIdx.x] += r[threadIdx.x + k];
        __syncthreads();
    }
    const float iz = 1.f / r[0];
    for (int i = threadIdx.x; i < n; i += 128) p[i] = __float2half(__expf(__half2float(p[i]) - m) * iz);
}
// V^T по головам: vt[(w * H + h)][e][t] = qkv[w * T + t][2d + h * dh + e]
__global__ void k_lid_vt(const __half * qkv, int T, int H, int dh, int d, __half * vt) {
    const int wh = blockIdx.x, w = wh / H, h = wh % H;
    for (int q = threadIdx.x; q < T * dh; q += blockDim.x) {
        const int e = q / T, t = q % T;
        vt[(size_t)wh * dh * T + q] = qkv[((size_t)w * T + t) * 3 * d + 2 * d + h * dh + e];
    }
}
// пулинг вниманием по первым valid кадрам окна, LayerNorm, голова языков, softmax: блок на окно
__global__ void k_lid_head(const __half * x, int T, int d, const int * valid, const float * pw, float pb, const float * nw,
                           const float * nb, const float * hw, const float * hb, int nl, float * prob) {
    extern __shared__ float sm[];
    float *sc = sm, *pv = sm + T, *lg = pv + d;
    __shared__ float r[256];
    const int w = blockIdx.x, v = valid[w];
    const __half * X = x + (size_t)w * T * d;
    for (int t = threadIdx.x; t < v; t += 256) {
        float s = pb;
        for (int i = 0; i < d; ++i) s += __half2float(X[(size_t)t * d + i]) * pw[i];
        sc[t] = s;
    }
    __syncthreads();
    float m = -1e30f;
    for (int t = threadIdx.x; t < v; t += 256) m = fmaxf(m, sc[t]);
    r[threadIdx.x] = m;
    __syncthreads();
    for (int k = 128; k; k >>= 1) {
        if (threadIdx.x < k) r[threadIdx.x] = fmaxf(r[threadIdx.x], r[threadIdx.x + k]);
        __syncthreads();
    }
    m = r[0];
    __syncthreads();
    float z = 0;
    for (int t = threadIdx.x; t < v; t += 256) {
        sc[t] = __expf(sc[t] - m);
        z += sc[t];
    }
    r[threadIdx.x] = z;
    __syncthreads();
    for (int k = 128; k; k >>= 1) {
        if (threadIdx.x < k) r[threadIdx.x] += r[threadIdx.x + k];
        __syncthreads();
    }
    const float iz = 1.f / r[0];
    __syncthreads();
    for (int i = threadIdx.x; i < d; i += 256) {
        float s = 0;
        for (int t = 0; t < v; ++t) s += sc[t] * __half2float(X[(size_t)t * d + i]);
        pv[i] = s * iz;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float a = 0, b = 0;
        for (int i = 0; i < d; ++i) {
            a += pv[i];
            b += pv[i] * pv[i];
        }
        a /= d;
        r[0] = a;
        r[1] = rsqrtf(fmaxf(b / d - a * a, 0.f) + 1e-5f);
    }
    __syncthreads();
    const float mu = r[0], inv = r[1];
    __syncthreads();
    for (int i = threadIdx.x; i < d; i += 256) pv[i] = (pv[i] - mu) * inv * nw[i] + nb[i];
    __syncthreads();
    for (int k = threadIdx.x; k < nl; k += 256) {
        float s = hb[k];
        for (int i = 0; i < d; ++i) s += hw[(size_t)k * d + i] * pv[i];
        lg[k] = s;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float mx = -1e30f, s = 0;
        for (int k = 0; k < nl; ++k) mx = fmaxf(mx, lg[k]);
        for (int k = 0; k < nl; ++k) s += expf(lg[k] - mx);
        for (int k = 0; k < nl; ++k) prob[(size_t)w * nl + k] = expf(lg[k] - mx) / s;
    }
}
