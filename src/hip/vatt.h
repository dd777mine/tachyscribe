// [tachyscribe] Vega 8: внимание без mma (вместо k_lse и k_pv из kernels/attn.cuh). Группа — 64 строки куска (Blk), 256 нитей:
// оценки: нить = 4 строки x 2 ключа плитки (ключ из LDS — сразу в 4 строки); P·V: нить = строка r (tid / 4) и четверть q4 (tid % 4).
// Ключи идут плитками по 32 через LDS:
//   оценка s = Q·K (fp16, как mma f16 RTX) + Σe pq[e]·Pos[h][j - i + PMAX][e] + c0 — в единицах log2 (множитель внесён в веса);
//   MODE 0 — lse = log2 Σ 2^s по ключам куска; MODE 1 — самовнимание головы blockIdx.y (16 столбцов V);
//   MODE 2 — нелинейное внимание (оценки головы 0), CT столбцов V на группу (blockIdx.y), выход умножается на z.
// P = 2^(s - lse) — в LDS (fp16), P·V — суммы fp16 на плитку 32 ключей, между плитками fp32.
// V — построчно (эпилоги L_PAIR и L_TANH под TA_VATT, src/hip/vlin.h): самовнимание [R][H*16], нелинейное [R][ng*32], столбцы натуральные.
// Выход — в раскладке RTX (её ждут веса sout и nout): самовнимание O[h*16 + c*4 + t*2 + e], нелинейное O[G*32 + c*8 + t*2 + e] для столбца
// n = (голова или G)*… + t*8 + 2c + e.
#pragma once
#include "../kernels/attn.cuh"

template <int MODE, int CT>
__global__ void __launch_bounds__(256) k_vatt(AttArg a) {
    constexpr int CTV = CT > 0 ? CT : 8, CW = CTV / 4;  // столбцов V на нить
    __shared__ __align__(16) __half Ks[32][32];
    __shared__ __align__(16) __half Ps[64][40];
    __shared__ __align__(16) __half Vs[32][CTV];
    const Blk b = a.blk[blockIdx.x];
    const int tid = threadIdx.x, H = a.H, h = MODE == 2 ? 0 : blockIdx.y, j1 = b.st + b.t;
    // оценки: нить = 4 строки (rg * 4 ..) x 2 ключа плитки (2 ks, 2 ks + 1) — ключ из LDS идёт сразу в 4 строки
    // RPT строк на нить (нелинейное — 2: у него ещё 24 суммы P·V в регистрах), KPT = 8 / RPT ключей плитки на нить
    constexpr int RPT = MODE == 2 ? 2 : 4, TPR = 4 * RPT, KPT = 8 / RPT;
    const int rg = tid / TPR, ks = tid % TPR, ne = a.pmax + 4;
    __half2 qv[RPT][16];
    float pq[RPT][4], c0[RPT];
    int prw[RPT], par[RPT];
#pragma unroll
    for (int rr = 0; rr < RPT; ++rr) {
        const int row = b.st + b.i0 + rg * RPT + rr;
        prw[rr] = row;
        par[rr] = (a.pmax - row) & 1;  // v = j - row + pmax; j чётное -> чётность v = par
        const uint4 * qp = (const uint4 *)(a.q + (size_t)row * a.qs + h * 32);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint4 u = qp[i];
            __builtin_memcpy(&qv[rr][4 * i], &u, 16);
        }
        const uint2 u = *(const uint2 *)(a.q + (size_t)row * a.qs + H * 32 + h * 4);
        __half2 p2[2];
        __builtin_memcpy(p2, &u, 8);
        const float2 p0 = __half22float2(p2[0]), p1 = __half22float2(p2[1]);
        pq[rr][0] = p0.x;
        pq[rr][1] = p0.y;
        pq[rr][2] = p1.x;
        pq[rr][3] = p1.y;
        c0[rr] = MODE ? -a.lse[(size_t)min(row, j1 - 1) * H + h] : 0.f;
    }
    // P·V: нить = строка r, четверть q4 (как раньше)
    const int r = tid >> 2, q4 = tid & 3, row = b.st + b.i0 + r;
    const bool live = b.i0 + r < b.t;
    const int vstr = MODE == 1 ? H * 16 : a.ng * 32, cb = MODE == 2 ? blockIdx.y * CTV : 0, vo = MODE == 1 ? h * 16 : 0;
    float e[RPT] = {}, acc[CW];
#pragma unroll
    for (int i = 0; i < CW; ++i) acc[i] = 0.f;
    // плитки — от начала куска (b.st кратно 8, чётность j сохраняется): порядок сложения не зависит от места куска в пачке
    for (int j0 = b.st; j0 < j1; j0 += 32) {
        __syncthreads();
        if (tid < 128) {  // ключи плитки: 32 x 32 half головы h
            const int kj = tid >> 2, u = tid & 3, j = j0 + kj;
            uint4 v = make_uint4(0, 0, 0, 0);
            if (j >= b.st && j < j1) v = ((const uint4 *)a.k)[((size_t)(j >> 3) * H + h) * 32 + (j & 7) * 4 + u];
            *(uint4 *)&Ks[kj][u * 8] = v;
        }
        if (MODE) {  // V плитки: 32 ключа x CT столбцов; вне куска — нули (P там 0, но 0 * NaN = NaN)
            for (int i = tid; i < 32 * CTV / 8; i += 256) {
                const int kj = i / (CTV / 8), cc = i % (CTV / 8) * 8, j = j0 + kj, col = cb + cc;
                uint4 v = make_uint4(0, 0, 0, 0);
                if (j >= b.st && j < j1 && col < vstr) v = *(const uint4 *)(a.v + (size_t)j * vstr + vo + col);
                *(uint4 *)&Vs[kj][cc] = v;
            }
        }
        __syncthreads();
#pragma unroll
        for (int kp = 0; kp < KPT / 2; ++kp) {
            const int jp = j0 + ks * KPT + 2 * kp;  // чётный ключ пары
            float pp[RPT][2];
#pragma unroll
            for (int rr = 0; rr < RPT; ++rr) {
                const int idx = min(max((jp - prw[rr] + a.pmax - par[rr]) >> 1, 0), ne - 1);
                const uint4 pe = __ldg((const uint4 *)a.pos + (size_t)(h * 2 + par[rr]) * ne + idx);
                __half2 ph[4];
                __builtin_memcpy(ph, &pe, 16);
                pp[rr][0] = pp[rr][1] = 0.f;
#pragma unroll
                for (int x = 0; x < 4; ++x) {
                    const float2 f = __half22float2(ph[x]);
                    pp[rr][0] = fmaf(pq[rr][x], f.x, pp[rr][0]);
                    pp[rr][1] = fmaf(pq[rr][x], f.y, pp[rr][1]);
                }
            }
#pragma unroll
            for (int x = 0; x < 2; ++x) {
                const int jj = ks * KPT + 2 * kp + x, j = j0 + jj;
                __half2 kk[16];
                __builtin_memcpy(kk, &Ks[jj][0], 64);
                const bool ok = j >= b.st && j < j1;
#pragma unroll
                for (int rr = 0; rr < RPT; ++rr) {
                    __half2 d = __float2half2_rn(0.f);
#pragma unroll
                    for (int i = 0; i < 16; ++i) d = __hfma2(qv[rr][i], kk[i], d);
                    const float2 f = __half22float2(d);
                    const float sv = ok ? exp2f(f.x + f.y + pp[rr][x] + c0[rr]) : 0.f;
                    if (MODE == 0)
                        e[rr] += sv;
                    else
                        Ps[rg * RPT + rr][jj] = __float2half(sv);
                }
            }
        }
        if (MODE == 0) continue;
        __syncthreads();
        __half2 ah[CW / 2];
#pragma unroll
        for (int i = 0; i < CW / 2; ++i) ah[i] = __float2half2_rn(0.f);
#pragma unroll 4
        for (int k = 0; k < 32; ++k) {
            const __half2 p2 = __half2half2(Ps[r][k]);
            const __half2 * vr = (const __half2 *)&Vs[k][q4 * CW];
#pragma unroll
            for (int i = 0; i < CW / 2; ++i) ah[i] = __hfma2(p2, vr[i], ah[i]);
        }
#pragma unroll
        for (int i = 0; i < CW / 2; ++i) {
            const float2 f = __half22float2(ah[i]);
            acc[2 * i] += f.x;
            acc[2 * i + 1] += f.y;
        }
    }
    if (MODE == 0) {
#pragma unroll
        for (int rr = 0; rr < RPT; ++rr) {
            float v = e[rr];
#pragma unroll
            for (int o = 1; o < TPR; o <<= 1) v += __shfl_xor(v, o, 64);
            if (ks == 0 && b.i0 + rg * RPT + rr < b.t) a.lse[(size_t)prw[rr] * H + h] = log2f(v);
        }
        return;
    }
    if (!live) return;
    __half * o = a.o + (size_t)row * a.os;
    if (MODE == 1) {
#pragma unroll
        for (int i = 0; i < CW; ++i) {
            const int n = q4 * CW + i, c8 = n & 7;
            o[h * 16 + (c8 >> 1) * 4 + (n >> 3) * 2 + (c8 & 1)] = __float2half(acc[i]);
        }
    } else {
        const __half * z = a.z + (size_t)row * a.os;
#pragma unroll
        for (int i = 0; i < CW; ++i) {
            const int n = cb + q4 * CW + i, c8 = n & 7;
            if (n >= a.os) break;
            const int p = (n >> 5) * 32 + (c8 >> 1) * 8 + ((n >> 3) & 3) * 2 + (c8 & 1);
            o[p] = __hmul(__float2half(acc[i]), z[p]);
        }
    }
}
