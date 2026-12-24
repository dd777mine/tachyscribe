// [tachyscribe] Упаковка весов под mma m8n8k32.s4: поворот Адамара на всю ширину K, один масштаб на строку выхода,
// 1 плоскость (W4) или 2 плоскости (W8 = 16*hi + lo, обе s4). Раскладка: [плоскость][плитка n8][блок k128][32 нити] по 16 байт.
#pragma once
#include <cmath>
#include <cstdint>
#include <vector>
#include <algorithm>
#include <thread>
#include <atomic>

#include "rot.h"

// поворот строки из kb блоков — тот же порядок действий, что в quant_rows (kernels/common.cuh): группы вперемежку, бабочки по 16 парам,
// затем H4 между четвёрками нитей
inline void rot_host(float * v, int kb) {
    const std::vector<float> o(v, v + kb * 128);
    for (int u = 0; u < kb; ++u)
        for (int q = 0; q < 4; ++q) {
            float * g = v + u * 128 + q * 32;
            for (int i = 0; i < 4; ++i)
                for (int e = 0; e < 8; ++e) g[i * 8 + e] = o[rot_src(kb, u, q, i) * 8 + e];
            for (int s = 0; s < 4; ++s)
                for (int i = 0; i < 16; ++i) {
                    const int h = 8 >> s;
                    if (i & h) continue;
                    for (int x = 0; x < 2; ++x) {
                        float &p = g[2 * i + x], &r = g[2 * (i + h) + x];
                        const float a = p + r, b = p - r;
                        if (rot_swp(s, i)) {
                            p = b;
                            r = a;
                        } else {
                            p = a;
                            r = b;
                        }
                    }
                }
        }
    for (int u = 0; u < kb; ++u)
        for (int h = 1; h < 4; h <<= 1)
            for (int q = 0; q < 4; ++q)
                if (!(q & h))
                    for (int k = 0; k < 32; ++k) {
                        float &a = v[u * 128 + q * 32 + k], &b = v[u * 128 + (q + h) * 32 + k];
                        const float x = a + b, y = a - b;
                        a = x;
                        b = y;
                    }
    for (int k = 0; k < kb * 128; ++k) v[k] *= ROT_NORM;
}

#ifdef TA_HIP
// Vega (src/hip/vlin.h): из раскладки RTX — в раскладку V0: [N/128][KT][8 kq][64 нити] слов, слово — пара столбцов (c0 в битах 4kk,
// c0+1 в 16+4kk), k = 32kt + 4kq + kk, код +8; затем Sb — суммы кодов столбца: [Np] или (wide) [KB][Np] по блокам 128.
// Столбцы сверх N32 — код 0 (+8).
inline void vega_repack(const std::vector<uint32_t> & w, int N32, int KB, bool wide, uint32_t * out) {
    const int Np = (N32 + 127) / 128 * 128, Kp = KB * 128, KT = Kp / 32;
    auto code = [&](int n, int k) -> uint32_t {  // код +8 (0..15)
        if (n >= N32) return 8;
        const int t = n >> 3, rr = n & 7, b = k >> 7, kk = k & 127, wd = kk >> 3, nb = ((kk >> 1) & 3) + 4 * (kk & 1);
        const int lane = rr * 4 + (wd >> 2), el = wd & 3;
        return ((w[(((size_t)t * KB + b) * 32 + lane) * 4 + el] >> (4 * nb)) & 15u) ^ 8u;
    };
    int * Sb = (int *)(out + (size_t)Np * Kp / 8);
    for (int n = 0; n < Np; ++n) {
        int s = 0;
        for (int k = 0; k < Kp; ++k) {
            s += (int)code(n, k);
            if (wide && (k & 127) == 127) {
                Sb[(size_t)(k >> 7) * Np + n] = s;
                s = 0;
            }
        }
        if (!wide) Sb[n] = s;
    }
    for (int nt = 0; nt < Np / 128; ++nt)
        for (int kt = 0; kt < KT; ++kt)
            for (int kq = 0; kq < 8; ++kq)
                for (int l = 0; l < 64; ++l) {
                    const int c0 = nt * 128 + 2 * l;
                    uint32_t x = 0;
                    for (int kk = 0; kk < 4; ++kk) {
                        const int k = kt * 32 + kq * 4 + kk;
                        x |= code(c0, k) << (4 * kk);
                        x |= code(c0 + 1, k) << (16 + 4 * kk);
                    }
                    out[(((size_t)nt * KT + kt) * 8 + kq) * 64 + l] = x;
                }
}
inline size_t vega_bytes(int N32, int KB, bool wide) {
    const size_t Np = (N32 + 127) / 128 * 128;
    return Np * KB * 128 / 2 + Np * 4 * (wide ? KB : 1);
}
#endif

struct Packed {
    int N = 0, N32 = 0, KB = 0, PW = 1;  // выходов, выходов с дополнением до 32, блоков k128, плоскостей
    std::vector<uint32_t> w;  // [PW][N32/8][KB][32][4]
    std::vector<float> s;  // масштаб строки [N32]
};

inline int kb_for(int K) {
    return (K + 127) / 128;
}

template <class F>
inline void par_for(int n, F f) {
    const int nt = std::min(n, std::max(1, (int)std::thread::hardware_concurrency()));
    std::atomic<int> i{0};
    std::vector<std::thread> th;
    for (int t = 0; t < nt; ++t)
        th.emplace_back([&] {
            for (int j; (j = i++) < n;) f(j);
        });
    for (auto & t : th) t.join();
}

// w: [N][K]; wide: поворот по отдельным блокам 128 (вход потоком блоков), иначе на всю ширину (KB <= 4)
inline Packed pack_w(const std::vector<float> & w, int N, int K, int PW, bool wide) {
    Packed p;
    p.N = N;
    p.N32 = (N + 31) / 32 * 32;
    p.KB = kb_for(K);
    p.PW = PW;
    const int KB = p.KB, Kp = KB * 128, N8 = p.N32 / 8;
    p.w.assign((size_t)PW * N8 * KB * 32 * 4, 0);
    p.s.assign(p.N32, 0.f);
    auto tile = [&](int t) {
        std::vector<float> r(Kp);
        for (int n = t * 8; n < std::min(N, t * 8 + 8); ++n) {
            std::fill(r.begin(), r.end(), 0.f);
            std::copy(&w[(size_t)n * K], &w[(size_t)n * K] + K, r.begin());
            if (wide)
                for (int b = 0; b < KB; ++b) rot_host(&r[b * 128], 1);
            else
                rot_host(r.data(), KB);
            float mx = 0, ss = 0;
            for (float v : r) {
                mx = std::max(mx, std::fabs(v));
                ss += v * v;
            }
            if (mx == 0) continue;
            float st;
            const int lo = PW == 1 ? -8 : -136, hi = PW == 1 ? 7 : 119;
            if (PW == 2)
                st = mx / 119.f;
            else {
                const float rms = std::sqrt(ss / Kp);
                float best = 1e30f;
                st = 0.335f * rms;
                for (int i = 0; i < 13; ++i) {
                    const float c = rms * (0.24f + 0.02f * i), ic = 1.f / c;
                    float e = 0;
                    for (float v : r) {
                        const float q = std::min(7.f, std::max(-8.f, std::nearbyint(v * ic)));
                        const float d = q * c - v;
                        e += d * d;
                    }
                    if (e < best) {
                        best = e;
                        st = c;
                    }
                }
            }
            p.s[n] = st;
            const float inv = 1.f / st;
            const int rr = n - t * 8;
            for (int b = 0; b < KB; ++b)
                for (int k = 0; k < 128; ++k) {
                    const int q = std::min(hi, std::max(lo, (int)std::nearbyint(r[b * 128 + k] * inv)));
                    // пара p = k/2 -> слово p/4; первые элементы четырёх пар — полубайты 0..3, вторые — 4..7
                    const int wd = k >> 3, nb = ((k >> 1) & 3) + 4 * (k & 1);
                    const int lane = rr * 4 + (wd >> 2), el = wd & 3;  // нить (строка rr, c = wd/4), слово шага wd%4
                    for (int pl = 0; pl < PW; ++pl) {
                        const uint32_t v = pl == 0 ? (uint32_t)(q & 15) : (uint32_t)(((q + 8) >> 4) & 15);
                        p.w[((((size_t)pl * N8 + t) * KB + b) * 32 + lane) * 4 + el] |= v << (4 * nb);
                    }
                }
        }
    };
    for (int t = 0; t < N8; ++t) tile(t);
    return p;
}
