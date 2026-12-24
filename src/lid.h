// [tachyscribe] Определитель языка на GPU: файл tinylid (TLID v1), окна по 6.4 с одной пачкой.
// Формат и устройство сети — по исходнику tinylid (github.com/dkaraush/tinylid, только чтение); код свой.
#pragma once
#include "kernels/lid.cuh"
#include "hostio.h"
#include <cmath>
#include <cstring>
#include <string>
#include <vector>

struct Lid {
    static constexpr int L = 102400, F = 640, T = 320;  // окно: 6.4 с, кадров мела 640, кадров энкодера 320
    // sis — близкие языки (uk -> ru …)
    int nm = 0, d = 0, H = 0, nl = 0;
    std::vector<int> ffn;
    std::vector<std::string> langs;
    std::vector<std::vector<int>> sis;
    bool ok = false;
    std::string err;
    // веса на хосте (fp16 матрицы, float векторы) и их место на GPU
    struct HL {
        std::vector<__half> qkv, o, f1, f2;
        std::vector<float> l1w, l1b, bqkv, bo, l2w, l2b, b1, b2;
    };
    std::vector<float> mf, c1b, c2b, low, lob, pw, nw, nb, hw, hb, pos;
    float pb = 0;
    std::vector<__half> c1, c2, dft;
    std::vector<HL> hl;
    struct GL {
        __half *qkv, *o, *f1, *f2;
        float *l1w, *l1b, *bqkv, *bo, *l2w, *l2b, *b1, *b2;
    };
    std::vector<GL> gl;
    __half *gc1 = nullptr, *gc2 = nullptr, *gdft = nullptr;
    float *gmf, *gc1b, *gc2b, *glow, *glob, *gpw, *gnw, *gnb, *ghw, *ghb, *gpos;
    std::vector<void *> mem;
    int cap = 0;  // всё выделенное; cap — окон, под сколько есть рабочие буферы
    short * pcm = nullptr;
    int * gn = nullptr;
    __half *fr = nullptr, *melh, *col, *h1, *x, *h, *qkv, *S, *vt, *ctx, *ff;
    float *spec, *mel, *prob;

    static float f16(uint16_t h) {
        const uint32_t s = (uint32_t)(h >> 15) << 31;
        int e = (h >> 10) & 31;
        uint32_t m = h & 1023, b;
        if (e == 0) {
            if (!m)
                b = s;
            else {
                e = 113;
                while (!(m & 1024)) {
                    m <<= 1;
                    --e;
                }
                b = s | ((uint32_t)e << 23) | ((m & 1023) << 13);
            }
        } else if (e == 31)
            b = s | 0x7f800000u | (m << 13);
        else
            b = s | ((uint32_t)(e + 112) << 23) | (m << 13);
        float f;
        memcpy(&f, &b, 4);
        return f;
    }

    bool load(const char * path) {
        FILE * f = fopen8(path, L"rb");
        if (!f) {
            err = std::string(TR("no file ", "нет файла ")) + path;
            return false;
        }
        std::vector<uint8_t> b;
        {
            uint8_t t[65536];
            size_t n;
            while ((n = fread(t, 1, sizeof t, f)) > 0) b.insert(b.end(), t, t + n);
        }
        fclose(f);
        size_t p = 0;
        bool bad = false;
        auto take = [&](size_t n) -> const uint8_t * {
            if (p + n > b.size()) {
                bad = true;
                static uint8_t z[8] = {};
                p = b.size();
                return z;
            }
            const uint8_t * r = &b[p];
            p += n;
            return r;
        };
        auto u32 = [&] {
            uint32_t v;
            memcpy(&v, take(4), 4);
            return (int)v;
        };
        auto mat = [&](int rows, int cols) {  // f32 или 4 бита с fp16-масштабом на group весов
            std::vector<float> v;
            const int kind = *take(1);
            if (u32() != rows || u32() != cols) {
                bad = true;
                return v;
            }
            const size_t n = (size_t)rows * cols;
            v.resize(n);
            if (kind == 0) {
                memcpy(v.data(), take(n * 4), bad ? 0 : n * 4);
                return v;
            }
            const int g = u32();
            if (kind != 1 || g <= 0 || n % g) {
                bad = true;
                return v;
            }
            const uint8_t *sc = take(n / g * 2), *q = take(n / 2);
            if (bad) return v;
            for (size_t i = 0; i < n; ++i) {
                uint16_t h;
                memcpy(&h, sc + i / g * 2, 2);
                v[i] = (float)(((q[i / 2] >> (4 * (i % 2))) & 15) - 8) * f16(h);
            }
            return v;
        };
        auto half = [](const std::vector<float> & v, float k = 1) {
            std::vector<__half> o(v.size());
            for (size_t i = 0; i < v.size(); ++i) o[i] = __float2half(v[i] * k);
            return o;
        };
        if (memcmp(take(4), "TLID", 4) || u32() != 1) {
            err = TR("not a tinylid v1 file", "не файл tinylid v1");
            return false;
        }
        nm = u32();
        d = u32();
        H = u32();
        const int ly = u32();
        nl = u32();
        if (bad || nm != 80 || d != 384 || H != 6 || ly < 1 || ly > 16 || nl < 1 || nl > 256) {
            err = TR("tinylid: expected 80 mel bins, width 384, 6 heads", "tinylid: ждали 80 мел, ширину 384, 6 голов");
            return false;
        }
        for (int i = 0; i < ly; ++i) ffn.push_back(u32());
        std::vector<std::vector<std::string>> sn;
        for (int i = 0; i < nl; ++i) {
            const int n = *take(1);
            std::string raw((const char *)take(n), n);
            const size_t z = raw.find('\0');
            langs.push_back(raw.substr(0, z));
            sn.emplace_back();
            if (z != std::string::npos)
                for (size_t a = z + 1; a <= raw.size();) {
                    size_t c = raw.find(',', a);
                    if (c == std::string::npos) c = raw.size();
                    if (c > a) sn.back().push_back(raw.substr(a, c - a));
                    a = c + 1;
                }
        }
        sis.resize(nl);
        for (int i = 0; i < nl; ++i)
            for (auto & s : sn[i])
                for (int j = 0; j < nl; ++j)
                    if (j != i && langs[j] == s) sis[i].push_back(j);
        mf.resize(80 * 201);
        memcpy(mf.data(), take(mf.size() * 4), bad ? 0 : mf.size() * 4);
        c1 = half(mat(d, nm * 3));
        c1b = mat(d, 1);
        c2 = half(mat(d, d * 3));
        c2b = mat(d, 1);
        const float qs = 1.f / std::sqrt((float)(d / H));  // масштаб q вложен в веса и смещение q
        for (int i = 0; i < ly; ++i) {
            HL l;
            l.l1w = mat(d, 1);
            l.l1b = mat(d, 1);
            auto q = mat(d, d), qb = mat(d, 1), k = mat(d, d), v = mat(d, d), vb = mat(d, 1);
            std::vector<float> w;
            w.insert(w.end(), q.begin(), q.end());
            for (auto & a : w) a *= qs;
            w.insert(w.end(), k.begin(), k.end());
            w.insert(w.end(), v.begin(), v.end());
            l.qkv = half(w);
            l.bqkv = qb;
            for (auto & a : l.bqkv) a *= qs;
            l.bqkv.resize(2 * d, 0.f);
            l.bqkv.insert(l.bqkv.end(), vb.begin(), vb.end());
            l.o = half(mat(d, d));
            l.bo = mat(d, 1);
            l.l2w = mat(d, 1);
            l.l2b = mat(d, 1);
            l.f1 = half(mat(ffn[i], d));
            l.b1 = mat(ffn[i], 1);
            l.f2 = half(mat(d, ffn[i]));
            l.b2 = mat(d, 1);
            hl.push_back(std::move(l));
        }
        low = mat(d, 1);
        lob = mat(d, 1);
        pw = mat(1, d);
        pb = mat(1, 1)[0];
        nw = mat(d, 1);
        nb = mat(d, 1);
        hw = mat(nl, d);
        hb = mat(nl, 1);
        if (bad || p != b.size()) {
            err = TR("tinylid: the file is truncated or of another version", "tinylid: файл обрезан или не той версии");
            return false;
        }
        // строки 2k / 2k+1: окно Ханна (периодическое) * cos / sin полосы k
        const double PI = 3.14159265358979323846;
        dft.resize((size_t)402 * 400);
        for (int k = 0; k < 201; ++k)
            for (int n = 0; n < 400; ++n) {
                const double wn = 0.5 - 0.5 * std::cos(2 * PI * n / 400), a = 2 * PI * ((k * n) % 400) / 400;
                dft[(size_t)2 * k * 400 + n] = __float2half((float)(wn * std::cos(a)));
                dft[(size_t)(2 * k + 1) * 400 + n] = __float2half((float)(wn * std::sin(a)));
            }
        pos.resize((size_t)T * d);
        const double inc = std::log(10000.0) / (d / 2 - 1);
        for (int t = 0; t < T; ++t)
            for (int i = 0; i < d / 2; ++i) {
                const double a = t * std::exp(-inc * i);
                pos[(size_t)t * d + i] = (float)std::sin(a);
                pos[(size_t)t * d + d / 2 + i] = (float)std::cos(a);
            }
        return ok = true;
    }
    int find(const std::string & c) const {
        for (int i = 0; i < nl; ++i)
            if (langs[i] == c) return i;
        return -1;
    }

    template <class V>
    auto up(const std::vector<V> & v) {
        V * q;
        CK(cudaMalloc(&q, v.size() * sizeof(V)));
        mem.push_back(q);
        CK(cudaMemcpy(q, v.data(), v.size() * sizeof(V), cudaMemcpyHostToDevice));
        return q;
    }
    template <class V>
    V * buf(size_t n) {
        V * q;
        CK(cudaMalloc(&q, n * sizeof(V)));
        mem.push_back(q);
        return q;
    }
    void release() {
        for (void * q : mem) CK(cudaFree(q));
        mem.clear();
        gl.clear();
        cap = 0;
        gc1 = nullptr;
    }
    void ready(int W) {  // веса и буферы на W окон
        if (gc1 && W <= cap) return;
        release();
        cap = std::max(W, 8);
        gc1 = up(c1);
        gc2 = up(c2);
        gdft = up(dft);
        gmf = up(mf);
        gc1b = up(c1b);
        gc2b = up(c2b);
        glow = up(low);
        glob = up(lob);
        gpw = up(pw);
        gnw = up(nw);
        gnb = up(nb);
        ghw = up(hw);
        ghb = up(hb);
        gpos = up(pos);
        for (auto & l : hl)
            gl.push_back({up(l.qkv), up(l.o), up(l.f1), up(l.f2), up(l.l1w), up(l.l1b), up(l.bqkv), up(l.bo), up(l.l2w), up(l.l2b),
                          up(l.b1), up(l.b2)});
        int fm = 0;
        for (int q : ffn) fm = std::max(fm, q);
        const size_t R = (size_t)cap * T, Rf = (size_t)cap * F;
        pcm = buf<short>((size_t)cap * L);
        gn = buf<int>(cap * 2);
        fr = buf<__half>(Rf * 400);
        spec = buf<float>(Rf * 402);
        mel = buf<float>(Rf * 80);
        melh = buf<__half>(Rf * 80);
        col = buf<__half>(std::max(Rf * 240, R * d * 3));
        h1 = buf<__half>(Rf * d);
        x = buf<__half>(R * d);
        h = buf<__half>(R * d);
        qkv = buf<__half>(R * 3 * d);
        S = buf<__half>((size_t)cap * H * T * T);
        vt = buf<__half>((size_t)cap * H * (d / H) * T);
        ctx = buf<__half>(R * d);
        ff = buf<__half>(R * fm);
        prob = buf<float>((size_t)cap * nl);
    }
    static void gemm(GArg g, int batch = 1) { k_hgemm<<<dim3((g.N + 63) / 64, (g.M + 63) / 64, batch), 128>>>(g); }
    static GArg ga(const __half * A, int lda, const __half * B, int ldb, void * C, int ldc, int M, int N, int K) {
        GArg g;
        g.A = A;
        g.B = B;
        g.C = C;
        g.lda = lda;
        g.ldb = ldb;
        g.ldc = ldc;
        g.M = M;
        g.N = N;
        g.K = K;
        return g;
    }

    // вероятности языков (nl на окно) для W окон по L отсчётов; n — сколько отсчётов окна настоящие (остальное — нули)
    // Lw — длина окна в отсчётах, кратна 2560 (кадров энкодера кратно 8), не больше L: окна в a лежат с этим шагом
    std::vector<float> predict(const std::vector<short> & a, const std::vector<int> & n, int Lw = L) {
        const int W = (int)n.size();
        if (!W) return {};
        ready(W);
        const int L = Lw, F = L / 160, T = L / 320;  // заслоняют наибольшие размеры: буферы рассчитаны на них
        std::vector<int> nv(2 * W);
        for (int w = 0; w < W; ++w) {
            nv[w] = std::min(n[w], L);
            nv[W + w] = std::max(1, std::min(T, nv[w] / 320));
        }
        CK(cudaMemcpy(pcm, a.data(), (size_t)W * L * 2, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(gn, nv.data(), 2 * W * 4, cudaMemcpyHostToDevice));
        const int Rf = W * F, R = W * T, dh = d / H;
        k_lid_frames<<<Rf, 128>>>(pcm, gn, L, F, fr);
        {
            GArg g = ga(fr, 400, gdft, 400, spec, 402, Rf, 402, 400);
            g.f32 = 1;
            gemm(g);
        }
        k_lid_mel<<<Rf, 128>>>(spec, gmf, mel);
        k_lid_norm<<<W, 256>>>(mel, F, melh);
        k_lid_im2col<<<Rf, 128>>>(melh, F, F, nm, 1, col);
        {
            GArg g = ga(col, nm * 3, gc1, nm * 3, h1, d, Rf, d, nm * 3);
            g.bias = gc1b;
            g.gelu = 1;
            gemm(g);
        }
        k_lid_im2col<<<R, 128>>>(h1, F, T, d, 2, col);
        {
            GArg g = ga(col, d * 3, gc2, d * 3, x, d, R, d, d * 3);
            g.bias = gc2b;
            g.gelu = 1;
            g.add = gpos;
            g.addmod = T;
            gemm(g);
        }
        for (size_t i = 0; i < gl.size(); ++i) {
            const GL & l = gl[i];
            const int fn = ffn[i];
            k_lid_ln<<<R, 128>>>(x, l.l1w, l.l1b, d, h);
            {
                GArg g = ga(h, d, l.qkv, d, qkv, 3 * d, R, 3 * d, d);
                g.bias = l.bqkv;
                gemm(g);
            }
            {
                GArg g = ga(qkv, 3 * d, qkv + d, 3 * d, S, T, T, T, dh);
                g.H = H;
                g.sA1 = g.sB1 = (long long)T * 3 * d;
                g.sA2 = g.sB2 = dh;
                g.sC1 = (long long)H * T * T;
                g.sC2 = (long long)T * T;
                gemm(g, W * H);
            }
            k_lid_softmax<<<W * H * T, 128>>>(S, T);
            k_lid_vt<<<W * H, 256>>>(qkv, T, H, dh, d, vt);
            {
                GArg g = ga(S, T, vt, T, ctx, d, T, dh, T);
                g.H = H;
                g.sA1 = (long long)H * T * T;
                g.sA2 = (long long)T * T;
                g.sB1 = (long long)H * dh * T;
                g.sB2 = (long long)dh * T;
                g.sC1 = (long long)T * d;
                g.sC2 = dh;
                gemm(g, W * H);
            }
            {
                GArg g = ga(ctx, d, l.o, d, x, d, R, d, d);
                g.bias = l.bo;
                g.res = 1;
                gemm(g);
            }
            k_lid_ln<<<R, 128>>>(x, l.l2w, l.l2b, d, h);
            {
                GArg g = ga(h, d, l.f1, d, ff, fn, R, fn, d);
                g.bias = l.b1;
                g.gelu = 1;
                gemm(g);
            }
            {
                GArg g = ga(ff, fn, l.f2, fn, x, d, R, d, fn);
                g.bias = l.b2;
                g.res = 1;
                gemm(g);
            }
        }
        k_lid_ln<<<R, 128>>>(x, glow, glob, d, h);
        k_lid_head<<<W, 256, (T + d + nl) * 4>>>(h, T, d, gn + W, gpw, pb, gnw, gnb, ghw, ghb, nl, prob);
        std::vector<float> o((size_t)W * nl);
        CK(cudaMemcpy(o.data(), prob, o.size() * 4, cudaMemcpyDeviceToHost));
        return o;
    }
    // вероятности, сведённые к разрешённым языкам: чужой язык отдаёт вероятность самому вероятному разрешённому близкому, иначе — other
    std::vector<float> restrict(const float * p, const std::vector<int> & ok) const {
        std::vector<float> o(nl, 0.f);
        const int other = find("other");
        float s = 0;
        for (int i = 0; i < nl; ++i) {
            if (ok[i] || i == other) {
                o[i] += p[i];
                continue;
            }
            int b = -1;
            for (int j : sis[i])
                if (ok[j] && (b < 0 || p[j] > p[b])) b = j;
            if (b < 0) b = other;
            if (b >= 0) o[b] += p[i];
        }
        for (float v : o) s += v;
        if (s > 0)
            for (float & v : o) v /= s;
        return o;
    }
};
