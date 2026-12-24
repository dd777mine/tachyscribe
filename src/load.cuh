// [tachyscribe] Загрузка: поворот и упаковка весов на хосте (все ядра CPU), одна заливка на GPU.
#pragma once
#include "engine.h"
#include "pack.h"
#include "onnx.h"
#include <sys/stat.h>
#include <functional>

#ifdef TA_HIP
inline int novg() {  // отладка Vega: TA_NOVG=маска (1 embed.out, 2 convnext, 4 ff стеков, 8 слои 8 бит) — раскладка RTX и эмуляция mma
    static const int v = getenv("TA_NOVG") ? atoi(getenv("TA_NOVG")) : 0;
    return v;
}
#endif
struct Loader {
    std::atomic<int> tiny{0};  // масштабы, которым мало точности fp16
    const Tzf & m;
    std::vector<std::function<void()>> jobs;
    std::vector<uint8_t> blob;
    std::vector<std::pair<void **, size_t>> fix;
    int nov = 0;  // Vega, отладка: следующие веса — в раскладке RTX
    explicit Loader(const Tzf & m) : m(m) { blob.reserve((size_t)160 << 20); }
    size_t put(const void * p, size_t n) {
        const size_t o = (blob.size() + 255) & ~(size_t)255;
        blob.resize(o + n);
        memcpy(&blob[o], p, n);
        return o;
    }
    template <class T>
    void arr(T *& dst, const std::vector<T> & v) {
        fix.push_back({(void **)&dst, put(v.data(), v.size() * sizeof(T))});
    }
    // место под веса выделяется сразу, упаковка идёт потом параллельно
    void lin(Lin & L, std::vector<float> w, int N, int K, const std::vector<float> * bias, Planes p,
             const std::vector<float> * p0 = nullptr, const std::vector<float> * p1 = nullptr, bool wide = false, int Npad = 0,
             bool perm = false) {
        // perm: четыре пары одной нити ложатся в выход подряд (см. k_lin)
        const int Nt = (std::max(N, Npad) + 31) / 32 * 32;
        w.resize((size_t)Nt * K, 0.f);
        L.N = std::max(N, Npad);
        L.N32 = Nt;
        L.KB = kb_for(K);
        L.K = K;
        L.pa = p.pa;
        L.pw = p.pw;
#ifdef TA_HIP
        // Vega: A4/W4 — k_vgemm (2 — широкий вход); 8 бит — веса fp16, k_hgemm (3)
        L.vg = nov || (p.pa != 1 && (novg() & 8)) ? 0 : p.pa == 1 && p.pw == 1 ? (wide ? 2 : 1) : 3;
        const size_t nw = L.vg == 3 ? (size_t)(L.N32 + 127) / 128 * 128 * L.KB * 128 * 2 : L.vg ? vega_bytes(L.N32, L.KB, wide) : (size_t)p.pw * (L.N32 / 8) * L.KB * 32 * 16,
#else
        const size_t nw = (size_t)p.pw * (L.N32 / 8) * L.KB * 32 * 16,
#endif
                     ow = (blob.size() + 255) & ~(size_t)255;
        blob.resize(ow + nw);
        // логический столбец -> место в выходе
        auto at = [perm](int n) {
            if (!perm) return n;
            const int t = n >> 3, c = (n >> 1) & 3;
            return (t >> 2) * 32 + (c * 4 + (t & 3)) * 2 + (n & 1);
        };
        std::vector<ParH> pr(Nt / 8);
        memset(pr.data(), 0, pr.size() * sizeof(ParH));
        auto cell = [](ParH * q, int n, int f) -> __half & {
            const int t = n >> 3;
            return ((__half *)&q[(t >> 2) * 4 + ((n >> 1) & 3)])[f * 8 + (t & 3) * 2 + (n & 1)];
        };
        for (int n = 0; n < Nt; ++n) {
            const int o = at(n);
            if (o >= N) continue;
            if (bias) cell(pr.data(), n, 1) = __float2half((*bias)[o]);
            if (p0) cell(pr.data(), n, 2) = __float2half((*p0)[o]);
            if (p1) cell(pr.data(), n, 3) = __float2half((*p1)[o]);
        }
        if (perm) {
            std::vector<float> q(w.size());
            for (int n = 0; n < Nt; ++n)
                std::copy(w.begin() + (size_t)at(n) * K, w.begin() + (size_t)(at(n) + 1) * K, q.begin() + (size_t)n * K);
            w.swap(q);
        }
        const size_t op = put(pr.data(), pr.size() * sizeof(ParH));
        fix.push_back({(void **)&L.W, ow});
        fix.push_back({(void **)&L.P, op});
        const int vg = L.vg;
        jobs.push_back([this, w = std::move(w), Nt, K, p, wide, ow, op, cell, vg] {
#ifdef TA_HIP
            if (vg == 3) {  // [Kp][Np] half, без поворота; масштаб 1
                const int Np = (Nt + 127) / 128 * 128, Kp = kb_for(K) * 128;
                __half * h = (__half *)&blob[ow];
                for (int k = 0; k < Kp; ++k)
                    for (int n = 0; n < Np; ++n) h[(size_t)k * Np + n] = __float2half(n < Nt && k < K ? w[(size_t)n * K + k] : 0.f);
                for (int n = 0; n < Nt; ++n) cell((ParH *)&blob[op], n, 0) = __float2half(1.f);
                return;
            }
#endif
            const Packed k = pack_w(w, Nt, K, p.pw, wide);
#ifdef TA_HIP
            if (vg)
                vega_repack(k.w, Nt, k.KB, wide, (uint32_t *)&blob[ow]);
            else
#endif
                memcpy(&blob[ow], k.w.data(), k.w.size() * 4);
            for (int n = 0; n < Nt; ++n) {
                cell((ParH *)&blob[op], n, 0) = __float2half(k.s[n]);
                if (k.s[n] > 0 && k.s[n] < 2e-4f) ++tiny;
            }
        });
    }
    void std_lin(Lin & L, const std::string & k, Planes p, int Npad = 0, bool perm = false) {
        const Tensor & w = m.get(k + ".weight");
        const auto b = m.t.find(k + ".bias");
        lin(L, w.v, w.rows(), w.cols(), b == m.t.end() ? nullptr : &b->second.v, p, nullptr, nullptr, false, Npad, perm);
    }
    void pack() {
        par_for((int)jobs.size(), [&](int i) { jobs[jobs.size() - 1 - i](); });
    }
};

static std::vector<float> softmax_v(const std::vector<float> & b) {
    float m = -1e30f, s = 0;
    for (float v : b) m = std::max(m, v);
    std::vector<float> o;
    for (float v : b) {
        o.push_back(std::exp(v - m));
        s += o.back();
    }
    for (float & v : o) v /= s;
    return o;
}
static std::vector<__half> half_v(const std::vector<float> & x) {
    std::vector<__half> o(x.size());
    for (size_t i = 0; i < x.size(); ++i) o[i] = __float2half(x[i]);
    return o;
}
static std::vector<float> transp(const std::vector<float> & x, int r, int c) {
    std::vector<float> o(x.size());
    for (int i = 0; i < r; ++i)
        for (int j = 0; j < c; ++j) o[(size_t)j * r + i] = x[(size_t)i * c + j];
    return o;
}
static void rel_pe(float v, float * o) {
    const float cl = std::sqrt(48.f), ls = 48.f / 6.283185307f,
                xc = cl *
                     (v > 0   ? 1.f
                      : v < 0 ? -1.f
                              : 0.f) *
                     (std::log(std::fabs(v) + cl) - std::log(cl)),
                a = std::atan(xc / ls);
    for (int f = 0; f < 24; ++f) {
        o[2 * f] = std::cos(a * (f + 1));
        o[2 * f + 1] = std::sin(a * (f + 1));
    }
    o[47] = 1.f;
}

// g — плоскости групп стека i по узлам (см. GNAME)
// отладка: TA_D4 — маска слоёв декодера, считаемых в A4/W4 (1 eproj, 2 dproj, 4 jout, 8 hh)
static Planes dpl(Planes p, int bit) {
    const char * v = getenv("TA_D4");
    if (v && (atoi(v) & bit)) p.pa = p.pw = 1;
    return p;
}
static void load_layer(Loader & ld, const Tzf & m, StackW & S, int i, int l, const uint8_t * g) {
    const int d = S.d;
    LayerW & L = S.l[l];
    auto P = [g](int t) {
        Planes p;
        p.pa = p.pw = g[t];
        return p;
    };
    const std::string k = "encoder.encoders." + std::to_string(i) + (i ? ".encoder.layers." : ".layers.") + std::to_string(l) + ".";
    {  // оценки внимания — в единицах log2: множитель 1/ln2 у строк Q и у таблицы Pos
        Tensor w = m.get(k + "self_attn_weights.in_proj.weight"), b = m.get(k + "self_attn_weights.in_proj.bias");
        for (int r = 0; r < S.H * 32; ++r) {
            b.v[r] *= 1.44269504f;
            for (int c = 0; c < d; ++c) w.v[(size_t)r * d + c] *= 1.44269504f;
        }
        ld.lin(L.att, w.v, w.rows(), d, &b.v, P(0));
    }
    {  // таблица позиционного члена
        const Tensor & w = m.get(k + "self_attn_weights.linear_pos.weight");
        const int np = 2 * Engine::PMAX + 4, hp = S.H * 4, ne = Engine::PMAX + 4;
        std::vector<__half> t((size_t)S.H * 2 * ne * 8, __float2half(0.f));
        for (int v = 0; v < np; ++v) {
            float pe[48];
            rel_pe((float)(v - Engine::PMAX), pe);
            for (int o = 0; o < hp; ++o) {
                float a = 0;
                for (int c = 0; c < 48; ++c) a += w.v[o * 48 + c] * pe[c];
                const __half q = __float2half(a * 1.44269504f);
                const int h = o / 4, cc = o & 3;
                t[(((size_t)(h * 2) * ne + v / 2) * 4 + cc) * 2 + (v & 1)] = q;  // чётные v: (v, v+1)
                if (v > 0) t[(((size_t)(h * 2 + 1) * ne + (v - 1) / 2) * 4 + cc) * 2 + ((v - 1) & 1)] = q;  // нечётные
            }
        }
        ld.arr(L.pos, t);
    }
    const auto &byp = m.get(k + "bypass.bypass_scale").v, &mid = m.get(k + "bypass_mid.bypass_scale").v, &nb = m.get(k + "norm.bias").v;
    L.lscale = std::exp(m.get(k + "norm.log_scale").v[0]);
    for (int f = 0; f < 3; ++f) {
        const std::string fk = k + "feed_forward" + std::to_string(f + 1);
        const Tensor &a = m.get(fk + ".in_proj.weight"), &b = m.get(fk + ".out_proj.weight");
        const int n1 = a.rows(), np = (n1 + 127) / 128 * 128;
#ifdef TA_HIP
        ld.nov = novg() & 4;
#endif
        ld.std_lin(L.ff[f][0], fk + ".in_proj", P(3 + f), np);
        std::vector<float> w2((size_t)d * np, 0.f);
        for (int r = 0; r < d; ++r)
            std::copy(b.v.begin() + (size_t)r * n1, b.v.begin() + (size_t)(r + 1) * n1, w2.begin() + (size_t)r * np);
        ld.lin(L.ff[f][1], std::move(w2), d, np, &m.get(fk + ".out_proj.bias").v, P(3 + f),
               f == 1   ? &mid
               : f == 2 ? &byp
                        : nullptr,
               f == 2 ? &nb : nullptr, true, 0, true);
    }
    ld.nov = 0;
    auto pairs = [&](Lin & T, const std::string & kk) {  // GLU: строки (значение, затвор) вперемежку
        const Tensor &w = m.get(kk + ".weight"), &b = m.get(kk + ".bias");
        const int K = w.cols(), N = w.rows();
        std::vector<float> o(w.v.size()), ob(N);
        for (int p = 0; p < N; ++p) {
            const int r = p / 2 + (p & 1) * d;
            std::copy(w.v.begin() + (size_t)r * K, w.v.begin() + (size_t)(r + 1) * K, o.begin() + (size_t)p * K);
            ob[p] = b.v[r];
        }
        ld.lin(T, std::move(o), N, K, &ob, P(6), nullptr, nullptr, false, 0, true);
    };
    // строки весов по списку (-1 — нулевая), столбцы по списку
    auto rows = [&](Lin & T, const std::string & kk, const std::vector<int> & q, Planes pl) {
        const Tensor &w = m.get(kk + ".weight"), &b = m.get(kk + ".bias");
        const int K = w.cols(), N = (int)q.size();
        std::vector<float> o((size_t)N * K, 0.f), ob(N, 0.f);
        for (int p = 0; p < N; ++p)
            if (q[p] >= 0) {
                std::copy(w.v.begin() + (size_t)q[p] * K, w.v.begin() + (size_t)(q[p] + 1) * K, o.begin() + (size_t)p * K);
                ob[p] = b.v[q[p]];
            }
        ld.lin(T, std::move(o), N, K, &ob, pl);
    };
    auto cols = [&](Lin & T, const std::string & kk, const std::vector<int> & q, Planes pl) {
        const Tensor & w = m.get(kk + ".weight");
        const int K = w.cols(), N = w.rows(), Kn = (int)q.size();
        std::vector<float> o((size_t)N * Kn, 0.f);
        for (int n = 0; n < N; ++n)
            for (int c = 0; c < Kn; ++c)
                if (q[c] >= 0) o[(size_t)n * Kn + c] = w.v[(size_t)n * K + q[c]];
        ld.lin(T, std::move(o), N, Kn, &m.get(kk + ".bias").v, pl, nullptr, nullptr, false, 0, true);
    };
    {  // нелинейное внимание: веса файла [затвор | значение | z]; раскладка выходов k_lin — см. L_TANH, вход nout — см. выход k_pv
        const int hid = S.hid, hp = (hid + 31) / 32 * 32;
        std::vector<int> q, z, cz;
        // логическая пара (плитка t, c) -> столбец u
        for (int n = 0; n < 2 * hid; ++n) {
            const int t = n >> 3, c = (n >> 1) & 3, u = ((t >> 2) * 2 + ((t & 3) >> 1)) * 8 + 2 * c + (t & 1);
            q.push_back((n & 1 ? 0 : hid) + u);
        }
        // у пары логических столбцов (2c, 2c+1) одной плитки — значение и затвор одного u; плитки 2j, 2j+1 дают u и u+1
        for (int n = 0; n < hp; ++n) {
            const int v = n < hid ? 2 * hid + n : -1;
            q.push_back(v);
        }
        rows(L.nin, k + "nonlin_attention.in_proj", q, P(1));
        for (int p = 0; p < hp; ++p) {
            const int c = (p >> 3) & 3, t = (p >> 1) & 3, n = (p >> 5) * 32 + t * 8 + 2 * c + (p & 1);
            cz.push_back(n < hid ? n : -1);
        }
        cols(L.nout, k + "nonlin_attention.out_proj", cz, P(1));
    }
    for (int j = 0; j < 2; ++j) {
        const std::string jn = std::to_string(j + 1), ak = k + "self_attn" + jn, ck = k + "conv_module" + jn, dk = ck + ".depthwise_conv.";
        std::vector<int> qi, qo;  // V и выход внимания: по 16 столбцов на голову (12 рабочих)
        for (int n = 0; n < S.H * 16; ++n) {
            const int h = n >> 4, q = n & 15, u = ((q >> 1) & 1) * 8 + ((q >> 2) & 3) * 2 + (q & 1);
            qi.push_back(q < 12 ? h * 12 + q : -1);
            qo.push_back(u < 12 ? h * 12 + u : -1);
        }
        rows(L.sin[j], ak + ".in_proj", qi, P(2));
        cols(L.sout[j], ak + ".out_proj", qo, P(2));
        ConvW & C = L.cv[j];
        pairs(C.in, ck + ".in_proj");
        ld.std_lin(C.out, ck + ".out_proj", P(6), 0, true);
        auto kw = transp(m.get(dk + "chunkwise_conv.weight").v, d, S.K), w = kw,
             cw = transp(m.get(dk + "causal_conv.weight").v, d, S.K / 2 + 1);
        auto kb = m.get(dk + "chunkwise_conv.bias").v, bs = kb;
        const auto & cb = m.get(dk + "causal_conv.bias").v;
        for (size_t q = 0; q < cw.size(); ++q) w[q] += cw[q];
        for (int c = 0; c < d; ++c) bs[c] += cb[c];
        ld.arr(C.w, half_v(w));
        ld.arr(C.bs, half_v(bs));
        ld.arr(C.kw, half_v(kw));
        ld.arr(C.kb, half_v(kb));
        const auto & sc = m.get(dk + "chunkwise_conv_scale").v;
        std::vector<float> t(sc.size());
        for (int h = 0; h < 2; ++h)
            for (int c = 0; c < d; ++c)
                for (int q = 0; q < S.K; ++q) t[((size_t)h * S.K + q) * d + c] = sc[((size_t)h * d + c) * S.K + q];
        ld.arr(C.sc, half_v(t));
    }
}

// язык k пишет: общий блок, первый блок (при first_block_all — всем языкам, иначе только языку 0) и свой блок; кусок с буквой, которой
// владеет
// другой язык (и не владеет k), — только тому языку. Так же у эталона tinyasr (model.rs, GPL-3.0)
static std::vector<int> lang_ids(const Tzf & m, int k, int nl) {
    const int sh = m.c("shared"), ls = m.c("lang_size");
    const auto fa = m.cfg.find("first_block_all");
    const bool all = fa == m.cfg.end() || fa->second != 0;
    auto chars = [](const std::string & s) {
        std::vector<std::string> r;
        for (size_t p = 0; p < s.size();) {
            const uint8_t c = s[p];
            const int n = c < 0x80 ? 1 : c < 0xE0 ? 2 : c < 0xF0 ? 3 : 4;
            r.push_back(s.substr(p, n));
            p += n;
        }
        return r;
    };
    auto own = [&](int j) {
        auto it = m.text.find("lang." + std::to_string(j) + ".own");
        return it == m.text.end() ? std::vector<std::string>() : chars(it->second);
    };
    const auto mine = own(k);
    std::vector<std::string> theirs;
    for (int j = 0; j < nl; ++j)
        if (j != k)
            for (auto & c : own(j))
                if (std::find(mine.begin(), mine.end(), c) == mine.end()) theirs.push_back(c);
    std::vector<int> id;
    const int first = all || k == 0 ? sh + ls : sh;
    for (int i = 0; i < first; ++i) id.push_back(i);
    if (k)
        for (int i = sh + k * ls; i < sh + (k + 1) * ls; ++i) id.push_back(i);
    std::vector<int> r;
    for (int i : id) {
        bool bad = false;
        for (auto & c : theirs)
            if (m.pieces[i].find(c) != std::string::npos) {
                bad = true;
                break;
            }
        if (!bad) r.push_back(i);
    }
    return r;
}

static void load_decoder(Loader & ld, Engine & e) {
    const Tzf & m = ld.m;
    ld.std_lin(e.eproj, "joiner.encoder_proj", dpl(e.dec, 1), 0, true);
    for (int lang = 0; lang < e.nl; ++lang) {
        const std::vector<int> id = lang_ids(m, lang, e.nl);
        e.nv[lang] = (int)id.size();
        ld.arr(e.ids[lang], id);
        const auto &w = m.get("joiner.output_linear.weight").v, &b = m.get("joiner.output_linear.bias").v,
                   &dw = m.get("joiner.duration_linear.weight").v, &db = m.get("joiner.duration_linear.bias").v;
        std::vector<float> o, ob;
        for (int i : id) {
            o.insert(o.end(), w.begin() + (size_t)i * 512, w.begin() + (size_t)(i + 1) * 512);
            ob.push_back(b[i]);
        }
        o.insert(o.end(), dw.begin(), dw.end());
        ob.insert(ob.end(), db.begin(), db.end());
        ld.lin(e.jout[lang], std::move(o), e.nv[lang] + 5, 512, &ob, dpl(e.dec, 4), nullptr, nullptr, false, 0, true);
    }
    ld.lin(e.hh, m.get("decoder.lstm.weight_hh_l0").v, 2048, 512, nullptr, dpl(e.dec, 8), nullptr, nullptr, false, 0, true);
    {  // dec = Dp * (relu + gate * Pj * h): одна матрица [Dp | gate * Dp * Pj]
        const auto &D = m.get("joiner.decoder_proj.weight").v, &J = m.get("decoder.lstm_proj.weight").v;
        const float g = m.get("decoder.lstm_gate_m.g").v[0];
        std::vector<float> o((size_t)512 * 1024, 0.f);
        par_for(512, [&](int r) {
            float * q = &o[(size_t)r * 1024];
            std::copy(D.begin() + (size_t)r * 512, D.begin() + (size_t)(r + 1) * 512, q);
            for (int k = 0; k < 512; ++k) {
                const float a = g * D[(size_t)r * 512 + k];
                for (int c = 0; c < 512; ++c) q[512 + c] += a * J[(size_t)k * 512 + c];
            }
        });
        // TZF6: вектор языка v прибавляется к выходу декодера перед проекцией: Dp * (y + v) + b = Dp * y + (b + Dp * v) — свой dproj языка
        // отличается только смещением
        const auto & b0 = m.get("joiner.decoder_proj.bias").v;
        e.ldec = m.t.count("lang_dec.weight") ? 1 : 0;
        for (int k = 0; k < (e.ldec ? e.nl : 1); ++k) {
            std::vector<float> bk = b0;
            if (e.ldec) {
                const auto & v = m.get("lang_dec.weight").v;
                for (int r = 0; r < 512; ++r) {
                    double a = 0;
                    for (int c = 0; c < 512; ++c) a += (double)D[(size_t)r * 512 + c] * v[(size_t)k * 512 + c];
                    bk[r] += (float)a;
                }
            }
            ld.lin(e.dproj[k], k + 1 < (e.ldec ? e.nl : 1) ? o : std::move(o), 512, 1024, &bk, dpl(e.dec, 2), nullptr, nullptr, true, 0, true);
        }
    }
    const auto &em = m.get("decoder.embedding.weight").v, &cv = m.get("decoder.conv.weight").v, &wi = m.get("decoder.lstm.weight_ih_l0").v,
               &bi = m.get("decoder.lstm.bias_ih_l0").v, &bh = m.get("decoder.lstm.bias_hh_l0").v;
    const int V = m.c("vocab");
    std::vector<float> t0((size_t)V * 512), t1((size_t)V * 512);
    std::vector<__half> it((size_t)V * 2048);
    par_for(V, [&](int v) {
        for (int o = 0; o < 512; ++o) {
            float a = 0, b = 0;
            for (int i = 0; i < 4; ++i) {
                const float x = em[(size_t)v * 512 + o / 4 * 4 + i];
                a += cv[(o * 4 + i) * 2] * x;
                b += cv[(o * 4 + i) * 2 + 1] * x;
            }
            t0[(size_t)v * 512 + o] = a;
            t1[(size_t)v * 512 + o] = b;
        }
        const float * x = &em[(size_t)v * 512];
        for (int r = 0; r < 2048; ++r) {
            const float * w = &wi[(size_t)r * 512];
            float a[8] = {};
            for (int k = 0; k < 512; k += 8)
                for (int q = 0; q < 8; ++q) a[q] += x[k + q] * w[k + q];
            it[(size_t)v * 2048 + r] = __float2half(a[0] + a[1] + a[2] + a[3] + a[4] + a[5] + a[6] + a[7] + bi[r] + bh[r]);
        }
    });
    ld.arr(e.ct[0], t0);
    ld.arr(e.ct[1], t1);
    ld.arr(e.ih, it);
}

// веса mma fp16 фрагментами B: w [N][K], K = G * 32 -> [плитка n8][группа k32][нить][4 шага] half2
static void frag_b(Loader & ld, uint4 *& dst, const std::vector<float> & w, int N, int K) {
    const int G = K / 32;
    std::vector<__half> q((size_t)N * K);
    for (int t = 0; t < N / 8; ++t)
        for (int g = 0; g < G; ++g)
            for (int l = 0; l < 32; ++l)
                for (int s = 0; s < 4; ++s)
                    for (int e = 0; e < 2; ++e)
                        q[((((size_t)t * G + g) * 32 + l) * 4 + s) * 2 + e] =
                                __float2half(w[(size_t)(t * 8 + (l >> 2)) * K + g * 32 + s * 8 + 2 * (l & 3) + e]);
    ld.fix.push_back({(void **)&dst, ld.put(q.data(), q.size() * 2)});
}
static void load_vad(Loader & ld, Engine & e, const char * path) {
    Onnx o;
    o.load(path);
    VadW & w = e.vad;
    const Tzf & m = ld.m;
    // нулевая строка базиса — само окно Ханна
    {
        const auto & b = o.get("stft.forward_basis_buffer", 258 * 256);
        ld.arr(w.win, std::vector<float>(b.begin(), b.begin() + 256));
    }
    // [co][ci][3] -> [co][отвод][каналы с дополнением до 32]; у свёртки 3 вход длины 1 — работает средний отвод
    auto conv = [&](uint4 *& dst, int i, int ci, int co) {
        const auto & s = o.get("encoder." + std::to_string(i) + ".reparam_conv.weight", (size_t)ci * co * 3);
        const int cp = (ci + 31) / 32 * 32, T = i == 3 ? 1 : 3;
        std::vector<float> q((size_t)co * T * cp, 0.f);
        for (int a = 0; a < co; ++a)
            for (int b = 0; b < ci; ++b)
                for (int k = 0; k < T; ++k) q[((size_t)a * T + k) * cp + b] = s[((size_t)a * ci + b) * 3 + (T == 1 ? 1 : k)];
        frag_b(ld, dst, q, co, T * cp);
    };
    conv(w.c0, 0, 129, 128);
    conv(w.c1, 1, 128, 64);
    conv(w.c2, 2, 64, 64);
    conv(w.c3, 3, 64, 128);
    ld.arr(w.b0, half_v(o.get("encoder.0.reparam_conv.bias", 128)));
    ld.arr(w.b1, half_v(o.get("encoder.1.reparam_conv.bias", 64)));
    ld.arr(w.b2, half_v(o.get("encoder.2.reparam_conv.bias", 64)));
    ld.arr(w.b3, half_v(o.get("encoder.3.reparam_conv.bias", 128)));
    {  // выход n = (группа ячеек w)*32 + гейт*8 + ячейка внутри восьмёрки
        const auto &ih = o.get("decoder.rnn.weight_ih", 512 * 128), &hh = o.get("decoder.rnn.weight_hh", 512 * 128),
                   &a = o.get("decoder.rnn.bias_ih", 512), &b = o.get("decoder.rnn.bias_hh", 512);
        std::vector<float> i2(512 * 128), h2_(512 * 128), bg(512);
        for (int n = 0; n < 512; ++n) {
            const int q = ((n >> 3) & 3) * 128 + (n >> 5) * 8 + (n & 7);
            std::copy(&ih[(size_t)q * 128], &ih[(size_t)q * 128] + 128, &i2[(size_t)n * 128]);
            std::copy(&hh[(size_t)q * 128], &hh[(size_t)q * 128] + 128, &h2_[(size_t)n * 128]);
            bg[n] = a[q] + b[q];
        }
        frag_b(ld, w.ih, i2, 512, 128);
        frag_b(ld, w.hh, h2_, 512, 128);
#ifdef TA_HIP
        ld.arr(w.hhr, half_v(hh));
#endif
        ld.arr(w.bg, half_v(bg));
    }
    ld.arr(w.wf, o.get("decoder.decoder.2.weight", 128));
    w.bf = o.get("decoder.decoder.2.bias", 1)[0];
    const auto on = m.text.find("vad_on"), off = m.text.find("vad_off");
    e.vad_on = on == m.text.end() ? 0.5f : (float)atof(on->second.c_str());
    e.vad_off = off != m.text.end() ? (float)atof(off->second.c_str()) : on == m.text.end() ? 0.35f : e.vad_on * 0.7f;
}

static void fix_h(Loader & ld, uint4 *& p, const std::vector<__half> & v) {
    ld.fix.push_back({(void **)&p, ld.put(v.data(), v.size() * 2)});
}

void Engine::build(const char * path, const char * onnx, Loader & ld) {
    const Tzf & m = ld.m;
    const std::string EE = "encoder_embed.";
    for (int i = 0; i < 6; ++i) {
        StackW & S = s[i];
        S.d = m.c("encoder_dim", i);
        S.ds = m.c("downsampling_factor", i);
        S.H = m.c("num_heads", i);
        S.K = m.c("cnn_module_kernel", i);
        S.hid = 3 * S.d / 4;
        S.n = m.c("num_encoder_layers", i);
        const std::string sb = "encoder.encoders." + std::to_string(i);
        if (S.ds > 1) {
            const auto w = softmax_v(m.get(sb + ".downsample.bias").v);
            std::copy(w.begin(), w.end(), S.down);
            ld.arr(S.comb, m.get(sb + ".out_combiner.bypass_scale").v);
        }
        for (int l = 0; l < S.n; ++l) load_layer(ld, m, S, i, l, gp + i * 7);
    }
    // вход; столбец свёртки (a*3+b)*cin+ci <- PyTorch ci*9+a*3+b
    auto taps = [&](const std::string & k, int cout, int cin) {
        const auto & w = m.get(k + ".weight").v;
        std::vector<float> o(w.size());
        for (int c = 0; c < cout; ++c)
            for (int i = 0; i < cin; ++i)
                for (int t = 0; t < 9; ++t) o[((size_t)c * 9 + t) * cin + i] = w[((size_t)c * cin + i) * 9 + t];
        return o;
    };
    {
        const auto t0 = taps(EE + "conv.0", 8, 1), t1 = taps(EE + "conv.4", 32, 8);
        std::vector<__half> q0(9 * 8), q1(9 * 32 * 8);
        for (int t = 0; t < 9; ++t)
            for (int c = 0; c < 8; ++c) q0[t * 8 + c] = __float2half(t0[c * 9 + t]);
        for (int t = 0; t < 9; ++t)
            for (int l = 0; l < 32; ++l)
                for (int n = 0; n < 4; ++n)
                    for (int e = 0; e < 2; ++e)
                        q1[((t * 32 + l) * 4 + n) * 2 + e] = __float2half(t1[(n * 8 + (l >> 2)) * 72 + t * 8 + 2 * (l & 3) + e]);
        fix_h(ld, w0, q0);
        fix_h(ld, w1, q1);
        ld.arr(b0, half_v(m.get(EE + "conv.0.bias").v));
        ld.arr(b1, half_v(m.get(EE + "conv.4.bias").v));
        auto t7 = taps(EE + "conv.7", 128, 32), p7 = t7;  // каналы входа переставлены так, как их пишет k_conv01
        for (int n = 0; n < 128; ++n)
            for (int t = 0; t < 9; ++t)
                for (int q = 0; q < 32; ++q)
                    p7[((size_t)n * 9 + t) * 32 + q] = t7[((size_t)n * 9 + t) * 32 + ((q >> 1) & 3) * 8 + 2 * (q >> 3) + (q & 1)];
        ld.lin(c7, std::move(p7), 128, 288, &m.get(EE + "conv.7.bias").v, pg(G_C7), nullptr, nullptr, false, 0, true);
    }
    ld.arr(dw7, half_v(transp(m.get(EE + "convnext.depthwise_conv.weight").v, 128, 49)));
    ld.arr(dw7b, half_v(m.get(EE + "convnext.depthwise_conv.bias").v));
#ifdef TA_HIP
    ld.nov = novg() & 2;
#endif
    ld.std_lin(pw[0], EE + "convnext.pointwise_conv1", pg(G_CNX));
    ld.lin(pw[1], m.get(EE + "convnext.pointwise_conv2.weight").v, 128, 384, &m.get(EE + "convnext.pointwise_conv2.bias").v, pg(G_CNX),
           nullptr, nullptr, true, 0, true);
    {
        const auto & w = m.get(EE + "out.weight").v;
        std::vector<float> o(w.size());
        for (int r = 0; r < 192; ++r)
            for (int q = 0; q < 2432; ++q) o[(size_t)r * 2432 + q] = w[(size_t)r * 2432 + (q % 128) * 19 + q / 128];
        const auto & le = m.get("lang_embed.weight").v;
        nl = m.c("n_langs");
        if (nl < 1 || nl > NL || (int)le.size() < nl * 192) {
            fprintf(stderr, TR("[tachyscribe] the model has %d languages: the engine supports up to %d\n", "[tachyscribe] языков в модели %d: движок держит до %d\n"), nl, NL);
            exit(1);
        }
        eou = m.t.count("eou_head.e.0.weight") ? 12 : -1;
        static const char * const OLD[3] = {"en", "ru", "uk"};  // файлы до TZF3 кодов не пишут
        for (int k = 0; k < nl; ++k) {
            auto c = m.text.find("lang." + std::to_string(k));
            snprintf(code[k], sizeof code[k], "%s", c != m.text.end() ? c->second.c_str() : k < 3 ? OLD[k] : "?");
            auto q = m.text.find("lang." + std::to_string(k) + ".quotes");
            if (q != m.text.end()) {
                const std::string & t = q->second;
                const uint8_t c0 = t[0];
                const size_t n0 = c0 < 0x80 ? 1 : c0 < 0xE0 ? 2 : c0 < 0xF0 ? 3 : 4;
                if (t.size() > n0 && n0 < 5 && t.size() - n0 < 5) {
                    memcpy(quo[k][0], t.data(), n0);
                    memcpy(quo[k][1], t.data() + n0, t.size() - n0);
                }
            }
        }
        for (int k = 0; k < nl; ++k) {
            std::vector<float> lv(le.begin() + k * 192, le.begin() + (k + 1) * 192);
#ifdef TA_HIP
            ld.nov = novg() & 1;
#endif
            ld.lin(eout[k], o, 192, 2432, &m.get(EE + "out.bias").v, pg(G_EOUT), &lv, &m.get(EE + "out_norm.bias").v, true, 0, true);
        }
        ld.nov = 0;
        eout_ls = std::exp(m.get(EE + "out_norm.log_scale").v[0]);
    }
    {
        const auto w = softmax_v(m.get("encoder.downsample_output.bias").v);
        ow[0] = w[0];
        ow[1] = w[1];
    }
    load_decoder(ld, *this);
    load_vad(ld, *this, onnx);
    {  // fbank
        std::vector<float> wn(400), mt(80 * 24, 0.f);
        std::vector<int> f0(80, 0);
        for (int i = 0; i < 400; ++i) wn[i] = (float)std::pow(0.5 - 0.5 * std::cos(6.283185307179586 * i / 399), 0.85);
        auto mel_f = [](double f) {
            return 1127.0 * std::log(1.0 + f / 700.0);
        };
        const double lo = mel_f(20), de = (mel_f(7600) - lo) / 81;
        for (int b = 0; b < 80; ++b) {
            const double l = lo + b * de, c = l + de, r = c + de;
            int n = 0;
            for (int i = 0; i < 256; ++i) {
                const double q = mel_f(i * 31.25);
                if (q > l && q < r) {
                    if (!n) f0[b] = i;
                    mt[b * 24 + n++] = (float)(q <= c ? (q - l) / (c - l) : (r - q) / (r - c));
                }
            }
        }
        std::vector<float2> t(512);
        for (int i = 0; i < 512; ++i) {
            const double q = -6.283185307179586 * i / 512;
            t[i] = float2{(float)std::cos(q), (float)std::sin(q)};
        }
        for (int b = 0, tp[5] = {3, 4, 6, 10, 16}; b < 80; ++b)
            if (mt[b * 24 + tp[b / 16]] != 0.f) {
                fprintf(stderr, TR("[tachyscribe] mel band %d is wider than k_fbank expects\n", "[tachyscribe] полоса мела %d шире, чем ждёт k_fbank\n"), b);
                exit(1);
            }
        ld.arr(win, wn);
        ld.arr(mw, mt);
        ld.arr(m0, f0);
        ld.arr(tw, t);
    }
    ld.pack();
    if (ld.tiny) printf(TR("[tachyscribe] warning: %d weight scales are below 2e-4\n", "[tachyscribe] внимание: %d масштабов весов меньше 2e-4\n"), (int)ld.tiny);
    pieces = m.pieces;
    (void)path;
}

// Кэш <модель>.gpu<плоскости>: шапка, структура Weights (указатели — смещения в блоке), словарь, блок весов. Ключ — версия раскладки,
// размеры и время файлов.
static constexpr uint32_t CACHE_VER = 13;  // менять при любой правке раскладки весов, поворота или структуры Weights
struct CacheHead {
    char mg[8];
    uint32_t ver, nw;
    long long key[4];
    uint32_t nfix, npc;
    uint64_t nblob;
};
// имя кэша зависит от плоскостей всех групп: однородный выбор — прежнее .gpu<энкодер><вход><декодер>, смешанный — .gpum<45 цифр по
// группам><декодер>
void Engine::warm(const char * tzf) {
    bool uni = true;
    std::string q;
    for (int g = 0; g < NG; ++g) {
        q += char('0' + gp[g]);
        uni = uni && gp[g] == (g < G_C7 ? enc.pa : fe.pa);
    }
    cpath = std::string(tzf) + ".gpu" + (uni ? std::to_string(enc.pa * 100 + fe.pa * 10 + dec.pa) : "m" + q + std::to_string(dec.pa));
#ifdef TA_HIP
    cpath += ".vega4";  // раскладка весов W4 — V0 (src/hip/vlin.h)
    if (novg()) cpath += "n" + std::to_string(novg());
#endif
    if (getenv("TA_D4")) cpath += std::string("d") + getenv("TA_D4");  // отладка: свой кэш для маски TA_D4
    if (cache.open(arg8(cpath.c_str()).c_str())) cache.warm(2);
}
void Engine::unload() {
    if (!wbase) return;
    CK(cudaFree(wbase));
    vram -= wsize;
    wbase = wdst = nullptr;
    wsrc = nullptr;
    wn = wsize = 0;
    cache.close();
}
void Engine::load(const char * tzf, const char * onnx) {
    CacheHead h{{'T', 'A', 'G', 'P', 'U', 0, 0, 0}, CACHE_VER, (uint32_t)sizeof(Weights), {}, 0, 0, 0};
#ifdef _WIN32
    struct _stat64 a {}, b{};
    const bool miss = _stat64(tzf, &a) || _stat64(onnx, &b);
#else
    struct stat a {}, b{};
    const bool miss = stat(tzf, &a) || stat(onnx, &b);
#endif
    if (miss) throw Err(std::string(TR("no model file ", "нет файла модели ")) + tzf + TR(" or ", " или ") + onnx);
    if (!cache.p) warm(tzf);
    pieces.clear();
    h.key[0] = a.st_size;
    h.key[1] = a.st_mtime;
    h.key[2] = b.st_size;
    h.key[3] = b.st_mtime;
    const std::string & cp = cpath;
    Weights * W = this;
    uint8_t * g;
    std::vector<uint64_t> fx;
    std::vector<char> pc;
    if (cache.p && cache.n > sizeof(CacheHead) + sizeof(Weights)) {
        CacheHead q;
        const uint8_t * c = cache.p;
        memcpy(&q, c, sizeof q);
        c += sizeof q;
        if (!memcmp(&q, &h, offsetof(CacheHead, nfix)) && cache.n == sizeof q + sizeof(Weights) + (size_t)q.nfix * 16 + q.npc + q.nblob) {
            memcpy((void *)W, c, sizeof(Weights));
            c += sizeof(Weights);
            fx.resize((size_t)q.nfix * 2);
            memcpy(fx.data(), c, fx.size() * 8);
            c += fx.size() * 8;
            pc.assign(c, c + q.npc);
            c += q.npc;
            mem(cudaMalloc(&g, q.nblob));
            vram += q.nblob;
            wbase = g;
            wsize = q.nblob;
            wsrc = c;
            wdst = g;
            wn = q.nblob;
            for (size_t i = 0; i < q.nfix; ++i) *(void **)((uint8_t *)W + fx[2 * i]) = g + fx[2 * i + 1];
            for (size_t i = 0; i < pc.size();) {
                pieces.emplace_back(&pc[i]);
                i += pieces.back().size() + 1;
            }
            return;
        }
    }
    cache.close();
    Tzf m;
    m.load(tzf);
    Loader ld(m);
    build(tzf, onnx, ld);
    for (auto & q : ld.fix) {
        fx.push_back((uint64_t)((uint8_t *)q.first - (uint8_t *)W));
        fx.push_back(q.second);
    }
    for (auto & q : pieces) pc.insert(pc.end(), q.c_str(), q.c_str() + q.size() + 1);
    h.nfix = (uint32_t)ld.fix.size();
    h.npc = (uint32_t)pc.size();
    h.nblob = ld.blob.size();
    if (FILE * f = fopen((cp + ".tmp").c_str(), "wb")) {
        const bool ok = fwrite(&h, sizeof h, 1, f) == 1 && fwrite(W, sizeof(Weights), 1, f) == 1 &&
                        fwrite(fx.data(), 8, fx.size(), f) == fx.size() && fwrite(pc.data(), 1, pc.size(), f) == pc.size() &&
                        fwrite(ld.blob.data(), 1, ld.blob.size(), f) == ld.blob.size();
        fclose(f);
        remove(cp.c_str());
        if (ok) rename((cp + ".tmp").c_str(), cp.c_str());
    }
    mem(cudaMalloc(&g, ld.blob.size()));
    wbase = g;
    wsize = ld.blob.size();
    CK(cudaMemcpy(g, ld.blob.data(), ld.blob.size(), cudaMemcpyHostToDevice));
    vram += ld.blob.size();
    for (auto & f : ld.fix) *f.first = g + f.second;
    printf(TR("[tachyscribe] weight cache built: %s (%.0f MB)\n", "[tachyscribe] собран кэш весов %s (%.0f МБ)\n"), cp.c_str(), ld.blob.size() / 1e6);
}
