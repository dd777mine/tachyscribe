// [tachyscribe] Прогон энкодера по пачке кусков и цикл декодера.
#pragma once
#include "engine.h"

#define PL_SW(L, F)                                                                                                                        \
    do {                                                                                                                                   \
        if ((L).pa == 1) {                                                                                                                 \
            F(1, 1);                                                                                                                       \
        } else {                                                                                                                           \
            F(2, 2);                                                                                                                       \
        }                                                                                                                                  \
    } while (0)

#ifdef TA_HIP
// Vega: веса в раскладке RTX (TA_NOVG) читают ядра k_lin/k_ff/k_wide — они есть только в отладочной сборке
[[noreturn]] static void vega_rtx() {
    fprintf(stderr, TR("[tachyscribe] Vega: weights are in the RTX layout (TA_NOVG) - build with -DTA_EMU\n", "[tachyscribe] Vega: веса в раскладке RTX (TA_NOVG) — нужна сборка с -DTA_EMU\n"));
    exit(1);
}
#endif
void Engine::lin(const Lin & L, LinArg a, int M) {
    a.W = L.W;
    a.P = L.P;
    a.N = L.N;
    a.N32 = L.N32;
    a.K0 = L.K;
    const int R = L.pa == 1 ? lin_rows<1>() : lin_rows<2>(), g = (M + R - 1) / R;
#ifdef TA_HIP
    if (L.vg == 3) {  // Vega: 8 бит — fp16 (src/hip/vk_h.cpp)
        vk_h_lin(a.epi, (L.N32 + 127) / 128 * 128, a, L.W, L.N, L.N32, L.P, M);
        return;
    }
    if (L.vg == 1) {  // Vega: квантование строк + целый GEMM (src/hip/vk_lin.cpp)
        const int KB = a.epi == L_SWR ? 3 : L.KB, Kp = KB * 128, Np = (L.N32 + 127) / 128 * 128, gv = (M + 63) / 64;
        vgrow(std::max((size_t)gv * 64, (size_t)FR), Kp);
        if (prof == 3) tick(a.epi == L_SWL ? "· before vq ff1" : "· before vq lin");
        vk_q(KB, gv, a, vs);
        if (prof == 3) {  // --prof 3: части пути GEMM Веги (отладка); «вызовов/строк» — счётчики, не мс
            const std::string k = "· vq KB=" + std::to_string(KB) + (a.conv ? " conv" : "");
            tick(k.c_str());
            pt[k + " calls"] += 1;
            pt[k + " k rows"] += M * 1e-3;
        }
        vk_gemm_lin(a.epi, Np, gv, a, L.W, L.N, L.N32, L.P, vs, Kp, M);
        if (prof == 3) {
            const std::string k = a.epi == L_SWL ? "· vgemm ff1" : "· vgemm lin";
            tick(k.c_str());
            pt[k + " Gop"] += 2e-9 * M * L.N32 * Kp;  // счётчик операций, не мс
        }
        return;
    }
#ifndef TA_EMU
    vega_rtx();
    (void)g;
#endif
#endif
#if !defined(TA_HIP) || defined(TA_EMU)
    a.ny = std::min((L.N32 + 127) / 128, std::max(1, 40 / g));
#define K_(pa, pw, kb, e)                                                                                                                  \
    k_lin<pa, pw, kb, e><<<dim3(g, a.ny), 256>>>(a);                                                                                       \
    break;
#define KB_(pa, pw, e)                                                                                                                     \
    switch (L.KB) {                                                                                                                        \
    case 1: K_(pa, pw, 1, e) case 2 : K_(pa, pw, 2, e) case 3 : K_(pa, pw, 3, e) default : K_(pa, pw, 4, e)                                \
    }
#define F_(pa, pw)                                                                                                                         \
    switch (a.epi) {                                                                                                                       \
    case L_ATT: KB_(pa, pw, L_ATT) break;                                                                                                  \
    case L_RAW: KB_(pa, pw, L_RAW) break;                                                                                                  \
    case L_PAIR: KB_(pa, pw, L_PAIR) break;                                                                                                \
    case L_TANH: KB_(pa, pw, L_TANH) break;                                                                                                \
    case L_SIGM: KB_(pa, pw, L_SIGM) break;                                                                                                \
    case L_ADD: KB_(pa, pw, L_ADD) break;                                                                                                  \
    case L_SWR: K_(pa, pw, 3, L_SWR) default : switch (L.KB) {                                                                             \
        case 3: K_(pa, pw, 3, L_SWL) default : K_(pa, pw, 4, L_SWL)                                                                        \
        }                                                                                                                                  \
    }
    PL_SW(L, F_);
#undef F_
#endif
}
#ifdef TA_HIP
// рабочие буферы k_vgemm: строки A4 (Kp/8 слов), суммы кодов и множители по блокам 128, шаги строк; растут с запасом
void Engine::vgrow(size_t rows, int Kp) {
    const size_t words = rows * Kp / 8, blk = rows * std::max(1, Kp / 128);
    if (words > vs.cap) {
        vs.cap = words + words / 4;
        vs.A = gpu<uint32_t>(vs.cap, false);
    }
    if (rows > vs.rows) {
        vs.rows = rows + rows / 4;
        vs.sA = gpu<float>(vs.rows, false);
    }
    if (blk > vs.blk) {
        vs.blk = blk + blk / 4;
        vs.Sa = gpu<int>(vs.blk, false);
        vs.Mb = gpu<int>(vs.blk, false);
    }
}
#endif
void Engine::ff(const Lin & a1, const Lin & a2, FfArg a, int M, int D) {
#ifdef TA_HIP
    if (a1.vg && a2.vg) {  // Vega: первый слой k_vgemm (L_SWL) в vs.T, второй — широкий вход
        const size_t need = (size_t)(M + 63) / 64 * 64 * a1.N32;
        if (need > vs.tcap) {
            vs.tcap = need + need / 4;
            vs.T = gpu<__half>(vs.tcap);
        }
        LinArg l{};
        l.x = a.x;
        l.xs = a.xs;
        l.y = vs.T;
        l.ys = a1.N32;
        l.epi = L_SWL;
        lin(a1, l, M);
        FfArg w = a;
        w.x = vs.T;
        w.xs = a1.N32;
        if (D == 128) w.epi = E_ADD;  // как у RTX: D = 128 — всегда E_ADD
        wide(a2, w, M, D);
        return;
    }
#ifndef TA_EMU
    vega_rtx();
#endif
#endif
#if !defined(TA_HIP) || defined(TA_EMU)
    a.W1 = a1.W;
    a.P1 = a1.P;
    a.N1 = a1.N32;
    a.W2 = a2.W;
    a.P2 = a2.P;
    const int g = (M + BMR - 1) / BMR;
#define NW_(d) (d == 128 ? 8 : d == 192 || d == 384 ? 12 : d == 256 ? 8 : 16)
#define D_(pa, pw, d, e)                                                                                                                   \
    k_ff<pa, pw, d, e, NW_(d)><<<g, NW_(d) * 32>>>(a);                                                                                     \
    break;
#define E_(pa, pw, d)                                                                                                                      \
    switch (a.epi) {                                                                                                                       \
    case E_ADD: D_(pa, pw, d, E_ADD) case E_MID : D_(pa, pw, d, E_MID) default : D_(pa, pw, d, E_NORM)                                     \
    }                                                                                                                                      \
    break;
#define F_(pa, pw)                                                                                                                         \
    switch (D) {                                                                                                                           \
    case 128: D_(pa, pw, 128, E_ADD)                                                                                                       \
    case 192: E_(pa, pw, 192) case 256 : E_(pa, pw, 256) case 384 : E_(1, 1, 384) default : E_(1, 1, 512)                                  \
    }
    if (a1.pa == 2 && D >= 384) {  // A8: не влезает в 48 КБ SMEM — двумя проходами
        LinArg l{};
        l.x = a.x;
        l.xs = a.xs;
        l.y = T2;
        l.ys = a1.N32;
        l.epi = L_SWL;
        lin(a1, l, M);
        FfArg w = a;
        w.x = T2;
        w.xs = a1.N32;
        wide(a2, w, M, D);
        return;
    }
    PL_SW(a1, F_);
#undef F_
#undef E_
#undef D_
#endif
}
void Engine::wide(const Lin & L, FfArg a, int M, int D) {
    a.W2 = L.W;
    a.P2 = L.P;
    a.N1 = L.KB * 128;
    a.K0 = L.K;
#ifdef TA_HIP
    // Vega: эпилог берётся из a.epi как есть (у RTX D = 192 — всегда E_EMBED, но здесь через wide идут и FF стеков с d = 192)
    if (L.vg == 3 || L.vg == 2) {
        const int Np = (L.N32 + 127) / 128 * 128;
        if (L.vg == 3)  // 8 бит: fp16 (src/hip/vk_h.cpp)
            vk_h_ff(a.epi, Np, a, L.W, L.N, L.N32, L.P, M);
        else {  // W4A4 (src/hip/vk_ff.cpp)
            const int KBT = L.KB, Kp = KBT * 128, gv = (M + 63) / 64;
            vgrow((size_t)gv * 64, Kp);
            vk_qw(KBT, gv, a, vs);
            if (prof == 3) tick("· vqw");
            vk_gemm_ff(a.epi, Np, gv, a, L.W, L.N, L.N32, L.P, vs, Kp, M);
            if (prof == 3) {
                tick("· vgemm ff2");
                pt["· vgemm ff2 Gop"] += 2e-9 * M * L.N32 * Kp;
            }
        }
        vk_norm(a.epi, a, D, M);
        if (prof == 3) tick(a.epi == E_NORM || a.epi == E_EMBED ? "· vnorm" : "· vnorm empty");
        return;
    }
#ifndef TA_EMU
    vega_rtx();
#endif
#endif
#if !defined(TA_HIP) || defined(TA_EMU)
    const int g = (M + BMR - 1) / BMR;
#define D_(pa, pw, d, e)                                                                                                                   \
    k_wide<pa, pw, d, e, NW_(d)><<<g, NW_(d) * 32>>>(a);                                                                                   \
    break;
#define E_(pa, pw, d)                                                                                                                      \
    switch (a.epi) {                                                                                                                       \
    case E_ADD: D_(pa, pw, d, E_ADD) case E_MID : D_(pa, pw, d, E_MID) default : D_(pa, pw, d, E_NORM)                                     \
    }                                                                                                                                      \
    break;
#define F_(pa, pw)                                                                                                                         \
    switch (D) {                                                                                                                           \
    case 192: D_(pa, pw, 192, E_EMBED)                                                                                                     \
    case 384: E_(pa, pw, 384) default : if (a.epi == E_PLAIN){D_(pa, pw, 512, E_PLAIN)} E_(pa, pw, 512)                                    \
    }
    PL_SW(L, F_);
#undef F_
#undef E_
#undef D_
#endif
}

void Engine::alloc(int rows, int ep) {
    // c7o и dw служат и буферами VAD
    const size_t r = rows + 64, rf = std::min(rows, FR) + 512;
    nc7 = std::max(rf * 2432, (size_t)16384 * 1920);
    mel = gpu<__half>((2 * r + 64) * 80);
    c4 = gpu<__half>(rf * 39 * 32);
    c7o = gpu<__half>(nc7);
    dw = gpu<__half>(nc7);
    A = gpu<__half>(r * 192);
    B = gpu<__half>(r * 192);
    Q = gpu<__half>(r * 144);
    Kf = gpu<__half>(r * 128);
    N = gpu<__half>(r * 160);
    Z = gpu<__half>(r * 160);
    V = gpu<__half>(r * 64);
    O = gpu<__half>(r * 192);
    G = gpu<__half>(r * 192);
    G2 = gpu<__half>(r * 192);
    lse = gpu<float>(r * 4);
    for (int i = 0; i < 6; ++i) Y[i] = gpu<__half>(r * s[i].d / s[i].ds);  // выходы стеков на их частоте
    // A8 FF при D >= 384 идёт двумя проходами через T2
    bool t2 = false;
    for (int i = 0; i < 6; ++i)
        for (int f = 3; f < 6; ++f) t2 = t2 || (s[i].d >= 384 && gp[i * 7 + f] == 2);
    if (t2) T2 = gpu<__half>(r * 320);
    E = gpu<__half>(r / 2 * 512);
    EP = gpu<__half>(((size_t)ep + 64) * 512);
}

void Engine::vad_run(const short * pcm, size_t n, int w0, int w1, const std::function<void(size_t)> & ready) {
    // промежуточное живёт в буферах входа энкодера: гейты [окно][512] в dw, признаки в c7o
    const int CG = (int)(nc7 / 512) / 4096 * 4096 - 4096, CF = std::min(32768, (int)(nc7 / 1920) / 1024 * 1024 - 1024);
    __half * S = c7o;
    for (int b = w0; b < w1; b += CG) {
        const int wu = b ? VAD_WU : 0, n_out = std::min(CG, w1 - b), n_loc = n_out + wu;
        for (int f = 0; f < n_loc; f += CF) {
            const int m = std::min(CF, n_loc - f), mp = (m + 127) / 128 * 128;
            __half *E0 = S + (size_t)mp * 640, *E1 = E0 + (size_t)mp * 512, *E2 = E1 + (size_t)mp * 128, *X = E2 + (size_t)mp * 64;
            ready(std::min(n, (size_t)(b - wu + f + mp) * 512));
            k_vfft<<<mp / 4, 128>>>(pcm, (long long)n, b - wu + f, vad.win, tw, S);
            tick("VAD FFT");
            auto g = [&](const __half * x, int L, int Gc, const uint4 * w, const __half * bs, int N, int P, int T, int st, int relu,
                         __half * y) {
                FgArg a{x, L, Gc, w, bs, N, P, T, st, relu, y};
                k_fgemm<<<(mp * P + 127) / 128, 128>>>(a);
            };
            g(S, 4, 5, vad.c0, vad.b0, 128, 4, 3, 1, 1, E0);
            tick("VAD conv 0");
            g(E0, 4, 4, vad.c1, vad.b1, 64, 2, 3, 2, 1, E1);
            g(E1, 2, 2, vad.c2, vad.b2, 64, 1, 3, 2, 1, E2);
            g(E2, 1, 2, vad.c3, vad.b3, 128, 1, 1, 1, 1, X);
            tick("VAD conv 1-3");
            g(X, 1, 4, vad.ih, vad.bg, 512, 1, 1, 1, 0, dw + (size_t)f * 512);
            tick("VAD gates");
            cudaStreamQuery(0);
        }
#if defined(TA_HIP) && !defined(TA_OLDVAD)
        k_vlstm_h<<<(n_out + 16 * VAD_SEG - 1) / (16 * VAD_SEG), 512>>>(dw, n_loc, wu, vad, vpd + b);
#else
        k_vlstm<<<(n_out + 16 * VAD_SEG - 1) / (16 * VAD_SEG), 512>>>(dw, n_loc, wu, vad, vpd + b);
#endif
        tick("VAD LSTM");
    }
    // строки между кусками энкодер не пишет: мусор от VAD дал бы там inf, а 0 * inf = NaN в P*V
    CK(cudaMemsetAsync(dw, 0, nc7 * 2));
    CK(cudaMemcpyAsync(vp + w0, vpd + w0, (size_t)(w1 - w0) * 4, cudaMemcpyDeviceToHost));
}
// гистерезис; окно учитывается кадром 40 мс, в котором оно закончилось
void Engine::vad_flags(int w1, size_t nf, std::vector<uint8_t> & f) {
    for (size_t i = f.size(); i < nf; ++i) {
        for (; vd < w1 && (size_t)(vd + 1) * 512 <= (i + 1) * 640; ++vd) von = vp[vd] > vad_on || (von && vp[vd] > vad_off);
        f.push_back(von);
    }
}

void Engine::layer(const StackW & S, int l, const Level & v, int M) {
    // g0 + t — группа точности узла t (для --prof 2)
    const LayerW & L = S.l[l];
    const int d = S.d, H = S.H, hid = S.hid, g0 = int(&S - s) * 7;
    auto add = [&](const Lin & X, const __half * x, int xs, int t) {
        LinArg a{};
        a.x = x;
        a.xs = xs;
        a.y = B;
        a.ys = d;
        a.epi = L_ADD;
        lin(X, a, M);
        tick("lin +=", S.ds, g0 + t);
    };
    auto raw = [&](const Lin & X, __half * y, int ys, int epi, int ng, int t) {
        LinArg a{};
        a.x = B;
        a.xs = d;
        a.y = y;
        a.ys = ys;
        a.epi = epi;
        a.NG = ng;
        lin(X, a, M);
        tick("lin in", S.ds, g0 + t);
    };
    auto feed = [&](int i, const __half * x, int epi) {
        FfArg a{};
        a.x = x;
        a.xs = d;
        a.K0 = d;
        a.res = x;
        a.orig = A;
        a.y = B;
        a.ys = d;
        a.epi = epi;
        a.lscale = L.lscale;
        ff(L.ff[i][0], L.ff[i][1], a, M, d);
        tick("ff", S.ds, g0 + 3 + i);
    };
    auto conv = [&](int i) {
        raw(L.cv[i].in, G, d, L_SIGM, 2 * d, 6);
        DwArg a{v.b32, G, G2, d, L.cv[i].w, L.cv[i].bs, L.cv[i].kw, L.cv[i].kb, L.cv[i].sc};
        if (S.K == 31)
            k_dw<31><<<dim3(v.n32, (d + 127) / 128), 64>>>(a);
        else
            k_dw<15><<<dim3(v.n32, (d + 127) / 128), 64>>>(a);
        tick("depthwise", S.ds);
        add(L.cv[i].out, G2, d, 6);
    };
    AttArg at{};
    at.q = Q;
    at.qs = H * 36;
    at.k = (const uint4 *)Kf;
    at.H = H;
    at.pos = L.pos;
    at.pmax = PMAX;
    at.blk = v.b64;
    at.lse = lse;
    auto sa = [&](int i) {
        raw(L.sin[i], V, 0, L_PAIR, H, 2);
        AttArg a = at;
        a.v = V;
        a.o = O;
        a.os = H * 16;
#ifdef TA_VATT
        k_vatt<1, 16><<<dim3(v.n64, H), 256>>>(a);
#else
        k_pv<2, 4><<<dim3(v.n64, H), 64>>>(a);
#endif
        tick("P*V", S.ds);
        add(L.sout[i], O, H * 16, 2);
    };
    {
        LinArg a{};
        a.x = A;
        a.xs = d;
        a.y = Q;
        a.ys = H * 36;
        a.y2 = Kf;
        a.epi = L_ATT;
        a.NG = H;
        lin(L.att, a, M);
        tick("lin in", S.ds, g0);
    }
#ifdef TA_VATT
    k_vatt<0, 0><<<dim3(v.n64, H), 256>>>(at);
#else
    k_lse<<<dim3(v.n64, H), 64>>>(at);
#endif
    tick("lse", S.ds);
    feed(0, A, E_ADD);
    const int hp = (hid + 31) / 32 * 32, ng = (hid / 8 + 3) / 4;  // ширина O и Z с дополнением, групп по 4 плитки V
    {
        LinArg a{};
        a.x = B;
        a.xs = d;
        a.y = N;
        a.y2 = Z;
        a.ys = hp;
        a.epi = L_TANH;
        a.NG = 2 * hid;
        a.ng = ng;
        lin(L.nin, a, M);
        tick("lin in", S.ds, g0 + 1);
    }
    {
        AttArg a = at;
        a.v = N;
        a.z = Z;
        a.o = O;
        a.os = hp;
        a.ng = ng;
#ifdef TA_VATT
        if (hp % 96 == 0)
            k_vatt<2, 96><<<dim3(v.n64, hp / 96), 256>>>(a);
        else
            k_vatt<2, 80><<<dim3(v.n64, (hp + 79) / 80), 256>>>(a);
#else
        if (hid % 144 == 0)
            k_pv<20, 2><<<dim3(v.n64, (hid + 159) / 160), 128>>>(a);
        else
            k_pv<24, 2><<<dim3(v.n64, hid / 192), 128>>>(a);
#endif
        tick("nonlin P*V", S.ds);
    }
    add(L.nout, O, hp, 1);
    sa(0);
    conv(0);
    feed(1, B, E_MID);
    sa(1);
    conv(1);
    feed(2, B, E_NORM);
    std::swap(A, B);
}

void Engine::encode(const short * pcm, const Batch & b) {
    const int Rn = b.rows;
    {
        // хвосты кусков (выравнивание до 16 строк) fbank не пишет, а свёртки входа читают; поправка sc в k_dw7 считает их нулями.
        // Без обнуления там остаётся mel прошлой пачки или прошлого запроса — текст зависел от того, что считалось раньше
        CK(cudaMemsetAsync(mel, 0, (size_t)(2 * Rn + 64) * 80 * sizeof(__half)));
        FbArg a{pcm, b.keep, b.ms, b.jobs, mel, win, mw, m0, tw};
        k_fbank<<<b.nj, 128>>>(a);
        tick("fbank");
    }
    for (const Sub & q : b.sub) {  // вход долями: указатели c7o и dw сдвинуты так, что ядра видят общую нумерацию строк
        const int n = q.r1 - q.r0;
        const size_t o = (size_t)q.r0 * 2432;
        {
            C01Arg a{mel + (size_t)q.r0 * 160, c4, w0, b0, w1, b1};
#if defined(TA_HIP) && !defined(TA_OLDC01)
            if (!c01w) c01w = gpu<__half>(9 * 8 * 32);
            k_vc01w<<<1, 320>>>(w1, c01w);  // веса модели могут смениться — раскладка каждый раз (288 нитей)
            k_vconv01<<<(n + 7) / 8, 320>>>(a, (const __half2 *)c01w);
#else
            k_conv01<<<(n + 7) / 8, 160>>>(a);
#endif
            tick("conv01");
        }
        {
            LinArg a{};
            a.x = c4;
            a.y = c7o;
            a.ys = 128;
            a.epi = L_SWR;
            a.conv = 1;
            lin(c7, a, n * 19);
            tick("conv7", 0, G_C7);
        }
        {
            Dw7Arg a{b.lv[0].b32 + q.b0, c7o - o, dw - o, dw7, dw7b};
            k_dw7<<<dim3(q.nb, 2), 64>>>(a);
            tick("dw7");
        }
        {
            FfArg a{};
            a.x = dw;
            a.xs = 128;
            a.K0 = 128;
            a.res = c7o;
            a.y = c7o;
            a.ys = 128;
            a.epi = E_ADD;
            ff(pw[0], pw[1], a, n * 19, 128);
            tick("convnext ff", 0, G_CNX);
        }
        {
            FfArg a{};
            a.x = c7o;
            a.xs = 2432;
            a.y = A + (size_t)q.r0 * 192;
            a.ys = 192;
            a.epi = E_EMBED;
            a.lscale = eout_ls;
            wide(eout[lang], a, n, 192);
            tick("embed.out", 0, G_EOUT);
        }
    }
    // таблица склейки стеков — из весов текущей модели: в пуле модель меняется без drop(), таблица считается заново при смене
    if (!mixc || mixw != wbase) {
        if (!mixc) mixc = gpu<__half>(42 * 512);
        mixw = wbase;
        MixCoef a{};
        for (int i = 0; i < 6; ++i) {
            a.comb[i] = s[i].comb;
            a.d[i] = s[i].d;
        }
        a.C = mixc;
        k_mixcoef<<<4, 128>>>(a);
    }
    auto mix = [&](int t, int n, __half * y, int ys, int dt, const float * w) {  // цель t по таблице, n источников
        MixArg a{};
        for (int j = 0; j < n; ++j) {
            a.x[j] = Y[j];
            a.d[j] = s[j].d;
            a.ds[j] = s[j].ds;
        }
        a.n = n;
        a.C = mixc + (size_t)t * 3072;
        a.y = y;
        a.ys = ys;
        a.dt = dt;
        a.grp = b.grp;
        a.seq = b.seq;
        std::copy(w, w + dt, a.w);
        k_mix<<<(Rn / dt * (ys / 8) + 255) / 256, 256>>>(a);
        tick("stitch");
    };
    for (int i = 0; i < 6; ++i) {
        const StackW & S = s[i];
        const int lv = S.ds == 1 ? 0 : S.ds == 2 ? 1 : S.ds == 4 ? 2 : 3;
        if (i) mix(i - 1, i, A, S.d, S.ds, S.down);
        for (int l = 0; l < S.n; ++l) {
            if (l + 1 < S.n) {
                layer(S, l, b.lv[lv], Rn / S.ds);
                continue;
            }
            __half * t = B;
            B = Y[i];
            layer(S, l, b.lv[lv], Rn / S.ds);
            A = t;  // последний слой пишет прямо в Y[i]
        }
    }
    mix(6, 6, E, 512, 2, ow);
    {
        LinArg a{};
        a.x = E;
        a.xs = 512;
        a.y = EP + (size_t)b.ep0 * 512;
        a.ys = 512;
        lin(eproj, a, Rn / 2);
        tick("out");
    }
}

std::vector<std::vector<int>> Engine::decode(const std::vector<std::pair<int, int>> & sp0) {
    // куски по убыванию длины: короткие заканчиваются раньше, и число строк в шаге Ba уменьшается
    const int n = (int)sp0.size();
    std::vector<int> ord(n);
    for (int i = 0; i < n; ++i) ord[i] = i;
    std::stable_sort(ord.begin(), ord.end(), [&](int x, int y) { return sp0[x].second - sp0[x].first > sp0[y].second - sp0[y].first; });
    std::vector<std::pair<int, int>> sp(n);
    for (int i = 0; i < n; ++i) sp[i] = sp0[ord[i]];
    int Ba;
    const int Bn = (n + 63) / 64 * 64, cap = 512;
    DecArg a{};
    std::vector<DState> st(Bn);
    int alive = 0;
    for (int i = 0; i < Bn; ++i) {
        const int on = i < n && sp[i].second > sp[i].first;
        st[i] = DState{on ? sp[i].first : 0, on ? sp[i].second : 0, 0, 0, 0, on, 0, !on, 0};
        alive += on;
    }
    if (!alive) return std::vector<std::vector<int>>(n);
    const Lin & jl = jout[lang];
    a.ls = jl.N32;
    a.score = score;
    lp = 0;
    size_t used = 0;
    const size_t per = sizeof(DState) + (size_t)cap * 4 + 512 * (2 + 2 + 2 + 4) + 2048 * 2 + 1024 * 2 + (size_t)a.ls * 2 +
                       (conf ? (size_t)cap * 4 : 0),
                 need = per * Bn + 16 * 256;
    if (need > dcap) {
        if (dbuf) {
            for (size_t i = 0; i < own.size(); ++i)
                if (own[i].first == dbuf) {
                    vram -= own[i].second;
                    own.erase(own.begin() + i);
                    break;
                }
            CK(cudaFree(dbuf));
        }
        dcap = need + need / 4;
        dbuf = gpu<uint8_t>(dcap);
    }
    CK(cudaMemsetAsync(dbuf, 0, need));
    auto get = [&](auto *& q, size_t k) {
        q = (std::remove_reference_t<decltype(q)>)(dbuf + used);
        used += (k * sizeof(*q) + 255) & ~(size_t)255;
    };
    get(a.st, Bn);
    get(a.alive, 1);
    get(a.dec, (size_t)Bn * 512);
    get(a.J, (size_t)Bn * 512);
    __half *lg, *hy;
    get(lg, (size_t)Bn * a.ls);
    a.L = lg;
    get(a.toks, (size_t)Bn * cap);
    get(a.h, (size_t)Bn * 512);
    get(a.c, (size_t)Bn * 512);
    get(hy, (size_t)Bn * 2048);
    a.hh = hy;
    get(a.XR, (size_t)Bn * 1024);
    if (conf) get(a.tlp, (size_t)Bn * cap);
    a.B = Bn;
    a.ep = EP;
    a.nv = nv[lang];
    a.ids = ids[lang];
    a.cap = cap;
    a.ih = ih;
    a.c0 = ct[0];
    a.c1 = ct[1];
    CK(cudaMemcpy(a.st, st.data(), Bn * sizeof(DState), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(a.alive, &alive, 4, cudaMemcpyHostToDevice));
#if defined(TA_HIP) && !defined(TA_OLDBM)
    int Bm = 0;  // Vega: строк для GEMM декодера — только настоящие куски (строки сверх n мертвы, их буферы нулевые)
#define BM_ Bm
#else
#define BM_ Ba
#endif
    auto advance = [&] {  // шаг LSTM там, где выдан токен, и выход декодера
        {
            LinArg l{};
            l.x = a.h;
            l.xs = 512;
            l.y = (__half *)a.hh;
            l.ys = 2048;
            lin(hh, l, BM_);
            tick("dec hh");
        }
        k_lstm<<<dim3(Ba, 2), 256>>>(a);
        tick("dec lstm");
        {
            FfArg f{};
            f.x = a.XR;
            f.xs = 1024;
            f.y = a.dec;
            f.ys = 512;
            f.epi = E_PLAIN;
            wide(dproj[ldec ? lang : 0], f, BM_, 512);
            tick("dec dproj");
        }
    };
    Ba = Bn;
#if defined(TA_HIP) && !defined(TA_OLDBM)
    Bm = std::min(Ba, n);
#endif
    advance();
    steps = 0;
    while (alive > 0) {
        for (int q = 0; q < 32; ++q, ++steps) {
            k_joint<<<dim3(Ba, 2), 256>>>(a);
            tick("dec joint");
            {
                LinArg l{};
                l.x = a.J;
                l.xs = 512;
                l.y = (__half *)a.L;
                l.ys = a.ls;
                lin(jl, l, BM_);
                tick("dec jout");
            }
            k_pick<<<Ba, 32>>>(a);
            tick("dec pick");
            advance();
        }
        CK(cudaMemcpy(st.data(), a.st, Ba * sizeof(DState), cudaMemcpyDeviceToHost));
        for (alive = Ba; alive > 0 && st[alive - 1].done; --alive)
            ;
        Ba = (alive + 63) / 64 * 64;
#if defined(TA_HIP) && !defined(TA_OLDBM)
        Bm = std::min(Ba, n);
#endif
    }
    std::vector<int> t((size_t)Bn * cap);
    CK(cudaMemcpy(st.data(), a.st, Bn * sizeof(DState), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(t.data(), a.toks, t.size() * 4, cudaMemcpyDeviceToHost));
    if (score)
        for (int i = 0; i < n; ++i) lp += st[i].lp;
    std::vector<std::vector<int>> o(n);
    for (int i = 0; i < n; ++i) o[ord[i]].assign(t.begin() + (size_t)i * cap, t.begin() + (size_t)i * cap + std::min(st[i].n, cap));
    tlp.clear();
    if (conf) {
        std::vector<float> q((size_t)Bn * cap);
        CK(cudaMemcpy(q.data(), a.tlp, q.size() * 4, cudaMemcpyDeviceToHost));
        tlp.resize(n);
        for (int i = 0; i < n; ++i) tlp[ord[i]].assign(q.begin() + (size_t)i * cap, q.begin() + (size_t)i * cap + std::min(st[i].n, cap));
    }
    // кадр — от начала куска
    for (int i = 0; i < n; ++i)
        for (int & q : o[i]) q = (q & 0xffff) | (int)((((uint32_t)q >> 16) - (uint32_t)sp0[i].first & 0xffff) << 16);
    return o;
}
