// [tachyscribe] TDT-декодер: все куски сразу, шаг в ногу; выбор токена и LSTM — здесь, матрицы — k_lin / k_wide.
#pragma once
#include "common.cuh"

struct DState {
    int pos, end, run, prev, last, emit, n, done;
    float lp;
};
struct DecArg {
    DState * st;
    int B;
    const __half * ep;
    __half *dec, *J;  // [R25][512], [B][512], [B][512]
    const __half * L;
    int ls, nv;
    const int * ids;  // логиты [B][ls]: nv разрешённых токенов, затем 5 длительностей
    int * toks;
    int cap;  // [B][cap] выданные токены
    __half * h;
    float * c;
    const __half * hh;
    __half * XR;  // LSTM; XR = [relu | h]
    const __half * ih;
    const float *c0, *c1;  // таблицы по номеру токена: [V][2048], [V][512] x 2
    int * alive;
    int score;  // score — копить log p токенов
    float * tlp = nullptr;  // [B][cap] log p каждого выданного токена (каскад языков); nullptr — не писать
};

__global__ void k_joint(DecArg a) {  // 256 нитей = полстроки
    const int b = blockIdx.x, i = blockIdx.y * 256 + threadIdx.x;
    const DState s = a.st[b];
    if (s.done) return;
    a.J[(size_t)b * 512 + i] = f2h(tanh_f(h2f(a.ep[(size_t)s.pos * 512 + i]) + h2f(a.dec[(size_t)b * 512 + i])));
}

__global__ void __launch_bounds__(32) k_pick(DecArg a) {  // варп на кусок
    const int b = blockIdx.x, t = threadIdx.x;
    DState s = a.st[b];
    if (s.done) {
        if (!t) a.st[b].emit = 0;
        return;
    }
    const __half * L = a.L + (size_t)b * a.ls;
    float m = -1e30f;
    int k = 0;
    for (int i = t; i < a.nv; i += 32) {
        const float v = h2f(L[i]);
        if (v > m) {
            m = v;
            k = i;
        }
    }
#pragma unroll
    for (int q = 1; q < 32; q <<= 1) {
        const float m2 = __shfl_xor_sync(0xffffffffu, m, q);
        const int k2 = __shfl_xor_sync(0xffffffffu, k, q);
        if (m2 > m || (m2 == m && k2 < k)) {
            m = m2;
            k = k2;
        }
    }
    float z = 1;
    if (a.score || a.tlp) {
        z = 0;
        for (int i = t; i < a.nv; i += 32) z += expf(h2f(L[i]) - m);
        for (int q = 1; q < 32; q <<= 1) z += __shfl_xor_sync(0xffffffffu, z, q);
    }
    if (t) return;
    const int id = a.ids[k];
    int d = id ? 0 : 1;
    float dm = h2f(L[a.nv + d]);
    for (int i = d + 1; i < 5; ++i) {
        const float v = h2f(L[a.nv + i]);
        if (v > dm) {
            dm = v;
            d = i;
        }
    }
    s.emit = 0;
    if (id) {
        if (s.n < a.cap) a.toks[(size_t)b * a.cap + s.n] = id | (s.pos & 0xffff) << 16;  // вместе с кадром 25 Гц, на котором выдан
        if (a.tlp && s.n < a.cap) a.tlp[(size_t)b * a.cap + s.n] = -logf(z);
        if (a.score) s.lp -= logf(z);
        ++s.n;
        s.emit = 1;
        s.prev = s.last;
        s.last = id;
        s.run = d == 0 ? s.run + 1 : 0;
        if (s.run >= 5) {
            d = 1;
            s.run = 0;
        }
    } else
        s.run = 0;
    s.pos += d;
    if (s.pos >= s.end) {
        s.done = 1;
        s.emit = 0;
        atomicAdd(a.alive, -1);
    }
    a.st[b] = s;
}

__global__ void k_lstm(DecArg a) {  // 256 нитей = полстроки
    const int b = blockIdx.x, i = blockIdx.y * 256 + threadIdx.x;
    const DState s = a.st[b];
    if (!s.emit) return;
    const __half *x = a.ih + (size_t)s.last * 2048 + i, *y = a.hh + (size_t)b * 2048 + i;
    const float gi = sigmoid_f(h2f(x[0]) + h2f(y[0])), gf = sigmoid_f(h2f(x[512]) + h2f(y[512]));
    const float gg = tanh_f(h2f(x[1024]) + h2f(y[1024])), go = sigmoid_f(h2f(x[1536]) + h2f(y[1536]));
    const size_t e = (size_t)b * 512 + i;
    const float c = gf * a.c[e] + gi * gg;
    const __half h = f2h(go * tanh_f(c));
    a.c[e] = c;
    a.h[e] = h;
    a.XR[(size_t)b * 1024 + 512 + i] = h;
    a.XR[(size_t)b * 1024 + i] = f2h(fmaxf(a.c0[(size_t)s.prev * 512 + i] + a.c1[(size_t)s.last * 512 + i], 0.f));
}
