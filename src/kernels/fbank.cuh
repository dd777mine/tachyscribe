// [tachyscribe] Kaldi fbank 80 на GPU: виртуальная сборка звука куска из оставленных кадров 40 мс, БПФ 512 вещественных точек, мел,
// ln.
#pragma once
#include "common.cuh"

struct MelSeq {
    int row0, tf, keep0, nk;
};  // первая строка мела, кадров, начало списка кадров 40 мс, их число
// tw: exp(-2 pi i k / 512)
struct FbArg {
    const short * pcm;
    const int * keep;
    const MelSeq * ms;
    const int2 * jobs;
    __half * mel;
    const float * win;
    const float * mw;
    const int * m0;
    const float2 * tw;
};
// jobs: (кусок, первый кадр из четырёх; кусок -1 — пусто); mw: [80][24] веса треугольника, m0: [80] первый бин

DEV float2 cmul(float2 a, float2 b) {
    return make_float2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}
DEV float2 cadd(float2 a, float2 b) {
    return make_float2(a.x + b.x, a.y + b.y);
}
DEV float2 csub(float2 a, float2 b) {
    return make_float2(a.x - b.x, a.y - b.y);
}
DEV void fft4(float2 & a, float2 & b, float2 & c, float2 & d) {  // вперёд, порядок выхода естественный
    const float2 s0 = cadd(a, c), s1 = csub(a, c), s2 = cadd(b, d), t = csub(b, d), s3 = make_float2(t.y, -t.x);
    a = cadd(s0, s2);
    b = cadd(s1, s3);
    c = csub(s0, s2);
    d = csub(s1, s3);
}
DEV void fft16(float2 (&v)[16]) {  // вперёд, порядок выхода естественный
#pragma unroll
    for (int i = 0; i < 4; ++i) fft4(v[i], v[i + 4], v[i + 8], v[i + 12]);
    const float a = 0.92387953f, b = 0.38268343f, q = 0.70710678f;
    v[5] = cmul(v[5], make_float2(a, -b));
    v[9] = cmul(v[9], make_float2(q, -q));
    v[13] = cmul(v[13], make_float2(b, -a));
    v[6] = cmul(v[6], make_float2(q, -q));
    v[10] = make_float2(v[10].y, -v[10].x);
    v[14] = cmul(v[14], make_float2(-q, -q));
    v[7] = cmul(v[7], make_float2(b, -a));
    v[11] = cmul(v[11], make_float2(-q, -q));
    v[15] = cmul(v[15], make_float2(-a, b));
#pragma unroll
    for (int k = 0; k < 4; ++k) fft4(v[4 * k], v[4 * k + 1], v[4 * k + 2], v[4 * k + 3]);
    float2 o[16];
#pragma unroll
    for (int k = 0; k < 4; ++k)
#pragma unroll
        for (int j = 0; j < 4; ++j) o[k + 4 * j] = v[4 * k + j];
#pragma unroll
    for (int i = 0; i < 16; ++i) v[i] = o[i];
}

// Блок — 8 групп по 16 нитей, группа = 4 кадра подряд (шаг 160 отсчётов = 5 рядов по 16 пар, поэтому звук читается один раз на группу).
// Кадр: 400 отсчётов -> 256 комплексных -> БПФ 16 x 16 в регистрах -> вещественный спектр (пары k и 256 - k) -> мел.
__global__ void __launch_bounds__(128) k_fbank(FbArg a) {
    __shared__ float2 X[8][272];
    __shared__ float P[8][272];
    const int tid = threadIdx.x, q = tid >> 4, t = tid & 15, lane = tid & 31, gb = lane & 16;
    const int2 job = a.jobs[blockIdx.x * 8 + q];
    if (job.x < 0 && a.jobs[blockIdx.x * 8 + (q ^ 1)].x < 0) return;  // варп стоит, только если обе его группы пусты
    const bool on = job.x >= 0;
    const MelSeq m = a.ms[on ? job.x : 0];
    constexpr int NR = 28;
    const int p0 = job.y * 160 - 120 + 2 * t, k0 = max(job.y * 160 - 120, 0) / 640;
    int kp[3];
    int2 x[NR];
    float pv[NR];
#pragma unroll
    for (int i = 0; i < 3; ++i) kp[i] = on && k0 + i < m.nk ? a.keep[m.keep0 + k0 + i] : -1;
#pragma unroll
    for (int r = 0; r < NR; ++r) {
        int p = p0 + 32 * r;
        const bool neg = p < 0;
        if (neg) p = -p - 2;
        const int k = p / 640, kk = kp[k - k0 == 0 ? 0 : k - k0 == 1 ? 1 : 2];
        x[r] = make_int2(0, 0);
        if (kk >= 0) {
            const int u = *(const int *)(a.pcm + (size_t)kk * 640 + (p - k * 640)), lo = (short)u, hi = u >> 16;
            x[r] = neg ? make_int2(hi, lo) : make_int2(lo, hi);
        }
    }
    {  // предыдущий отсчёт — у соседней нити группы, у нулевой — у пятнадцатой рядом выше
        float h = 0;
#pragma unroll
        for (int r = 0; r < NR; ++r) {
            const float u = __shfl_sync(0xffffffffu, (float)x[r].y, gb | ((t + 15) & 15));
            pv[r] = t ? u : h;
            h = u;
        }
    }
    float2 w[13], tw1[16], tw2[8];
    float mw[39];
    int mk[5];
#pragma unroll
    for (int r = 0; r < 13; ++r) {
        w[r] = make_float2(0, 0);
        if (r < 12 || t < 8) w[r] = __ldg((const float2 *)a.win + t + 16 * r);
        w[r].x *= 1.f / 32768.f;
        w[r].y *= 1.f / 32768.f;
    }
#pragma unroll
    for (int r = 1; r < 16; ++r) tw1[r] = __ldg(a.tw + 2 * r * t);
#pragma unroll
    for (int r = 0; r < 8; ++r) tw2[r] = __ldg(a.tw + r * 16 + t);
    constexpr int TP[5] = {3, 4, 6, 10, 16};  // отводов в полосах t + 16 i
    {
        int n = 0;
#pragma unroll
        for (int i = 0; i < 5; ++i) {
            mk[i] = a.m0[t + 16 * i];
#pragma unroll
            for (int j = 0; j < TP[i]; ++j) mw[n++] = __ldg(a.mw + (t + 16 * i) * 24 + j);
        }
    }
    for (int f = 0; f < 4; ++f) {
        float2 v[16];
        float mean = 0;
#pragma unroll
        for (int r = 0; r < 13; ++r) {
            float2 y;
            float b;
            if (f == 0) {
                y = make_float2(x[r].x, x[r].y);
                b = pv[r];
            } else if (f == 1) {
                y = make_float2(x[r + 5].x, x[r + 5].y);
                b = pv[r + 5];
            } else if (f == 2) {
                y = make_float2(x[r + 10].x, x[r + 10].y);
                b = pv[r + 10];
            } else {
                y = make_float2(x[r + 15].x, x[r + 15].y);
                b = pv[r + 15];
            }
            if (r == 0 && t == 0) b = y.x;
            if (r < 12 || t < 8) mean += y.x + y.y;
            v[r] = make_float2(y.x - 0.97f * b, y.y - 0.97f * y.x);
        }
#pragma unroll
        for (int h = 1; h < 16; h <<= 1) mean += __shfl_xor_sync(0xffffffffu, mean, h);
        mean *= 0.03f / 400;
#pragma unroll
        for (int r = 0; r < 13; ++r) v[r] = make_float2(w[r].x * (v[r].x - mean), w[r].y * (v[r].y - mean));
        v[13] = v[14] = v[15] = make_float2(0, 0);
        fft16(v);
#pragma unroll
        for (int r = 0; r < 16; ++r) X[q][t * 17 + r] = v[r];
        __syncwarp();
#pragma unroll
        for (int r = 0; r < 16; ++r) {
            v[r] = X[q][r * 17 + t];
            if (r) v[r] = cmul(v[r], tw1[r]);
        }
        fft16(v);  // v[r] — гармоника k = 16 r + t; пара 256 - k у нити 16 - t под номером 15 - r
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int o = gb | ((16 - t) & 15);
            const float2 s = v[15 - r], z = t ? s : v[(16 - r) & 15];
            const float2 b = make_float2(__shfl_sync(0xffffffffu, z.x, o), __shfl_sync(0xffffffffu, z.y, o)), u = v[r], tw = tw2[r];
            const float ex = 0.5f * (u.x + b.x), ey = 0.5f * (u.y - b.y), ox = 0.5f * (u.y + b.y), oy = 0.5f * (b.x - u.x),
                        hx = tw.x * ox - tw.y * oy, hy = tw.x * oy + tw.y * ox;
            const int k = r * 16 + t;
            P[q][k] = (ex + hx) * (ex + hx) + (ey + hy) * (ey + hy);
            P[q][256 - k] = (ex - hx) * (ex - hx) + (ey - hy) * (ey - hy);
        }
        if (t == 0) P[q][128] = v[8].x * v[8].x + v[8].y * v[8].y;
        __syncwarp();
        int n = 0;
#pragma unroll
        for (int i = 0; i < 5; ++i) {
            float s = 0;
#pragma unroll
            for (int j = 0; j < TP[i]; ++j) s += mw[n++] * P[q][mk[i] + j];
            if (on) a.mel[(size_t)(m.row0 + job.y + f) * 80 + t + 16 * i] = f2h(logf(fmaxf(s, 1.1920929e-7f)));
        }
        __syncwarp();
    }
}
