// [tachyscribe] Раскладка кусков по пачкам: куски подряд по времени на 50 Гц, начало кратно 64; таблицы блоков для ядер.
#pragma once
#include "engine.h"
#include <type_traits>

struct Small : Err {
    using Err::Err;
};  // оценка буферов мала: слишком много коротких кусков

struct Plan {
    std::vector<Batch> b;
    std::vector<std::pair<int, int>> spans, sl;  // spans: кадры 25 Гц каждого куска в EP; sl — сами куски
    int rows = 0, ep = 0, cap = 0;
    double frames = 0;
    size_t taken = 0;
    uint8_t *h = nullptr, *g = nullptr;
    size_t used = 0, size = 0;
    cudaStream_t st = nullptr;
    void init(int cap_, size_t bytes) {
        cap = cap_;
        size = bytes;
        Engine::mem(cudaMalloc(&g, size));
        CK(cudaHostAlloc(&h, size, 0));
        if (!st) CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    }
    void free() {
        CK(cudaFree(g));
        CK(cudaFreeHost(h));
        g = h = nullptr;
    }
    void reset() {
        b.clear();
        spans.clear();
        sl.clear();
        rows = ep = 0;
        frames = 0;
        taken = used = 0;
    }
    template <class T>
    void put(T *& p, const std::vector<T> & v) {
        const size_t o = (used + 63) & ~(size_t)63, n = v.size() * sizeof(T);
        if (o + n + 64 > size) throw Small(TR("batch tables do not fit", "таблицы пачек не влезли"));
        if (n) memcpy(h + o, v.data(), n);
        p = (T *)(g + o);
        used = o + n;
    }
    // собирает из накопленных кусков полные пачки (last — и последнюю неполную) и отправляет их таблицы на GPU
    void build(const std::vector<uint8_t> & vf, bool last) {
        const size_t u0 = used;
        while (taken < sl.size()) {
            Batch B{};
            B.first = (int)taken;
            B.ep0 = ep;
            std::vector<Seq> seq;
            std::vector<int> grp, keep, kp;
            std::vector<MelSeq> ms;
            std::vector<int2> jobs;
            int r = 0;
            size_t i = taken;
            double fr = 0;
            std::vector<std::pair<int, int>> sp;
            bool full = false;
            grp.reserve(cap / 8 + 8);
            jobs.reserve(cap);
            keep.reserve(cap);
            for (; i < sl.size(); ++i) {
                kp.clear();
                compress(vf, sl[i].first, sl[i].second, kp);
                const int nk = (int)kp.size(), tf = 4 * nk + 80, t = (tf - 7) / 2, w = (t + 4 + 63) / 64 * 64;
                // w кратна 64: внимание считает плитками по 8 строк, а в стеках ds = 8 это 64 строки на 50 Гц. Иначе кусок
                // начинался бы с середины плитки, и текст зависел бы от раскладки по пачкам (--rows)
                if (r + w > cap && r) {
                    full = true;
                    break;
                }
                const int id = (int)seq.size();
                seq.push_back({r, t});
                ms.push_back({2 * r, tf, (int)keep.size(), nk});
                keep.insert(keep.end(), kp.begin(), kp.end());
                for (int f = 0; f < tf; f += 4) jobs.push_back(int2{id, f});
                grp.insert(grp.end(), w / 8, id);
                sp.push_back({ep + r / 2, ep + r / 2 + (t + 1) / 2});
                fr += t;
                r += w;
            }
            if (!full && !last) break;
            taken = i;
            frames += fr;
            spans.insert(spans.end(), sp.begin(), sp.end());
            if (getenv("TA_SEQ"))  // отладка: начало и длина кусков в строках
                for (auto & q : seq) fprintf(stderr, TR("[tachyscribe] slice st=%d t=%d\n", "[tachyscribe] кусок st=%d t=%d\n"), q.st, q.t);
            B.count = (int)seq.size();
            B.rows = (r + 511) / 512 * 512;
            grp.resize(B.rows / 8 + 8, -1);
            rows = std::max(rows, B.rows);
            ep += B.rows / 2;
            while (jobs.size() & 7) jobs.push_back(int2{-1, 0});
            B.nj = (int)jobs.size() / 8;
            put(B.grp, grp);
            put(B.seq, seq);
            put(B.ms, ms);
            put(B.jobs, jobs);
            put(B.keep, keep);
            for (int lv = 0; lv < 4; ++lv) {
                const int ds = 1 << lv;
                std::vector<Blk> b32, b64;
                for (auto & q : seq) {
                    const int t = (q.t + ds - 1) / ds, tp = (t + 7) & ~7;
                    Blk k{q.st / ds, t, 0, tp};
                    for (k.i0 = 0; k.i0 < t; k.i0 += 32) b32.push_back(k);
                    for (k.i0 = 0; k.i0 < t; k.i0 += 64) b64.push_back(k);
                }
                Level & L = B.lv[lv];
                L.n32 = (int)b32.size();
                L.n64 = (int)b64.size();
                put(L.b32, b32);
                put(L.b64, b64);
                if (lv == 0) {
                    Sub q{0, 0, 0, 0};
                    size_t k = 0;
                    for (size_t i = 0; i < seq.size(); ++i) {
                        const int e = i + 1 < seq.size() ? seq[i + 1].st : B.rows;
                        if (e - q.r0 > Engine::FR) {
                            B.sub.push_back(q);
                            q = {seq[i].st, 0, (int)k, 0};
                        }
                        while (k < b32.size() && b32[k].st == seq[i].st) ++k;
                        q.r1 = e;
                        q.nb = (int)k - q.b0;
                    }
                    B.sub.push_back(q);
                }
            }
            b.push_back(B);
        }
        if (used > u0) {
            CK(cudaMemcpyAsync(g + u0, h + u0, used - u0, cudaMemcpyHostToDevice, st));
            CK(cudaStreamSynchronize(st));
        }
    }
};
