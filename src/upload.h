// [tachyscribe] Копии с хоста на GPU в фоне: нити набивают закреплённую память кусками по 4 МБ, DMA идёт своими потоками, не ждёт
// ядер и не мешает им.
#pragma once
#include "engine.h"
#include "hostio.h"
#include "media.h"

struct Uploader {
    static constexpr size_t CH = (size_t)4 << 20;
    static constexpr int NT = 4;
    // md, need — сперва дождаться, пока ffmpeg раскодирует need отсчётов
    struct Job {
        const uint8_t * s;
        uint8_t * d;
        size_t n;
        Media * md;
        size_t need;
    };
    // закреплённая память, потоки и события живут между файлами
    std::vector<Job> jobs;
    std::unique_ptr<std::atomic<uint8_t>[]> ok;
    std::atomic<int> next{0};
    std::vector<std::thread> th;
    size_t done = 0;
    uint8_t * pin = nullptr;
    cudaStream_t st[NT];
    cudaEvent_t evs[NT][2];
    // возвращает номер первого куска этого блока
    size_t add(const void * s, void * d, size_t n, Media * md = nullptr) {
        const size_t f = jobs.size();
        for (size_t o = 0; o < n; o += CH)
            jobs.push_back({(const uint8_t *)s + o, (uint8_t *)d + o, std::min(CH, n - o), md, (o + std::min(CH, n - o)) / 2});
        return f;
    }
    void start() {
        ok.reset(new std::atomic<uint8_t>[jobs.size() + 1]);
        for (size_t i = 0; i <= jobs.size(); ++i) ok[i] = 0;
        if (!pin) {
            CK(cudaHostAlloc(&pin, CH * NT * 2, 0));
            for (int t = 0; t < NT; ++t) {
                CK(cudaStreamCreateWithFlags(&st[t], cudaStreamNonBlocking));
                CK(cudaEventCreate(&evs[t][0]));
                CK(cudaEventCreate(&evs[t][1]));
            }
        }
        for (int t = 0; t < NT; ++t)
            th.emplace_back([this, t] {
                CK(cudaSetDevice(0));
                const cudaStream_t s = st[t];
                const cudaEvent_t * ev = evs[t];
                int held[2] = {-1, -1};
                auto fin = [&](int k) {
                    if (held[k] >= 0) {
                        CK(cudaEventSynchronize(ev[k]));
                        ok[held[k]].store(1, std::memory_order_release);
                        held[k] = -1;
                    }
                };
                for (int k = 0;; k ^= 1) {
                    const int j = next++;
                    if (j >= (int)jobs.size()) {
                        fin(k);
                        fin(k ^ 1);
                        break;
                    }
                    fin(k);
                    if (jobs[j].md) {
                        fin(k ^ 1);
                        jobs[j].md->wait(jobs[j].need);
                    }
                    uint8_t * b = pin + (size_t)(t * 2 + k) * CH;
                    memcpy(b, jobs[j].s, jobs[j].n);
                    CK(cudaMemcpyAsync(jobs[j].d, b, jobs[j].n, cudaMemcpyHostToDevice, s));
                    CK(cudaEventRecord(ev[k], s));
                    cudaStreamQuery(s);
                    held[k] = j;
                    if (held[k ^ 1] >= 0 && cudaEventQuery(ev[k ^ 1]) == cudaSuccess) fin(k ^ 1);
                }
            });
    }
    // первые n кусков уже на GPU
    void wait(size_t n) {
        for (; done < std::min(n, jobs.size()); ++done)
            while (!ok[done].load(std::memory_order_acquire)) std::this_thread::yield();
    }
    bool have(size_t n) {
        while (done < std::min(n, jobs.size()) && ok[done].load(std::memory_order_acquire)) ++done;
        return done >= std::min(n, jobs.size());
    }
    // после этого можно снова add и start
    void join() {
        for (auto & t : th) t.join();
        th.clear();
        jobs.clear();
        next = 0;
        done = 0;
    }
};
