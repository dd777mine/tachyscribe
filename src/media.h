// [tachyscribe] Любой звук и видео через ffmpeg из PATH: несколько процессов раскодируют отрезки по порядку прямо в общий буфер, а
// счёт идёт следом, не дожидаясь конца.
// Отрезки стыкуются до отсчёта: начинаются на целой секунде, первые 0.5 с (кодек и фильтр после перемотки врут) выбрасываются, лишние 0.1 с
// в конце тоже. Длину файла сообщает первый же процесс, отдельный ffprobe не нужен.
#pragma once
#include "proc.h"
#include <algorithm>
#include <condition_variable>
#include <mutex>
#include <vector>

struct Media {
    // S0 — первый отрезок; PAD — запас: длина в заголовке бывает чуть меньше настоящей; PRE — разгон кодека перед отрезком
    static constexpr size_t SR = 16000, S0 = 120 * SR, PAD = SR / 10, PRE = SR / 2;
    // n — сколько отсчётов обещано счёту, real — сколько вышло на деле
    std::string path;  // UTF-8
    short * x = nullptr;
    size_t n = 0, cap = 0, real = 0;
    // начала отрезков и готовность; seen — готовы подряд от начала
    std::vector<size_t> at;
    std::vector<uint8_t> ok;
    size_t seen = 0, next = 1;
    std::vector<std::thread> th;
    std::mutex m;
    std::condition_variable cv;
    std::atomic<bool> stop{false};
    Kids kids;
    bool part = false;

    Media() = default;
    Media(const Media &) = delete;
    ~Media() {
        stop = true;
        kids.kill();
        for (auto & t : th) t.join();
        big_free(x);
    }

    using Proc = Kid;
    // запустить ffmpeg на отрезок [a, a + len) (len = 0 — до конца); первый процесс ещё и рассказывает о файле в stderr
    Proc run(size_t a, size_t len, bool info) {
        char z[64];
        std::vector<std::string> c = {"ffmpeg", "-hide_banner", "-nostdin", "-nostats", "-threads", "1", "-v", info ? "info" : "quiet"};
        if (a) {
            snprintf(z, sizeof z, "%.6f", (double)(a - PRE) / SR);
            c.insert(c.end(), {"-ss", z});
        }
        if (len) {
            snprintf(z, sizeof z, "%.6f", (double)(len + (a ? PRE : 0) + PAD) / SR);
            c.insert(c.end(), {"-t", z});
        }
        // async — дыры и поздний старт дорожки заполнить тишиной: тайм-коды не съедут; крупные пачки и flush_packets 0 — вдвое быстрее,
        // иначе ffmpeg пишет в канал каждые 26 мс звука
        c.insert(c.end(), {"-i", "file:" + path, "-map", "0:a:0", "-vn", "-sn", "-dn", "-af",
                           "aresample=16000:ochl=mono:osf=s16:async=1:first_pts=0,asetnsamples=n=32768:p=0", "-flush_packets", "0", "-f",
                           "s16le", "pipe:1"});
        return spawn(kids, c, info, TR("this is not a 16 kHz mono s16 wav, and other formats need ffmpeg in PATH", "это не wav 16 кГц моно s16, а для других форматов нужен ffmpeg в PATH"));
    }
    static bool skip(Fd h) {
        std::vector<uint8_t> t(PRE * 2);
        size_t u = 0, k;
        while (u < t.size() && (k = fd_read(h, &t[u], t.size() - u))) u += k;
        return u == t.size();
    }
    static size_t drain(Fd h, uint8_t * d, size_t max) {  // читать до конца потока; лишнее выбросить
        size_t got = 0, k;
        uint8_t t[4096];
        for (;;) {
            const bool in = got < max;
            if (!(k = fd_read(h, in ? d + got : t, in ? std::min<size_t>(max - got, 1 << 20) : sizeof t))) break;
            got += k;
        }
        return got;
    }
    void end(Proc & q, bool kill = false) { reap(kids, q, kill); }

    // открыть файл: после возврата n известно, отрезки раскодируются в фоне
    void open(const std::string & p) {
        path = p;
        // ждём из stderr длину и список дорожек; "Stream mapping" или "Press" — разбор окончен
        Proc q = run(0, S0, true);
        std::string s;
        char t[4096];
        size_t k;
        double dur = -1;
        bool au = false, end_ = false;
        while (!end_) {
            if (!(k = fd_read(q.e, t, sizeof t)))
                end_ = true;
            else
                s.append(t, k);
            if (s.find("Stream mapping:") != std::string::npos || s.find("Output #0") != std::string::npos) break;
        }
        if (const size_t d = s.find("Duration: "); d != std::string::npos) {
            int h, mi;
            double se;
            if (sscanf(s.c_str() + d + 10, "%d:%d:%lf", &h, &mi, &se) == 3) dur = h * 3600. + mi * 60 + se;
        }
        au = s.find("Audio: ") != std::string::npos;
        if (end_ || !au) {
            const bool in = s.find("Input #0") != std::string::npos;
            end(q, true);
            throw Err((!in   ? TR("ffmpeg cannot read the file: ", "ffmpeg не понял файл: ")
                       : !au ? TR("the file has no audio track: ", "в файле нет звуковой дорожки: ")
                             : TR("ffmpeg could not decode the audio: ", "ffmpeg не смог раскодировать звук: ")) +
                      p);
        }
        // чтобы ffmpeg не встал на полном канале
        std::thread([h = q.e]() mutable {
            drain(h, nullptr, 0);
            fd_close(h);
        }).detach();
        q.e = NO_FD;
        if (dur <= 0) {
            end(q, true);
            return whole(p);
        }
        n = (size_t)(dur * SR) + PAD;
        cap = n + 2 * SR;
        x = (short *)big_alloc(cap * 2);
        if (!x) {
            end(q, true);
            throw Err(TR("not enough memory for the audio", "не хватило памяти под звук"));
        }
        const int nt = std::max(2, (int)std::thread::hardware_concurrency());
        at.push_back(0);
        if (n > S0) {
            const size_t L = n - S0, g = std::max<size_t>(60 * SR, L / nt), k = std::max<size_t>(1, L / g);
            for (size_t i = 0; i < k; ++i) at.push_back((S0 + L / k * i) / SR * SR);
        }
        ok.assign(at.size(), 0);
        th.emplace_back([this, q]() mutable {
            take(q, 0);
            work();
        });
        for (int i = 1; i < std::min<int>(nt, (int)at.size()); ++i) th.emplace_back([this] { work(); });
    }
    void take(Proc & q, size_t i) {  // последний отрезок читается, сколько дадут: так видно, что файл длиннее обещанного
        const bool last = i + 1 == at.size();
        const size_t lim = (last ? cap : at[i + 1]) - at[i];
        size_t got = i ? skip(q.o) ? drain(q.o, (uint8_t *)(x + at[i]), lim * 2) / 2 : 0 : drain(q.o, (uint8_t *)x, lim * 2) / 2;
        end(q);
        if (!last) got = std::min(got, lim);
        std::lock_guard<std::mutex> g(m);
        ok[i] = 1;
        if (got) real = std::max(real, at[i] + got);
        if (!last && got + SR < lim) part = true;
        while (seen < ok.size() && ok[seen]) ++seen;
        cv.notify_all();
    }
    void work() {
        for (;;) {
            size_t i;
            {
                std::lock_guard<std::mutex> g(m);
                if (stop || next >= at.size()) return;
                i = next++;
            }
            try {
                Proc q = run(at[i], i + 1 == at.size() ? 0 : at[i + 1] - at[i], false);
                take(q, i);
            } catch (const std::exception &) {
                std::lock_guard<std::mutex> g(m);
                ok[i] = 1;
                part = true;
                while (seen < ok.size() && ok[seen]) ++seen;
                cv.notify_all();
            }
        }
    }
    // длины в заголовке нет (запись из браузера, сырой поток): раскодировать целиком, потом считать
    void whole(const std::string & p) {
        Proc q = run(0, 0, false);
        std::vector<std::vector<uint8_t>> b;
        size_t k = 0;
        for (;;) {
            b.emplace_back((size_t)8 << 20);
            size_t g, u = 0;
            while (u < b.back().size() && (g = fd_read(q.o, &b.back()[u], b.back().size() - u))) u += g;
            k += u;
            if (u < b.back().size()) {
                b.back().resize(u);
                break;
            }
        }
        end(q);
        if (!k) throw Err(TR("ffmpeg could not decode the audio: ", "ffmpeg не смог раскодировать звук: ") + p);
        n = real = k / 2;
        x = (short *)big_alloc(k + 4096);
        if (!x) throw Err(TR("not enough memory for the audio", "не хватило памяти под звук"));
        size_t o = 0;
        for (auto & v : b) {
            memcpy((uint8_t *)x + o, v.data(), v.size());
            o += v.size();
        }
    }
    // Linux: PR_SET_PDEATHSIG гасит ffmpeg, когда кончается ПОТОК, который его запустил. Поток, вызвавший open(), обязан прожить до
    // конца первого процесса — ждёт здесь (остальные процессы читает тот же поток, что их запустил)
    void hold() {
        std::unique_lock<std::mutex> g(m);
        cv.wait(g, [&] { return stop || ok.empty() || ok[0]; });
    }
    void wait(size_t k) {  // первые k отсчётов готовы
        std::unique_lock<std::mutex> g(m);
        cv.wait(g, [&] { return stop || seen >= at.size() || at[seen] >= k; });
    }
    void abort() {
        {
            std::lock_guard<std::mutex> g(m);
            stop = true;
        }
        cv.notify_all();
        kids.kill();
    }
    // после счёта: всё ли сошлось. true — файл длиннее, чем сказано в заголовке, и надо считать заново целиком
    bool longer() {
        for (auto & t : th) t.join();
        th.clear();
        if (!real) throw Err(TR("ffmpeg could not decode the audio", "ffmpeg не смог раскодировать звук"));
        if (part)
            printf(TR("[tachyscribe] part of the audio could not be decoded (damaged file or wrong length in the header): silence inserted\n", "[tachyscribe] часть звука не раскодировалась (файл повреждён или длина в заголовке неверна): вместо неё "
                   "тишина\n"));
        if (at.size() == 1 && real >= S0) return more();  // первый процесс остановился на своих 120 с, а файл, похоже, длиннее
        if (real < n) {
            n = real;
            return false;
        }  // заголовок обещал больше: хвост был тишиной
        if (real <= n) return false;
        if (real < cap) {
            n = real;
            return true;
        }
        return more();
    }
    bool more() {  // не влезло и в запас: дочитать с места, где кончился буфер
        Proc q = run(at.back(), 0, false);
        if (at.back()) skip(q.o);
        std::vector<uint8_t> t;
        size_t u = 0, g;
        for (;;) {
            if (u + (1 << 20) > t.size()) t.resize(t.size() * 2 + (4 << 20));
            if (!(g = fd_read(q.o, &t[u], 1 << 20))) break;
            u += g;
        }
        end(q);
        const size_t k = at.back() + u / 2;
        short * y = (short *)big_alloc(k * 2 + 4096);
        if (!y) throw Err(TR("not enough memory for the audio", "не хватило памяти под звук"));
        memcpy(y, x, at.back() * 2);
        memcpy(y + at.back(), t.data(), u);
        big_free(x);
        x = y;
        n = real = cap = k;
        return true;
    }
};
