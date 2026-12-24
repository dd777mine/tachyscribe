// [tachyscribe] Постоянно живущий процесс: контекст CUDA, веса и буферы готовы заранее, файлы приходят по каналу (proto.h) по
// одному, HTTP — параллельно (http.h).
#pragma once
#include "session.h"
#include "cascade.h"
#include "proto.h"
#include "http.h"
#include <mutex>

struct Server {
    // keep — сколько секунд после файла держать видеопамять: 0 — отдать сразу, < 0 — не отдавать
    Session & s;
    const Opts & o;
    double keep;
    IpcServer ch;
    std::mutex mx;
    std::atomic<uint64_t> due{0};  // due — когда отдать (0 — нечего)
    uint64_t used = 0;  // когда карта считала в последний раз
    void later() {
        used = now_ms();
        if (keep == 0)
            s.release();
        else if (keep > 0)
            due = now_ms() + (uint64_t)(keep * 1000);
    }
    void janitor() {
        CK(cudaSetDevice(0));
        for (;; sleep_ms(50)) {
            const uint64_t d = due;
            if (!d || now_ms() < d) continue;
            std::lock_guard<std::mutex> g(mx);
            if (due && now_ms() >= due) {
                s.release();
                due = 0;
            }
        }
    }
    // журнал не должен останавливать счёт: непрочитанный канал при переполнении теряет строки, а выделение мышью в консоли отключено (оно
    // замораживает вывод)
    static void free_log() {
#ifdef _WIN32
        HANDLE so = GetStdHandle(STD_OUTPUT_HANDLE), si = GetStdHandle(STD_INPUT_HANDLE);
        DWORD m;
        if (GetFileType(so) == FILE_TYPE_PIPE) {
            m = PIPE_READMODE_BYTE | PIPE_NOWAIT;
            SetNamedPipeHandleState(so, &m, nullptr, nullptr);
        }
        if (GetConsoleMode(si, &m)) SetConsoleMode(si, (m & ~ENABLE_QUICK_EDIT_MODE) | ENABLE_EXTENDED_FLAGS);
#endif
    }
    bool recv(std::string & m) { return ch.recv(m); }
    void send(const std::string & m) { ch.send(m); }
    // пока ffmpeg раскрывает файл, разбудить карту: веса, буфера на n отсчётов и шум по 60 с, чтобы поднялись частоты, — до конца
    // раскрытия, но не дольше 0.4 с. Занято или считали только что — не нужно: веса живут дольше частот, те падают через секунду-другую
    void wake(size_t n, const std::atomic<bool> & done) {
        std::unique_lock<std::mutex> g(mx, std::try_to_lock);
        if (!g || (s.e.wbase && now_ms() - used < 500)) return;
        due = 0;
        // не вышло — настоящий счёт разберётся сам
        try {
            s.model();
            s.reserve(n);
            const uint64_t t = now_ms();
            do noise(60);
            while (!done && now_ms() - t < 400);
        } catch (const std::exception &) {
            s.release();
            return;
        }
        later();
    }
    // все ядра и страницы видеопамяти — до первого файла: 4 минуты шума, весь звук считается речью; остальным моделям пула — по 20 с, чтобы
    // их веса уже лежали в видеопамяти
    void warm() {
        noise(240);
        for (int k = 1; k < (int)s.pool.m.size(); ++k) {
            s.pool.use(s.e, k);
            s.e.lang = 0;
            noise(20);
        }
        s.home();
    }
    void noise(int sec) {
        std::vector<short> x((size_t)16000 * sec);
        uint32_t r = 1;
        for (auto & v : x) {
            r = r * 1664525u + 1013904223u;
            v = (short)((int)(r >> 20) - 2048);
        }
        Wav w;
        w.n = x.size();
        w.x = x.data();
        Opts q = o;
        q.all = true;
        q.times = false;
        Stat t;
        s.run(w, q, t);
    }
    // присланный по сети «звук», который на деле список ссылок (HLS, ffconcat, DASH, SDP): ffmpeg пошёл бы по ним и отдал клиенту
    // файлы этой машины. Настоящие звук и видео так не начинаются (AMR начинается с «#!AMR» и проходит)
    static bool playlist(const char * p, size_t n) {
        if (n >= 3 && !memcmp(p, "\xEF\xBB\xBF", 3)) p += 3, n -= 3;
        while (n && (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n')) ++p, --n;
        for (const char * s : {"#EXTM3U", "ffconcat", "<", "v=0"}) {
            const size_t k = strlen(s);
            if (n >= k && !memcmp(p, s, k)) return true;
        }
        return false;
    }
    // запрос по HTTP: звук из памяти, большой — отображением временного файла; не wav 16 кГц — через временный файл и ffmpeg ещё до очереди
    // к GPU. lang — код языка пула, пусто — определить
    // fwd — язык не из пула можно отдать прежнему серверу
    // grp — номер модели пула, если клиент выбрал группу языков (язык — внутри неё), иначе -1
    Heard hear(const Sound & f, const std::string & lang, int off, int dur, bool fwd, int grp = -1) {
        const auto t0 = Session::clk::now();
        Wav w;
        Media md;
        Heard r;
        static std::atomic<int> no{0};
        MapFile big;
        if (!f.path.empty() && !big.open(f.path.c_str())) throw Err(TR("cannot open the temporary file", "не открыть временный файл"));
        if (!(big.p ? mem_wav(big.p, big.n, w) : mem_wav(f.d.data(), f.d.size(), w))) {
            if (big.p ? playlist((const char *)big.p, big.n) : playlist(f.d.data(), f.d.size()))
                throw BadAudio(TR("a playlist is not accepted, send the audio itself", "список воспроизведения не принимается, нужен сам звук"));
            big.close();
            const std::string & d = f.d;
            std::string src = f.path;
            // временный файл: путь в кодировке системы (для fopen/remove) и он же в UTF-8 (для ffmpeg)
            char b[1100];
#ifdef _WIN32
            char t[MAX_PATH];
            GetTempPathA(MAX_PATH, t);
            const std::string dir = t;
#else
            const char * td = getenv("TMPDIR");
            const std::string dir = std::string(td && *td ? td : "/tmp") + "/";
#endif
            snprintf(b, sizeof b, "%stachyscribe-%lu-%d.bin", dir.c_str(), self_pid(), no++);
            struct Del {
                const char * p;
                ~Del() {
                    if (p) remove(p);
                }
            } del{src.empty() ? b : nullptr};
            if (src.empty()) {
                src = arg8(b);
                FILE * f = fopen(b, "wb");
                if (!f) throw Err(TR("cannot write the temporary file", "не записать временный файл"));
                const bool bad = fwrite(d.data(), 1, d.size(), f) != d.size();
                if (fclose(f) || bad) throw Err(TR("cannot finish writing the temporary file", "не дописать временный файл"));
            }
            try {
                md.open(src.c_str());
                std::atomic<bool> done{false};
                std::thread k;
                const size_t n0 = md.n;
                if (keep != 0) k = std::thread([this, n0, &done] { wake(n0, done); });
                struct Join {
                    std::thread & t;
                    std::atomic<bool> & d;
                    ~Join() {
                        d = true;
                        if (t.joinable()) t.join();
                    }
                } j{k, done};
                md.longer();
            } catch (const std::exception & x) { throw BadAudio(x.what()); }
            w.x = md.x;
            w.n = md.n;
        }
        r.sec = w.n / 16000.0;
        const size_t a = std::min(w.n, (size_t)std::max(0, off) / 40 * 640);
        w.x += a;
        w.n -= a;
        if (dur > 0) w.n = std::min(w.n, (size_t)dur * 16);
        for (int tr = 0;; ++tr) {
            try {
                std::lock_guard<std::mutex> g(mx);
                const auto t1 = Session::clk::now();
                due = 0;
                struct Fin {
                    Server & v;
                    ~Fin() {
                        v.s.e.conf = false;
                        v.s.only = -1;
                        v.s.home();
                        v.later();
                    }
                } fin{*this};
                Stat t;
                std::vector<std::vector<int>> tk;
                r.p.clear();
                if (lang.empty()) {
                    s.only = grp;
                    if (!auto_lang(w, r, tk, t, fwd)) break;
                } else {
                    s.pick(s.pool.find(lang));
                    r.p.push_back({lang, 1.f});
                    tk = s.run(w, o, t);
                }
                r.lang = s.e.code[s.e.lang];
                r.w = timed(tk, s.p_sl(), s.vf, s.e.pieces, s.spell(), s.e.conf ? &s.e.tlp : nullptr);
                if (s.e.conf) {  // auto: неуверенные места проверить на другой язык пула
                    // окна файла согласны — вставки редки, мест немного
                    s.e.conf = false;
                    Cascade c;
                    c.max_spans = s.lid_agree < 1 ? 48 : 12;
                    cascade(s, w, o, r.w, r.lang, c);
                    printf(TR("[tachyscribe] cascade: %d places, %d re-transcribed (%.1f s%s%s), %.1f ms, of which places and tinylid %.1f\n", "[tachyscribe] каскад: мест %d, пересчитано %d (%.1f с%s%s), %.1f мс, из них места и tinylid %.1f\n"),
                           c.spans, c.moved, c.sec, c.langs.empty() ? "" : ": ", c.langs.c_str(), c.ms, c.lid);
                }
                r.run = Session::ms(t1);
                break;
            } catch (const std::exception & x) {
                if (tr >= 20 || !strstr(x.what(), TR("video memory", "видеопамяти"))) throw;
                printf(TR("[tachyscribe] video memory is taken by other programs, waiting\n", "[tachyscribe] видеопамять занята другими программами, жду\n"));
                fflush(stdout);
            }
            sleep_ms(500);
        }
        for (auto & q : r.w) {
            q.a += (int)(a / 640);
            q.b += (int)(a / 640);
        }
        r.ms = Session::ms(t0);
        return r;
    }
    // язык не задан: tinylid по окнам файла выбирает язык пула. Звучит язык не из пула и есть прежний сервер — false: счёта нет, r.foreign
    // — что звучит.
    // ru / uk почти поровну — решает разбор первых 60 с обеими (Session::detect). Без tinylid — как раньше: ru / uk / en по первым 60 с
    bool auto_lang(Wav & w, Heard & r, std::vector<std::vector<int>> & tk, Stat & t, bool fwd) {
        if (s.lid.ok) {
            const auto g = s.guess(w);
            printf(TR("[tachyscribe] language: %d windows, %s%s, %.1f ms\n", "[tachyscribe] язык: окон %d, %s%s, %.1f мс\n"), g.wins, g.best.c_str(), g.foreign ? TR(" (not in the pool)", " (не из пула)") : "",
                   s.lid_ms);
            if (g.foreign && fwd && s.only < 0) {  // группу клиент выбрал сам — считаем ею
                r.foreign = g.best;
                return false;
            }
            if (g.li >= 0) {
                // каскад — если в пуле есть языки другой модели
                s.pick(g.li);
                r.p = g.p;
                s.e.conf = s.only < 0 && (s.pool.langs.size() > (size_t)s.e.nl || s.pool.m.size() > 1);
                const bool ru_uk = g.p.size() > 1 &&
                                   ((g.p[0].first == "ru" && g.p[1].first == "uk") || (g.p[0].first == "uk" && g.p[1].first == "ru")) &&
                                   g.p[0].second - g.p[1].second < .5f && s.pool.langs[s.pool.find("uk")].k == s.pool.cur;
                if (ru_uk) {  // готовый ответ detect — без каскада: log p токенов там от другого прохода
                    s.pick(s.pool.find("ru"));
                    float pr[Engine::NL] = {};
                    s.detect(w, o, pr, tk, t);
                    if (!tk.empty()) s.e.conf = false;
                    r.p.clear();
                    for (int k = 0; k < s.e.nl; ++k)
                        if (pr[k] > 0) r.p.push_back({s.e.code[k], pr[k]});
                }
                if (tk.empty()) tk = s.run(w, o, t);
                return true;
            }
        }
        int ru = s.pool.find("ru");
        if (s.only >= 0 && ru >= 0 && s.pool.langs[ru].k != s.only) ru = -1;  // в выбранной группе русского нет
        if (ru < 0) {
            if (s.only >= 0) {  // группа без определителя: первый язык её модели
                for (int i = 0; i < (int)s.pool.langs.size(); ++i)
                    if (s.pool.langs[i].k == s.only) {
                        s.pick(i);
                        break;
                    }
            } else {
                s.home();
            }
            r.p.push_back({s.e.code[s.e.lang], 1.f});
            tk = s.run(w, o, t);
            return true;
        }
        s.pick(ru);
        float pr[Engine::NL] = {};
        s.detect(w, o, pr, tk, t);
        if (tk.empty()) tk = s.run(w, o, t);
        for (int k = 0; k < s.e.nl; ++k)
            if (pr[k] > 0) r.p.push_back({s.e.code[k], pr[k]});
        return true;
    }
    Http http;
    int loop(double hours) {
        if (!ch.listen(ipc_name())) {
            fprintf(stderr, TR("[tachyscribe] the channel is busy: a server is already running\n", "[tachyscribe] канал занят: сервер уже запущен\n"));
            return 3;
        }
        http.hear = [this](const Sound & d, const std::string & l, int off, int dur, bool fwd, int grp) {
            return hear(d, l, off, dur, fwd, grp);
        };
        for (auto & l : s.pool.langs) http.langs.push_back(l.code);
        // группы = модели пула; имя — коды её языков через «-» (en-ru-uk), им клиент и выбирает группу в поле language
        http.groups.assign(s.pool.m.size(), {});
        for (auto & l : s.pool.langs) {
            auto & g = http.groups[l.k];
            g.first += (g.first.empty() ? "" : "-") + l.code;
            g.second.push_back(l.code);
        }
        http.mixed = s.pool.m.size() > 1 && s.lid.ok;
        if (http.port && !http.start()) {
            fprintf(stderr, TR("[tachyscribe] port %d is busy\n", "[tachyscribe] порт %d занят\n"), http.port);
            return 3;
        }
        free_log();
        if (keep < 0) s.reserve((size_t)(hours * 3600 * 16000));
        // не хватило видеопамяти при входе в систему — не повод не работать
        try {
            warm();
        } catch (const std::exception & x) {
            printf(TR("[tachyscribe] warm-up failed: %s\n", "[tachyscribe] прогрев не удался: %s\n"), x.what());
            s.release();
        }
        if (keep > 0) std::thread([this] { janitor(); }).detach();
        later();
        if (keep < 0)
            printf(TR("[tachyscribe] server ready: holds %.0f MB of video memory, buffers for %.1f h of audio\n", "[tachyscribe] сервер готов: держит %.0f МБ видеопамяти, буферы на %.1f ч звука\n"), s.e.vram / 1e6, hours);
        else
            printf(TR("[tachyscribe] server ready: video memory is taken per file and released %.1f s after it\n", "[tachyscribe] сервер готов: видеопамять берётся под файл и отдаётся через %.1f с после него\n"), keep);
        if (http.port) {
            http.ready = true;
            printf(TR("[tachyscribe] HTTP on %s:%d\n", "[tachyscribe] HTTP на %s:%d, как у whisper-server\n"), http.host.c_str(), http.port);
        }
        fflush(stdout);
        for (bool on = true; on; ch.drop()) {
            if (!ch.accept()) continue;
            std::string m;
            if (!recv(m)) continue;
            if (m == "P") {
                send(TR("OK the server is running", "OK сервер работает"));
                continue;
            }
            if (m == "S") {
                on = false;
                send(TR("OK server stopped", "OK сервер остановлен"));
                continue;
            }
            const size_t a = m.find('\n'), b = a == std::string::npos ? a : m.find('\n', a + 1);
            if (b == std::string::npos || m.compare(0, a, "R")) {
                send(TR("ERR unknown request", "ERR непонятный запрос"));
                continue;
            }
            const std::string wav = m.substr(a + 1, b - a - 1);
            std::vector<std::string> out;
            for (size_t q = b + 1, c; q <= m.size(); q = c + 1) {
                c = std::min(m.size(), m.find('\n', q));
                if (c > q) out.push_back(m.substr(q, c - q));
            }
            char z[512];
            std::string r;
            Stat t;
            {
                std::lock_guard<std::mutex> g(mx);
                due = 0;
                try {
                    s.run_file(wav.c_str(), out, o, t);
                    snprintf(z, sizeof z,
                             TR("OK audio %.0f s, slices %zu, tokens %zu | ms: preparation %.0f, VAD + encoder %.0f, decoder %.0f, total on the server %.0f", "OK звук %.0f с, кусков %zu, токенов %zu | мс: подготовка %.0f, VAD + энкодер %.0f, декодер %.0f, всего на "
                             "сервере %.0f"),
                             t.sec, t.slices, t.tokens, t.prep, t.calc, t.dec, t.total);
                    r = z;
                } catch (const std::exception & x) { r = std::string("ERR ") + x.what(); }
                send(r);
                s.close();
                later();
            }
            printf("[tachyscribe] %s\n", r.c_str());
            for (auto & q : s.e.pt) printf(TR("  %-28s %7.1f ms\n", "  %-28s %7.1f мс\n"), q.first.c_str(), q.second);
            fflush(stdout);
        }
        return 0;
    }
};
