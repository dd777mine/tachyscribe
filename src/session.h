// [tachyscribe] Распознавание одного файла, сколько угодно раз подряд: буферы, закреплённая память и потоки живут между файлами.
// Ошибки файла и запроса — исключения Err (сервер отвечает и живёт дальше); ошибки CUDA завершают процесс.
#pragma once
#include "batch.h"
#include "upload.h"
#include "words.h"
#include "lang.h"
#include "pool.h"
#include "lid.h"
#include <chrono>
#include <future>
#include <thread>

// all — считать весь звук речью (прогрев)
struct Opts {
    double slice = 30, pause = 0.8;
    int limit = 1 << 30;
    bool times = false, all = false;
    const char *vff = nullptr, *vfo = nullptr;
};
struct Stat {
    double sec = 0, fed = 0, prep = 0, calc = 0, plan = 0, dec = 0, total = 0;
    size_t slices = 0, batches = 0, tokens = 0;
    int rows = 0;
};

// откуда берётся звук: wav 16 кГц — отображение файла, остальное — ffmpeg в фоне
struct Source {
    MapFile m;
    Media md;
    Wav w;
    std::future<void> f;
    std::thread opener;  // открывает сжатый файл и живёт, пока идёт первый ffmpeg (Media::hold)
    Source() = default;
    ~Source() {
        if (!opener.joinable()) return;
        md.abort();
        opener.join();
    }
    void open(const std::string & p) {
        if (open_wav(p.c_str(), w)) {
            if (!m.open(p.c_str())) throw Err(TR("cannot open ", "не открыть ") + p);
            w.x = (const short *)(m.p + w.off);
            m.warm(4);
        } else {
            std::promise<void> opened;
            f = opened.get_future();
            opener = std::thread([this, p, opened = std::move(opened)]() mutable {
                try {
                    md.open(p);
                } catch (...) {
                    opened.set_exception(std::current_exception());
                    return;
                }
                opened.set_value();
                md.hold();
            });
        }
    }
    Wav & get() {
        if (f.valid()) {
            f.get();
            w.x = md.x;
            w.n = md.n;
            w.md = &md;
        }
        return w;
    }
};

struct Session {
    using clk = std::chrono::steady_clock;
    // cn, ce — на сколько отсчётов и строк 25 Гц хватает буферов
    Engine & e;
    const int cap;
    std::unique_ptr<Source> m;
    std::vector<uint8_t> vf;
    Uploader up;
    Plan p;
    short * pcm = nullptr;
    cudaEvent_t ev[2]{};
    size_t cn = 0, ce = 0;
    const char * onnx;
    Pool pool;
    Session(Engine & e_, int cap_, const char * t, const char * o) : e(e_), cap(cap_), onnx(o) { pool.add(e, t); }
    static double ms(clk::time_point a) { return std::chrono::duration<double, std::milli>(clk::now() - a).count(); }
    double kx = 1.35;
    // строк 50 Гц сверху: звук + хвосты 0.8 с и выравнивание кусков до 64 строк
    size_t rows_est(size_t n) const { return (size_t)(n / 320 * kx) + 4096; }

    // буферы под звук в n отсчётов: есть — взять прежние, мало — выделить заново
    void reserve(size_t n) {
        if (cn && n <= cn) return;
        if (!ev[0]) {
            CK(cudaEventCreate(&ev[0]));
            CK(cudaEventCreate(&ev[1]));
        }
        drop();
        try {
            const size_t est = rows_est(n), W = n / 512;
            cn = std::max<size_t>(n, 1);
            ce = est / 2 + 4096;
            pcm = e.gpu<short>(n + 640, false);  // без обнуления: оно асинхронно и затёрло бы звук, который льют другие потоки
            CK(cudaHostAlloc(&e.vp, (W + 1) * 4, 0));
            e.vpd = e.gpu<float>(W + 1);
            e.alloc((int)std::min((size_t)cap, est / 512 * 512 + 512), (int)ce);
            p.init(cap, est * 16 + (1 << 20));
        } catch (...) {
            drop();
            throw;
        }
    }
    void drop() {
        if (!cn) return;
        CK(cudaDeviceSynchronize());
        e.drop();
        if (e.vp) CK(cudaFreeHost(e.vp));
        e.vp = nullptr;
        p.free();
        cn = ce = 0;
    }
    // отдать всё: буферы и веса всех моделей; контекст CUDA и ядра остаются
    void release() {
        drop();
        const int c = pool.cur;
        for (int k = 0; k < (int)pool.m.size(); ++k) {
            pool.use(e, k);
            e.unload();
        }
        pool.use(e, c);
        lid.release();
    }
    void model() {
        if (!e.wbase) e.load(pool.tzf(), onnx);
    }
    // ещё модели в пул; загружаются сразу (кэш весов собирается при первом запуске), в движке остаётся первая
    void more_models(const std::vector<std::string> & tzf) {
        for (auto & t : tzf) pool.add(e, t);
        for (int k = 1; k < (int)pool.m.size(); ++k) {
            pool.use(e, k);
            model();
        }
        pool.use(e, 0);
        pool.index(e);
    }
    // язык пула li: его модель — в движок, его номер в модели — в e.lang
    void pick(int li) {
        const auto & l = pool.langs[li];
        pool.use(e, l.k);
        model();
        e.lang = l.j;
    }
    int lang_index() const {
        for (int i = 0; i < (int)pool.langs.size(); ++i)
            if (pool.langs[i].k == pool.cur && pool.langs[i].j == e.lang) return i;
        return -1;
    }
    // после запроса: первая модель, русский, если он в ней есть
    void home() {
        pool.use(e, 0);
        e.lang = 0;
        for (int j = 0; j < e.nl; ++j)
            if (!strcmp(e.code[j], "ru")) e.lang = j;
    }
    Spell spell() const {
        Spell s;
        s.eou = e.eou;
        s.qa = e.quo[e.lang][0];
        s.qb = e.quo[e.lang][1];
        return s;
    }

    // определитель языка (tinylid). Язык файла: до 6 окон по 6.4 с из первых 10 минут — из громкой половины, равномерно по времени
    // всё время и из него — выбор окон на процессоре; доля окон за язык файла
    Lid lid;
    double lid_ms = 0, lid_scan = 0;
    float lid_agree = 1;
    // agree — доля окон за выбранный язык: меньше 1 — файл, похоже, смешанный
    struct Guess {
        int li = -1;
        bool foreign = false;
        std::string best;
        std::vector<std::pair<std::string, float>> p;
        int wins = 0;
        float agree = 1;
    };
    // only — запрос выбрал группу (одну модель пула): язык ищется только среди её языков, каскада на другие модели нет; -1 — весь пул
    int only = -1;
    std::vector<int> pool_ok() const {
        std::vector<int> ok(lid.nl, 0);
        for (int i = 0; i < lid.nl; ++i) {
            const int p = pool.find(lid.langs[i]);
            ok[i] = p >= 0 && (only < 0 || pool.langs[p].k == only);
        }
        return ok;
    }
    // вероятности окон -> язык пула; foreign — звучит язык, которого в пуле нет и нет близкого к нему
    Guess decide(const std::vector<float> & pr, int W) const {
        Guess g;
        g.wins = W;
        if (!W) return g;
        const int nl = lid.nl;
        const auto ok = pool_ok();
        std::vector<float> avg(nl, 0.f), rp(nl, 0.f);
        for (int w = 0; w < W; ++w) {
            const float * p = &pr[(size_t)w * nl];
            const auto r = lid.restrict(p, ok);
            for (int i = 0; i < nl; ++i) {
                avg[i] += p[i] / W;
                rp[i] += r[i] / W;
            }
        }
        int b = 0;
        for (int i = 1; i < nl; ++i)
            if (avg[i] > avg[b]) b = i;
        bool sis = false;
        for (int j : lid.sis[b]) sis = sis || ok[j];
        g.best = lid.langs[b];
        g.foreign = !ok[b] && !sis && avg[b] > 0.5f;
        int q = -1;
        for (int i = 0; i < nl; ++i)
            if (ok[i] && (q < 0 || rp[i] > rp[q])) q = i;
        g.agree = 0;
        for (int w = 0; w < W; ++w) {
            const auto r = lid.restrict(&pr[(size_t)w * nl], ok);
            int t = 0;
            for (int i = 1; i < nl; ++i)
                if (r[i] > r[t]) t = i;
            if (t == q) g.agree += 1.f / W;
        }
        if (q >= 0) g.li = pool.find(lid.langs[q]);
        std::vector<int> ord;
        for (int i = 0; i < nl; ++i)
            if (ok[i] && rp[i] > .005f) ord.push_back(i);
        std::sort(ord.begin(), ord.end(), [&](int x, int y) { return rp[x] > rp[y]; });
        for (int i : ord) g.p.push_back({lid.langs[i], rp[i]});
        return g;
    }
    Guess guess(const Wav & w) {
        const auto t0 = clk::now();
        const size_t lim = std::min(w.n, (size_t)600 * 16000), L = Lid::L;
        if (w.md) w.md->wait(lim);
        std::vector<std::pair<double, size_t>> c;  // (громкость, начало окна)
        for (size_t a = 0; a + L <= lim || (a == 0 && lim); a += L) {
            double s = 0;
            const size_t e2 = std::min(a + L, lim);
            for (size_t i = a; i < e2; i += 4) s += (double)w.x[i] * w.x[i];
            c.push_back({s / ((e2 - a) / 4 + 1), a});
            if (a + L > lim) break;
        }
        std::vector<std::pair<double, size_t>> top = c;
        std::sort(top.begin(), top.end(), [](auto & x, auto & y) { return x.first > y.first; });
        top.resize((top.size() + 1) / 2);
        std::sort(top.begin(), top.end(), [](auto & x, auto & y) { return x.second < y.second; });
        const int W = (int)std::min<size_t>(6, top.size());
        std::vector<short> a((size_t)W * L, 0);
        std::vector<int> n(W);
        for (int k = 0; k < W; ++k) {
            const size_t s = top[(size_t)k * top.size() / W].second;
            n[k] = (int)std::min(L, w.n - s);
            memcpy(&a[(size_t)k * L], w.x + s, (size_t)n[k] * 2);
        }
        lid_scan = ms(t0);
        Guess g = decide(lid.predict(a, n), W);
        lid_ms = ms(t0);
        lid_agree = g.agree;
        return g;
    }

    // звук уже в памяти; возвращает номера токенов по кускам
    std::vector<std::vector<int>> run(Wav & w, const Opts & o, Stat & s) {
        auto r = once(w, o, s);
        if (!w.md) return r;
        if (w.md->longer()) {
            printf(TR("[tachyscribe] the file is longer than its header says: processing it again as a whole\n", "[tachyscribe] файл длиннее, чем сказано в его заголовке: считается заново целиком\n"));
            w.x = w.md->x;
            w.n = w.md->n;
            r = once(w, o, s);
        }
        w.n = w.md->n;
        s.sec = w.n / 16000.0;
        return r;
    }
    std::vector<std::vector<int>> once(const Wav & w, const Opts & o, Stat & s) {
        try {
            return pass(w, o, s);
        } catch (const Small &) {}
        kx = 2.6;
        drop();
        printf(TR("[tachyscribe] many short slices: buffers enlarged, processing the file again\n", "[tachyscribe] много коротких кусков: буферы увеличены, файл считается заново\n"));
        // редкая речь: каждый кусок добавляет до 1.2 с тишины и выравнивания
        try {
            auto r = pass(w, o, s);
            kx = 1.35;
            return r;
        } catch (...) {
            kx = 1.35;
            throw;
        }
    }
    std::vector<std::vector<int>> pass(const Wav & w, const Opts & o, Stat & s) {
        const auto t0 = clk::now();
        model();
        reserve(w.n);
        e.reset();
        p.reset();
        s.sec = w.n / 16000.0;
        // в первый раз сначала веса, потом звук по порядку
        CK(cudaMemsetAsync(pcm + w.n, 0, 1280));
        if (e.wn) {
            up.add(e.wsrc, e.wdst, e.wn);
            e.wn = 0;
        }
        const size_t j0 = up.add(w.x, pcm, w.n * 2, w.md);
        up.start();
        s.prep = ms(t0);
        try {
            auto r = flow(w, o, s, j0);
            s.total = ms(t0);
            return r;
        } catch (const Small &) {
            up.join();
            CK(cudaDeviceSynchronize());
            throw;
        } catch (...) {
            if (w.md) w.md->abort();
            up.join();
            CK(cudaDeviceSynchronize());
            throw;
        }
    }

    void run_file(const char * wav, const std::vector<std::string> & out, const Opts & o, Stat & s) {
        const auto t0 = clk::now();
        m.reset(new Source);
        m->open(wav);
        Wav & w = m->get();
        const auto tk = run(w, o, s);
        write(out, tk, s);
        s.total = ms(t0);
    }

    // какой язык звучит: первые 60 с (нет речи — больше) проходят русским и украинским. Украинский — только если он убедительно лучше
    // (сумма log p выше на 2 и больше):
    // на коротком отрывке разница тонет в шуме, а русский вероятнее. Английский узнаётся по тексту: русский режим пишет английскую речь
    // латиницей. p — вероятности языков
    struct Pass {
        std::vector<std::vector<int>> tk;
        std::vector<uint8_t> vf;
        std::vector<std::pair<int, int>> sl;
        double lp = 0;
        size_t n = 0;
    };
    Pass hyp(const Wav & h, const Opts & o, Stat & s, int k) {
        e.lang = k;
        e.score = true;
        Pass r;
        try {
            r.tk = once(h, o, s);
        } catch (...) {
            e.score = false;
            throw;
        }
        e.score = false;
        r.vf = vf;
        r.sl = p.sl;
        r.lp = e.lp;
        for (auto & q : r.tk) r.n += q.size();
        return r;
    }
    // если весь звук уже разобран (не длиннее 60 с), в tk — готовый ответ
    int detect(const Wav & w, const Opts & o, float pr[Engine::NL], std::vector<std::vector<int>> & tk, Stat & s) {
        size_t n = std::min<size_t>(w.n, 60 * 16000);
        Wav h;
        h.x = w.x;
        h.n = n;
        Pass b = hyp(h, o, s, 1);
        while (!b.n && n < w.n) {
            n = std::min(w.n, n * 8);
            h.n = n;
            b = hyp(h, o, s, 1);
        }
        int lang = 1;
        pr[0] = pr[2] = 0;
        pr[1] = 1;
        if (b.n) {
            Pass u = hyp(h, o, s, 2);
            const double d = uk_edge(b.lp, b.n, u.lp, u.n);
            pr[2] = (float)(1 / (1 + exp(-d)));
            pr[1] = 1 - pr[2];
            if (d > 0) {
                lang = 2;
                b = std::move(u);
            }
            if (const double l = latin(b.tk, e.pieces, e.eou); l > .6) {
                lang = 0;
                pr[0] = (float)l;
                pr[1] *= 1 - pr[0];
                pr[2] *= 1 - pr[0];
                b = hyp(h, o, s, 0);
            }
        }
        e.lang = lang;
        if (n == w.n) {
            tk = std::move(b.tk);
            vf = std::move(b.vf);
            p.sl = std::move(b.sl);
        }
        return lang;
    }

    // снять отображение файла или буфер звука: ~60 мс на 400 МБ, поэтому после ответа и в фоне
    void close() {
        std::thread([q = std::move(m)] {}).detach();
    }

    // вид файла — по расширению: .srt, .vtt, .json — с тайм-кодами, иначе текст, строка на кусок
    void write(const std::vector<std::string> & out, const std::vector<std::vector<int>> & tk, Stat & s) {
        std::vector<Word> w;
        bool have = false;
        for (auto & p : out) {
            std::string x = p.substr(std::min(p.size(), p.find_last_of("./\\") == std::string::npos ? p.size() : p.find_last_of("./\\")));
            for (char & c : x) c = (char)tolower((uint8_t)c);
            if (x != ".srt" && x != ".vtt" && x != ".json") {
                write(p.c_str(), tk, s);
                continue;
            }
            if (!have) {
                w = timed(tk, p_sl(), vf, e.pieces, spell());
                have = true;
            }
            const std::string t = x == ".json" ? json(w, s.sec, e.code[e.lang]) : srt(w, x == ".vtt");
            FILE * f = fopen8(p.c_str(), L"wb");
            if (!f) throw Err(TR("cannot write ", "не записать ") + p);
            const bool bad = fwrite(t.data(), 1, t.size(), f) != t.size();
            if (fclose(f) || bad) throw Err(TR("cannot finish writing ", "не дописать ") + p);
        }
        s.tokens = 0;
        for (auto & q : tk) s.tokens += q.size();
    }
    const std::vector<std::pair<int, int>> & p_sl() const { return p.sl; }
    void write(const char * out, const std::vector<std::vector<int>> & tk, Stat & s) {
        FILE * f = fopen8(out, L"wb");
        if (!f) throw Err(std::string(TR("cannot write ", "не записать ")) + out);
        s.tokens = 0;
        for (auto & q : tk) {
            std::string t;
            for (int i : q)
                if ((i & 0xffff) != e.eou) t += e.pieces[i & 0xffff];
            quotes(t, spell());
            s.tokens += q.size();
            for (size_t k; (k = t.find("\xE2\x96\x81")) != std::string::npos;) t.replace(k, 3, " ");
            if (!t.empty() && t[0] == ' ') t.erase(0, 1);
            fprintf(f, "%s\n", t.c_str());
        }
        const bool bad = ferror(f);
        if (fclose(f) || bad) throw Err(std::string(TR("cannot finish writing ", "не дописать ")) + out);
    }

private:
    // Конвейер: VAD идёт кусками чуть больше пачки, как только пришёл звук; в очереди GPU всегда есть работа, пока CPU строит следующий
    // план
    std::vector<std::vector<int>> flow(const Wav & w, const Opts & o, Stat & s, size_t j0) {
        auto t1 = e.last = clk::now();
        const int W = (int)(w.n / 512);
        const size_t nf = (w.n + 639) / 640;
        vf.clear();
        vf.reserve(nf);
        auto ready = [&](size_t n) {
            if (w.md) w.md->wait(std::min(w.n, n + Uploader::CH / 2));
            up.wait(j0 + (n * 2 + up.CH - 1) / up.CH);
        };
        std::vector<std::pair<std::string, double>> tl;
        auto mk = [&](const char * n, size_t k) {
            if (o.times) tl.push_back({n + std::string(" ") + std::to_string(k), ms(t1)});
        };
        int pos = 0;
        size_t sent = 0;
        const int mx = (int)(o.slice * 25);
        bool fin = false;
        auto more = [&](bool last) {
            if (o.all) std::fill(vf.begin(), vf.end(), (uint8_t)1);
            slices(vf, (int)vf.size(), last, w, mx, std::max(1, (int)(o.pause * 25 + .5)), pos, p.sl);
            if ((int)p.sl.size() >= o.limit) {
                p.sl.resize(o.limit);
                last = true;
            }
            p.build(vf, last);
            if ((size_t)p.ep > ce) throw Small(TR("the row estimate is too small for this audio", "оценка числа строк мала для этого звука"));
            fin = last;
        };
        auto push = [&] {
            if (sent < p.b.size()) {
                mk("batch", sent);
                e.encode(pcm, p.b[sent++]);
                cudaStreamQuery(0);
            }
        };
        if (o.vff) {
            FILE * f = fopen(o.vff, "rb");
            if (!f) throw Err(std::string(TR("cannot open ", "не открыть ")) + o.vff);
            for (int c; (c = fgetc(f)) != EOF;)
                if (c == '0' || c == '1') vf.push_back(c == '1');
            fclose(f);
            ready(w.n);
            more(true);
        } else if (W) {
            const int Wp = (int)(cap / 50 * 1.25 * 16000 / 512);
            int wq = 0, nv = 0, ng = 0, we[2];
            auto wend = [&] {
                return W - wq < Wp * 3 / 2 ? W : wq + Wp;
            };
            auto vad = [&] {
                const int w1 = wend();
                e.vad_run(pcm, w.n, wq, w1, ready);
                CK(cudaEventRecord(ev[nv & 1]));
                cudaStreamQuery(0);
                we[nv & 1] = w1;
                mk("VAD in the queue", nv++);
                wq = w1;
            };
            vad();
            while (ng < nv && !fin) {
                const int w1 = we[ng & 1];
                CK(cudaEventSynchronize(ev[ng & 1]));
                mk("flags", ng);
                e.vad_flags(w1, w1 == W ? nf : (size_t)w1 * 512 / 640, vf);
                more(w1 == W);
                ++ng;
                push();
                while (wq < W && nv - ng < 2 && !fin &&
                       (nv == ng || up.have(j0 + (std::min(w.n, (size_t)(wend() + 128) * 512) * 2 + up.CH - 1) / up.CH)))
                    vad();
            }
        }
        s.plan = ms(t1);
        while (sent < p.b.size()) push();
        if (o.vfo)
            if (FILE * f = fopen(o.vfo, "wb")) {
                for (uint8_t v : vf) fputc('0' + v, f);
                fclose(f);
            }
        CK(cudaDeviceSynchronize());
        s.calc = ms(t1);
        up.join();
        t1 = clk::now();
        auto tk = e.decode(p.spans);
        s.dec = ms(t1);
        for (auto & q : tl) printf(TR("   %-24s %.0f ms\n", "   %-24s %.0f мс\n"), q.first.c_str(), q.second);
        s.slices = p.sl.size();
        s.fed = p.frames / 50;
        s.batches = p.b.size();
        s.rows = p.rows;
        return tk;
    }
};
