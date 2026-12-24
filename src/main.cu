// [tachyscribe] Точка входа tachyscribe: разбор ключей, проверка видеокарты, загрузка моделей, затем один файл или сервер.
// Ключи и примеры — src/version.h (USAGE, он же --help).
#include "engine.h"
#include "load.cuh"
#include "encode.cuh"
#include "session.h"
#include "server.h"
#include "version.h"
#ifdef _WIN32
#include <process.h>
#else
#include <unistd.h>
#endif

// есть ли подходящая видеокарта: ядра на int4-MMA (mma.m8n8k32.s4) — Turing и новее; false — сообщение уже напечатано
static bool gpu_ok() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) {
        fprintf(stderr, TR("[tachyscribe] no NVIDIA GPU with CUDA found (or the driver is too old: CUDA 12.x is required)\n", "[tachyscribe] нет видеокарты NVIDIA с CUDA (или драйвер слишком старый: нужен для CUDA 12.x)\n"));
        return false;
    }
    cudaDeviceProp p{};
    CK(cudaGetDeviceProperties(&p, 0));
    const int cc = p.major * 10 + p.minor;
#ifdef TA_HIP
    // Vega: свои ядра (src/hip), проверки поколения NVIDIA не нужны
    fprintf(stderr, TR("[tachyscribe] %s (%s): Vega (HIP) path\n", "[tachyscribe] %s (%s): путь Vega (HIP)\n"), p.name, p.gcnArchName);
    (void)cc;
    return true;
#endif
    if (cc < 75) {
        fprintf(stderr, TR("[tachyscribe] %s (compute %d.%d) is not supported: NVIDIA Turing or newer is required (RTX 20xx, GTX 16xx, T4, ...)\n", "[tachyscribe] %s (compute %d.%d) не подходит: нужна NVIDIA Turing или новее (RTX 20xx, GTX 16xx, T4 и т. д.)\n"),
                p.name, p.major, p.minor);
        return false;
    }
    if (cc >= 90)
        fprintf(stderr, TR("[tachyscribe] %s (compute %d.%d): int4 MMA is untested on this GPU, the engine may fail to start\n", "[tachyscribe] %s (compute %d.%d): int4-MMA на этой карте не проверен, движок может не запуститься\n"), p.name,
                p.major, p.minor);
    return true;
}

int main(int argc, char ** argv) {
    const auto t0 = Session::clk::now();
    if (argc > 1 && (!strcmp(argv[1], "--help") || !strcmp(argv[1], "-h"))) {
        fputs(USAGE, stdout);
        return 0;
    }
    if (argc > 1 && !strcmp(argv[1], "--version")) {
#ifdef TA_HIP
        printf("tachyscribe %s (HIP %d.%d, Vega)\n", TA_VERSION, HIP_VERSION_MAJOR, HIP_VERSION_MINOR);
#else
        printf("tachyscribe %s (CUDA %d.%d)\n", TA_VERSION, CUDART_VERSION / 1000, CUDART_VERSION % 1000 / 10);
#endif
        return 0;
    }
    const bool serve = argc > 1 && !strcmp(argv[1], "--serve");
    const int first = serve ? 4 : 5;
    if (argc < first) {
        fputs(USAGE, stderr);
        return 1;
    }
    static Engine e;
    Opts o;
    const std::string wav = serve ? "" : arg8(argv[1]), out0 = serve ? "" : arg8(argv[4]);
    std::vector<std::string> out{out0};
    int cap = 98304;
    double hours = 5, keep = 5;
    std::string hh, ho, web, whost = "127.0.0.1";
    std::string key = getenv("TACHYSCRIBE_API_KEY") ? getenv("TACHYSCRIBE_API_KEY") : "";
    size_t maxup = 0;
    int hp = 0, wp = 8090;
    const char *tzf = argv[2], *onnx = argv[3];
    std::string models, lang, lidp;
    auto pl = [](const char * s) {
        Planes p;
        p.pa = s[0] - '0';
        p.pw = s[1] - '0';
        if (p.pa != p.pw) p.pa = p.pw = 2;
        return p;
    };
    e.enc = pl("11");
    e.fe = pl("11");
    e.dec = pl("22");
    std::vector<std::pair<int, std::string>> gs;  // --a8 / --a4 по порядку
    auto groups = [](const std::string & v, int pa, uint8_t * gp) {  // отметить группы списка; false — что-то не разобрано
        for (size_t b = 0; b <= v.size();) {
            size_t c = v.find(',', b);
            if (c == std::string::npos) c = v.size();
            const std::string t = v.substr(b, c - b);
            b = c + 1;
            bool hit = false;
            for (int g = 0; g < NG; ++g) {
                bool m = t == gname(g) || (t == "fe" && g >= G_C7);
                if (g < G_C7 && t.size() >= 2) {
                    const std::string st = t.substr(0, 1), nd = t.substr(1);
                    m = m || ((st == "*" || st == std::to_string(g / 7)) && (nd == "*" || nd == GNAME[g % 7]));
                }
                if (m) {
                    gp[g] = (uint8_t)pa;
                    hit = true;
                }
            }
            if (!hit) return false;
        }
        return true;
    };
    for (int i = first; i + 1 < argc; i += 2) {
        const std::string k = argv[i];
        const char * v = argv[i + 1];
        if (k == "--planes")
            e.enc = pl(v);
        else if (k == "--fe")
            e.fe = pl(v);
        else if (k == "--dec")
            e.dec = pl(v);
        else if (k == "--prof")
            e.prof = atoi(v);
        else if (k == "--a8" || k == "--a4")
            gs.push_back({k == "--a8" ? 2 : 1, v});
        else if (k == "--slice")
            o.slice = std::min(32., std::max(4., atof(v)));
        else if (k == "--pause")
            o.pause = atof(v);
        else if (k == "--rows")
            cap = atoi(v);
        else if (serve && k == "--hours")
            hours = atof(v);
        else if (serve && k == "--keep")
            keep = atof(v);
        else if (serve && k == "--http") {
            const std::string q = v;
            const size_t c = q.rfind(':');
            hh = c == std::string::npos ? "0.0.0.0" : q.substr(0, c);
            hp = atoi(q.c_str() + (c == std::string::npos ? 0 : c + 1));
        } else if (serve && k == "--api-key")
            key = v;
        else if (serve && k == "--max-upload")
            maxup = (size_t)strtoull(v, nullptr, 10) << 20;
        else if (serve && k == "--http-old")
            ho = v;
        else if (serve && k == "--web")
            web = arg8(v);
        else if (serve && k == "--web-port")
            wp = atoi(v);
        else if (serve && k == "--web-host")
            whost = v;
        else if (k == "--models")
            models = v;
        else if (!serve && k == "--lang")
            lang = v;
        else if (k == "--lid")
            lidp = v;
        else if (!serve && k == "--vf")
            o.vff = v;
        else if (!serve && k == "--vf-out")
            o.vfo = v;
        else if (!serve && k == "--out")
            out.push_back(arg8(v));
        else if (!serve && k == "--times")
            o.times = atoi(v) != 0;
        else if (!serve && k == "--limit")
            o.limit = atoi(v);
        else {
            fprintf(stderr, TR("[tachyscribe] unknown option %s (see: tachyscribe --help)\n", "[tachyscribe] неизвестный ключ %s (справка: tachyscribe --help)\n"), k.c_str());
            return 1;
        }
    }
    if ((argc - first) % 2) {
        fprintf(stderr, TR("[tachyscribe] option %s needs a value (see: tachyscribe --help)\n", "[tachyscribe] у ключа %s нет значения (справка: tachyscribe --help)\n"), argv[argc - 1]);
        return 1;
    }
    for (const char * f : {tzf, onnx})
        if (FILE * h = fopen8(f, L"rb"))
            fclose(h);
        else {
            fprintf(stderr, TR("[tachyscribe] no file %s (models: python scripts/get-models.py)\n", "[tachyscribe] нет файла %s (модели: python scripts/get-models.py)\n"), f);
            return 1;
        }
    if (!gpu_ok()) return 1;
    for (int g = 0; g < NG; ++g) e.gp[g] = (uint8_t)(g < G_C7 ? e.enc.pa : e.fe.pa);
    for (auto & q : gs)
        if (!groups(q.second, q.first, e.gp)) {
            fprintf(stderr, TR("[tachyscribe] unknown group in %s\n", "[tachyscribe] непонятная группа в %s\n"), q.second.c_str());
            return 1;
        }
    int rc = 0;
    try {
        static Source src;
        if (!serve) src.open(wav);
        e.warm(tzf);  // страницы файлов греются, пока создаётся контекст
        auto t1 = Session::clk::now();
        CK(cudaSetDevice(0));
        CK(cudaFree(nullptr));
        const double tc = Session::ms(t1);
        t1 = Session::clk::now();
        e.load(tzf, onnx);
        const double tl = Session::ms(t1);
        static Session s(e, cap, tzf, onnx);
        {  // пул: --models fr-de,pl-cs-sk — имена рядом с первой моделью или пути
            std::vector<std::string> more;
            const std::string t0 = tzf;
            const size_t sl = t0.find_last_of("/\\");
            const std::string dir = sl == std::string::npos ? "" : t0.substr(0, sl + 1);
            for (size_t b = 0; b < models.size();) {
                size_t c = models.find(',', b);
                if (c == std::string::npos) c = models.size();
                std::string n = models.substr(b, c - b);
                b = c + 1;
                if (n.empty()) continue;
                if (n.find_first_of("/\\") == std::string::npos) n = dir + n;
                if (n.size() < 4 || n.compare(n.size() - 4, 4, ".tzf")) n += ".tzf";
                // первая модель (из --serve) и повторы второй раз не грузятся: --models en-ru-uk,fr-de — то же, что --models fr-de
                auto same = [](std::string x, std::string y) {
                    for (auto * s : {&x, &y})
                        for (char & ch : *s) ch = ch == '\\' ? '/' : (char)tolower((uint8_t)ch);
                    return x == y;
                };
                if (same(n, t0) || std::any_of(more.begin(), more.end(), [&](const std::string & m) { return same(n, m); })) continue;
                more.push_back(n);
            }
            t1 = Session::clk::now();
            s.more_models(more);
            s.home();
            std::string ls;
            for (auto & l : s.pool.langs) ls += " " + l.code;
            printf(TR("[tachyscribe] models %zu, languages:%s (%.0f ms)\n", "[tachyscribe] моделей %zu, языки:%s (%.0f мс)\n"), s.pool.m.size(), ls.c_str(), Session::ms(t1));
            // определитель языка: --lid <файл> или tinylid.bin рядом с моделью (или в dl/); --lid - — без него
            // грузится ~0.2 с: одному файлу — только при --lang auto, серверу — всегда (один раз при старте)
            if (lidp != "-" && (serve || lang == "auto")) {
                const std::vector<std::string> tryp = lidp.empty() ? std::vector<std::string>{dir + "tinylid.bin", dir + "dl/tinylid.bin"}
                                                                   : std::vector<std::string>{lidp};
                for (auto & q : tryp)
                    if (FILE * f = fopen8(q.c_str(), L"rb")) {
                        fclose(f);
                        if (!s.lid.load(q.c_str()))
                            printf("[tachyscribe] %s: %s\n", q.c_str(), s.lid.err.c_str());
                        else
                            printf(TR("[tachyscribe] language identifier: %s, %d languages\n", "[tachyscribe] определитель языка: %s, языков %d\n"), q.c_str(), s.lid.nl);
                        break;
                    }
            }
            if (lang == "auto") {  // разовый запуск: язык по окнам файла
                if (!s.lid.ok) {
                    fprintf(stderr, TR("[tachyscribe] --lang auto: no language identifier\n", "[tachyscribe] --lang auto: нет определителя языка\n"));
                    _exit(1);
                }
                const auto g = s.guess(src.get());
                std::string ps;
                char z[48];
                for (auto & q : g.p) {
                    snprintf(z, sizeof z, " %s %.3f", q.first.c_str(), q.second);
                    ps += z;
                }
                printf(TR("[tachyscribe] language: %d windows, heard %s%s, pool:%s, %.1f ms (window selection %.1f)\n", "[tachyscribe] язык: окон %d, звучит %s%s, пул:%s, %.1f мс (из них выбор окон %.1f)\n"), g.wins,
                       g.best.c_str(), g.foreign ? TR(" (not in the pool)", " (не из пула)") : "", ps.c_str(), s.lid_ms, s.lid_scan);
                if (g.li >= 0) s.pick(g.li);
            } else if (!lang.empty()) {
                const int li = s.pool.find(lang);
                if (li < 0) {
                    fprintf(stderr, TR("[tachyscribe] language %s is not in the pool\n", "[tachyscribe] языка %s нет в пуле\n"), lang.c_str());
                    _exit(1);
                }
                s.pick(li);
            }
        }
        if (serve) {
            static Server v{s, o, keep};
            v.http.host = hh;
            v.http.port = hp;
            v.http.old = ho;
            v.http.key = key;
            v.http.max_upload = maxup;
            v.http.web = web;
            v.http.web_port = wp;
            v.http.web_host = whost;
            rc = v.loop(hours);
        } else {
            Stat q;
            const auto tk = s.run(src.get(), o, q);
            s.write(out, tk, q);
            printf(TR("[tachyscribe] audio %.0f s, slices %zu (%.0f s fed), batches %zu, rows %d, tokens %zu, steps %d, VRAM %.0f MB\n", "[tachyscribe] звук %.0f с, кусков %zu (%.0f с на вход), пачек %zu, строк %d, токенов %zu, шагов %d, VRAM %.0f "
                   "МБ\n"),
                   q.sec, q.slices, q.fed, q.batches, q.rows, q.tokens, e.steps, e.vram / 1e6);
            printf(TR("[tachyscribe] ms: CUDA %.0f | memory and weights %.0f | COMPUTE (VAD + encoder) %.0f, up to the last plan %.0f%s | DECODER %.0f | WHOLE PROCESS %.0f\n", "[tachyscribe] мс: CUDA %.0f | память и веса %.0f | СЧЁТ (VAD + энкодер) %.0f, из них до последнего плана %.0f%s "
                   "| ДЕКОДЕР %.0f | ВЕСЬ ПРОЦЕСС %.0f\n"),
                   tc, tl + q.prep, q.calc, q.plan, o.vff ? TR(" (flags from a file!)", " (флаги из файла!)") : "", q.dec, Session::ms(t0));
            for (auto & x : e.pt) printf(TR("  %-28s %7.1f ms\n", "  %-28s %7.1f мс\n"), x.first.c_str(), x.second);
        }
    } catch (const std::exception & x) {
        fprintf(stderr, "[tachyscribe] %s\n", x.what());
        rc = 1;
    }
    fflush(stdout);
    _exit(rc);
}
