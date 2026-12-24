// [tachyscribe] HTTP как у whisper.cpp server (examples/server/server.cpp, MIT): адреса, поля и вид ответов повторены с него. Сам
// протокол — third_party/httplib.h (cpp-httplib 0.20.0, MIT).
#include "../third_party/httplib.h"
#include "http.h"
#include "http_page.h"
#include <mutex>
#include <thread>
#ifndef _WIN32
#include <signal.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

namespace {
// языки Whisper: код и полное имя; первые три — наши
const char * const LN[][2] = {
        {"en", "english"},        {"ru", "russian"},       {"uk", "ukrainian"},  {"zh", "chinese"},   {"de", "german"},
        {"es", "spanish"},        {"ko", "korean"},        {"fr", "french"},     {"ja", "japanese"},  {"pt", "portuguese"},
        {"tr", "turkish"},        {"pl", "polish"},        {"ca", "catalan"},    {"nl", "dutch"},     {"ar", "arabic"},
        {"sv", "swedish"},        {"it", "italian"},       {"id", "indonesian"}, {"hi", "hindi"},     {"fi", "finnish"},
        {"vi", "vietnamese"},     {"he", "hebrew"},        {"el", "greek"},      {"ms", "malay"},     {"cs", "czech"},
        {"ro", "romanian"},       {"da", "danish"},        {"hu", "hungarian"},  {"ta", "tamil"},     {"no", "norwegian"},
        {"th", "thai"},           {"ur", "urdu"},          {"hr", "croatian"},   {"bg", "bulgarian"}, {"lt", "lithuanian"},
        {"la", "latin"},          {"mi", "maori"},         {"ml", "malayalam"},  {"cy", "welsh"},     {"sk", "slovak"},
        {"te", "telugu"},         {"fa", "persian"},       {"lv", "latvian"},    {"bn", "bengali"},   {"sr", "serbian"},
        {"az", "azerbaijani"},    {"sl", "slovenian"},     {"kn", "kannada"},    {"et", "estonian"},  {"mk", "macedonian"},
        {"br", "breton"},         {"eu", "basque"},        {"is", "icelandic"},  {"hy", "armenian"},  {"ne", "nepali"},
        {"mn", "mongolian"},      {"bs", "bosnian"},       {"kk", "kazakh"},     {"sq", "albanian"},  {"sw", "swahili"},
        {"gl", "galician"},       {"mr", "marathi"},       {"pa", "punjabi"},    {"si", "sinhala"},   {"km", "khmer"},
        {"sn", "shona"},          {"yo", "yoruba"},        {"so", "somali"},     {"af", "afrikaans"}, {"oc", "occitan"},
        {"ka", "georgian"},       {"be", "belarusian"},    {"tg", "tajik"},      {"sd", "sindhi"},    {"gu", "gujarati"},
        {"am", "amharic"},        {"yi", "yiddish"},       {"lo", "lao"},        {"uz", "uzbek"},     {"fo", "faroese"},
        {"ht", "haitian creole"}, {"ps", "pashto"},        {"tk", "turkmen"},    {"nn", "nynorsk"},   {"mt", "maltese"},
        {"sa", "sanskrit"},       {"lb", "luxembourgish"}, {"my", "myanmar"},    {"bo", "tibetan"},   {"tl", "tagalog"},
        {"mg", "malagasy"},       {"as", "assamese"},      {"tt", "tatar"},      {"haw", "hawaiian"}, {"ln", "lingala"},
        {"ha", "hausa"},          {"ba", "bashkir"},       {"jw", "javanese"},   {"su", "sundanese"}, {"yue", "cantonese"}};

using Req = httplib::Request;
using Res = httplib::Response;
int ln_of(const std::string & l) {
    for (int i = 0; i < (int)(sizeof LN / sizeof *LN); ++i)
        if (l == LN[i][0] || l == LN[i][1]) return i;
    return -1;
}
const char * full_name(const std::string & code) {
    const int i = ln_of(code);
    return i < 0 ? code.c_str() : LN[i][1];
}
std::string fld(const Req & q, const char * k, const char * d = "") {
    return q.has_file(k) ? q.get_file_value(k).content : d;
}
bool flag(const Req & q, const char * k, bool d = false) {
    if (!q.has_file(k)) return d;
    const std::string s = fld(q, k);
    return s == "true" || s == "1" || s == "yes" || s == "y";
}
// поле-число с ошибкой в значении: ответ 400 с именем поля
struct BadField : std::runtime_error {
    using std::runtime_error::runtime_error;
};
double number(const Req & q, const char * k, double lo, double hi) {
    if (!q.has_file(k)) return 0;
    const std::string s = fld(q, k);
    char * e = nullptr;
    const double v = strtod(s.c_str(), &e);
    if (s.empty() || *e || !(v >= lo && v <= hi)) throw BadField(std::string("invalid value of field ") + k);
    return v;
}
int num(const Req & q, const char * k) {
    return (int)number(q, k, -2147483648.0, 2147483647.0);
}
void real(std::string & s, double v) {
    char b[32];
    snprintf(b, sizeof b, "%.6g", v);
    s += b;
    if (!strpbrk(b, ".en")) s += ".0";
}

#ifndef _WIN32
inline void Sleep(int ms) {
    std::this_thread::sleep_for(std::chrono::milliseconds(ms));
}
inline unsigned long long GetTickCount64() {
    return (unsigned long long)std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now().time_since_epoch())
            .count();
}
#endif

// чужой процесс с детьми: гаснет вместе с нами
struct Child {
#ifdef _WIN32
    HANDLE job = nullptr, p = nullptr;
    bool alive() const { return p && WaitForSingleObject(p, 0) == WAIT_TIMEOUT; }
    bool any() const { return job; }
    void kill() {
        TerminateJobObject(job, 0);
        CloseHandle(job);
        CloseHandle(p);
        job = p = nullptr;
    }
    bool run(const std::string & cmd, int port) {
        job = CreateJobObjectA(nullptr, nullptr);
        JOBOBJECT_EXTENDED_LIMIT_INFORMATION li{};
        li.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
        SetInformationJobObject(job, JobObjectExtendedLimitInformation, &li, sizeof li);
        std::string c = "cmd.exe /s /c \"\"" + cmd + "\" " + std::to_string(port) + "\"";
        STARTUPINFOA si{};
        si.cb = sizeof si;
        PROCESS_INFORMATION pi{};
        if (!CreateProcessA(nullptr, &c[0], nullptr, nullptr, FALSE, CREATE_NO_WINDOW | CREATE_SUSPENDED, nullptr, nullptr, &si, &pi)) {
            CloseHandle(job);
            job = nullptr;
            return false;
        }
        AssignProcessToJobObject(job, pi.hProcess);
        ResumeThread(pi.hThread);
        CloseHandle(pi.hThread);
        p = pi.hProcess;
        return true;
    }
#else
    pid_t p = 0;
    bool alive() {
        if (p && waitpid(p, nullptr, WNOHANG) == p) {
            ::kill(-p, SIGKILL);
            p = 0;
        }
        return p;
    }
    bool any() const { return p; }
    void kill() {
        ::kill(-p, SIGKILL);
        waitpid(p, nullptr, 0);
        p = 0;
    }
    bool run(const std::string & cmd, int port) {  // контейнер гаснет целиком, отдельно следить за сиротами не надо
        const std::string n = std::to_string(port);
        p = fork();
        if (p < 0) {
            p = 0;
            return false;
        }
        if (!p) {
            setpgid(0, 0);
            for (int i = 3; i < 4096; ++i) close(i);
            execl("/bin/sh", "sh", cmd.c_str(), n.c_str(), (char *)nullptr);
            _exit(127);
        }
        setpgid(p, p);
        return true;
    }
#endif
};

// прежний whisper-server по требованию: запускается командой old, гасится через 2 минуты без работы
struct Old {
    static constexpr int PORT = 8091, IDLE = 120000;
    std::string cmd;
    std::mutex m;
    Child ch;
    unsigned long long last = 0;
    void stop() {
        if (ch.any()) {
            ch.kill();
            printf(TR("[tachyscribe] fallback whisper server stopped\n", "[tachyscribe] прежний whisper-server погашен\n"));
            fflush(stdout);
        }
    }
    bool up() {
        if (ch.alive()) return true;
        stop();
        printf(TR("[tachyscribe] starting the fallback whisper server\n", "[tachyscribe] поднимаю прежний whisper-server\n"));
        fflush(stdout);
        if (!ch.run(cmd, PORT)) return false;
        httplib::Client h("127.0.0.1", PORT);
        h.set_connection_timeout(1);
        h.set_read_timeout(2);
        // "/" есть у всех сборок, "/health" — нет
        for (const auto t = GetTickCount64(); GetTickCount64() - t < 60000 && ch.alive(); Sleep(100))
            if (auto r = h.Get("/"))
                if (r->status == 200) return true;
        stop();
        return false;
    }
    bool ask(const Req & q, const Sound & s, Res & r) {
        std::lock_guard<std::mutex> g(m);
        if (cmd.empty() || !up()) return false;
        httplib::Client h("127.0.0.1", PORT);
        h.set_read_timeout(600);
        h.set_write_timeout(600);
        httplib::MultipartFormDataItems it;
        httplib::MultipartFormDataProviderItems big;
        for (auto & f : q.files) {
            it.push_back(f.second);
            if (f.first != "file") continue;
            if (s.path.empty())
                it.back().content = s.d;
            else
                it.pop_back();
        }
        if (!s.path.empty()) {  // большой файл — с диска по частям
            auto f = std::shared_ptr<FILE>(fopen8(s.path.c_str(), L"rb"), [](FILE * p) {
                if (p) fclose(p);
            });
            if (!f) return false;
            const auto & z = q.files.find("file")->second;
            big.push_back({"file",
                           [f](size_t, httplib::DataSink & k) {
                               char b[65536];
                               const size_t n = fread(b, 1, sizeof b, f.get());
                               if (n) return k.write(b, n);
                               k.done();
                               return true;
                           },
                           z.filename, z.content_type});
        }
        auto a = big.empty() ? h.Post("/inference", it) : h.Post("/inference", httplib::Headers{}, it, big);
        last = GetTickCount64();
        if (!a) {
            stop();
            return false;
        }
        r.status = a->status;
        r.set_content(a->body, a->get_header_value("Content-Type"));
        return true;
    }
    void janitor() {
        for (;; Sleep(1000)) {
            std::unique_lock<std::mutex> g(m, std::try_to_lock);
            if (g && ch.any() && (GetTickCount64() - last > IDLE || !ch.alive())) stop();
        }
    }
} old;

// временные файлы присланного звука
#ifdef _WIN32
std::string tmp() {
    wchar_t t[MAX_PATH + 1];
    GetTempPathW(MAX_PATH, t);
    return utf8(t);
}
void remove8(const std::string & p) {
    DeleteFileW(widen(p.c_str()).c_str());
}
unsigned long pid() {
    return GetCurrentProcessId();
}
void sweep() {  // остались от убитого процесса: старше суток — удалить
    WIN32_FIND_DATAW d;
    const std::string t = tmp();
    HANDLE h = FindFirstFileW(widen((t + "tachyscribe-*.bin").c_str()).c_str(), &d);
    if (h == INVALID_HANDLE_VALUE) return;
    FILETIME n;
    GetSystemTimeAsFileTime(&n);
    auto u = [](const FILETIME & f) {
        return (unsigned long long)f.dwHighDateTime << 32 | f.dwLowDateTime;
    };
    do
        if (u(n) > u(d.ftLastWriteTime) + 864000000000ull) remove8(t + utf8(d.cFileName));
    while (FindNextFileW(h, &d));
    FindClose(h);
}
#else
std::string tmp() {
    return "/tmp/";
}
void remove8(const std::string & p) {
    remove(p.c_str());
}
unsigned long pid() {
    return getpid();
}
void sweep() {}
#endif

// страница: отдельный сервер (по умолчанию только на 127.0.0.1), чтобы порт счёта остался таким, как у whisper-server.
// /engine.js сообщает странице порт API: открытая с другой машины, она идёт в движок на том же хосте, с которого пришла
void pages(const std::string & dir, const std::string & host, int port, int api) {
    static httplib::Server w;
    w.new_task_queue = [] {
        return new httplib::ThreadPool(4);
    };
    w.set_default_headers({{"Cache-Control", "no-cache"}, {"X-Content-Type-Options", "nosniff"}});
#ifdef _WIN32
    w.set_socket_options([](socket_t k) {
        const int v = 1;
        setsockopt(k, SOL_SOCKET, SO_EXCLUSIVEADDRUSE, (const char *)&v, sizeof v);
    });
#endif
    static std::string js = "window.TACHYSCRIBE_ENGINE_PORT = " + std::to_string(api) + ";\n";
    w.Get("/engine.js", [](const Req &, Res & r) { r.set_content(js, "text/javascript"); });
    if (!w.set_mount_point("/", dir))
        printf(TR("[tachyscribe] no web client folder %s\n", "[tachyscribe] нет папки страницы %s\n"), dir.c_str());
    else if (!w.bind_to_port(host, port))
        printf(TR("[tachyscribe] web client port %d is busy, running without the page\n", "[tachyscribe] порт страницы %d занят, работаю без неё\n"), port);
    else {
        std::thread([] { w.listen_after_bind(); }).detach();
        printf(TR("[tachyscribe] web client: http://%s:%d/\n", "[tachyscribe] страница: http://%s:%d/\n"), host.c_str(), port);
    }
    fflush(stdout);
}

struct Ask {
    std::string fmt;
    bool det, notime, wtime, noprob;
    int n0, mc;
    double temp;
    bool openai, segs, wsegs;  // запрос пришёл на /v1: свой вид ответов; что класть в verbose_json
};
std::string say(const std::vector<Word> & w, const Cue & c) {
    std::string s;
    for (size_t i = c.i; i < c.j; ++i) {
        s += ' ';
        s += w[i].t;
    }
    return s;
}

}
#include "openai.h"
namespace {
void answer(const Heard & h, const Ask & a, Res & res) {
    // отрезок — предложение, не длиннее 30 с: через паузу от 0.8 с и границу кусков не переходит (по временам отрезков шлюз разбирает
    // склеенные голосовые)
    const auto c = cues(h.w, a.mc > 0 ? a.mc : 1 << 30, 750, 1, true);
    Text o;
    const char * full = full_name(h.lang);
    if (a.fmt == "srt" || a.fmt == "vtt") {
        const bool v = a.fmt == "vtt";
        if (v) o.s = "WEBVTT\n\n";
        for (size_t k = 0; k < c.size(); ++k) {
            if (!v) o.s += std::to_string((int)k + 1 + a.n0) + "\n";
            o.clock(c[k].a, v ? '.' : ',');
            o.s += " --> ";
            o.clock(c[k].b, v ? '.' : ',');
            o.s += "\n" + say(h.w, c[k]) + "\n\n";
        }
        return res.set_content(o.s, v ? "text/vtt" : "application/x-subrip");
    }
    std::string t;
    for (auto & q : c) t += say(h.w, q) + "\n";
    if (a.fmt == "text") return res.set_content(t, a.openai ? "text/plain; charset=utf-8" : "text/html; charset=utf-8");
    if (a.openai && a.fmt == "verbose_json") return oa::verbose(h, c, t, full, a.temp, a.segs, a.wsegs, res);
    auto js = [&](const std::string & s) {
        for (size_t i = 0, e; i <= s.size(); i = e + 1) {
            e = std::min(s.size(), s.find('\n', i));
            o.str(s.substr(i, e - i));
            if (e < s.size()) o.s += "\\n";
        }
    };
    if (a.fmt != "verbose_json") {
        o.s = "{\"text\":\"";
        js(t);
        o.s += '"';
        if (a.det) o.s += std::string(",\"language\":\"") + full + '"';
        o.s += '}';
        return res.set_content(o.s, "application/json");
    }
    o.s = std::string("{\"task\":\"transcribe\",\"language\":\"") + full + "\",\"duration\":";
    real(o.s, h.sec);
    o.s += ",\"text\":\"";
    js(t);
    o.s += "\",\"segments\":[";
    for (size_t k = 0; k < c.size(); ++k) {
        o.s += k ? ",{\"id\":" : "{\"id\":";
        o.num((int)k, 1);
        o.s += ",\"text\":\"";
        js(say(h.w, c[k]));
        o.s += '"';
        if (!a.notime) {
            o.s += ",\"start\":";
            o.sec(c[k].a);
            o.s += ",\"end\":";
            o.sec(c[k].b);
        }
        // фраза, пересчитанная каскадом моделью другого языка (смена языка рвёт фразу, поэтому язык у неё один) — своё поле language
        if (c[k].i < c[k].j && !h.w[c[k].i].lg.empty()) o.s += std::string(",\"language\":\"") + full_name(h.w[c[k].i].lg) + '"';
        o.s += ",\"tokens\":[],\"words\":[";
        for (size_t i = c[k].i; i < c[k].j; ++i) {
            o.s += i > c[k].i ? ",{\"word\":\" " : "{\"word\":\" ";
            o.str(h.w[i].t);
            o.s += '"';
            if (a.wtime) {
                o.s += ",\"start\":";
                o.sec(h.w[i].a);
                o.s += ",\"end\":";
                o.sec(h.w[i].b);
                o.s += ",\"t_dtw\":-1";
            }
            o.s += ",\"probability\":1.0}";
        }
        o.s += "],\"temperature\":";
        real(o.s, a.temp);
        o.s += ",\"avg_logprob\":0.0,\"no_speech_prob\":0.0}";
    }
    o.s += ']';
    if (!a.noprob) {
        size_t b = 0;
        for (size_t i = 1; i < h.p.size(); ++i)
            if (h.p[i].second > h.p[b].second) b = i;
        const std::string bl = h.p.empty() ? h.lang : h.p[b].first;
        const float bp = h.p.empty() ? 1.f : h.p[b].second;
        o.s += std::string(",\"detected_language\":\"") + full_name(bl) + "\",\"detected_language_probability\":";
        real(o.s, bp);
        o.s += ",\"language_probabilities\":{";
        bool f = false;
        for (auto & q : h.p)
            if (q.second > .001f) {
                o.s += std::string(f ? ",\"" : "\"") + q.first + "\":";
                real(o.s, q.second);
                f = true;
            }
        o.s += '}';
    }
    o.s += '}';
    res.set_content(o.s, "application/json");
}

void infer(Http & h, const Req & q, const Sound & snd, Res & res) {
    const bool openai = oa::path(q.path);
    auto bad = [&](int st, const char * why) {
        res.status = st;
        res.set_content(openai ? oa::error(why) : std::string("{\"error\":\"") + why + "\"}", "application/json");
    };
    if (!q.has_file("file")) return bad(400, "no 'file' field in the request");
    const auto & f = q.files.find("file")->second;
    Ask a;
    std::string l = fld(q, "language", "auto");
    for (char & c : l) c = (char)tolower((uint8_t)c);
    a.fmt = fld(q, "response_format", "json");
    a.det = flag(q, "detect_language");
    a.notime = flag(q, "no_timestamps");
    a.wtime = !a.notime && flag(q, "token_timestamps", true);
    a.noprob = flag(q, "no_language_probabilities");
    a.n0 = num(q, "offset_n");
    a.mc = num(q, "max_len");
    a.temp = number(q, "temperature", -1e6, 1e6);
    a.openai = openai;
    a.segs = true;
    a.wsegs = false;
    if (openai) {
        a.det = a.notime = false;
        a.wtime = a.noprob = true;
        if (flag(q, "stream")) return bad(400, "streaming is not supported");
        if (a.fmt != "json" && a.fmt != "text" && a.fmt != "srt" && a.fmt != "vtt" && a.fmt != "verbose_json")
            return bad(400, "unknown response_format");
        const auto r = q.files.equal_range("timestamp_granularities[]");
        for (auto i = r.first; i != r.second; ++i) a.wsegs |= i->second.content == "word";
        if (a.wsegs) {
            a.segs = false;
            for (auto i = r.first; i != r.second; ++i) a.segs |= i->second.content == "segment";
        }
        // поле model: имя группы пула выбирает модель; чужие имена (whisper-1 и т. п.) не мешают
        const std::string m = fld(q, "model", "");
        if (l == "auto")
            for (auto & g : h.groups)
                if (g.first == m) l = m;
    }
    const int off = num(q, "offset_t"), dur = num(q, "duration");
    if (a.det) l = "auto";
    // группа языков (модель пула) по имени, например en-ru-uk: язык определяется только внутри неё
    int grp = -1;
    for (size_t g = 0; g < h.groups.size(); ++g)
        if (h.groups[g].first == l) grp = (int)g;
    if (grp >= 0) l = "auto";
    const int ln = ln_of(l);
    std::string lang = ln < 0 ? "" : LN[ln][0];  // пусто — определить
    const bool ours = lang.empty() || std::find(h.langs.begin(), h.langs.end(), lang) != h.langs.end();
    if (!ours || flag(q, "translate") || flag(q, "diarize")) {  // нашим моделям это не под силу
        printf(TR("[tachyscribe] http %s: language %s goes to the fallback server\n", "[tachyscribe] http %s: язык %s — прежнему серверу\n"), f.filename.c_str(), l.c_str());
        fflush(stdout);
        if (old.ask(q, snd, res)) return;
        if (flag(q, "translate")) return bad(500, "failed to process audio");
        if (!ours) lang.clear();  // лучше распознать ближайшим языком, чем уронить задачу клиента
    }
    // detect_language — только язык, без текста
    Heard r;
    try {
        r = h.hear(snd, lang, off, dur, !h.old.empty() && !a.det, grp);
    } catch (const BadAudio & x) {
        printf("[tachyscribe] http %s: %s\n", f.filename.c_str(), x.what());
        fflush(stdout);
        return bad(400, "failed to read audio data");
    }
    if (a.det) r.w.clear();
    if (!r.foreign.empty()) {  // tinylid слышит язык, которого в пуле нет
        printf(TR("[tachyscribe] http %s: heard %s, goes to the fallback server\n", "[tachyscribe] http %s: звучит %s — прежнему серверу\n"), f.filename.c_str(), r.foreign.c_str());
        fflush(stdout);
        if (old.ask(q, snd, res)) return;
        r = h.hear(snd, lang, off, dur, false, grp);  // прежний сервер не поднялся: ближайшим языком пула
    }
    printf(TR("[tachyscribe] http %s: audio %.1f s, language %s%s, words %zu, compute %.0f ms, total %.0f\n", "[tachyscribe] http %s: звук %.1f с, язык %s%s, слов %zu, счёт %.0f мс, всего %.0f\n"), f.filename.c_str(), r.sec,
           lang.empty() ? "auto -> " : "", r.lang.c_str(), r.w.size(), r.run, r.ms);
    fflush(stdout);
    // сверх whisper-server: чистое время счёта, его показывает бот
    char z[32];
    snprintf(z, sizeof z, "%.1f", r.run);
    res.set_header("X-Processing-Ms", z);
    answer(r, a, res);
}

// тело запроса по частям: поле file — в Sound, остальные поля — в память, как обычно
void take(Http & h, const Req & q0, Res & res, const httplib::ContentReader & body) {
    if (!h.key.empty() && !oa::allowed(q0.get_header_value("Authorization"), h.key)) {
        if (q0.is_multipart_form_data())
            body([](const httplib::MultipartFormData &) { return true; }, [](const char *, size_t) { return true; });
        else
            body([](const char *, size_t) { return true; });
        res.status = 401;
        res.set_content(oa::error("invalid or missing API key", "authentication_error"), "application/json");
        return;
    }
    Req q = q0;
    Sound s;
    httplib::MultipartFormData * cur = nullptr;
    bool snd = false, got = false;
    const bool ok = !q.is_multipart_form_data() ? body([](const char *, size_t) { return true; })
                                                : body(
                                                          [&](const httplib::MultipartFormData & f) {
                                                              snd = f.name == "file" && !got;
                                                              got |= snd;
                                                              cur = &q.files.emplace(f.name, f)->second;
                                                              return true;
                                                          },
                                                          // диск кончился — дочитать и ответить ошибкой, а не рвать соединение
                                                          [&](const char * p, size_t n) {
                                                              if (snd)
                                                                  s.add(p, n);
                                                              else if (cur->content.size() < 65536)  // поля — короткие; лишнее не копить в памяти
                                                                  cur->content.append(p, n);
                                                              return true;
                                                          });
    if (!ok) {
        if (res.status < 400) res.status = 400;
        return;
    }  // клиент отключился или тело битое
    if (!s.end()) throw Err(TR("cannot write the temporary file: is the disk full?", "не записать временный файл: мало места на диске?"));
    while (!h.ready) Sleep(20);
    infer(h, q, s, res);
}
}

Sound::~Sound() {
    if (f) fclose(f);
    if (!path.empty()) remove8(path);
}
bool Sound::add(const char * p, size_t n) {
    if (bad) return false;
    if (!f && d.size() + n <= RAM) {
        d.append(p, n);
        return true;
    }
    if (!f) {
        static std::atomic<int> no{0};
        path = tmp() + "tachyscribe-" + std::to_string(pid()) + "-up" + std::to_string(no++) + ".bin";
        f = fopen8(path.c_str(), L"wb");
        bad = !f || fwrite(d.data(), 1, d.size(), f) != d.size();
        std::string().swap(d);
    }
    if (!bad) bad = fwrite(p, 1, n, f) != n;
    return !bad;
}
bool Sound::end() {
    if (f && fclose(f)) bad = true;
    f = nullptr;
    return !bad;
}

bool Http::start() {
    static httplib::Server s;
    ::old.cmd = old;
    s.new_task_queue = [] {
        return new httplib::ThreadPool(32);
    };  // /health отвечает и тогда, когда запросы стоят в очереди к GPU
#ifdef _WIN32
    // два сервера на одном порту Windows иначе допускает
    s.set_socket_options([](socket_t k) {
        const int v = 1;
        setsockopt(k, SOL_SOCKET, SO_EXCLUSIVEADDRUSE, (const char *)&v, sizeof v);
    });
#else
    s.set_socket_options([](socket_t k) {
        const int v = 1;
        setsockopt(k, SOL_SOCKET, SO_REUSEADDR, &v, sizeof v);
    });
#endif
    s.set_default_headers({{"Server", "whisper.cpp"},
                           {"Access-Control-Allow-Origin", "*"},
                           {"Access-Control-Allow-Headers", "content-type, authorization"},
                           {"Access-Control-Expose-Headers", "X-Processing-Ms, X-Engine"}});
    s.set_read_timeout(600);
    s.set_write_timeout(600);
    s.set_payload_max_length(max_upload ? max_upload : (size_t)-1);
    if (!key.empty())
        s.set_pre_routing_handler([this](const Req & q, Res & r) {
            // приём файла проверяет ключ сам, после того как дочитает тело: ответ до конца отправки клиент видит как обрыв связи
            if (q.method == "OPTIONS" || !oa::closed(q.path) || (q.method == "POST" && q.path != "/load") || oa::allowed(q.get_header_value("Authorization"), key))
                return httplib::Server::HandlerResponse::Unhandled;
            r.status = 401;
            r.set_content(oa::error("invalid or missing API key", "authentication_error"), "application/json");
            return httplib::Server::HandlerResponse::Handled;
        });
    static std::string page = PAGE;
    for (size_t k; (k = page.find("@PORT@")) != std::string::npos;) page.replace(k, 6, std::to_string(port));
    s.Get("/", [](const Req &, Res & r) { r.set_content(page, "text/html"); });
    // по X-Engine шлюз узнаёт, что звук можно слать целиком и сжатым
    s.Get("/health", [this](const Req &, Res & r) {
        r.set_content(ready ? "{\"status\":\"ok\"}" : "{\"status\":\"loading model\"}", "application/json");
        r.set_header("X-Engine", "tachyscribe");
        if (!ready) r.status = 503;
    });
    s.Get("/languages", [this](const Req &, Res & r) {  // языки пула моделей: их считаем сами, остальные уходят прежнему серверу
        std::string o = "{\"languages\":[";
        for (size_t i = 0; i < langs.size(); ++i)
            o += (i ? ",{\"code\":\"" : "{\"code\":\"") + langs[i] + "\",\"name\":\"" + full_name(langs[i]) + "\"}";
        // groups — модели пула: значение name идёт в поле language, язык определяется внутри группы
        o += "],\"groups\":[";
        for (size_t g = 0; g < groups.size(); ++g) {
            o += (g ? ",{\"name\":\"" : "{\"name\":\"") + groups[g].first + "\",\"languages\":[";
            for (size_t i = 0; i < groups[g].second.size(); ++i) o += (i ? ",\"" : "\"") + groups[g].second[i] + '"';
            o += "]}";
        }
        r.set_content(o + "],\"fallback\":" + (old.empty() ? "false" : "true") + ",\"mixed\":" + (mixed ? "true" : "false") + "}",
                      "application/json");
    });
    s.Options("/inference", [](const Req &, Res &) {});
    s.Post("/inference", [this](const Req & q, Res & r, const httplib::ContentReader & b) { take(*this, q, r, b); });
    // как у OpenAI: тот же приём файла, другие адрес, поля и вид ответа
    s.Options("/v1/.*", [](const Req &, Res &) {});
    s.Post("/v1/audio/transcriptions", [this](const Req & q, Res & r, const httplib::ContentReader & b) { take(*this, q, r, b); });
    s.Get("/v1/models", [this](const Req &, Res & r) { r.set_content(oa::models(groups), "application/json"); });
    // модель одна
    s.Post("/load", [](const Req &, Res & r) {
        r.status = 400;
        r.set_content("{\"error\":\"model is fixed\"}", "application/json");
    });
    s.set_exception_handler([](const Req & q, Res & r, std::exception_ptr e) {
        std::string w = "Unknown Exception";
        try {
            std::rethrow_exception(e);
        } catch (const BadField & x) {
            r.status = 400;
            r.set_content(oa::path(q.path) ? oa::error(x.what()) : std::string("{\"error\":\"") + x.what() + "\"}", "application/json");
            return;
        } catch (const std::exception & x) { w = x.what(); } catch (...) {
        }
        printf("[tachyscribe] http 500: %s\n", w.c_str());
        fflush(stdout);
        r.set_content("500 Internal Server Error\n" + w, "text/plain");
        r.status = 500;
    });
    s.set_error_handler([](const Req & q, Res & r) {
        if (r.status == 413 && r.body.empty())
            r.set_content(oa::path(q.path) ? oa::error("file is too large") : "{\"error\":\"file is too large\"}", "application/json");
        if (r.status == 401 || r.status == 413 || (oa::path(q.path) && !r.body.empty())) return;
        if (r.status == 400)
            r.set_content("Invalid request", "text/plain");
        else if (r.status != 500) {
            r.set_content("File Not Found (" + q.path + ")", "text/plain");
            r.status = 404;
        }
    });
    // страница в сети (--web-host не 127.0.0.1) — ещё и на порту API по /web/: тот же адрес, что у движка, — без CORS и без
    // разрешения второго порта в браузере; корень / остаётся формой как у whisper-server
    if (!web.empty() && web_host != "127.0.0.1" && s.set_mount_point("/web", web)) {
        static std::string js = "window.TACHYSCRIBE_ENGINE_PORT = " + std::to_string(port) + ";\n";
        s.Get("/web/engine.js", [](const Req &, Res & r) { r.set_content(js, "text/javascript"); });
        s.Get("/web", [](const Req &, Res & r) { r.set_redirect("/web/"); });
    }
    if (!s.bind_to_port(host, port)) return false;
    sweep();
    if (!web.empty()) pages(web, web_host, web_port, port);
    std::thread([] { s.listen_after_bind(); }).detach();
    if (!old.empty()) std::thread([] { ::old.janitor(); }).detach();
    return true;
}
