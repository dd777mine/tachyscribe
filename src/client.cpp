// [tachyscribe] Клиент сервера, без CUDA: tachyscribe-cli <звук или видео> <выход.txt|.srt|.vtt|.json> [ещё выходы] | tachyscribe-cli --ping |
// tachyscribe-cli --stop
#include <cstdio>
#include <string>
#include "proto.h"
#ifndef _WIN32
#include <climits>
#include <cstdlib>
#endif

static const char * const HELP = TR("tachyscribe-cli <audio or video> <out.txt|.srt|.vtt|.json> [more outputs] | --ping | --stop\n",
                                   "tachyscribe-cli <звук или видео> <выход.txt|.srt|.vtt|.json> [ещё выходы] | --ping | --stop\n");

#ifdef _WIN32
static std::string full(const wchar_t * p) {  // у сервера своя текущая папка; в канале — UTF-8
    static wchar_t b[32768];
    const DWORD n = GetFullPathNameW(p, 32768, b, nullptr);
    const wchar_t * w = n && n < 32768 ? b : p;
    std::string s(WideCharToMultiByte(CP_UTF8, 0, w, -1, nullptr, 0, nullptr, nullptr), 0);
    WideCharToMultiByte(CP_UTF8, 0, w, -1, &s[0], (int)s.size(), nullptr, nullptr);
    s.pop_back();
    return s;
}
static bool is(const wchar_t * a, const wchar_t * b) {
    return !wcscmp(a, b);
}
int wmain(int argc, wchar_t ** argv) {
    SetConsoleOutputCP(CP_UTF8);
#define ARG(s) L##s
#else
static std::string full(const char * p) {  // у сервера своя текущая папка: относительный путь — от текущей
    if (p[0] == '/') return p;
    char b[PATH_MAX];
    return getcwd(b, sizeof b) ? std::string(b) + "/" + p : p;
}
static bool is(const char * a, const char * b) {
    return !strcmp(a, b);
}
int main(int argc, char ** argv) {
#define ARG(s) s
#endif
    std::string q;
    if (argc > 1 && (is(argv[1], ARG("--help")) || is(argv[1], ARG("-h")))) {
        fputs(HELP, stdout);
        return 0;
    }
    if (argc > 1 && is(argv[1], ARG("--ping")))
        q = "P";
    else if (argc > 1 && is(argv[1], ARG("--stop")))
        q = "S";
    else if (argc >= 3) {
        q = "R";
        for (int i = 1; i < argc; ++i) q += "\n" + full(argv[i]);
    } else {
        fputs(HELP, stderr);
        return 1;
    }
    std::string r, err;
    const int rc = ipc_call(ipc_name(), q, r, err);
    if (rc == 2 && err.empty()) {
        fprintf(stderr, TR("[tachyscribe] the server is not running: tachyscribe --serve <model.tzf> <silero_vad.onnx>\n", "[tachyscribe] сервер не запущен: tachyscribe --serve <модель .tzf> <silero_vad.onnx>\n"));
        return 2;
    }
    if (rc) {
        fprintf(stderr, "[tachyscribe] %s\n", err.c_str());
        return rc;
    }
    const bool ok = r.compare(0, 3, "OK ") == 0;
    fprintf(ok ? stdout : stderr, "[tachyscribe] %s\n", r.c_str() + (ok ? 3 : 4));
    return ok ? 0 : 1;
}
