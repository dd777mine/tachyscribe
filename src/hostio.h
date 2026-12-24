// [tachyscribe] Всё, что зависит от системы, кроме процессов (proc.h) и канала клиент-сервер (ipc.h): пути в UTF-8, файлы
// отображением в память (страницы прогреваются нитями, пока создаётся контекст CUDA), время, большие буферы с нулями.
#pragma once
#include "ui.h"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <thread>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#define WIN32_LEAN_AND_MEAN
#include <windows.h>

// пути к звуку и тексту внутри программы — UTF-8
inline std::wstring widen(const char * s, UINT cp = CP_UTF8) {
    std::wstring w(MultiByteToWideChar(cp, 0, s, -1, nullptr, 0), 0);
    MultiByteToWideChar(cp, 0, s, -1, &w[0], (int)w.size());
    w.resize(wcslen(w.c_str()));
    return w;
}
inline std::string utf8(const wchar_t * w) {
    std::string s(WideCharToMultiByte(CP_UTF8, 0, w, -1, nullptr, 0, nullptr, nullptr), 0);
    WideCharToMultiByte(CP_UTF8, 0, w, -1, &s[0], (int)s.size(), nullptr, nullptr);
    s.resize(strlen(s.c_str()));
    return s;
}
// аргумент командной строки (кодовая страница системы) -> UTF-8
inline std::string arg8(const char * s) {
    return utf8(widen(s, CP_ACP).c_str());
}
inline FILE * fopen8(const char * p, const wchar_t * mode) {
    return _wfopen(widen(p).c_str(), mode);
}
inline uint64_t now_ms() {
    return GetTickCount64();
}
inline void sleep_ms(int ms) {
    Sleep(ms);  // 0 — уступить квант
}
inline unsigned long self_pid() {
    return GetCurrentProcessId();
}
// большой буфер под звук: сразу обнулён, отдаётся системе целиком
inline void * big_alloc(size_t n) {
    return VirtualAlloc(nullptr, n, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
}
inline void big_free(void * p) {
    if (p) VirtualFree(p, 0, MEM_RELEASE);
}
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#define _fseeki64 fseeko
#define _ftelli64 ftello

// пути и аргументы и так UTF-8
inline std::string arg8(const char * s) {
    return s;
}
inline FILE * fopen8(const char * p, const wchar_t * m) {
    std::string q;
    for (; *m; ++m) q += (char)*m;
    return fopen(p, q.c_str());
}
inline uint64_t now_ms() {
    return (uint64_t)std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
inline void sleep_ms(int ms) {
    if (ms <= 0)
        std::this_thread::yield();
    else
        std::this_thread::sleep_for(std::chrono::milliseconds(ms));
}
inline unsigned long self_pid() {
    return (unsigned long)getpid();
}
// размер хранится перед буфером: munmap нужна длина
inline void * big_alloc(size_t n) {
    const size_t h = 64, all = n + h;
    void * p = mmap(nullptr, all, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p == MAP_FAILED) return nullptr;
    *(size_t *)p = all;
    return (uint8_t *)p + h;
}
inline void big_free(void * p) {
    if (!p) return;
    uint8_t * b = (uint8_t *)p - 64;
    munmap(b, *(size_t *)b);
}
#endif

struct MapFile {
    const uint8_t * p = nullptr;
    size_t n = 0;
    struct Heat {
        std::atomic<size_t> next{0};
        std::atomic<int> live{0};
    };
    std::shared_ptr<Heat> heat;
    MapFile() = default;
    MapFile(const MapFile &) = delete;
    MapFile & operator=(const MapFile &) = delete;
    ~MapFile() { close(); }
    void close() {  // нити прогрева читают отображение: остановить и дождаться, потом снимать
        if (heat) {
            heat->next = n;
            while (heat->live.load()) std::this_thread::yield();
            heat.reset();
        }
#ifdef _WIN32
        if (p) UnmapViewOfFile(p);
#else
        if (p) munmap((void *)p, n);
#endif
        p = nullptr;
        n = 0;
    }
    bool open(const char * path) {
#ifdef _WIN32
        HANDLE h = CreateFileW(widen(path).c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr,
                               OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (h == INVALID_HANDLE_VALUE) return false;
        LARGE_INTEGER z;
        GetFileSizeEx(h, &z);
        n = (size_t)z.QuadPart;
        HANDLE m = n ? CreateFileMappingA(h, nullptr, PAGE_READONLY, 0, 0, nullptr) : nullptr;
        if (m) {
            p = (const uint8_t *)MapViewOfFile(m, FILE_MAP_READ, 0, 0, 0);
            CloseHandle(m);
        }
        CloseHandle(h);
#else
        const int fd = ::open(path, O_RDONLY | O_CLOEXEC);
        if (fd < 0) return false;
        struct stat st;
        if (fstat(fd, &st) == 0 && st.st_size > 0) {
            n = (size_t)st.st_size;
            void * m = mmap(nullptr, n, PROT_READ, MAP_SHARED, fd, 0);
            p = m == MAP_FAILED ? nullptr : (const uint8_t *)m;
        }
        ::close(fd);
        if (!p) n = 0;
#endif
        return p != nullptr;
    }
    // прогрев: фоновые нити трогают страницы по порядку, процесс их не ждёт
    void warm(int nt) {
        auto h = heat = std::make_shared<Heat>();
        h->live = nt;
        const uint8_t * q = p;
        const size_t N = n;
        for (int t = 0; t < nt; ++t)
            std::thread([=] {
                volatile uint8_t s = 0;
                for (size_t o; (o = h->next.fetch_add((size_t)1 << 20)) < N;)
                    for (size_t i = o; i < std::min(N, o + ((size_t)1 << 20)); i += 4096) s = s + q[i];
                --h->live;
            }).detach();
    }
};
