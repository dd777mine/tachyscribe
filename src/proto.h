// [tachyscribe] Разговор клиента с сервером, только этот компьютер: на Windows — именованный канал в режиме сообщений, на Linux —
// Unix-сокет SOCK_SEQPACKET (тоже сообщения целиком). Сервер обслуживает одного клиента за раз, остальные ждут очереди.
// Запрос — одно сообщение: "R\n<звук или видео>\n<выход>[\n<выход>…]" распознать, "P" жив ли, "S" остановиться. Ответ: "OK <текст>" или
// "ERR <текст>" (UTF-8).
#pragma once
#include "ui.h"
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <chrono>
#include <string>
#include <thread>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <cerrno>
#include <poll.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>
#endif

#define TA_MSG 65536

// имя канала; TACHYSCRIBE_PIPE — другое имя, чтобы тесты жили рядом с боевым сервером
inline std::string ipc_name() {
    const char * s = getenv("TACHYSCRIBE_PIPE");
    const std::string n = s && *s ? s : "tachyscribe";
#ifdef _WIN32
    return "\\\\.\\pipe\\" + n;
#else
    const char * d = getenv("XDG_RUNTIME_DIR");
    return (d && *d ? std::string(d) : std::string("/tmp")) + "/" + n + "-" + std::to_string((unsigned)getuid()) + ".sock";
#endif
}

// сторона сервера
struct IpcServer {
#ifdef _WIN32
    HANDLE h = INVALID_HANDLE_VALUE;
    // false — канал уже занят другим сервером
    bool listen(const std::string & name) {
        h = CreateNamedPipeA(name.c_str(), PIPE_ACCESS_DUPLEX | FILE_FLAG_FIRST_PIPE_INSTANCE,
                             PIPE_TYPE_MESSAGE | PIPE_READMODE_MESSAGE | PIPE_WAIT | PIPE_REJECT_REMOTE_CLIENTS, 1, TA_MSG, TA_MSG, 0,
                             nullptr);
        return h != INVALID_HANDLE_VALUE;
    }
    // дождаться клиента; false — сбой, попробовать снова
    bool accept() {
        if (ConnectNamedPipe(h, nullptr) || GetLastError() == ERROR_PIPE_CONNECTED) return true;
        if (GetLastError() != ERROR_NO_DATA) Sleep(10);
        return false;
    }
    // ждать, пока у клиента появится сообщение; молчащий клиент очередь не держит
    bool recv(std::string & m) {
        const ULONGLONG t = GetTickCount64() + 2000;
        for (int i = 0; GetTickCount64() < t; ++i) {
            DWORD n = 0, got = 0;
            if (!PeekNamedPipe(h, nullptr, 0, nullptr, &n, nullptr)) return false;
            if (n) {
                m.resize(TA_MSG);
                if (!ReadFile(h, &m[0], TA_MSG, &got, nullptr)) return false;
                m.resize(got);
                return true;
            }
            Sleep(i < 200 ? 0 : 1);
        }
        return false;
    }
    void send(const std::string & m) {
        DWORD n;
        if (!WriteFile(h, m.data(), (DWORD)m.size(), &n, nullptr)) return;
        // клиент прочтёт и закроет канал сам
        const ULONGLONG t = GetTickCount64() + 2000;
        while (GetTickCount64() < t && PeekNamedPipe(h, nullptr, 0, nullptr, nullptr, nullptr)) Sleep(0);
    }
    void drop() { DisconnectNamedPipe(h); }
#else
    int s = -1, c = -1;
    std::string path;
    bool listen(const std::string & name) {
        path = name;
        sockaddr_un a{};
        a.sun_family = AF_UNIX;
        if (name.size() >= sizeof a.sun_path) return false;
        memcpy(a.sun_path, name.c_str(), name.size() + 1);
        // жив ли прежний сервер: отвечает — занято, нет — остался файл от упавшего процесса
        const int t = socket(AF_UNIX, SOCK_SEQPACKET | SOCK_CLOEXEC, 0);
        if (t >= 0 && connect(t, (sockaddr *)&a, sizeof a) == 0) {
            close(t);
            return false;
        }
        if (t >= 0) close(t);
        unlink(name.c_str());
        s = socket(AF_UNIX, SOCK_SEQPACKET | SOCK_CLOEXEC, 0);
        if (s < 0 || bind(s, (sockaddr *)&a, sizeof a) || ::listen(s, 16)) return false;
        return true;
    }
    bool accept() {
        c = ::accept4(s, nullptr, nullptr, SOCK_CLOEXEC);
        if (c >= 0) return true;
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
        return false;
    }
    bool recv(std::string & m) {
        pollfd p{c, POLLIN, 0};
        if (poll(&p, 1, 2000) <= 0) return false;
        m.resize(TA_MSG);
        const ssize_t n = ::recv(c, &m[0], TA_MSG, 0);
        if (n <= 0) return false;
        m.resize((size_t)n);
        return true;
    }
    void send(const std::string & m) {
        if (::send(c, m.data(), m.size(), MSG_NOSIGNAL) < 0) return;
        pollfd p{c, POLLIN, 0};  // клиент прочтёт и закроет сокет сам
        poll(&p, 1, 2000);
    }
    void drop() {
        if (c >= 0) close(c);
        c = -1;
    }
    ~IpcServer() {
        if (s >= 0) {
            close(s);
            unlink(path.c_str());
        }
    }
#endif
};

// сторона клиента: 0 — ответ получен, 2 — сервер не запущен, 3 — связь оборвалась; err — что сказать человеку
inline int ipc_call(const std::string & name, const std::string & q, std::string & r, std::string & err) {
#ifdef _WIN32
    HANDLE h;
    for (;;) {  // занят другим файлом — ждём своей очереди
        h = CreateFileA(name.c_str(), GENERIC_READ | GENERIC_WRITE, 0, nullptr, OPEN_EXISTING, SECURITY_SQOS_PRESENT | SECURITY_IDENTIFICATION,
                        nullptr);
        if (h != INVALID_HANDLE_VALUE) break;
        const DWORD x = GetLastError();
        if (x != ERROR_PIPE_BUSY) {
            err = x == ERROR_FILE_NOT_FOUND ? "" : TR("cannot open the pipe, error ", "канал не открылся, ошибка ") + std::to_string(x);
            return 2;
        }
        WaitNamedPipeA(name.c_str(), 1000);
    }
    DWORD md = PIPE_READMODE_MESSAGE, n;
    SetNamedPipeHandleState(h, &md, nullptr, nullptr);
    static char b[TA_MSG];
    if (!WriteFile(h, q.data(), (DWORD)q.size(), &n, nullptr) || !ReadFile(h, b, sizeof b, &n, nullptr)) {
        err = TR("the server closed the connection, error ", "сервер оборвал связь, ошибка ") + std::to_string(GetLastError());
        CloseHandle(h);
        return 3;
    }
    CloseHandle(h);
    r.assign(b, n);
    return 0;
#else
    sockaddr_un a{};
    a.sun_family = AF_UNIX;
    if (name.size() >= sizeof a.sun_path) {
        err = TR("socket path is too long: ", "слишком длинный путь сокета ") + name;
        return 3;
    }
    memcpy(a.sun_path, name.c_str(), name.size() + 1);
    const int s = socket(AF_UNIX, SOCK_SEQPACKET | SOCK_CLOEXEC, 0);
    if (s < 0 || connect(s, (sockaddr *)&a, sizeof a)) {
        const int x = errno;
        if (s >= 0) close(s);
        err = x == ENOENT || x == ECONNREFUSED ? "" : TR("cannot open the socket: ", "сокет не открылся: ") + std::string(strerror(x));
        return 2;
    }
    static char b[TA_MSG];
    ssize_t n = -1;
    if (::send(s, q.data(), q.size(), MSG_NOSIGNAL) == (ssize_t)q.size()) n = ::recv(s, b, sizeof b, 0);  // в очереди ждём сколько нужно
    close(s);
    if (n <= 0) {
        err = TR("the server closed the connection", "сервер оборвал связь");
        return 3;
    }
    r.assign(b, (size_t)n);
    return 0;
#endif
}
