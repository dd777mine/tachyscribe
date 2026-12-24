// [tachyscribe] Дочерние процессы (ffmpeg): запуск с каналами на stdout / stderr, чтение, ожидание. Все дети одной группы гаснут
// вместе с ней и вместе с нами: на Windows — задание (job) с KILL_ON_JOB_CLOSE, на Linux — список pid и PR_SET_PDEATHSIG.
#pragma once
#include "audio.h"
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>
#ifndef _WIN32
#include <cerrno>
#include <csignal>
#include <sys/prctl.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

#ifdef _WIN32
using Fd = HANDLE;
static const Fd NO_FD = nullptr;
#else
using Fd = int;
static const Fd NO_FD = -1;
#endif

// процесс: p — он сам, o — его stdout, e — stderr (NO_FD — выброшен)
struct Kid {
#ifdef _WIN32
    HANDLE p = nullptr;
#else
    pid_t p = 0;
#endif
    Fd o = NO_FD, e = NO_FD;
};

// прочитать до n байт; 0 — конец потока или ошибка
inline size_t fd_read(Fd f, void * d, size_t n) {
#ifdef _WIN32
    DWORD k = 0;
    return ReadFile(f, d, (DWORD)std::min<size_t>(n, 1u << 30), &k, nullptr) ? k : 0;
#else
    for (;;) {
        const ssize_t k = ::read(f, d, n);
        if (k >= 0) return (size_t)k;
        if (errno != EINTR) return 0;
    }
#endif
}
inline void fd_close(Fd & f) {
#ifdef _WIN32
    if (f) CloseHandle(f);
#else
    if (f >= 0) ::close(f);
#endif
    f = NO_FD;
}

// группа детей; kill — погасить всех сразу (отмена или выход)
struct Kids {
#ifdef _WIN32
    HANDLE job = nullptr;
    Kids() {
        job = CreateJobObjectA(nullptr, nullptr);
        JOBOBJECT_EXTENDED_LIMIT_INFORMATION li{};
        li.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
        SetInformationJobObject(job, JobObjectExtendedLimitInformation, &li, sizeof li);
    }
    ~Kids() {
        if (job) CloseHandle(job);
    }
    void kill() {
        if (job) TerminateJobObject(job, 1);
    }
#else
    std::mutex m;
    std::vector<pid_t> live;
    bool dead = false;
    Kids() {}  // явный: у hipcc неявный конструктор с std::mutex удалён
    ~Kids() { kill(); }
    void kill() {
        std::lock_guard<std::mutex> g(m);
        dead = true;
        for (pid_t p : live) ::kill(p, SIGKILL);
    }
    void add(pid_t p) {
        std::lock_guard<std::mutex> g(m);
        live.push_back(p);
        if (dead) ::kill(p, SIGKILL);
    }
    void gone(pid_t p) {
        std::lock_guard<std::mutex> g(m);
        for (size_t i = 0; i < live.size(); ++i)
            if (live[i] == p) {
                live.erase(live.begin() + (long)i);
                break;
            }
    }
#endif
    Kids(const Kids &) = delete;
    Kids & operator=(const Kids &) = delete;
};

// запустить a[0] из PATH с аргументами a; stdout — в канал, stderr — в канал (err) или в никуда. Не нашлось программы — исключение с
// текстом missing
inline Kid spawn(Kids & g, const std::vector<std::string> & a, bool err, const std::string & missing) {
    Kid q;
#ifdef _WIN32
    std::wstring c;  // командная строка: аргумент с пробелом или пустой — в кавычках
    for (auto & s : a) {
        if (!c.empty()) c += L' ';
        const bool qt = s.empty() || s.find_first_of(" \t\"") != std::string::npos;
        c += qt ? L"\"" + widen(s.c_str()) + L"\"" : widen(s.c_str());
    }
    SECURITY_ATTRIBUTES sa{sizeof sa, nullptr, TRUE};
    HANDLE ow = nullptr, ew = nullptr;
    if (!CreatePipe(&q.o, &ow, &sa, 1 << 20)) throw Err(TR("cannot create a pipe to ", "не создать канал к ") + a[0]);
    SetHandleInformation(q.o, HANDLE_FLAG_INHERIT, 0);
    if (err) {
        if (!CreatePipe(&q.e, &ew, &sa, 1 << 16)) throw Err(TR("cannot create a pipe to ", "не создать канал к ") + a[0]);
        SetHandleInformation(q.e, HANDLE_FLAG_INHERIT, 0);
    } else
        ew = CreateFileW(L"NUL", GENERIC_WRITE, FILE_SHARE_WRITE | FILE_SHARE_READ, &sa, OPEN_EXISTING, 0, nullptr);
    // наследуются только эти два описателя: иначе соседний процесс держал бы чужой канал открытым
    HANDLE hs[2] = {ow, ew};
    SIZE_T k = 0;
    InitializeProcThreadAttributeList(nullptr, 1, 0, &k);
    std::vector<uint8_t> al(k);
    auto * L = (LPPROC_THREAD_ATTRIBUTE_LIST)al.data();
    InitializeProcThreadAttributeList(L, 1, 0, &k);
    UpdateProcThreadAttribute(L, 0, PROC_THREAD_ATTRIBUTE_HANDLE_LIST, hs, sizeof hs, nullptr, nullptr);
    STARTUPINFOEXW si{};
    si.StartupInfo.cb = sizeof si;
    si.StartupInfo.dwFlags = STARTF_USESTDHANDLES;
    si.StartupInfo.hStdOutput = ow;
    si.StartupInfo.hStdError = ew;
    si.lpAttributeList = L;
    PROCESS_INFORMATION pi{};
    const BOOL r = CreateProcessW(nullptr, &c[0], nullptr, nullptr, TRUE, CREATE_NO_WINDOW | CREATE_SUSPENDED | EXTENDED_STARTUPINFO_PRESENT,
                                  nullptr, nullptr, &si.StartupInfo, &pi);
    const DWORD er = GetLastError();
    DeleteProcThreadAttributeList(L);
    CloseHandle(ow);
    CloseHandle(ew);
    if (!r) {
        fd_close(q.o);
        fd_close(q.e);
        throw Err(er == ERROR_FILE_NOT_FOUND ? missing : a[0] + TR(" did not start, error ", " не запустился, ошибка ") + std::to_string(er));
    }
    AssignProcessToJobObject(g.job, pi.hProcess);
    ResumeThread(pi.hThread);
    CloseHandle(pi.hThread);
    q.p = pi.hProcess;
#else
    int o[2], e[2] = {-1, -1}, x[2];  // x — канал «exec не удался»: закрывается сам при успешном exec
    if (pipe2(o, O_CLOEXEC) || (err && pipe2(e, O_CLOEXEC)) || pipe2(x, O_CLOEXEC)) throw Err(TR("cannot create a pipe to ", "не создать канал к ") + a[0]);
    fcntl(o[1], F_SETPIPE_SZ, 1 << 20);  // как на Windows; не дали — не беда
    std::vector<char *> av;
    for (auto & s : a) av.push_back((char *)s.c_str());
    av.push_back(nullptr);
    // vfork, не fork: fork на миг делает все страницы процесса «копировать при записи» (только чтение), и если GPU в это время пишет в
    // память хоста (прогрев карты идёт параллельно с ffmpeg), gfx90c (xnack-) падает: «Write access to a read-only page»
    // (LOG 2026-12-07). vfork не копирует память; ребёнок до exec делает только prctl/open/dup2/execvp/write/_exit
    const pid_t parent = getpid(), p = vfork();
    if (p == 0) {
        prctl(PR_SET_PDEATHSIG, SIGKILL);
        if (getppid() != parent) _exit(127);
        const int nul = ::open("/dev/null", O_RDWR);
        dup2(nul, 0);
        dup2(o[1], 1);
        dup2(err ? e[1] : nul, 2);
        execvp(av[0], av.data());
        const int z = errno;
        if (::write(x[1], &z, sizeof z) < 0) {}
        _exit(127);
    }
    ::close(o[1]);
    if (err) ::close(e[1]);
    ::close(x[1]);
    int z = 0;
    const ssize_t got = p > 0 ? ::read(x[0], &z, sizeof z) : 0;
    ::close(x[0]);
    if (p < 0 || got == (ssize_t)sizeof z) {
        if (p > 0) waitpid(p, nullptr, 0);
        ::close(o[0]);
        if (err) ::close(e[0]);
        throw Err(p > 0 && z == ENOENT ? missing : a[0] + TR(" did not start: ", " не запустился: ") + strerror(p < 0 ? errno : z));
    }
    g.add(p);
    q.p = p;
    q.o = o[0];
    q.e = err ? e[0] : -1;
#endif
    return q;
}

// дождаться конца (kill — сначала погасить) и закрыть каналы
inline void reap(Kids & g, Kid & q, bool kill = false) {
#ifdef _WIN32
    (void)g;
    if (kill) TerminateProcess(q.p, 1);
    WaitForSingleObject(q.p, INFINITE);
    CloseHandle(q.p);
#else
    if (kill) ::kill(q.p, SIGKILL);
    while (waitpid(q.p, nullptr, 0) < 0 && errno == EINTR) {}
    g.gone(q.p);
#endif
    fd_close(q.o);
    fd_close(q.e);
}
