// [tachyscribe] Хост: wav, флаги речи, независимая нарезка по паузам и сжатие тишины (логика file.rs slices() и session.rs
// compress()).
#pragma once
#include "hostio.h"
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

struct Err : std::runtime_error {
    using std::runtime_error::runtime_error;
};  // ошибка файла или запроса: процесс жив
struct Media;
// где в файле лежат отсчёты, сколько их и сами отсчёты (отображение файла); md — звук ещё раскодируется
struct Wav {
    size_t off = 0, n = 0;
    const short * x = nullptr;
    Media * md = nullptr;
};
// wav 16 кГц моно s16 идёт прямым путём; false — всё остальное, этим займётся ffmpeg (media.h)
inline bool open_wav(const char * p, Wav & w) {
    FILE * f = fopen8(p, L"rb");
    if (!f) throw Err(std::string(TR("cannot open ", "не открыть ")) + p);
    _fseeki64(f, 0, SEEK_END);
    const size_t n = (size_t)_ftelli64(f);
    _fseeki64(f, 12, SEEK_SET);
    uint32_t sr = 0;
    uint16_t fm = 0, ch = 0, bits = 0;
    uint8_t h[8];
    char id[12] = {};
    _fseeki64(f, 0, SEEK_SET);
    if (fread(id, 1, 12, f) != 12 || memcmp(id, "RIFF", 4) || memcmp(id + 8, "WAVE", 4)) {
        fclose(f);
        return false;
    }
    for (size_t i = 12; i + 8 <= n && fread(h, 1, 8, f) == 8;) {
        uint32_t sz;
        memcpy(&sz, h + 4, 4);
        if (!memcmp(h, "fmt ", 4)) {
            uint8_t q[16];
            if (fread(q, 1, 16, f) != 16) break;
            memcpy(&fm, q, 2);
            memcpy(&ch, q + 2, 2);
            memcpy(&sr, q + 4, 4);
            memcpy(&bits, q + 14, 2);
        }
        if (!memcmp(h, "data", 4)) {
            if (sr != 16000 || ch != 1 || bits != 16 || (fm != 1 && fm != 0xFFFE)) {
                fclose(f);
                return false;
            }
            w.off = i + 8;
            w.n = std::min<size_t>(sz, n - i - 8) / 2;
            fclose(f);
            return true;
        }
        i += 8 + (size_t)sz + (sz & 1);
        _fseeki64(f, (long long)i, SEEK_SET);
    }
    fclose(f);
    return false;
}

// то же для wav в памяти (тело HTTP-запроса); длина data в потоковых записях бывает 0 или -1 — тогда до конца
inline bool mem_wav(const void * d, size_t n, Wav & w) {
    const uint8_t * p = (const uint8_t *)d;
    bool fmt = false;
    if (n < 12 || memcmp(p, "RIFF", 4) || memcmp(p + 8, "WAVE", 4)) return false;
    for (size_t i = 12; i + 8 <= n;) {
        uint32_t sz;
        memcpy(&sz, p + i + 4, 4);
        if (!memcmp(p + i, "fmt ", 4) && i + 24 <= n) {
            uint16_t f, c, b;
            uint32_t sr;
            memcpy(&f, p + i + 8, 2);
            memcpy(&c, p + i + 10, 2);
            memcpy(&sr, p + i + 12, 4);
            memcpy(&b, p + i + 22, 2);
            fmt = sr == 16000 && c == 1 && b == 16 && (f == 1 || f == 0xFFFE);
        }
        if (!memcmp(p + i, "data", 4)) {
            if (!fmt) return false;
            const size_t k = n - i - 8;
            w.off = i + 8;
            w.n = (sz ? std::min<size_t>(sz, k) : k) / 2;
            w.x = (const short *)(p + w.off);
            return true;
        }
        i += 8 + (size_t)sz + (sz & 1);
    }
    return false;
}

// Поля куска в кадрах 40 мс [2026-12-24]: LEAD — тишина перед речью (короче — модель глотает первые слова); TAIL — не меньше стольких кадров
// после речи (запаздывание модели 8 кадров), из них настоящей тишины до TAIL_REAL, дальше нули
static constexpr int LEAD = 20, TAIL = 12, TAIL_REAL = 4;

// куски [a, b) в кадрах 40 мс, не длиннее mx; режем в самой длинной паузе, вторая половина окна важнее.
// Можно звать по частям: known — сколько флагов уже известно, last — дальше звука нет; p — откуда продолжать. Кусок выдаётся, только если
// будущие флаги его не изменят
inline void slices(const std::vector<uint8_t> & v, int known, bool last, const Wav & w, int mx, int pz, int & p,
                   std::vector<std::pair<int, int>> & out) {
    const int n = known;
    for (;;) {
        int s = p;
        while (s < n && !v[s]) ++s;
        if (s >= n) {
            if (!last) p = std::max(p, n - LEAD);
            break;
        }
        const int a = std::max(p, s - LEAD), lim = std::min(a + mx, n);
        int i = s, end = 0, bw = 0, bp = 0;
        if (!last && a + mx + 80 >= n) break;
        while (i < lim) {
            if (v[i]) {
                ++i;
                continue;
            }
            int j = i;
            while (j < n && !v[j]) ++j;
            if (j - i >= pz || j == n) {
                end = j == n ? std::min(i + 20, n) : std::min(i + 20, std::max(i + (j - i) / 2, j - LEAD));
                break;
            }
            const int g = std::min(j - i, lim - i) * (i >= a + mx / 2 ? 4 : 1);
            if (g >= bw) {
                bw = g;
                bp = i + (j - i) / 2;
            }
            i = j;
        }
        if (!end) {
            if (lim == n)
                end = n;
            else if (bw > 0)
                end = std::min(bp, lim);
            else {  // речь без пауз: самый тихий кадр последних 3 с
                double be = 1e300;
                for (int f = lim - 75; f < lim; ++f) {
                    double e = 0;
                    for (int k = 0; k < 640; ++k) {
                        const double q = w.x[(size_t)f * 640 + k];
                        e += q * q;
                    }
                    if (e < be) {
                        be = e;
                        end = f;
                    }
                }
            }
        }
        end = std::min(end, a + mx);
        out.push_back({a, end});
        p = std::max(end, a + 1);
    }
}

// какие кадры 40 мс куска видит модель: ведущая тишина до 1 с, паузы длиннее 1.6 с -> 0.8 + 0.8 с
inline void compress(const std::vector<uint8_t> & v, int a, int b, std::vector<int> & keep) {
    int first = a;
    while (first < b && !v[first]) ++first;
    for (int i = a; i < b;) {
        if (v[i]) {
            keep.push_back(i++);
            continue;
        }
        int j = i;
        while (j < b && !v[j]) ++j;
        const bool lead = first >= b || i < first;
        for (int k = i; k < j; ++k)
            if ((lead ? j - k <= 25 : j - i <= 40 || k - i < 20 || j - k <= 20) || (j == b && k - i < 20)) keep.push_back(k);
        i = j;
    }
}

// строк 50 Гц у куска из f кадров 40 мс; кратно 64: внимание считает плитками по 8 строк, а в стеках ds = 8 это 64 строки на 50 Гц.
// Иначе кусок начинался бы с середины плитки, и текст зависел бы от раскладки по пачкам (--rows)
inline int seq_len(int f) {
    return (4 * f - 7) / 2;
}
inline int seq_rows(int f) {
    return (seq_len(f) + 4 + 63) / 64 * 64;
}
// хвост куска: лишняя тишина в конце keep срезается, возвращает число кадров нулей после неё. Место до границы 64 строк считается всё равно,
// поэтому хвост растёт до неё, но не длиннее прежнего (вся тишина + 0.8 с)
inline int trim_tail(const std::vector<uint8_t> & v, std::vector<int> & keep) {
    const int nk = (int)keep.size();
    int ts = 0;
    while (ts < nk && !v[keep[nk - 1 - ts]]) ++ts;
    const int speech = nk - ts, mx = ts + 20;
    int q = std::min(TAIL, mx);
    while (q < mx && seq_rows(speech + q + 1) == seq_rows(speech + q)) ++q;
    const int zeros = std::max(0, q - std::min(ts, TAIL_REAL));
    keep.resize(speech + q - zeros);
    return zeros;
}
