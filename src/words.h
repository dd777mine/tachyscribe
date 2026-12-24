// [tachyscribe] Слова с тайм-кодами и субтитры. Времена — в кадрах 40 мс от начала файла.
// Логика времён — text.rs spans() из tinyasr (GPL-3.0): слово пишется моделью позже звука на LAG, края слова подрезаются по флагам речи.
#pragma once
#include "audio.h"

// [a, b); brk — первое слово куска; c — средний log p токенов (каскад); lg — язык, если слово пересчитано другой моделью
struct Word {
    std::string t;
    int a, b;
    bool brk;
    float c = 0;
    std::string lg;
};
static constexpr int LAG = 8;  // 0.32 с: запаздывание модели, измерено авторами tinyasr

// есть ли в куске словаря буква или цифра: знаки препинания модель часто пишет только после паузы, конец слова по ним не мерим
inline bool letter(const std::string & s) {
    for (size_t i = 0; i < s.size();) {
        const uint8_t c = s[i];
        const int n = c < 0x80 ? 1 : c < 0xE0 ? 2 : c < 0xF0 ? 3 : 4;
        uint32_t u = n == 1 ? c : c & (0xFF >> (n + 1));
        for (int k = 1; k < n && i + k < s.size(); ++k) u = u << 6 | (s[i + k] & 63);
        i += n;
        if (u < 0x80 ? (u >= '0' && u <= '9') || ((u | 32) >= 'a' && (u | 32) <= 'z')
                     : u >= 0xC0 && !(u >= 0x2000 && u < 0x2C00) && !(u >= 0x3000 && u < 0x3040) && u != 0x60C && u != 0x61B &&
                               u != 0x61F && u != 0x964 && u != 0x965 && !(u >= 0x17D4 && u <= 0x17DA) && !(u >= 0xFF00 && u < 0xFF10))
            return true;
    }
    return false;
}

// как модель пишет язык: eou — номер токена «конец реплики» (-1 — нет такого; тогда 12 — обычная кавычка), qa / qb — кавычки языка вместо «
// » (пусто — как есть)
struct Spell {
    int eou = 12;
    std::string qa, qb;
};
inline void quotes(std::string & t, const Spell & sp) {  // как show_quotes() у tinyasr (text.rs, GPL-3.0)
    if (sp.qa.empty()) return;
    for (size_t k; (k = t.find("\xC2\xAB")) != std::string::npos;) t.replace(k, 2, sp.qa);
    for (size_t k; (k = t.find("\xC2\xBB")) != std::string::npos;) t.replace(k, 2, sp.qb);
}

// tk — токены кусков (номер | кадр куска << 16), sl — куски, v — флаги речи
// lp — log p токенов (каскад языков): слово получит среднее
inline std::vector<Word> timed(const std::vector<std::vector<int>> & tk, const std::vector<std::pair<int, int>> & sl,
                               const std::vector<uint8_t> & v, const std::vector<std::string> & pieces, const Spell & sp,
                               const std::vector<std::vector<float>> * lp = nullptr) {
    std::vector<Word> out;
    std::vector<int> keep;
    int from = 0;
    std::vector<uint8_t> st(pieces.size()), lt(pieces.size());
    for (size_t i = 0; i < pieces.size(); ++i) {
        st[i] = !pieces[i].compare(0, 3, "\xE2\x96\x81");
        lt[i] = letter(pieces[i]);
    }
    auto on = [&](int f) {
        return f >= 0 && f < (int)v.size() && v[f];
    };
    for (size_t s = 0; s < tk.size(); ++s) {
        if (tk[s].empty()) continue;
        keep.clear();
        compress(v, sl[s].first, sl[s].second, keep);
        const int nk = (int)keep.size();
        if (!nk) continue;
        bool first = true;
        std::string w;
        int f0 = 0, f1 = 0, nc = 0;
        float sc = 0;
        auto flush = [&] {  // кадры модели -> кадры файла: сдвиг на запаздывание ещё до возврата вырезанной тишины
            if (w.empty()) return;
            const int ka = std::min(std::max(f0 - LAG, 0), nk - 1), kb = std::min(std::max(f1 - LAG, ka), nk - 1);
            int a = std::max(keep[ka], from), b = std::max(keep[kb] + 1, a + 1);
            while (b - a > 1 && !on(a)) ++a;
            while (b - a > 1 && !on(b - 1)) --b;
            if (!first && a - out.back().b <= 3) out.back().b = a;  // короткий промежуток между словами закрыть
            quotes(w, sp);
            out.push_back({w, a, b, first});
            out.back().c = nc ? sc / nc : 0;
            from = b;
            first = false;
            w.clear();
            nc = 0;
            sc = 0;
        };
        for (size_t i = 0; i < tk[s].size(); ++i) {
            // «конец реплики», не текст
            const int q = tk[s][i], id = q & 0xffff, f = (int)((uint32_t)q >> 16);
            if (id == sp.eou) continue;
            const float c = lp && s < lp->size() && i < (*lp)[s].size() ? (*lp)[s][i] : 0;
            if (st[id]) {
                flush();
                w = pieces[id].substr(3);
                f0 = f1 = f;
                sc = c;
                nc = 1;
                continue;
            }
            if (w.empty()) f0 = f1 = f;
            w += pieces[id];
            if (lt[id]) f1 = f;
            sc += c;
            ++nc;
        }
        flush();
    }
    return out;
}

inline int chars(const std::string & s) {
    int n = 0;
    for (char c : s) n += (c & 0xC0) != 0x80;
    return n;
}
inline bool ends(const std::string & s) {  // конец предложения, в том числе перед закрывающей кавычкой
    std::string t = s;
    if (!t.empty() && t.back() == '"')
        t.pop_back();
    else if (t.size() > 1 && !t.compare(t.size() - 2, 2, "\xC2\xBB"))
        t.resize(t.size() - 2);
    if (t.empty()) return false;
    const char c = t.back();
    if (c == '.' || c == '?' || c == '!') return true;
    if (t.size() < 3) return t.size() == 2 && t == "\xD8\x9F";
    const std::string e = t.substr(t.size() - 3);
    return e == "\xE2\x80\xA6" || e == "\xE3\x80\x82" || e == "\xEF\xBC\x9F" || e == "\xEF\xBC\x81" || e == "\xE0\xA5\xA4" ||
           e == "\xE1\x9F\x94" || e.compare(1, 2, "\xD8\x9F") == 0;
}

struct Cue {
    size_t i, j;
    int a, b;
};  // слова [i, j)
// фразы: новая — после паузы от 0.8 с, после конца предложения или когда не влезает; mc — знаков, mt — кадров, es — со скольки знаков
// резать по концу предложения
// brk — ещё и на границе кусков
inline std::vector<Cue> cues(const std::vector<Word> & w, int mc, int mt, int es, bool brk = false) {
    std::vector<Cue> o;
    for (size_t i = 0; i < w.size();) {
        size_t j = i, soft = 0;
        int n = 0;
        for (; j < w.size(); ++j) {
            const int l = chars(w[j].t) + (j > i);
            if (j > i) {
                if (w[j].a - w[j - 1].b >= 20 || (brk && w[j].brk) || (n >= es && ends(w[j - 1].t))) break;
                if (n + l > mc || w[j].b - w[i].a > mt) {
                    if (soft > i) j = soft;
                    break;
                }
                // при нехватке места лучше резать по запятой
                const char c = w[j - 1].t.back();
                if (n * 2 >= mc && (c == ',' || c == ';' || c == ':')) soft = j;
            }
            n += l;
        }
        o.push_back({i, j, w[i].a, w[j - 1].b});
        i = j;
    }
    return o;
}

struct Text {  // сборка файла в памяти, без printf: слов десятки тысяч
    std::string s;
    void num(int v, int w) {
        char b[12];
        int k = 0;
        do b[k++] = (char)('0' + v % 10);
        while ((v /= 10) || k < w);
        while (k) s += b[--k];
    }
    void clock(int f, char d) {
        const int ms = f * 40;
        num(ms / 3600000, 2);
        s += ':';
        num(ms / 60000 % 60, 2);
        s += ':';
        num(ms / 1000 % 60, 2);
        s += d;
        num(ms % 1000, 3);
    }
    void sec(int f) {
        num(f / 25, 1);
        s += '.';
        num(f % 25 * 4, 2);
    }
    void str(const std::string & t) {
        for (char c : t) {
            if (c == '"' || c == '\\') {
                s += '\\';
                s += c;
            } else if ((uint8_t)c < 32)
                s += ' ';
            else
                s += c;
        }
    }
};
// слова через пробел; wrap — со скольки знаков делить на две строки
inline void phrase(std::string & s, const std::vector<Word> & w, size_t i, size_t j, int wrap, bool json) {
    int n = -1;
    for (size_t k = i; k < j; ++k) n += chars(w[k].t) + 1;
    size_t cut = 0;
    if (n > wrap) {
        int c = 0, best = 1 << 30;
        for (size_t k = i; k + 1 < j; ++k) {
            c += chars(w[k].t) + 1;
            const int d = std::abs(2 * c - n);
            if (d < best) {
                best = d;
                cut = k + 1;
            }
        }
    }
    Text q;
    for (size_t k = i; k < j; ++k) {
        if (k > i) q.s += k == cut ? '\n' : ' ';
        if (json)
            q.str(w[k].t);
        else
            q.s += w[k].t;
    }
    s += q.s;
}
inline std::string srt(const std::vector<Word> & w, bool vtt) {
    Text o;
    if (vtt) o.s = "WEBVTT\n\n";
    const auto c = cues(w, 84, 175, 20);  // две строки по 42 знака, до 7 с
    for (size_t k = 0; k < c.size(); ++k) {
        // короткую фразу показать хотя бы 1 с
        int b = std::max(c[k].b, c[k].a + 25);
        if (k + 1 < c.size()) b = std::max(c[k].a + 1, std::min(b, c[k + 1].a));
        if (!vtt) {
            o.num((int)k + 1, 1);
            o.s += '\n';
        }
        o.clock(c[k].a, vtt ? '.' : ',');
        o.s += " --> ";
        o.clock(b, vtt ? '.' : ',');
        o.s += '\n';
        phrase(o.s, w, c[k].i, c[k].j, 42, false);
        o.s += "\n\n";
    }
    return o.s;
}
inline std::string json(const std::vector<Word> & w, double dur, const char * lang) {  // поля — как у Whisper
    Text o;
    o.s = "{\"language\":\"";
    o.s += lang;
    o.s += "\",\"duration\":";
    o.sec((int)(dur * 25 + .5));
    o.s += ",\"segments\":[";
    const auto c = cues(w, 1 << 30, 750, 1);
    for (size_t k = 0; k < c.size(); ++k) {
        o.s += k ? ",\n" : "\n";
        o.s += "{\"id\":";
        o.num((int)k, 1);
        o.s += ",\"start\":";
        o.sec(c[k].a);
        o.s += ",\"end\":";
        o.sec(c[k].b);
        o.s += ",\"text\":\"";
        phrase(o.s, w, c[k].i, c[k].j, 1 << 30, true);
        o.s += "\",\"words\":[";
        for (size_t i = c[k].i; i < c[k].j; ++i) {
            if (i > c[k].i) o.s += ',';
            o.s += "{\"word\":\"";
            o.str(w[i].t);
            o.s += "\",\"start\":";
            o.sec(w[i].a);
            o.s += ",\"end\":";
            o.sec(w[i].b);
            o.s += '}';
        }
        o.s += "]}";
    }
    o.s += "\n]}\n";
    return o.s;
}
