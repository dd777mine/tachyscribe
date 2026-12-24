// [tachyscribe] Каскад языков для смешанных файлов: весь файл уже разобран моделью его основного языка; неуверенные места
// (подряд слова с низким log p) расширяются до пауз, tinylid слушает их одной пачкой, и только куски на другом языке пула
// пересчитываются его моделью. Слова этих кусков заменяют слова основной модели по времени.
#pragma once
#include "session.h"

struct Cascade {
    float thr = -0.7f;  // слово неуверенное, если средний log p его токенов ниже (p ~ 0.5)
    int win = 6, need = 3;  // место подозрительное, если среди win слов подряд неуверенных не меньше need
    float lid_p = 0.6f;  // tinylid должен быть уверен в другом языке не меньше чем на столько
    int max_spans = 48;  // столько мест, самых неуверенных, проверяет tinylid за один раз
    // что сделано — для журнала
    int spans = 0, moved = 0;
    double sec = 0, ms = 0, lid = 0;
    std::string langs;  // lid — поиск мест и tinylid
};

// места [a, b) в кадрах 40 мс: подряд неуверенные слова, края — до пауз (до 1 с в каждую сторону), от 1 с до 30 с
inline std::vector<std::pair<int, int>> suspects(const std::vector<Word> & w, const std::vector<uint8_t> & vf, const Cascade & c) {
    const int n = (int)w.size();
    std::vector<uint8_t> low(n), sus(n, 0);
    for (int i = 0; i < n; ++i) low[i] = w[i].c < c.thr;
    for (int i = 0; i + c.win <= n; ++i) {
        int k = 0;
        for (int j = i; j < i + c.win; ++j) k += low[j];
        if (k >= c.need)
            for (int j = i; j < i + c.win; ++j) sus[j] |= low[j];
    }
    std::vector<std::pair<int, int>> r;
    for (int i = 0; i < n;) {
        if (!sus[i]) {
            ++i;
            continue;
        }
        // разрыв до 2 с и одно уверенное слово — то же место
        int j = i;
        while (j + 1 < n && (sus[j + 1] || (j + 2 < n && sus[j + 2] && w[j + 2].a - w[j].b < 50))) ++j;
        int a = w[i].a, b = w[j].b;
        auto on = [&](int f) {
            return f >= 0 && f < (int)vf.size() && vf[f];
        };
        for (int k = 0; k < 25 && on(a - 1); ++k) --a;
        for (int k = 0; k < 25 && on(b); ++k) ++b;
        r.push_back({a, b});
        i = j + 1;
    }
    // речь без слов: чужая модель на незнакомом языке часто молчит. Участки речи по флагам VAD (паузы до 0.8 с внутри),
    // где слов меньше одного на 1.5 с
    const int nf = (int)vf.size();
    size_t wi = 0;
    for (int f = 0; f < nf;) {
        if (!vf[f]) {
            ++f;
            continue;
        }
        int e = f, z = 0;
        while (e < nf && z < 20) {
            z = vf[e] ? 0 : z + 1;
            ++e;
        }
        e -= z;
        while (wi < w.size() && w[wi].b <= f) ++wi;
        int k = 0;
        for (size_t q = wi; q < w.size() && w[q].a < e; ++q) ++k;
        if (e - f >= 25 && k * 1.5 < (e - f) * 0.04) r.push_back({f, e});
        f = e + 1;
    }
    // слить пересекающиеся, порезать до 30 с, отбросить короче 1 с
    std::sort(r.begin(), r.end());
    std::vector<std::pair<int, int>> m, o;
    for (auto & q : r)
        if (!m.empty() && q.first <= m.back().second + 10)
            m.back().second = std::max(m.back().second, q.second);
        else
            m.push_back(q);
    for (auto & q : m)
        for (int x = q.first; x < q.second; x += 750)
            if (std::min(q.second, x + 750) - x >= 25) o.push_back({x, std::min(q.second, x + 750)});
    return o;
}

// words — слова основного прохода (с log p) по всему файлу; main — код его языка. Возвращает, сколько мест пересчитано
inline void cascade(Session & s, const Wav & w, const Opts & o, std::vector<Word> & words, const std::string & main, Cascade & c) {
    const auto t0 = Session::clk::now();
    auto sp = suspects(words, s.vf, c);
    c.spans = (int)sp.size();
    if (sp.empty() || !s.lid.ok) {
        c.ms = Session::ms(t0);
        return;
    }
    // самые неуверенные — первыми
    {  // оценка места — средний log p его слов (речь без слов — самое подозрительное); места и слова идут по времени — один проход
        std::vector<std::pair<double, std::pair<int, int>>> sc;
        size_t i = 0;
        for (auto & q : sp) {
            while (i < words.size() && words[i].a < q.first) ++i;
            double z = 0;
            int k = 0;
            for (size_t j = i; j < words.size() && words[j].a < q.second; ++j)
                if (words[j].b <= q.second) {
                    z += words[j].c;
                    ++k;
                }
            sc.push_back({k ? z / k : -10.0, q});
        }
        std::stable_sort(sc.begin(), sc.end(), [](auto & x, auto & y) { return x.first < y.first; });
        if ((int)sc.size() > c.max_spans) sc.resize(c.max_spans);
        sp.clear();
        for (auto & q : sc) sp.push_back(q.second);
        std::sort(sp.begin(), sp.end());
    }
    // tinylid: окно на место — его середина, до 6.4 с (окно 3.2 с проверено: на склейке языков расхождение 28% против 14%)
    const int W = (int)sp.size(), LW = Lid::L;
    std::vector<short> a((size_t)W * LW, 0);
    std::vector<int> n(W);
    for (int k = 0; k < W; ++k) {
        const size_t s0 = (size_t)sp[k].first * 640, s1 = std::min(w.n, (size_t)sp[k].second * 640), len = s1 > s0 ? s1 - s0 : 0,
                     take = std::min(len, (size_t)LW), from = s0 + (len - take) / 2;
        n[k] = (int)take;
        if (take) memcpy(&a[(size_t)k * LW], w.x + from, take * 2);
    }
    // язык -> места
    const auto pr = s.lid.predict(a, n, LW);
    const auto ok = s.pool_ok();
    std::map<std::string, std::vector<int>> to;
    for (int k = 0; k < W; ++k) {
        const auto r = s.lid.restrict(&pr[(size_t)k * s.lid.nl], ok);
        int b = -1;
        for (int i = 0; i < s.lid.nl; ++i)
            if (ok[i] && (b < 0 || r[i] > r[b])) b = i;
        if (b >= 0 && s.lid.langs[b] != main && r[b] >= c.lid_p && n[k] >= 16000) to[s.lid.langs[b]].push_back(k);
    }
    c.lid = Session::ms(t0);
    for (auto & q : to) {
        const auto tq = Session::clk::now();
        // куски подряд с паузой 1.2 с: нарезка разделит их по паузе, а кадры слов переводятся обратно по таблице сдвигов
        const size_t gap = 19200;
        std::vector<short> buf;
        std::vector<std::pair<size_t, int>> at;  // (начало в buf, кадр файла)
        for (int k : q.second) {
            const size_t s0 = (size_t)sp[k].first * 640, s1 = std::min(w.n, (size_t)sp[k].second * 640);
            at.push_back({buf.size(), sp[k].first});
            buf.insert(buf.end(), w.x + s0, w.x + s1);
            buf.insert(buf.end(), gap, 0);
        }
        Wav sub;
        sub.x = buf.data();
        sub.n = buf.size();
        Stat t;
        s.pick(s.pool.find(q.first));
        s.e.conf = false;
        const auto tk = s.run(sub, o, t);
        auto nw = timed(tk, s.p_sl(), s.vf, s.e.pieces, s.spell());
        std::vector<Word> put;
        for (auto & x : nw) {
            int j = (int)at.size() - 1;
            while (j > 0 && (size_t)x.a * 640 < at[j].first) --j;
            const int d = at[j].second - (int)(at[j].first / 640);
            x.a += d;
            x.b += d;
            x.lg = q.first;
            put.push_back(x);
        }
        for (int k : q.second) {  // слова основной модели в пересчитанных местах убрать
            words.erase(std::remove_if(words.begin(), words.end(),
                                       [&](const Word & x) {
                                           const int m = (x.a + x.b) / 2;
                                           return m >= sp[k].first && m < sp[k].second;
                                       }),
                        words.end());
            c.sec += (sp[k].second - sp[k].first) * 0.04;
            ++c.moved;
        }
        for (size_t i = 0; i < put.size(); ++i) put[i].brk = i == 0 || put[i].a - put[i - 1].b > 20;
        words.insert(words.end(), put.begin(), put.end());
        char z[64];
        snprintf(z, sizeof z, TR(" %.0f s in %.0f ms", " %.0f с за %.0f мс"), buf.size() / 16000.0, Session::ms(tq));
        c.langs += (c.langs.empty() ? "" : ",") + q.first + z;
    }
    std::stable_sort(words.begin(), words.end(), [](const Word & x, const Word & y) { return x.a < y.a; });
    for (size_t i = 1; i < words.size(); ++i)
        if (words[i].lg != words[i - 1].lg) words[i].brk = true;  // смена языка — новая фраза
    c.ms = Session::ms(t0);
}
