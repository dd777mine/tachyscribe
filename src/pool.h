// [tachyscribe] Пул языковых моделей: у каждой свой блок весов в видеопамяти, кэш и словарь; рабочие буферы движка общие.
// Модель в движке меняется обменом: структура Weights — это указатели на блок весов, поэтому смена модели не стоит ничего.
#pragma once
#include "engine.h"
#include <memory>

// веса модели вне движка: то же, что Engine держит про свою текущую модель
struct Held {
    Weights w;
    std::vector<std::string> pieces;
    MapFile cache;
    const uint8_t * wsrc = nullptr;
    uint8_t *wdst = nullptr, *wbase = nullptr;
    size_t wn = 0, wsize = 0;
    std::string cpath;
    std::string tzf;  // путь модели: остаётся за местом пула, не меняется обменом
};

// обменять модель движка и модель места пула
inline void trade(Engine & e, Held & h) {
    std::swap(static_cast<Weights &>(e), h.w);
    e.pieces.swap(h.pieces);
    std::swap(e.cache.p, h.cache.p);
    std::swap(e.cache.n, h.cache.n);
    e.cache.heat.swap(h.cache.heat);
    std::swap(e.wsrc, h.wsrc);
    std::swap(e.wdst, h.wdst);
    std::swap(e.wbase, h.wbase);
    std::swap(e.wn, h.wn);
    std::swap(e.wsize, h.wsize);
    std::swap(e.cpath, h.cpath);
}

struct Pool {
    std::vector<std::unique_ptr<Held>> m;
    int cur = 0;  // модель m[cur] сейчас в движке, само место пусто
    struct Lang {
        int k, j;
        std::string code;
    };  // язык пула: модель k, язык j в ней
    std::vector<Lang> langs;  // по порядку моделей; язык, который знают две модели, берётся у первой
    // место под модель; планы точности (gp, enc, fe, dec) — как у движка
    void add(const Engine & e, const std::string & tzf) {
        m.emplace_back(new Held);
        m.back()->w = static_cast<const Weights &>(e);
        m.back()->tzf = tzf;
    }
    void use(Engine & e, int k) {
        if (k == cur) return;
        trade(e, *m[cur]);
        trade(e, *m[k]);
        cur = k;
    }
    const char * tzf() const { return m[cur]->tzf.c_str(); }
    const Weights & of(const Engine & e, int k) const { return k == cur ? static_cast<const Weights &>(e) : m[k]->w; }
    // языки — после загрузки всех моделей (коды берутся из файлов)
    void index(const Engine & e) {
        langs.clear();
        for (int k = 0; k < (int)m.size(); ++k) {
            const Weights & w = of(e, k);
            for (int j = 0; j < w.nl; ++j)
                if (find(w.code[j]) < 0) langs.push_back({k, j, w.code[j]});
        }
    }
    int find(const std::string & code) const {
        for (int i = 0; i < (int)langs.size(); ++i)
            if (langs[i].code == code) return i;
        return -1;
    }
};
