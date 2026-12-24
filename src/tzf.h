// [tachyscribe] Загрузчик .tzf (TZF2..TZF7): настройки, тензоры (веса разворачиваются во float), словарь.
#pragma once
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>
#include "ui.h"

struct Tensor {
    std::vector<int> d;
    std::vector<float> v;
    int rows() const { return d.empty() ? 1 : d[0]; }
    int cols() const { return (int)(v.size() / rows()); }
};

struct Tzf {
    std::map<std::string, int> cfg;
    std::map<std::string, std::string> text;
    std::map<std::string, Tensor> t;
    std::vector<std::string> pieces;

    const Tensor & get(const std::string & k) const {
        auto i = t.find(k);
        if (i == t.end()) {
            fprintf(stderr, TR("[tachyscribe] missing tensor %s\n", "[tachyscribe] нет тензора %s\n"), k.c_str());
            exit(1);
        }
        return i->second;
    }
    int c(const std::string & k) const { return cfg.at(k); }
    int c(const char * k, int s) const { return cfg.at(std::string(k) + "." + std::to_string(s)); }

    static float f16(uint16_t h) {
        const uint32_t s = (uint32_t)(h >> 15) << 31;
        int e = (h >> 10) & 31;
        uint32_t m = h & 1023, b;
        if (e == 0) {
            if (!m)
                b = s;
            else {
                e = 113;
                while (!(m & 1024)) {
                    m <<= 1;
                    --e;
                }
                b = s | ((uint32_t)e << 23) | ((m & 1023) << 13);
            }
        } else if (e == 31)
            b = s | 0x7f800000u | (m << 13);
        else
            b = s | ((uint32_t)(e + 112) << 23) | (m << 13);
        float f;
        memcpy(&f, &b, 4);
        return f;
    }

    void load(const char * path) {
        FILE * f = fopen(path, "rb");
        if (!f) {
            fprintf(stderr, TR("[tachyscribe] cannot open %s\n", "[tachyscribe] не открыть %s\n"), path);
            exit(1);
        }
        fseek(f, 0, SEEK_END);
        const size_t n = ftell(f);
        fseek(f, 0, SEEK_SET);
        std::vector<uint8_t> b(n);
        if (fread(b.data(), 1, n, f) != n) exit(1);
        fclose(f);
        size_t p = 0;
        auto take = [&](size_t k) {
            if (p + k > n) {
                fprintf(stderr, TR("[tachyscribe] the .tzf file is truncated\n", "[tachyscribe] .tzf обрезан\n"));
                exit(1);
            }
            const uint8_t * r = &b[p];
            p += k;
            return r;
        };
        auto u8 = [&] {
            return (int)*take(1);
        };
        auto u16 = [&] {
            const uint8_t * q = take(2);
            return q[0] | q[1] << 8;
        };
        auto u32 = [&] {
            uint32_t v;
            memcpy(&v, take(4), 4);
            return v;
        };
        auto str = [&] {
            const int k = u16();
            return std::string((const char *)take(k), k);
        };
        auto align = [&] {
            p = (p + 3) & ~(size_t)3;
        };
        const uint8_t * mg = take(4);
        if (memcmp(mg, "TZF", 3) || mg[3] < '3') {
            fprintf(stderr, TR("[tachyscribe] TZF3 or newer is required\n", "[tachyscribe] нужен TZF3+\n"));
            exit(1);
        }
        for (uint32_t i = u32(); i--;) {
            std::string k = str();
            cfg[k] = (int)u32();
        }
        for (uint32_t i = u32(); i--;) {
            std::string k = str();
            text[k] = str();
        }
        for (uint32_t i = u32(); i--;) {
            std::string k = str();
            const int isint = u8(), nd = u8();
            Tensor T;
            size_t cnt = 1;
            for (int j = 0; j < nd; ++j) {
                T.d.push_back((int)u32());
                cnt *= T.d.back();
            }
            T.v.resize(cnt);
            if (!isint) {
                align();
                memcpy(T.v.data(), take(cnt * 4), cnt * 4);
                t[k] = std::move(T);
                continue;
            }
            const int bits = u8(), g = (int)u32(), st = u8();
            align();
            const int rows = T.d[0], cols = (int)(cnt / rows), row = (cols + g - 1) / g * g;
            const uint8_t * q = take(bits == 8 ? (size_t)rows * row : ((size_t)rows * row + 1) / 2);
            align();
            const int ng = row / g;
            const uint8_t * s = take((size_t)rows * ng * (st == 1 ? 2 : 4));
            for (int r = 0; r < rows; ++r)
                for (int c = 0; c < cols; ++c) {
                    const size_t ix = (size_t)r * row + c, is = (size_t)r * ng + c / g;
                    float sc;
                    if (st == 1) {
                        uint16_t h;
                        memcpy(&h, s + is * 2, 2);
                        sc = f16(h);
                    } else
                        memcpy(&sc, s + is * 4, 4);
                    const int code = bits == 8 ? (int)(int8_t)q[ix] : (int)((ix & 1) ? q[ix / 2] >> 4 : q[ix / 2] & 15) - 8;
                    T.v[(size_t)r * cols + c] = code * sc;
                }
            t[k] = std::move(T);
        }
        for (uint32_t i = u32(); i--;) pieces.push_back(str());
    }
};
