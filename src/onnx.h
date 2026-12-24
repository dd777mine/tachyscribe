// [tachyscribe] Минимальный разбор ONNX (protobuf): все float-тензоры файла по имени, включая узлы Constant и ветви If.
#pragma once
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include "ui.h"
#include <string>
#include <vector>

struct Onnx {
    std::map<std::string, std::vector<float>> t;
    struct Rd {
        const uint8_t *p, *e;
        uint64_t var() {
            uint64_t v = 0;
            for (int s = 0; p < e && s < 64; s += 7) {
                const uint8_t c = *p++;
                v |= (uint64_t)(c & 127) << s;
                if (c < 128) break;
            }
            return v;
        }
        // следующее поле: номер, для длины — границы содержимого, для числа — val
        bool next(int & num, int & wt, uint64_t & val, Rd & sub) {
            if (p >= e) return false;
            const uint64_t k = var();
            num = (int)(k >> 3);
            wt = (int)(k & 7);
            val = 0;
            sub = {p, p};
            if (wt == 0)
                val = var();
            else if (wt == 1)
                p += 8;
            else if (wt == 5)
                p += 4;
            else if (wt == 2) {
                const uint64_t n = var();
                if (n > (uint64_t)(e - p)) {
                    p = e;
                    return false;
                }
                sub = {p, p + n};
                p += n;
            } else {
                p = e;
                return false;
            }
            return true;
        }
        std::string str() const { return std::string((const char *)p, e - p); }
    };
    static std::pair<std::string, std::vector<float>> tensor(Rd r) {
        std::string name;
        std::vector<float> v;
        int ty = 0, n, w;
        uint64_t x;
        Rd s;
        Rd raw{nullptr, nullptr};
        while (r.next(n, w, x, s)) {
            if (n == 2)
                ty = (int)x;
            else if (n == 8)
                name = s.str();
            else if (n == 9)
                raw = s;
            else if (n == 4 && w == 2) {
                v.resize((s.e - s.p) / 4);
                memcpy(v.data(), s.p, v.size() * 4);
            }
        }
        if (ty != 1)
            v.clear();
        else if (raw.p) {
            v.resize((raw.e - raw.p) / 4);
            memcpy(v.data(), raw.p, v.size() * 4);
        }
        return {name, v};
    }
    void graph(Rd r, int depth) {
        int n, w;
        uint64_t x;
        Rd s;
        while (depth < 8 && r.next(n, w, x, s)) {
            if (n == 5) {
                auto q = tensor(s);
                t[q.first] = std::move(q.second);
                continue;
            }
            if (n != 1) continue;
            std::string op, out;
            std::vector<float> val;
            bool has = false;
            int an, aw, bn, bw;
            uint64_t ax, bx;
            Rd a, b;
            Rd nd = s;
            while (nd.next(an, aw, ax, a)) {
                if (an == 2 && out.empty())
                    out = a.str();
                else if (an == 4)
                    op = a.str();
                else if (an == 5)
                    while (a.next(bn, bw, bx, b)) {
                        if (bn == 5 && bw == 2) {
                            val = tensor(b).second;
                            has = true;
                        } else if (bn == 6 && bw == 2)
                            graph(b, depth + 1);
                    }
            }
            if (op == "Constant" && has) t[out] = std::move(val);
        }
    }
    void load(const char * path) {
        FILE * f = fopen(path, "rb");
        if (!f) {
            fprintf(stderr, TR("[tachyscribe] cannot open %s\n", "[tachyscribe] не открыть %s\n"), path);
            exit(1);
        }
        fseek(f, 0, SEEK_END);
        std::vector<uint8_t> b(ftell(f));
        fseek(f, 0, SEEK_SET);
        if (fread(b.data(), 1, b.size(), f) != b.size()) exit(1);
        fclose(f);
        Rd r{b.data(), b.data() + b.size()}, s;
        int n, w;
        uint64_t x;
        while (r.next(n, w, x, s))
            if (n == 7) graph(s, 0);
    }
    const std::vector<float> & get(const std::string & k, size_t n) const {
        auto i = t.find("If_0_then_branch__Inline_0__" + k);
        if (i == t.end()) i = t.find("16k/" + k);
        if (i == t.end() || i->second.size() != n) {
            fprintf(stderr, TR("[tachyscribe] VAD: weight %s is missing\n", "[tachyscribe] VAD: нет веса %s\n"), k.c_str());
            exit(1);
        }
        return i->second;
    }
};
