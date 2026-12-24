// [tachyscribe] Автоязык: русский по умолчанию; украинский — если сумма log p убедительно выше (на коротком отрывке разница тонет в
// шуме); английский — если русский режим пишет латиницей.
#pragma once
#include <cmath>
#include <string>
#include <vector>

// доля латинских букв в тексте из латиницы и кириллицы
inline double latin(const std::vector<std::vector<int>> & tk, const std::vector<std::string> & pieces, int eou) {
    int l = 0, c = 0;
    for (auto & t : tk)
        for (int i : t)
            if ((i & 0xffff) != eou)
                for (char x : pieces[i & 0xffff]) {
                    l += ((x | 32) >= 'a' && (x | 32) <= 'z');
                    c += (uint8_t)x == 0xD0 || (uint8_t)x == 0xD1 || (uint8_t)x == 0xD2;
                }
    return l + c ? (double)l / (l + c) : 0;
}
// > 0 — украинский; lp — суммы log p, n — число токенов русского и украинского разбора одного и того же звука
inline double uk_edge(double lr, size_t nr, double lu, size_t nu) {
    return nu && nr ? (lu / (double)nu - lr / (double)nr) * (double)nu - 2 : -9;
}
