// [tachyscribe] Язык сообщений программы: английский по умолчанию, русский — переменной TACHYSCRIBE_LANG=ru.
// TR("english", "русский"): обе строки с одинаковым набором %-форматов.
#pragma once
#include <cstdlib>

inline bool ui_ru() {
    static const bool ru = [] {
        const char * s = getenv("TACHYSCRIBE_LANG");
        return s && (s[0] == 'r' || s[0] == 'R') && (s[1] == 'u' || s[1] == 'U');
    }();
    return ru;
}
#define TR(en, ru) (ui_ru() ? (ru) : (en))
