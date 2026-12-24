// [tachyscribe] Общее для HIP-части (Vega 8, gfx90c): текст ошибки, проверка вызовов, профиль.
// Соглашение взято из ink-engine (kernels/hip/ink.h): функции возвращают 0 — успех, иначе текст в g_err.
#pragma once
#include "../ui.h"
#include <hip/hip_runtime.h>
#include <cstdio>
inline thread_local char g_err[256] = "";
#define CK(x)                                                                                                                              \
    do {                                                                                                                                   \
        hipError_t e_ = (x);                                                                                                               \
        if (e_ != hipSuccess) {                                                                                                            \
            snprintf(g_err, sizeof g_err, "%s: %s", #x, hipGetErrorString(e_));                                                            \
            return 1;                                                                                                                      \
        }                                                                                                                                  \
    } while (0)
inline bool g_prof = false;  // профиль по часам GPU, см. aql.cpp
