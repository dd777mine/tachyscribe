// [tachyscribe] Общие постоянные поворота: перестановки выходов бабочек (вместо случайных знаков: бесплатно на GPU) и нормировка.
#pragma once
#include <cstdint>
#if defined(__CUDACC__) || defined(__HIPCC__)
#define ROT_HD __host__ __device__ inline
#else
#define ROT_HD inline
#endif
// группа поворота — 64 пары fp16 (128 элементов): 4 ступени внутри нити (16 пар), 2 — между четырьмя нитями строки; переставить ли выходы
// бабочки (i, i + (8 >> s)), i — меньший из двух индексов
ROT_HD constexpr bool rot_swp(int s, int i) {
    const uint32_t m = s == 0 ? 0x002Du : s == 1 ? 0x0603u : s == 2 ? 0x1021u : 0x4105u;
    return (m >> i) & 1;
}
static constexpr float ROT_NORM = 0.125f;
// блок u, нить q (0..3), четвёрка пар i (0..3) берёт восьмёрку элементов строки с этим номером: группы собраны вперемежку по всей ширине
ROT_HD constexpr int rot_src(int KB, int u, int q, int i) {
    return (i * KB + u) * 4 + q;
}
