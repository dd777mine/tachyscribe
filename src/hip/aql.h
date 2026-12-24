// [tachyscribe] Скопировано из ink-engine (kernels/hip/aql.h, 2026-12-07) без изменений логики.
// [ink-engine] Запуск кернелов пакетами AQL прямо в очередь HSA, мимо потока HIP.
// Зачем: независимые кернелы идут одновременно (без бита барьера), а запуск стоит единицы микросекунд вместо десятков.
#pragma once
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>

// Слот аргументов в кольце; kernarg — заполненные байты. 0 — успех, иначе текст в g_err
int aql_push(const void* stub, uint32_t groups, uint32_t local, const void* kernarg, size_t n);
int aql_wait();                                                // всё отправленное посчитано
int aql_label(const char* name, int tag);                      // имя для профиля всем пакетам после прошлой метки

template <class A> inline void aql_put(uint8_t* b, size_t& at, const A& a) { at = (at + alignof(A) - 1) / alignof(A) * alignof(A); memcpy(b + at, &a, sizeof(A)); at += sizeof(A); }
// run(256, k_mul<T, W>, групп, аргументы...)
template <class... A, class... B> inline int run(uint32_t local, void (*k)(A...), uint32_t groups, const B&... b) {
    uint8_t buf[512]; size_t at = 0; (aql_put<std::remove_cv_t<A>>(buf, at, (std::remove_cv_t<A>)b), ...);
    static_assert((sizeof(A) + ... + 0) < 400); return aql_push((const void*)k, groups, local, buf, at);
}
