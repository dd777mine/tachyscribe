// [tachyscribe] Vega: запуск ядер GEMM из отдельных единиц сборки (src/hip/vk_*.cpp). main.cu их шаблоны не разворачивает —
// сборка идёт параллельно (scripts/ops/vega.sh engine). Параметры — как у ядер в src/hip/vlin.h и src/hip/vhlin.h.
#pragma once
#include "../kernels/ff.cuh"
#ifndef TA_EMU
#define TA_VATT 1  // внимание src/hip/vatt.h: V построчно (эпилоги L_PAIR, L_TANH в src/hip/vlin.h); с TA_EMU — фрагменты mma, как у RTX
#endif

struct VScr {
    uint32_t * A = nullptr;
    int *Sa = nullptr, *Mb = nullptr;
    float * sA = nullptr;
    size_t cap = 0, rows = 0, blk = 0;  // слов; строк; строк x блоков
    __half * T = nullptr;  // выход первого слоя FF (два прохода: k_vgemm L_SWL, затем широкий вход)
    size_t tcap = 0;
};

// W4A4: квантование строк A4 (k_vq) и целый GEMM с эпилогом k_lin (k_vgemm), gv групп по 64 строки
void vk_q(int KB, int gv, const LinArg & a, const VScr & vs);
void vk_gemm_lin(int epi, int Np, int gv, const LinArg & a, const void * W, int N, int N32, const ParH * P, const VScr & vs, int Kp, int M);
// широкий вход: квантование блоков 128 (k_vqw), GEMM с поправкой по блокам, BiasNorm (k_vnorm; для E_NORM и E_EMBED)
void vk_qw(int KBT, int gv, const FfArg & a, const VScr & vs);
void vk_gemm_ff(int epi, int Np, int gv, const FfArg & a, const void * W, int N, int N32, const ParH * P, const VScr & vs, int Kp, int M);
void vk_norm(int epi, const FfArg & a, int D, int M);
// 8 бит: веса fp16 (k_hgemm; M <= 8 — k_hgemm_s)
void vk_h_lin(int epi, int Np, const LinArg & a, const void * W, int N, int N32, const ParH * P, int M);
void vk_h_ff(int epi, int Np, const FfArg & a, const void * W, int N, int N32, const ParH * P, int M);
