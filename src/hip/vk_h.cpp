// [tachyscribe] Vega: единица сборки слоёв 8 бит (веса fp16) — k_hgemm, k_hgemm_s. См. src/hip/vk.h.
#include "vk.h"
#include "vhlin.h"

void vk_h_lin(int epi, int Np, const LinArg & a, const void * W, int N, int N32, const ParH * P, int M) {
    const dim3 gg(Np / 128, (M + 63) / 64);
    const __half2 * w = (const __half2 *)W;
#define V_(e)                                                                                                                              \
    case e:                                                                                                                                \
        if (M <= 8)                                                                                                                        \
            k_hgemm_s<e, -1, LinArg><<<Np / 128, 512>>>(a, w, N, N32, P, Np, M);                                                           \
        else                                                                                                                               \
            k_hgemm<e, -1, LinArg><<<gg, 512>>>(a, w, N, N32, P, Np, M);                                                                   \
        break;
    switch (epi) { V_(L_RAW) V_(L_TANH) V_(L_SIGM) V_(L_ADD) V_(L_SWR) V_(L_SWL) V_(L_PAIR) V_(L_ATT) }
#undef V_
}

void vk_h_ff(int epi, int Np, const FfArg & a, const void * W, int N, int N32, const ParH * P, int M) {
    const dim3 gg(Np / 128, (M + 63) / 64);
    const __half2 * w = (const __half2 *)W;
#define V_(e)                                                                                                                              \
    case e:                                                                                                                                \
        if (M <= 8)                                                                                                                        \
            k_hgemm_s<0, e, FfArg><<<Np / 128, 512>>>(a, w, N, N32, P, Np, M);                                                             \
        else                                                                                                                               \
            k_hgemm<0, e, FfArg><<<gg, 512>>>(a, w, N, N32, P, Np, M);                                                                     \
        break;
    switch (epi) { V_(E_ADD) V_(E_MID) V_(E_NORM) V_(E_PLAIN) V_(E_EMBED) }
#undef V_
}
