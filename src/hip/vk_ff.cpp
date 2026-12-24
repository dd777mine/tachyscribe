// [tachyscribe] Vega: единица сборки широкого входа FF — k_vqw, k_vgemm (FfArg), k_vnorm. См. src/hip/vk.h.
#include "vk.h"
#include "vlin.h"

void vk_qw(int KBT, int gv, const FfArg & a, const VScr & vs) {
    k_vqw<0><<<gv, 256>>>(a, KBT, vs.A, vs.Sa, vs.Mb, vs.sA);
}

void vk_gemm_ff(int epi, int Np, int gv, const FfArg & a, const void * W, int N, int N32, const ParH * P, const VScr & vs, int Kp, int M) {
    const dim3 gg(Np / 128, gv);
#define V_(e)                                                                                                                              \
    case e: k_vgemm<0, e, FfArg><<<gg, 512>>>(a, (const uint32_t *)W, N, N32, P, vs.A, vs.Sa, vs.Mb, vs.sA, Kp, Np, M); break;
    switch (epi) { V_(E_ADD) V_(E_MID) V_(E_NORM) V_(E_PLAIN) V_(E_EMBED) }
#undef V_
}

void vk_norm(int epi, const FfArg & a, int D, int M) {
    if (epi == E_NORM) k_vnorm<E_NORM><<<(M + 3) / 4, 256>>>(a, D, M);
    if (epi == E_EMBED) k_vnorm<E_EMBED><<<(M + 3) / 4, 256>>>(a, D, M);
}
