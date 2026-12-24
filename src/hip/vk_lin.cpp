// [tachyscribe] Vega: единица сборки k_vq + k_vgemm (вход k_lin). См. src/hip/vk.h.
#include "vk.h"
#include "vlin.h"

void vk_q(int KB, int gv, const LinArg & a, const VScr & vs) {
    switch (KB) {
    case 1: k_vq<1><<<gv, 256>>>(a, vs.A, vs.Sa, vs.sA); break;
    case 2: k_vq<2><<<gv, 256>>>(a, vs.A, vs.Sa, vs.sA); break;
    case 3: k_vq<3><<<gv, 256>>>(a, vs.A, vs.Sa, vs.sA); break;
    default: k_vq<4><<<gv, 256>>>(a, vs.A, vs.Sa, vs.sA); break;
    }
}

void vk_gemm_lin(int epi, int Np, int gv, const LinArg & a, const void * W, int N, int N32, const ParH * P, const VScr & vs, int Kp, int M) {
    const dim3 gg(Np / 128, gv);
#define V_(e)                                                                                                                              \
    case e: k_vgemm<e, -1, LinArg><<<gg, 512>>>(a, (const uint32_t *)W, N, N32, P, vs.A, vs.Sa, nullptr, vs.sA, Kp, Np, M); break;
    switch (epi) { V_(L_RAW) V_(L_TANH) V_(L_SIGM) V_(L_ADD) V_(L_SWR) V_(L_SWL) V_(L_PAIR) V_(L_ATT) }
#undef V_
}
