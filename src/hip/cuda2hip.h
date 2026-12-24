// [tachyscribe] Сборка общего исходника (engine.h, encode.cuh, load.cuh, kernels/*.cuh) компилятором hipcc под Vega 8 (gfx90c).
// 1) Имена CUDA runtime -> HIP. 2) Обмены внутри варпа: волна 64 делится на два «варпа» по 32 нити (__shfl_* с шириной 32), поэтому
//    вся раскладка нитей CUDA остаётся верной. 3) Команды PTX без аналога на gfx90c — эмуляция (mma — обменами внутри 32 нитей, точно,
//    но медленно): это эталон на самой Веге, быстрые ядра заменяют эмулированные по одному со сверкой.
#pragma once
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdint>

#define TA_HIP 1
#define cudaError_t hipError_t
#define cudaSuccess hipSuccess
#define cudaErrorMemoryAllocation hipErrorOutOfMemory
#define cudaGetErrorString hipGetErrorString
#define cudaStream_t hipStream_t
#define cudaEvent_t hipEvent_t
#define cudaDeviceProp hipDeviceProp_t
#define cudaMalloc hipMalloc
#define cudaFree hipFree
#define cudaHostAlloc hipHostMalloc
#define cudaFreeHost hipHostFree
#define cudaMemcpy hipMemcpy
#define cudaMemcpyAsync hipMemcpyAsync
#define cudaMemset hipMemset
#define cudaMemsetAsync hipMemsetAsync
#define cudaMemcpyHostToDevice hipMemcpyHostToDevice
#define cudaMemcpyDeviceToHost hipMemcpyDeviceToHost
#define cudaDeviceSynchronize hipDeviceSynchronize
#define cudaSetDevice hipSetDevice
#define cudaGetDeviceCount hipGetDeviceCount
#define cudaGetDeviceProperties hipGetDeviceProperties
#define cudaStreamCreateWithFlags hipStreamCreateWithFlags
#define cudaStreamNonBlocking hipStreamNonBlocking
#define cudaStreamSynchronize hipStreamSynchronize
#define cudaStreamQuery hipStreamQuery
#define cudaEventCreate hipEventCreate
#define cudaEventRecord hipEventRecord
#define cudaEventSynchronize hipEventSynchronize
#define cudaEventQuery hipEventQuery
#define cudaHostAllocDefault hipHostMallocDefault

// обмены варпа CUDA (32 нити) -> половина волны 64
#define __shfl_xor_sync(m, v, l) __shfl_xor((v), (l), 32)
#define __shfl_sync(m, v, s) __shfl((v), (s), 32)
#define __syncwarp(...) __builtin_amdgcn_wave_barrier()

namespace tahip {
__device__ __forceinline__ uint32_t sh(uint32_t v, int src) {
    return (uint32_t)__shfl((int)v, src, 32);
}
__device__ __forceinline__ int lane32() {
    return (int)(threadIdx.x & 31);
}
__device__ __forceinline__ int dot8_s4(uint32_t a, uint32_t b) {  // восемь произведений int4 (младший полубайт — первый)
    int s = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) s += ((int)(a << (28 - 4 * i)) >> 28) * ((int)(b << (28 - 4 * i)) >> 28);
    return s;
}
__device__ __forceinline__ float2 h2f2(uint32_t x) {
    __half2 h;
    __builtin_memcpy(&h, &x, 4);
    return __half22float2(h);
}
__device__ __forceinline__ float dot2h(uint32_t a, uint32_t b) {  // a.x * b.x + a.y * b.y (fp16 -> fp32)
    const float2 x = h2f2(a), y = h2f2(b);
    return fmaf(x.x, y.x, x.y * y.y);
}
}  // namespace tahip

// mma.m8n8k32.row.col.s32.s4.s4.s32: нить l — строка l/4 (A), столбец l/4 (B), слово k = (l%4)*8..+7; выход — строка l/4, столбцы 2(l%4), +1
__device__ __forceinline__ void ta_mma_s4(int & c0, int & c1, uint32_t a, uint32_t b) {
    const int l = tahip::lane32(), g = l >> 2, c = l & 3;
    int s0 = 0, s1 = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint32_t aw = tahip::sh(a, g * 4 + j), b0 = tahip::sh(b, (2 * c) * 4 + j), b1 = tahip::sh(b, (2 * c + 1) * 4 + j);
        s0 += tahip::dot8_s4(aw, b0);
        s1 += tahip::dot8_s4(aw, b1);
    }
    c0 += s0;
    c1 += s1;
}
// mma.m16n8k8.row.col (fp16 вход): a0 — строка g, a1 — строка g+8 (k 2c, 2c+1); b — k 2c, 2c+1 столбца g; выход — строки g, g+8, столбцы 2c, 2c+1
__device__ __forceinline__ void ta_mma16(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t b) {
    const int l = tahip::lane32(), g = l >> 2, c = l & 3;
    float s[4] = {0, 0, 0, 0};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float2 x0 = tahip::h2f2(tahip::sh(a0, g * 4 + j)), x1 = tahip::h2f2(tahip::sh(a1, g * 4 + j));
        const float2 y0 = tahip::h2f2(tahip::sh(b, (2 * c) * 4 + j)), y1 = tahip::h2f2(tahip::sh(b, (2 * c + 1) * 4 + j));
        s[0] += x0.x * y0.x + x0.y * y0.y;
        s[1] += x0.x * y1.x + x0.y * y1.y;
        s[2] += x1.x * y0.x + x1.y * y0.y;
        s[3] += x1.x * y1.x + x1.y * y1.y;
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) d[i] = s[i];
}
