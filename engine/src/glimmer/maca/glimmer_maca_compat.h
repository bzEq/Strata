#pragma once
// engine/src/glimmer/maca/glimmer_maca_compat.h - MetaX MACA compatibility shims for the Glimmer CUDA sources.
//
// Built with cu-bridge's cucc/mxcc for MACA (C600 = xcore1500) and no __CUDA_ARCH__ device macro:
// architecture-specific PTX blocks compile out and the portable C++ paths are built instead.

#include <cstdint>

#if defined(__CUDA_ARCH__)
#error "glimmer_maca_compat.h expects the MACA build without __CUDA_ARCH__ (pass -DNV_ARCH_MACA=1 to cucc)"
#endif

// CUDA's signed __dp4a: four signed byte products accumulated modulo 2^32.
// MXMACA has no __dp4a intrinsic; keep the exact integer contract in portable C++.
__device__ __forceinline__ int __dp4a(int a, int b, int c) {
    const uint32_t ua = static_cast<uint32_t>(a);
    const uint32_t ub = static_cast<uint32_t>(b);
    uint32_t sum = static_cast<uint32_t>(c);
#pragma unroll
    for (int lane = 0; lane < 4; ++lane) {
        const unsigned x = (ua >> (lane * 8)) & 0xffu;
        const unsigned y = (ub >> (lane * 8)) & 0xffu;
        const int sx = x < 0x80u ? static_cast<int>(x) : static_cast<int>(x) - 0x100;
        const int sy = y < 0x80u ? static_cast<int>(y) : static_cast<int>(y) - 0x100;
        sum += static_cast<uint32_t>(sx * sy);
    }
    return static_cast<int>(sum);
}

__device__ __forceinline__ uint32_t __dp4a(uint32_t a, uint32_t b, uint32_t c) {
    return static_cast<uint32_t>(__dp4a(static_cast<int>(a), static_cast<int>(b), static_cast<int>(c)));
}
