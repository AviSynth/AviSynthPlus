// Avisynth+
// https://avs-plus.net
//
// This file is part of Avisynth+ which is released under GPL2+ with exception.

// 16 bit float rows with F16C. Compiled with the AVX2 flags; dispatched on CPUF_AVX2 && CPUF_F16C.
// F16C is enabled on these two functions only, by a function attribute: the GCC/Clang AVX2 flags
// (-mavx2 -mfma) do not include it, MSVC /arch:AVX2 and clang-cl /arch:AVX2 do. Every AVX2 CPU known has
// F16C (Intel Haswell+, AMD Excavator/Zen, Zhaoxin), and x86-64-v3 requires both, but CPUID reports them
// separately (a VM may hide one), so the dispatcher checks both flags.
// vcvtps2ph with immediate 0 (_MM_FROUND_TO_NEAREST_INT): round to nearest even, independent of MXCSR.RC.
// MXCSR.FTZ does not apply to it; DAZ only changes float subnormal inputs, which round to a half zero anyway.
// Bit-identical to core/float16.h for all inputs (helper/float16/f16exact.cpp).
// Padded rows: 16 samples per step, no scalar tail; see the condition in convert_float16.h.

#include <avs/config.h>
#include "../convert_float16.h"
#include <immintrin.h>

#if defined(__GNUC__) || defined(__clang__) // also clang-cl
#define AVS_TARGET_F16C __attribute__((target("f16c")))
#else
#define AVS_TARGET_F16C // MSVC: intrinsics need no target flag
#endif

AVS_TARGET_F16C
void convert_half_to_float_row_avx2(const uint16_t* src, float* dst, int n)
{
  for (int x = 0; x < n; x += 16) {
    const __m256 a = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(src + x)));
    const __m256 b = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(src + x + 8)));
    _mm256_storeu_ps(dst + x, a);
    _mm256_storeu_ps(dst + x + 8, b);
  }
}

AVS_TARGET_F16C
void convert_float_to_half_row_avx2(const float* src, uint16_t* dst, int n)
{
  for (int x = 0; x < n; x += 16) {
    const __m128i a = _mm256_cvtps_ph(_mm256_loadu_ps(src + x), _MM_FROUND_TO_NEAREST_INT);
    const __m128i b = _mm256_cvtps_ph(_mm256_loadu_ps(src + x + 8), _MM_FROUND_TO_NEAREST_INT);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + x), a);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + x + 8), b);
  }
}
