// Avisynth+
// https://avs-plus.net
//
// This file is part of Avisynth+ which is released under GPL2+ with exception.

// 16 bit float rows with AVX-512F (vcvtph2ps / vcvtps2ph on zmm). Compiled with the AVX-512 base flags
// (*_avx512b.cpp); dispatched on CPUF_AVX512_BASE. Same instructions and rounding as the F16C version
// (immediate 0: round to nearest even), bit-identical to core/float16.h (helper/float16/x86_rows.cpp).
// The f16c target attribute is for compilers whose AVX-512F option does not enable F16C by itself.
// Padded rows: 32 samples per main step, then one 16-sample step: never past n rounded up to 16 samples,
// the condition in convert_float16.h.
// Speed against AVX2+F16C, i7-11700 (Rocket Lake, AVX-512 "fast"), one thread, 64 byte aligned rows as frame
// rows are (helper/float16/x86_rows.cpp): row in L1: half -> float about 25% faster (38 vs 30 Gsamples/s),
// float -> half about 50% faster (36.5 vs 24.5); 4K plane: the same within noise (1.8-2.8 Gsamples/s, memory
// bound). The instruction throughput is the same for ymm and zmm (1 per cycle), so zmm converts twice as many
// samples; the stores limit it. With only 16 byte aligned rows (a std::vector) the line-split stores cost both
// versions a lot (AVX2 half -> float 30 -> 19-21 Gsamples/s): measure with aligned buffers.

#include <avs/config.h>
#include "../convert_float16.h"
#include <immintrin.h>

#ifdef INTEL_INTRINSICS_AVX512

#if defined(__GNUC__) || defined(__clang__) // also clang-cl
#define AVS_TARGET_F16C __attribute__((target("f16c")))
#else
#define AVS_TARGET_F16C // MSVC: intrinsics need no target flag
#endif

AVS_TARGET_F16C
void convert_half_to_float_row_avx512(const uint16_t* src, float* dst, int n)
{
  int x = 0;
  for (; x + 32 <= n; x += 32) {
    const __m512 a = _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + x)));
    const __m512 b = _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + x + 16)));
    _mm512_storeu_ps(dst + x, a);
    _mm512_storeu_ps(dst + x + 16, b);
  }
  for (; x < n; x += 16) // 1..31 left: one or two 16-sample steps
    _mm512_storeu_ps(dst + x, _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + x))));
}

AVS_TARGET_F16C
void convert_float_to_half_row_avx512(const float* src, uint16_t* dst, int n)
{
  int x = 0;
  for (; x + 32 <= n; x += 32) {
    const __m256i a = _mm512_cvtps_ph(_mm512_loadu_ps(src + x), _MM_FROUND_TO_NEAREST_INT);
    const __m256i b = _mm512_cvtps_ph(_mm512_loadu_ps(src + x + 16), _MM_FROUND_TO_NEAREST_INT);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + x), a);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + x + 16), b);
  }
  for (; x < n; x += 16)
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + x), _mm512_cvtps_ph(_mm512_loadu_ps(src + x), _MM_FROUND_TO_NEAREST_INT));
}

#endif // INTEL_INTRINSICS_AVX512
