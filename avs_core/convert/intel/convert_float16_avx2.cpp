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

// Fused range change, see convert_float16.h: one loop template, the source and target sample types by
// loader / storer classes (8 samples per ymm of float). 16 samples per step: the padded row rule.
// The members carry the f16c target too: the intrinsics are inlined into them.
struct LoadHalf8 {
  typedef uint16_t pixel_t;
  AVS_TARGET_F16C static AVS_FORCEINLINE __m256 load(const uint16_t* p) {
    return _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p)));
  }
};
struct LoadFloat8 {
  typedef float pixel_t;
  static AVS_FORCEINLINE __m256 load(const float* p) { return _mm256_loadu_ps(p); }
};
struct StoreHalf8 {
  typedef uint16_t pixel_t;
  AVS_TARGET_F16C static AVS_FORCEINLINE void store(uint16_t* p, __m256 v) {
    _mm_storeu_si128(reinterpret_cast<__m128i*>(p), _mm256_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT));
  }
};
struct StoreFloat8 {
  typedef float pixel_t;
  static AVS_FORCEINLINE void store(float* p, __m256 v) { _mm256_storeu_ps(p, v); }
};

template<typename Loader, typename Storer>
AVS_TARGET_F16C
static void convert_range_avx2(const BYTE* srcp, BYTE* dstp, int width, int height, int src_pitch, int dst_pitch, float src_offset, float mul_factor, float dst_offset)
{
  const __m256 so = _mm256_set1_ps(src_offset);
  const __m256 mf = _mm256_set1_ps(mul_factor);
  const __m256 dof = _mm256_set1_ps(dst_offset);
  for (int y = 0; y < height; y++) {
    const typename Loader::pixel_t* s = reinterpret_cast<const typename Loader::pixel_t*>(srcp + (size_t)y * src_pitch);
    typename Storer::pixel_t* d = reinterpret_cast<typename Storer::pixel_t*>(dstp + (size_t)y * dst_pitch);
    for (int x = 0; x < width; x += 16) {
      const __m256 a = _mm256_fmadd_ps(_mm256_sub_ps(Loader::load(s + x), so), mf, dof);
      const __m256 b = _mm256_fmadd_ps(_mm256_sub_ps(Loader::load(s + x + 8), so), mf, dof);
      Storer::store(d + x, a);
      Storer::store(d + x + 8, b);
    }
  }
}

void convert_range_h2h_avx2(const BYTE* srcp, BYTE* dstp, int width, int height, int src_pitch, int dst_pitch, float src_offset, float mul_factor, float dst_offset) { convert_range_avx2<LoadHalf8, StoreHalf8>(srcp, dstp, width, height, src_pitch, dst_pitch, src_offset, mul_factor, dst_offset); }
void convert_range_h2f_avx2(const BYTE* srcp, BYTE* dstp, int width, int height, int src_pitch, int dst_pitch, float src_offset, float mul_factor, float dst_offset) { convert_range_avx2<LoadHalf8, StoreFloat8>(srcp, dstp, width, height, src_pitch, dst_pitch, src_offset, mul_factor, dst_offset); }
void convert_range_f2h_avx2(const BYTE* srcp, BYTE* dstp, int width, int height, int src_pitch, int dst_pitch, float src_offset, float mul_factor, float dst_offset) { convert_range_avx2<LoadFloat8, StoreHalf8>(srcp, dstp, width, height, src_pitch, dst_pitch, src_offset, mul_factor, dst_offset); }
