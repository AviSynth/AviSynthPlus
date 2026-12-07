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

// Fused range change, see convert_float16.h: one loop template, the source and target sample types by
// loader / storer classes (16 samples per zmm of float). 32 samples per main step, then 16-sample steps.
struct LoadHalf16 {
  typedef uint16_t pixel_t;
  AVS_TARGET_F16C static AVS_FORCEINLINE __m512 load(const uint16_t* p) {
    return _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p)));
  }
};
struct LoadFloat16 {
  typedef float pixel_t;
  static AVS_FORCEINLINE __m512 load(const float* p) { return _mm512_loadu_ps(p); }
};
struct StoreHalf16 {
  typedef uint16_t pixel_t;
  AVS_TARGET_F16C static AVS_FORCEINLINE void store(uint16_t* p, __m512 v) {
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(p), _mm512_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT));
  }
};
struct StoreFloat16 {
  typedef float pixel_t;
  static AVS_FORCEINLINE void store(float* p, __m512 v) { _mm512_storeu_ps(p, v); }
};

template<typename Loader, typename Storer>
AVS_TARGET_F16C
static void convert_range_avx512(const BYTE* srcp, BYTE* dstp, int width, int height, int src_pitch, int dst_pitch, float src_offset, float mul_factor, float dst_offset)
{
  const __m512 so = _mm512_set1_ps(src_offset);
  const __m512 mf = _mm512_set1_ps(mul_factor);
  const __m512 dof = _mm512_set1_ps(dst_offset);
  for (int y = 0; y < height; y++) {
    const typename Loader::pixel_t* s = reinterpret_cast<const typename Loader::pixel_t*>(srcp + (size_t)y * src_pitch);
    typename Storer::pixel_t* d = reinterpret_cast<typename Storer::pixel_t*>(dstp + (size_t)y * dst_pitch);
    int x = 0;
    for (; x + 32 <= width; x += 32) {
      const __m512 a = _mm512_fmadd_ps(_mm512_sub_ps(Loader::load(s + x), so), mf, dof);
      const __m512 b = _mm512_fmadd_ps(_mm512_sub_ps(Loader::load(s + x + 16), so), mf, dof);
      Storer::store(d + x, a);
      Storer::store(d + x + 16, b);
    }
    for (; x < width; x += 16)
      Storer::store(d + x, _mm512_fmadd_ps(_mm512_sub_ps(Loader::load(s + x), so), mf, dof));
  }
}

void convert_range_h2h_avx512(const BYTE* srcp, BYTE* dstp, int width, int height, int src_pitch, int dst_pitch, float src_offset, float mul_factor, float dst_offset) { convert_range_avx512<LoadHalf16, StoreHalf16>(srcp, dstp, width, height, src_pitch, dst_pitch, src_offset, mul_factor, dst_offset); }
void convert_range_h2f_avx512(const BYTE* srcp, BYTE* dstp, int width, int height, int src_pitch, int dst_pitch, float src_offset, float mul_factor, float dst_offset) { convert_range_avx512<LoadHalf16, StoreFloat16>(srcp, dstp, width, height, src_pitch, dst_pitch, src_offset, mul_factor, dst_offset); }
void convert_range_f2h_avx512(const BYTE* srcp, BYTE* dstp, int width, int height, int src_pitch, int dst_pitch, float src_offset, float mul_factor, float dst_offset) { convert_range_avx512<LoadFloat16, StoreHalf16>(srcp, dstp, width, height, src_pitch, dst_pitch, src_offset, mul_factor, dst_offset); }

#endif // INTEL_INTRINSICS_AVX512
