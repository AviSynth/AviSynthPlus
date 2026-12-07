// Avisynth+
// https://avs-plus.net
//
// This file is part of Avisynth+ which is released under GPL2+ with exception.

// ConvertBits with AVX-512 (base: F, CD, BW, DQ, VL). Compiled with the AVX-512 base flags (*_avx512b.cpp),
// dispatched on CPUF_AVX512_BASE.

#include <avs/config.h>
#include "convert_bits_avx512.h"
#include "../convert_helper.h"
#include <immintrin.h>

#ifdef INTEL_INTRINSICS_AVX512

// 32 bit float to 32 bit float with a range change: (x - src_offset) * mul + dst_offset, FMA (as the AVX2 version).
// 32 floats per main step, then 16-float steps: never past the row rounded up to 16 floats (64 bytes).
// In place (src == dst) is allowed: each step loads before it stores.
template<bool chroma, bool fulls, bool fulld>
void convert_float_to_float_avx512(const BYTE* srcp, BYTE* dstp, int src_rowsize, int src_height, int src_pitch, int dst_pitch, int source_bitdepth, int target_bitdepth, int dither_target_bitdepth)
{
  bits_conv_constants d;
  get_bits_conv_constants(d, chroma, fulls, fulld, source_bitdepth, target_bitdepth);
  const __m512 src_offset = _mm512_set1_ps(d.src_offset);
  const __m512 mul_factor = _mm512_set1_ps(d.mul_factor);
  const __m512 dst_offset = _mm512_set1_ps(d.dst_offset);
  const int width = src_rowsize / (int)sizeof(float);
  for (int y = 0; y < src_height; y++) {
    const float* s = reinterpret_cast<const float*>(srcp + (size_t)y * src_pitch);
    float* dp = reinterpret_cast<float*>(dstp + (size_t)y * dst_pitch);
    int x = 0;
    for (; x + 32 <= width; x += 32) {
      const __m512 a = _mm512_loadu_ps(s + x);
      const __m512 b = _mm512_loadu_ps(s + x + 16);
      _mm512_storeu_ps(dp + x, _mm512_fmadd_ps(_mm512_sub_ps(a, src_offset), mul_factor, dst_offset));
      _mm512_storeu_ps(dp + x + 16, _mm512_fmadd_ps(_mm512_sub_ps(b, src_offset), mul_factor, dst_offset));
    }
    for (; x < width; x += 16)
      _mm512_storeu_ps(dp + x, _mm512_fmadd_ps(_mm512_sub_ps(_mm512_loadu_ps(s + x), src_offset), mul_factor, dst_offset));
  }
}

template void convert_float_to_float_avx512<false, false, true>(const BYTE* srcp, BYTE* dstp, int src_rowsize, int src_height, int src_pitch, int dst_pitch, int source_bitdepth, int target_bitdepth, int dither_target_bitdepth);
template void convert_float_to_float_avx512<false, true, false>(const BYTE* srcp, BYTE* dstp, int src_rowsize, int src_height, int src_pitch, int dst_pitch, int source_bitdepth, int target_bitdepth, int dither_target_bitdepth);
template void convert_float_to_float_avx512<true, false, true>(const BYTE* srcp, BYTE* dstp, int src_rowsize, int src_height, int src_pitch, int dst_pitch, int source_bitdepth, int target_bitdepth, int dither_target_bitdepth);
template void convert_float_to_float_avx512<true, true, false>(const BYTE* srcp, BYTE* dstp, int src_rowsize, int src_height, int src_pitch, int dst_pitch, int source_bitdepth, int target_bitdepth, int dither_target_bitdepth);

#endif // INTEL_INTRINSICS_AVX512
