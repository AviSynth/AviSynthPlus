// Avisynth+
// https://avs-plus.net
//
// This file is part of Avisynth+ which is released under GPL2+ with exception.

// Blur/Sharpen, AVX-512 (F, BW: CPUF_AVX512_BASE). The same arithmetic as the C and the other SIMD paths (see
// focus.h for the integer kernel; 32 bit float not fused), so the output is the same on every CPU.
// Used by AdjustFocusHV only: its frames are its own, 64 byte aligned, pitch a multiple of 64.
// Vertical: whole 64 byte steps (writes into the row padding, as the AVX2 versions do in 32 byte steps).
// Horizontal, in place, any width: one vector per step while the right neighbour is inside the row; left of the next
// step is read before the store (the original sample); the rest of the row (with the right edge) in C.

#include <avs/config.h>
#include "../core/internal.h"
#include "check_avx512.h" // compiler avx512 directives check
#include <avs/types.h>
#include <cstdint>
#include "../focus.h"
#include "focus_avx512.h"
#include <immintrin.h>

// integer kernel, 16 bit lanes (8 bit samples): center + mulhrs(upper + lower - 2*center, outer_weight_15)
static AVS_FORCEINLINE __m512i af_blend_8_avx512(__m512i upper, __m512i center, __m512i lower, __m512i w) {
  const __m512i d = _mm512_sub_epi16(_mm512_add_epi16(upper, lower), _mm512_add_epi16(center, center));
  return _mm512_add_epi16(center, _mm512_mulhrs_epi16(d, w));
}

// unpacklo/hi with zero, not vpmovzx half loads: measured (i7-11700, L2 strip) zext + packus + permute 0.93-0.99x,
// zext + vpmovwb/vpmovdw 0.8x, and in the in-place horizontal pass 0.2x (the x-1 loads overlap the last store).
static AVS_FORCEINLINE __m512i af_unpack_blend_8_avx512(__m512i upper, __m512i center, __m512i lower, __m512i w) {
  const __m512i zero = _mm512_setzero_si512();
  const __m512i lo = af_blend_8_avx512(_mm512_unpacklo_epi8(upper, zero), _mm512_unpacklo_epi8(center, zero), _mm512_unpacklo_epi8(lower, zero), w);
  const __m512i hi = af_blend_8_avx512(_mm512_unpackhi_epi8(upper, zero), _mm512_unpackhi_epi8(center, zero), _mm512_unpackhi_epi8(lower, zero), w);
  return _mm512_packus_epi16(lo, hi);
}

// integer kernel, 32 bit lanes (10-16 bit samples): center + ((upper + lower - 2*center) * outer_weight_15 + 0x4000) >> 15
static AVS_FORCEINLINE __m512i af_blend_16_avx512(__m512i upper, __m512i center, __m512i lower, __m512i w) {
  const __m512i d = _mm512_sub_epi32(_mm512_add_epi32(upper, lower), _mm512_add_epi32(center, center));
  const __m512i m = _mm512_srai_epi32(_mm512_add_epi32(_mm512_mullo_epi32(d, w), _mm512_set1_epi32(0x4000)), 15);
  return _mm512_add_epi32(center, m);
}

static AVS_FORCEINLINE __m512i af_unpack_blend_16_avx512(__m512i upper, __m512i center, __m512i lower, __m512i w, __m512i limit) {
  const __m512i zero = _mm512_setzero_si512();
  const __m512i lo = af_blend_16_avx512(_mm512_unpacklo_epi16(upper, zero), _mm512_unpacklo_epi16(center, zero), _mm512_unpacklo_epi16(lower, zero), w);
  const __m512i hi = af_blend_16_avx512(_mm512_unpackhi_epi16(upper, zero), _mm512_unpackhi_epi16(center, zero), _mm512_unpackhi_epi16(lower, zero), w);
  return _mm512_min_epu16(_mm512_packus_epi32(lo, hi), limit); // clamp for 10-14 bits
}

// center * cw + (upper + lower) * ow, as one FMA: may differ by 1 ulp from C / SSE2.
static AVS_FORCEINLINE __m512 af_blend_float_avx512(__m512 upper, __m512 center, __m512 lower, __m512 cw, __m512 ow) {
  return _mm512_fmadd_ps(center, cw, _mm512_mul_ps(_mm512_add_ps(upper, lower), ow));
}

// ---------------- vertical ----------------

void af_vertical_avx512(BYTE* line_buf, BYTE* dstp, int height, int pitch, int width, int amount) {
  const __m512i w = _mm512_set1_epi16((short)af_outer_weight_q15(amount));
  for (int y = 0; y < height - 1; ++y) {
    for (int x = 0; x < width; x += 64) {
      const __m512i upper = _mm512_loadu_si512(line_buf + x);
      const __m512i center = _mm512_loadu_si512(dstp + x);
      const __m512i lower = _mm512_loadu_si512(dstp + pitch + x);
      _mm512_storeu_si512(line_buf + x, center);
      _mm512_storeu_si512(dstp + x, af_unpack_blend_8_avx512(upper, center, lower, w));
    }
    dstp += pitch;
  }
  for (int x = 0; x < width; x += 64) { // last line: center instead of lower
    const __m512i upper = _mm512_loadu_si512(line_buf + x);
    const __m512i center = _mm512_loadu_si512(dstp + x);
    _mm512_storeu_si512(dstp + x, af_unpack_blend_8_avx512(upper, center, center, w));
  }
}

void af_vertical_uint16_t_avx512(BYTE* line_buf, BYTE* dstp, int height, int pitch, int row_size, int amount, int bits_per_pixel) {
  const __m512i w = _mm512_set1_epi32(af_outer_weight_q15(amount));
  const __m512i limit = _mm512_set1_epi16((short)((1 << bits_per_pixel) - 1));
  for (int y = 0; y < height - 1; ++y) {
    for (int x = 0; x < row_size; x += 64) {
      const __m512i upper = _mm512_loadu_si512(line_buf + x);
      const __m512i center = _mm512_loadu_si512(dstp + x);
      const __m512i lower = _mm512_loadu_si512(dstp + pitch + x);
      _mm512_storeu_si512(line_buf + x, center);
      _mm512_storeu_si512(dstp + x, af_unpack_blend_16_avx512(upper, center, lower, w, limit));
    }
    dstp += pitch;
  }
  for (int x = 0; x < row_size; x += 64) {
    const __m512i upper = _mm512_loadu_si512(line_buf + x);
    const __m512i center = _mm512_loadu_si512(dstp + x);
    _mm512_storeu_si512(dstp + x, af_unpack_blend_16_avx512(upper, center, center, w, limit));
  }
}

void af_vertical_float_avx512(BYTE* line_buf, BYTE* dstp, int height, int pitch, int row_size, float amount) {
  const __m512 cw = _mm512_set1_ps(amount);
  const __m512 ow = _mm512_set1_ps((1.0f - amount) / 2.0f);
  for (int y = 0; y < height - 1; ++y) {
    for (int x = 0; x < row_size; x += 64) {
      const __m512 upper = _mm512_loadu_ps(line_buf + x);
      const __m512 center = _mm512_loadu_ps(dstp + x);
      const __m512 lower = _mm512_loadu_ps(dstp + pitch + x);
      _mm512_storeu_ps(line_buf + x, center);
      _mm512_storeu_ps(dstp + x, af_blend_float_avx512(upper, center, lower, cw, ow));
    }
    dstp += pitch;
  }
  for (int x = 0; x < row_size; x += 64) {
    const __m512 upper = _mm512_loadu_ps(line_buf + x);
    const __m512 center = _mm512_loadu_ps(dstp + x);
    _mm512_storeu_ps(dstp + x, af_blend_float_avx512(upper, center, center, cw, ow));
  }
}

// ---------------- horizontal ----------------

void af_horizontal_planar_avx512(BYTE* dstp8, size_t height, size_t pitch, size_t width, size_t amount) {
  const int w15 = af_outer_weight_q15(amount);
  const __m512i w = _mm512_set1_epi16((short)w15);
  for (size_t y = 0; y < height; ++y) {
    uint8_t* dstp = dstp8 + y * pitch;
    size_t x = 0;
    uint8_t left_s = dstp[0];
    if (width > 64) {
      // left of the first step: lane 0 = itself, lanes 1..63 from dstp - 1 (masked load: dstp[-1] is not read)
      const __m512i first = _mm512_loadu_si512(dstp);
      __m512i left = _mm512_mask_loadu_epi8(first, ~(__mmask64)1, dstp - 1);
      for (; x + 64 < width; x += 64) {
        const __m512i center = _mm512_loadu_si512(dstp + x);
        const __m512i right = _mm512_loadu_si512(dstp + x + 1);
        const __m512i next_left = _mm512_loadu_si512(dstp + x + 63);
        _mm512_storeu_si512(dstp + x, af_unpack_blend_8_avx512(left, center, right, w));
        left = next_left;
      }
      left_s = (uint8_t)_mm_cvtsi128_si32(_mm512_castsi512_si128(left));
    }
    af_horizontal_planar_process_line_c<uint8_t>(left_s, dstp + x, width - x, w15, 255);
  }
}

void af_horizontal_planar_uint16_t_avx512(BYTE* dstp8, size_t height, size_t pitch, size_t row_size, size_t amount, int bits_per_pixel) {
  const int w15 = af_outer_weight_q15(amount);
  const __m512i w = _mm512_set1_epi32(w15);
  const int max_pixel_value = (1 << bits_per_pixel) - 1;
  const __m512i limit = _mm512_set1_epi16((short)max_pixel_value);
  const size_t width = row_size / sizeof(uint16_t);
  for (size_t y = 0; y < height; ++y) {
    uint16_t* dstp = reinterpret_cast<uint16_t*>(dstp8 + y * pitch);
    size_t x = 0;
    uint16_t left_s = dstp[0];
    if (width > 32) {
      const __m512i first = _mm512_loadu_si512(dstp);
      __m512i left = _mm512_mask_loadu_epi16(first, ~(__mmask32)1, dstp - 1);
      for (; x + 32 < width; x += 32) {
        const __m512i center = _mm512_loadu_si512(dstp + x);
        const __m512i right = _mm512_loadu_si512(dstp + x + 1);
        const __m512i next_left = _mm512_loadu_si512(dstp + x + 31);
        _mm512_storeu_si512(dstp + x, af_unpack_blend_16_avx512(left, center, right, w, limit));
        left = next_left;
      }
      left_s = (uint16_t)_mm_cvtsi128_si32(_mm512_castsi512_si128(left));
    }
    af_horizontal_planar_process_line_c<uint16_t>(left_s, reinterpret_cast<BYTE*>(dstp + x), (width - x) * sizeof(uint16_t), w15, max_pixel_value);
  }
}

// In place, any width, no C rest. One load per 16 samples (the unaligned x+1 / x+15 loads split cache lines:
// 1.5x slower); left and right from the carried blocks by valignd. Rows end in a masked step: right of the last
// sample is itself. Reads up to the next 64 bytes of the row padding. (8 / 16 bit: the loads stay, their kernels
// are shuffle bound: valignd + vpalignr there measured 0.8-0.9x.)
void af_horizontal_planar_float_avx512(BYTE* dstp8, size_t height, size_t pitch, size_t row_size, float amount) {
  const __m512 cw = _mm512_set1_ps(amount);
  const __m512 ow = _mm512_set1_ps((1.0f - amount) / 2.0f);
  const __m512i iota1 = _mm512_setr_epi32(1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16);
  const int width = (int)(row_size / sizeof(float));
  for (size_t y = 0; y < height; ++y) {
    float* dstp = reinterpret_cast<float*>(dstp8 + y * pitch);
    __m512i c = _mm512_castps_si512(_mm512_loadu_ps(dstp));
    __m512i prev = _mm512_broadcastd_epi32(_mm512_castsi512_si128(c)); // lane 15 = sample 0: left of x = 0 is itself
    int x = 0;
    for (; x + 16 < width; x += 16) {
      const __m512i next = _mm512_castps_si512(_mm512_loadu_ps(dstp + x + 16));
      const __m512 left = _mm512_castsi512_ps(_mm512_alignr_epi32(c, prev, 15));
      const __m512 right = _mm512_castsi512_ps(_mm512_alignr_epi32(next, c, 1));
      _mm512_storeu_ps(dstp + x, af_blend_float_avx512(left, _mm512_castsi512_ps(c), right, cw, ow));
      prev = c;
      c = next;
    }
    const int n = width - x; // 1..16
    const __m512 left = _mm512_castsi512_ps(_mm512_alignr_epi32(c, prev, 15));
    const __m512 right = _mm512_castsi512_ps(_mm512_permutexvar_epi32(_mm512_min_epi32(iota1, _mm512_set1_epi32(n - 1)), c));
    _mm512_mask_storeu_ps(dstp + x, (__mmask16)((1u << n) - 1), af_blend_float_avx512(left, _mm512_castsi512_ps(c), right, cw, ow));
  }
}
