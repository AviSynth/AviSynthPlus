// Avisynth v2.5.  Copyright 2002 Ben Rudiak-Gould et al.
// http://avisynth.nl

// This program is free software; you can redistribute it and/or modify
// it under the terms of the GNU General Public License as published by
// the Free Software Foundation; either version 2 of the License, or
// (at your option) any later version.
//
// This program is distributed in the hope that it will be useful,
// but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
// GNU General Public License for more details.
//
// You should have received a copy of the GNU General Public License
// along with this program; if not, write to the Free Software
// Foundation, Inc., 675 Mass Ave, Cambridge, MA 02139, USA, or visit
// http://www.gnu.org/copyleft/gpl.html .
//
// Linking Avisynth statically or dynamically with other modules is making a
// combined work based on Avisynth.  Thus, the terms and conditions of the GNU
// General Public License cover the whole combination.
//
// As a special exception, the copyright holders of Avisynth give you
// permission to link Avisynth with independent modules that communicate with
// Avisynth solely through the interfaces defined in avisynth.h, regardless of the license
// terms of these independent modules, and to copy and distribute the
// resulting combined work under terms of your choice, provided that
// every copy of the combined work is accompanied by a complete copy of
// the source code of Avisynth (the version of Avisynth used to produce the
// combined work), being distributed under the terms of the GNU General
// Public License plus this exception.  An independent module is a module
// which is not derived from or based on Avisynth, such as 3rd-party filters,
// import and export plugins, or graphical user interfaces.


// Avisynth filter: YUV merge / Swap planes
// by Klaus Post (kp@interact.dk)
// adapted by Richard Berg (avisynth-dev@richardberg.net)
// iSSE code by Ian Brabham


// Intrinsics base header + really required extension headers
#if defined(_MSC_VER)
#include <intrin.h> // MSVC
#else 
#include <x86intrin.h> // GCC/MinGW/Clang/LLVM
#endif
#include <immintrin.h>
#include <avs/config.h>
#include <cstdint>
#include "../../core/float16.h"


#if !defined(__FMA__)
// Assume that all processors that have AVX2 also have FMA3
#if defined(__GNUC__) && !defined(__INTEL_COMPILER) && !defined(__clang__)
// Prevent error message in g++ when using FMA intrinsics with avx2:
#pragma message "It is recommended to specify also option -mfma when using -mavx2 or higher"
#else
#define __FMA__  1
#endif
#endif
// FMA3 instruction set
#if defined(__FMA__) && (defined(__GNUC__) || defined(__clang__))  && !defined(__INTEL_COMPILER)
#include <fmaintrin.h>
#endif // __FMA__

#include "merge_avx2.h"
#include <avisynth.h>
#include <avs/types.h>
#include <cstdint>

#ifndef _mm256_set_m128i
#define _mm256_set_m128i(v0, v1) _mm256_insertf128_si256(_mm256_castsi128_si256(v1), (v0), 1)
#endif

#ifndef _mm256_set_m128
#define _mm256_set_m128(v0, v1) _mm256_insertf128_ps(_mm256_castps128_ps256(v1), (v0), 1)
#endif

/* -----------------------------------
 *            average_plane
 * -----------------------------------
 */
// VS2017 15.5.1..2 optimizer generates illegal instructions for _mm_stream_load_si128 (vmovntdqa)
// just a note, don't use that.
// Can be called from Layer or Overlay, so no aligned loads/stores here and prepare for exact width
template<typename pixel_t>
void average_plane_avx2(BYTE *p1, const BYTE *p2, int p1_pitch, int p2_pitch, int rowsize, int height) {
  // width is RowSize here
  int mod32_width = rowsize / 32 * 32;
  int mod16_width = rowsize / 16 * 16;

  for(int y = 0; y < height; y++) {
    for(int x = 0; x < mod32_width; x+=32) {
      __m256i src1 = _mm256_loadu_si256(reinterpret_cast<__m256i*>(p1 + x));
      __m256i src2  = _mm256_loadu_si256(const_cast<__m256i*>(reinterpret_cast<const __m256i*>(p2+x)));
      __m256i dst;
      if constexpr(sizeof(pixel_t) == 1)
        dst  = _mm256_avg_epu8(src1, src2); // 16 pixels
      else // pixel_size == 2
        dst = _mm256_avg_epu16(src1, src2); // 8 pixels

      _mm256_storeu_si256(reinterpret_cast<__m256i*>(p1+x), dst);
    }

    for(int x = mod32_width; x < mod16_width; x+=16) {
      __m128i src1 = _mm_loadu_si128(reinterpret_cast<__m128i*>(p1 + x));
      __m128i src2 = _mm_loadu_si128(const_cast<__m128i*>(reinterpret_cast<const __m128i*>(p2 + x)));
      __m128i dst;
      if constexpr(sizeof(pixel_t) == 1)
        dst  = _mm_avg_epu8(src1, src2); // 8 pixels
      else // pixel_size == 2
        dst = _mm_avg_epu16(src1, src2); // 4 pixels

      _mm_storeu_si128(reinterpret_cast<__m128i*>(p1+x), dst);
    }

    if (mod16_width != rowsize) {
      for (size_t x = mod16_width / sizeof(pixel_t); x < rowsize/sizeof(pixel_t); ++x) {
        reinterpret_cast<pixel_t *>(p1)[x] = (int(reinterpret_cast<pixel_t *>(p1)[x]) + reinterpret_cast<const pixel_t *>(p2)[x] + 1) >> 1;
      }
    }
    p1 += p1_pitch;
    p2 += p2_pitch;
  }
}

// instantiate to let them access from other modules
template void average_plane_avx2<uint8_t>(BYTE *p1, const BYTE *p2, int p1_pitch, int p2_pitch, int rowsize, int height);
template void average_plane_avx2<uint16_t>(BYTE *p1, const BYTE *p2, int p1_pitch, int p2_pitch, int rowsize, int height);

// weighted_merge_planar AVX2 implementations moved to overlay/intel/blend_common_avx2.cpp
// (see weighted_merge_avx2 / weighted_merge_float_avx2)

// The sample type by an IO class: 32 bit float, or 16 bit float widened in registers (F16C) and rounded once
// at the store. The same arithmetic for both. gcc/clang -mavx2 does not enable F16C: the target is given.
#if defined(__GNUC__) || defined(__clang__)
#define AVS_TARGET_F16C_MG __attribute__((target("f16c")))
#else
#define AVS_TARGET_F16C_MG
#endif
namespace {
struct AvgIOFloat8 {
  typedef float pixel_t;
  static AVS_FORCEINLINE __m256 load8(const float* p) { return _mm256_loadu_ps(p); }
  static AVS_FORCEINLINE void store8(float* p, __m256 v) { _mm256_storeu_ps(p, v); }
  static AVS_FORCEINLINE float load1(const float* p) { return *p; }
  static AVS_FORCEINLINE void store1(float* p, float v) { *p = v; }
};
struct AvgIOHalf8 {
  typedef uint16_t pixel_t;
  AVS_TARGET_F16C_MG static AVS_FORCEINLINE __m256 load8(const uint16_t* p) {
    return _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p)));
  }
  AVS_TARGET_F16C_MG static AVS_FORCEINLINE void store8(uint16_t* p, __m256 v) {
    _mm_storeu_si128(reinterpret_cast<__m128i*>(p), _mm256_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT));
  }
  static AVS_FORCEINLINE float load1(const uint16_t* p) { return half_to_float(*p); }
  static AVS_FORCEINLINE void store1(uint16_t* p, float v) { *p = float_to_half(v); }
};
} // namespace

template<typename IO>
AVS_TARGET_F16C_MG
static void average_plane_avx2_float_t(BYTE* p1b, const BYTE* p2b, int p1_pitch, int p2_pitch, int width, int height) {
  typedef typename IO::pixel_t pixel_t;
  const auto v_half = _mm256_set1_ps(0.5f);

  const int wMod16 = (width / 16) * 16; // 16 samples per iteration
  const int wMod8 = (width / 8) * 8;    // 8 samples per iteration (for the remainder)

  for (int y = 0; y < height; y++) {
    pixel_t* p1 = reinterpret_cast<pixel_t*>(p1b + (size_t)y * p1_pitch);
    const pixel_t* p2 = reinterpret_cast<const pixel_t*>(p2b + (size_t)y * p2_pitch);
    int x = 0;

    for (; x < wMod16; x += 16) {
      auto p1_a = IO::load8(p1 + x);
      auto p1_b = IO::load8(p1 + x + 8);
      auto p2_a = IO::load8(p2 + x);
      auto p2_b = IO::load8(p2 + x + 8);

      // result = (p1 + p2) * 0.5
      auto res_a = _mm256_mul_ps(_mm256_add_ps(p1_a, p2_a), v_half);
      auto res_b = _mm256_mul_ps(_mm256_add_ps(p1_b, p2_b), v_half);

      IO::store8(p1 + x, res_a);
      IO::store8(p1 + x + 8, res_b);
    }

    for (; x < wMod8; x += 8) {
      auto px1 = IO::load8(p1 + x);
      auto px2 = IO::load8(p2 + x);
      IO::store8(p1 + x, _mm256_mul_ps(_mm256_add_ps(px1, px2), v_half));
    }

    // Scalar tail widths
    for (; x < width; x++)
      IO::store1(p1 + x, (IO::load1(p1 + x) + IO::load1(p2 + x)) * 0.5f);
  }
}

void average_plane_avx2_float(BYTE* p1, const BYTE* p2, int p1_pitch, int p2_pitch, int rowsize, int height) {
  average_plane_avx2_float_t<AvgIOFloat8>(p1, p2, p1_pitch, p2_pitch, rowsize / 4, height);
}

// needs F16C; rowsize in bytes
void average_plane_avx2_float16(BYTE* p1, const BYTE* p2, int p1_pitch, int p2_pitch, int rowsize, int height) {
  average_plane_avx2_float_t<AvgIOHalf8>(p1, p2, p1_pitch, p2_pitch, rowsize / 2, height);
}

