// Avisynth+
// https://avs-plus.net
//
// This file is part of Avisynth+ which is released under GPL2+ with exception.

#ifndef __Convert_YUV_To_RGB_Fused_NEON_H__
#define __Convert_YUV_To_RGB_Fused_NEON_H__

#include <avs/types.h>
#include <cstdint>

struct ConversionMatrix;
struct FusedFloatMatrix;

// NEON kernels of the fused YUV -> RGB32 converter, the arithmetic of the AVX2 ones (see
// intel/convert_yuv_to_rgb_fused_avx2.h); widening multiply-accumulate by scalar (vmlal_n_s16) needs no tap pairs.

// horizontal 2x upsampling where the program repeats with period 2: outputs 2i and 2i + 1 for i_begin <= i < i_end
// (i_end - i_begin: a multiple of 16)
template<typename pixel_t, bool lessthan16bit>
void fused_resize_h_up2_neon(pixel_t* dst, const pixel_t* src, int i_begin, int i_end,
  int o_even, int o_odd, const short* c_even, const short* c_odd, int taps, int limit);

// 8 bit, one output row: chroma from the vertical resizer taps (taps 1 with coefficient 1 << 14: direct), the
// matrix of convert_yv24_to_rgb_c, BGRA. Writes width rounded up to 16 pixels.
template<bool hasAlpha>
void convert_yuv_vtaps_to_rgb32_neon(BYTE* dstp, const BYTE* srcY, const BYTE* const* urows, const BYTE* const* vrows,
  const short* ucoeff, const short* vcoeff, int utaps, int vtaps, const BYTE* srcA, int width, const ConversionMatrix& m);

// above 8 bits, full range RGB output: one output row, the float workflow of convert_yuv_to_planarrgb_c
// (((k0 * Y + off) + k1 * U) + k2 * V, fused multiply-adds as GCC/Clang contract the C). Writes width rounded up to 8.
template<bool lessthan16bit, bool hasAlpha>
void convert_yuv16_vtaps_to_rgb32_neon(BYTE* dstp, const uint16_t* srcY, const uint16_t* const* urows, const uint16_t* const* vrows,
  const short* ucoeff, const short* vcoeff, int utaps, int vtaps, const BYTE* a8, int width, const FusedFloatMatrix& fm, int bits);

#endif
