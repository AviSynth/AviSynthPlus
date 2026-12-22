// Avisynth+
// https://avs-plus.net
//
// This file is part of Avisynth+ which is released under GPL2+ with exception.

#ifndef __Convert_YUV_To_RGB_Fused_AVX512_H__
#define __Convert_YUV_To_RGB_Fused_AVX512_H__

#include <avs/types.h>
#include <cstdint>
#include "convert_yuv_to_rgb_fused_avx2.h" // FusedFloatMatrix

struct ConversionMatrix;

// AVX-512 (F, BW, DQ, VL) versions of the AVX2 row kernels, same output; they write exactly width pixels.
template<bool hasAlpha>
void convert_yuv_vtaps_to_rgb32_avx512(BYTE* dstp, const BYTE* srcY, const BYTE* const* urows, const BYTE* const* vrows,
  const short* ucoeff, const short* vcoeff, int utaps, int vtaps, const BYTE* srcA, int width, const ConversionMatrix& m, bool stream);

// row pairs as build_vpair_row_avx2, in the AVX-512 order: per 64 pixels 4 registers, in each 128 bit lane j
// pixels 16j..16j+3, 16j+4..16j+7, 16j+8..16j+11, 16j+12..16j+15. dst: 64 byte aligned; writes width rounded up to 64
void build_vpair_row_avx512(BYTE* dst, const BYTE* a, const BYTE* b, int width);

// as convert_yuv_vpairs_to_rgb32_avx2, from the row pairs of build_vpair_row_avx512
template<bool hasAlpha>
void convert_yuv_vpairs_to_rgb32_avx512(BYTE* dstp, const BYTE* srcY, const BYTE* const* upairs, const BYTE* const* vpairs,
  const short* ucoeff, const short* vcoeff, int utaps, int vtaps, const BYTE* srcA, int width, const ConversionMatrix& m, bool stream);

template<bool lessthan16bit, bool hasAlpha>
void convert_yuv16_vtaps_to_rgb32_avx512(BYTE* dstp, const uint16_t* srcY, const uint16_t* const* urows, const uint16_t* const* vrows,
  const short* ucoeff, const short* vcoeff, int utaps, int vtaps, const BYTE* a8, int width, const FusedFloatMatrix& fm, int bits, bool stream);

// i_end - i_begin: multiple of 16 (the remainder below 32/64 goes to the AVX2 kernel)
template<typename pixel_t, bool lessthan16bit>
void fused_resize_h_up2_avx512(pixel_t* dst, const pixel_t* src, int i_begin, int i_end,
  int o_even, int o_odd, const short* c_even, const short* c_odd, int taps, int limit);

#endif
