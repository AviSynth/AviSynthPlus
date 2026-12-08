// Avisynth+
// https://avs-plus.net
//
// This file is part of Avisynth+ which is released under GPL2+ with exception.

// Blur/Sharpen, AVX-512 (focus_avx512b.cpp): dispatch on CPUF_AVX512_BASE, for AdjustFocusHV's own frames.
#ifndef __Focus_AVX512_H__
#define __Focus_AVX512_H__

#include <avisynth.h>

void af_vertical_avx512(BYTE* line_buf, BYTE* dstp, int height, int pitch, int width, int amount);
void af_vertical_uint16_t_avx512(BYTE* line_buf, BYTE* dstp, int height, int pitch, int row_size, int amount, int bits_per_pixel);
void af_vertical_float_avx512(BYTE* line_buf, BYTE* dstp, int height, int pitch, int row_size, float amount);
void af_horizontal_planar_avx512(BYTE* dstp, size_t height, size_t pitch, size_t width, size_t amount);
void af_horizontal_planar_uint16_t_avx512(BYTE* dstp, size_t height, size_t pitch, size_t row_size, size_t amount, int bits_per_pixel);
void af_horizontal_planar_float_avx512(BYTE* dstp, size_t height, size_t pitch, size_t row_size, float amount);

#endif // __Focus_AVX512_H__
