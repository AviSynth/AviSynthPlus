// Avisynth+
// https://avs-plus.net
//
// This file is part of Avisynth+ which is released under GPL2+ with exception.

#ifndef __Convert_Planar_YUVRGB_NEON_H__
#define __Convert_Planar_YUVRGB_NEON_H__

#include <avisynth.h>
#include "../convert_planar.h"

// 4:4:4 YUV <-> planar RGB (ConversionDirection::YUV_TO_RGB, RGB_TO_YUV) and YUV -> YUV (YUV_TO_YUV), 8-16 bit and float, with bit depth
// conversion: the NEON counterpart of convert_yuv_to_planarrgb_c, same parameters, same output.
template<ConversionDirection direction, typename pixel_t_src, bool lessthan16bit>
void convert_yuv_to_planarrgb_neon(BYTE* dstp[3], int dstPitch[3], const BYTE* srcp[3], const int srcPitch[3], int width, int height,
  const ConversionMatrix& m, int bits_per_pixel, int bits_per_pixel_target, bool force_float);

#endif
