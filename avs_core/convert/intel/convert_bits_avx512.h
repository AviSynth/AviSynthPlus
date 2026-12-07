// Avisynth+
// https://avs-plus.net
//
// This file is part of Avisynth+ which is released under GPL2+ with exception.

#ifndef __Convert_bits_AVX512_H__
#define __Convert_bits_AVX512_H__

#include <avs/types.h>

#ifdef INTEL_INTRINSICS_AVX512
// 32 bit float range change (fulls != fulld) with AVX-512F FMA, see convert_float_to_float_avx2.
// Dispatched on CPUF_AVX512_BASE. Padded rows: never past the row rounded up to 16 floats.
template<bool chroma, bool fulls, bool fulld>
void convert_float_to_float_avx512(const BYTE* srcp, BYTE* dstp, int src_rowsize, int src_height, int src_pitch, int dst_pitch, int source_bitdepth, int target_bitdepth, int dither_target_bitdepth);
#endif

#endif // __Convert_bits_AVX512_H__
