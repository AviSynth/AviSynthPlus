// Avisynth+
// https://avs-plus.net
//
// This file is part of Avisynth+ which is released under GPL2+ with exception.

#ifndef __Convert_YUV_To_RGB_Fused_AVX2_H__
#define __Convert_YUV_To_RGB_Fused_AVX2_H__

#include <avs/types.h>
#include <cstdint>

// float matrix workflow constants of convert_yuv_to_planarrgb_* for YUV -> 8 bit full range RGB
struct FusedFloatMatrix {
  float y_g, u_g, v_g, y_b, u_b, v_b, y_r, u_r, v_r; // coefficient * scale
  float offset_out;                                  // offset_out_f * scale
  int offset_in;
};

// 8 bit YUV -> RGB with a shared luma term. Coefficients are 13 bit fixed point. For each channel c (B, G, R):
//   old: c = ((y * (Y + offset_y) + u_c * U' + v_c * V' + 4096) >> 13) + offset_rgb
//   new: c =  (y * Y + p * q      + u_c * U' + v_c * V') >> 13,   p * q = y * offset_y + 4096 + offset_rgb * 8192
// (U' = U - 128, V' = V - 128). y * Y + p * q is one madd of the pairs (Y, p) and (y, q), computed once for all
// three channels. Same output as old (no saturation can occur).
// An optimization only: per 32 pixels 16 madd instead of 24, and no offset_y / offset_rgb adds (8 fewer).
// When it can be used: y_b == y_g == y_r (true for all standard matrices) and a byte p with an int16 q exists for
// the constant. Otherwise (ok false) the kernels use the old arithmetic.
struct SharedYMatrix { bool ok; int p, q; };
inline SharedYMatrix shared_y_matrix(int y_b, int y_g, int y_r, int offset_y, int offset_rgb)
{
  SharedYMatrix s = { false, 0, 0 };
  if (y_b != y_g || y_b != y_r) // cannot use shared luma matrix, no optimization possible
    return s;
  constexpr int OFFSET_SCALE = 1 << 13;
  constexpr int ROUNDER = 4096; // 1 << (13 - 1)
  const int64_t k = (int64_t)y_b * offset_y + ROUNDER + (int64_t)offset_rgb * OFFSET_SCALE;
  for (int p = 1; p <= 255; p++) {
    if (k % p == 0 && k / p >= -32768 && k / p <= 32767) {
      s.ok = true;
      s.p = p;
      s.q = (int)(k / p);
      return s;
    }
  }
  return s;
}

// vertical resizer pass, one output row; writes width rounded up to 16 samples
template<typename pixel_t, bool lessthan16bit>
void fused_resize_v_row_avx2(pixel_t* dst, const pixel_t* const* rows, const short* coeff, int taps, int width, int limit);

// horizontal 2x upsampling where the program repeats with period 2 (output 2i and 2i+1 for i_begin <= i < i_end)
template<typename pixel_t, bool lessthan16bit>
void fused_resize_h_up2_avx2(pixel_t* dst, const pixel_t* src, int i_begin, int i_end,
  int o_even, int o_odd, const short* c_even, const short* c_odd, int taps, int limit);

struct ConversionMatrix;
// YUV(A) 4:4:4 8 bit -> RGB32 (bottom-up, dstp: top row of the area); writes width rounded up to 16 pixels
template<bool hasAlpha>
void convert_yuv444_to_rgb32_avx2(BYTE* dstp, const BYTE* srcY, const BYTE* srcU, const BYTE* srcV, const BYTE* srcA,
  int dst_pitch, int pitchY, int pitchUV, int pitchA, int width, int height, const ConversionMatrix& m);

// one output row; chroma from vertical resizer taps (taps 1 with coefficient 1 << 14: direct). stream: non-temporal
// stores (dstp 32 byte aligned), the caller issues the sfence
template<bool hasAlpha>
void convert_yuv_vtaps_to_rgb32_avx2(BYTE* dstp, const BYTE* srcY, const BYTE* const* urows, const BYTE* const* vrows,
  const short* ucoeff, const short* vcoeff, int utaps, int vtaps, const BYTE* srcA, int width, const ConversionMatrix& m, bool stream);

// 8 bit: rows a and b interleaved as int16 pairs (a[i], b[i]) for madd, in the pixel order of
// convert_yuv_vpairs_to_rgb32_avx2: per 32 pixels 4 registers with pixels 0-3|16-19, 4-7|20-23, 8-11|24-27, 12-15|28-31.
// dst: 32 byte aligned, 4 bytes per pixel; writes width rounded up to 32 pixels
void build_vpair_row_avx2(BYTE* dst, const BYTE* a, const BYTE* b, int width);

// as convert_yuv_vtaps_to_rgb32_avx2, the chroma taps from row pairs of build_vpair_row_avx2: pairs[t] holds rows
// 2t and 2t+1 of the taps (an odd last tap pairs with any row, coefficient 0). Writes width rounded up to 16 pixels.
template<bool hasAlpha>
void convert_yuv_vpairs_to_rgb32_avx2(BYTE* dstp, const BYTE* srcY, const BYTE* const* upairs, const BYTE* const* vpairs,
  const short* ucoeff, const short* vcoeff, int utaps, int vtaps, const BYTE* srcA, int width, const ConversionMatrix& m, bool stream);

// above 8 bits, full range RGB output: one output row (see the .cpp)
template<bool lessthan16bit, bool hasAlpha>
void convert_yuv16_vtaps_to_rgb32_avx2(BYTE* dstp, const uint16_t* srcY, const uint16_t* const* urows, const uint16_t* const* vrows,
  const short* ucoeff, const short* vcoeff, int utaps, int vtaps, const BYTE* a8, int width, const FusedFloatMatrix& fm, int bits, bool stream);

#endif
