// Avisynth+
// https://avs-plus.net
//
// This file is part of Avisynth+ which is released under GPL2+ with exception.

// NEON 4:4:4 YUV <-> planar RGB and YUV -> YUV matrix conversion, the counterpart of convert_yuv_to_planarrgb_c (same output).
//
// The C template is auto-vectorized by GCC and Clang; this one is mainly quicker by how it writes (RPi 5):
// - one step computes all its pixels, then each of the three planes gets them in one go;
// - 16 bit output works on 32 pixels, float on 16, so that every plane receives a whole 64 byte line per step.
//   10-16 bit integer at 1080p is about twice as quick this way on Cortex-A76. The gain of float output depends on
//   the buffer addresses there: from nothing to twice as quick;
// - 8 bit output stays at 16 pixels: 64 would run out of registers in the float matrix;
// - the integer matrix uses 16 x 16 -> 32 bit multiply-adds (vmlal), the samples are not widened first.
//   For 10-14 bit this assumes pixel values within the bit depth (as the SSE2/AVX2 code does).
// The float matrix sums ((k0 * in0 + off) + k1 * in1) + k2 * in2 with fused multiply-adds, as GCC and Clang
// contract the C expression (-ffp-contract=fast).

#include <avs/config.h>
#include "convert_planar_yuvrgb_neon.h"
#include "../convert_matrix.h"
#include "../convert_helper.h"
#include <arm_neon.h>
#include <type_traits>

#if defined(__clang__)
#define UNROLL_ALL _Pragma("unroll")
#elif defined(__GNUC__)
#define UNROLL_ALL _Pragma("GCC unroll 16")
#else
#define UNROLL_ALL
#endif

namespace {

// matrix of one conversion; row n makes output plane n from the three input planes
struct MatrixNeon {
  // integer: ((k0 * (in0 + off) + k1 * (in1 + off) + k2 * (in2 + off)) + round) >> shift
  int16_t k[3][4];
  int32_t round[3];
  int in_off[3];
  int shift;
  int max_value;
  // float
  float kf[3][4];
  float off_f[3];
  float in_add_f[3]; // float source: added before the multiplication (-0.0f: nothing)
};

struct PlanesNeon {
  BYTE** dstp;
  const int* dst_pitch;
  const BYTE** srcp;
  const int* src_pitch;
  int width, height;
};

// pixel_t: source sample, pixel_t_dst: target sample, FLOAT_MATRIX: the float workflow.
// SHIFT: constant part of the integer matrix shift, one shift-and-narrow instruction (sqshrun #n); 0: all of it is
// in mx.shift, a vector shift and a narrow (bit depth increase, where the shift is less than the matrix precision).
// DOWN: bit depth decrease, the rest of the shift (mx.shift - SHIFT) follows on the narrowed 16 bit values. Exact:
// what saturates at 65535 is above the target maximum after the second shift as well, or equal to it.
template<typename pixel_t, bool lessthan16bit, typename pixel_t_dst, bool FLOAT_MATRIX, int SHIFT, bool DOWN>
void convert_matrix_neon(const PlanesNeon& p, const MatrixNeon& mx)
{
  constexpr bool src_float = std::is_floating_point<pixel_t>::value;
  constexpr bool dst_float = std::is_floating_point<pixel_t_dst>::value;
  constexpr int LINE_PIXELS = sizeof(pixel_t_dst) == 2 ? 32 : 16; // pixels per step of the main loop

  [[maybe_unused]] int16x4_t ki[3];
  [[maybe_unused]] int32x4_t round[3];
  [[maybe_unused]] int16x8_t in_off[3];
  [[maybe_unused]] float32x4_t kf[3], off_f[3], in_add_f[3];
  [[maybe_unused]] int32x4_t in_off32[3];
  for (int i = 0; i < 3; i++) {
    ki[i] = vld1_s16(mx.k[i]);
    round[i] = vdupq_n_s32(mx.round[i]);
    in_off[i] = vdupq_n_s16((int16_t)mx.in_off[i]);
    in_off32[i] = vdupq_n_s32(mx.in_off[i]);
    kf[i] = vld1q_f32(mx.kf[i]);
    off_f[i] = vdupq_n_f32(mx.off_f[i]);
    in_add_f[i] = vdupq_n_f32(mx.in_add_f[i]);
  }
  [[maybe_unused]] const int32x4_t vshift = vdupq_n_s32(-mx.shift);
  [[maybe_unused]] const int16x8_t vshift_down = vdupq_n_s16((int16_t)(SHIFT - mx.shift));
  [[maybe_unused]] const uint16x8_t vmax = vdupq_n_u16((uint16_t)mx.max_value);

  // 8 integer source samples as uint16
  auto load_u16 = [](const BYTE* ptr, int x) -> uint16x8_t {
    if constexpr (sizeof(pixel_t) == 1) return vmovl_u8(vld1_u8(ptr + x));
    else return vld1q_u16(reinterpret_cast<const uint16_t*>(ptr) + x);
  };
  // upper limit; 8 bit output needs none, its narrowing saturates at 255
  auto limit = [&](uint16x8_t v) -> uint16x8_t {
    if constexpr (sizeof(pixel_t_dst) == 1) return v;
    else return vminq_u16(v, vmax);
  };
  auto to_u16 = [&](int32x4_t lo, int32x4_t hi) -> uint16x8_t {
    return limit(vqmovun_high_s32(vqmovun_s32(lo), hi));
  };
  auto shift_to_u16 = [&](int32x4_t lo, int32x4_t hi) -> uint16x8_t {
    if constexpr (SHIFT > 0) {
      uint16x8_t v = vqshrun_high_n_s32(vqshrun_n_s32(lo, SHIFT), hi, SHIFT);
      if constexpr (DOWN) v = vshlq_u16(v, vshift_down);
      return limit(v);
    }
    else
      return to_u16(vshlq_s32(lo, vshift), vshlq_s32(hi, vshift));
  };

  BYTE* d[3] = { p.dstp[0], p.dstp[1], p.dstp[2] };
  const BYTE* s[3] = { p.srcp[0], p.srcp[1], p.srcp[2] };

  // one step of G x 8 pixels from x0: all computed first, then stored plane by plane
  auto block = [&](auto groups, int x0) {
    constexpr int G = decltype(groups)::value;
    [[maybe_unused]] uint16x8_t r16[3][G];
    [[maybe_unused]] float32x4_t rf[3][2 * G];

    UNROLL_ALL
    for (int h = 0; h < G; h++) {
      const int x = x0 + 8 * h;
      if constexpr (!FLOAT_MATRIX) {
        const uint16x8_t r0 = load_u16(s[0], x), r1 = load_u16(s[1], x), r2 = load_u16(s[2], x);
        int16x8_t in0, in1, in2;
        if constexpr (lessthan16bit) {
          in0 = vaddq_s16(vreinterpretq_s16_u16(r0), in_off[0]);
          in1 = vaddq_s16(vreinterpretq_s16_u16(r1), in_off[1]);
          in2 = vaddq_s16(vreinterpretq_s16_u16(r2), in_off[2]);
        }
        else { // 16 bit: v - 32768 (the pivot of luma and RGB, the centering of U and V)
          const uint16x8_t sign = vdupq_n_u16(0x8000);
          in0 = vreinterpretq_s16_u16(veorq_u16(r0, sign));
          in1 = vreinterpretq_s16_u16(veorq_u16(r1, sign));
          in2 = vreinterpretq_s16_u16(veorq_u16(r2, sign));
        }
        UNROLL_ALL
        for (int o = 0; o < 3; o++) {
          int32x4_t lo = vmlal_lane_s16(round[o], vget_low_s16(in0), ki[o], 0);
          int32x4_t hi = vmlal_high_lane_s16(round[o], in0, ki[o], 0);
          lo = vmlal_lane_s16(lo, vget_low_s16(in1), ki[o], 1);
          hi = vmlal_high_lane_s16(hi, in1, ki[o], 1);
          lo = vmlal_lane_s16(lo, vget_low_s16(in2), ki[o], 2);
          hi = vmlal_high_lane_s16(hi, in2, ki[o], 2);
          if constexpr (!dst_float)
            r16[o][h] = shift_to_u16(lo, hi);
        }
      }
      else {
        float32x4_t in[3][2];
        UNROLL_ALL
        for (int i = 0; i < 3; i++) {
          if constexpr (src_float) {
            const float* ptr = reinterpret_cast<const float*>(s[i]) + x;
            in[i][0] = vaddq_f32(vld1q_f32(ptr), in_add_f[i]);
            in[i][1] = vaddq_f32(vld1q_f32(ptr + 4), in_add_f[i]);
          }
          else {
            const uint16x8_t r = load_u16(s[i], x);
            in[i][0] = vcvtq_f32_s32(vaddq_s32(vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(r))), in_off32[i]));
            in[i][1] = vcvtq_f32_s32(vaddq_s32(vreinterpretq_s32_u32(vmovl_high_u16(r)), in_off32[i]));
          }
        }
        UNROLL_ALL
        for (int o = 0; o < 3; o++) {
          float32x4_t v[2];
          UNROLL_ALL
          for (int j = 0; j < 2; j++) {
            v[j] = vfmaq_laneq_f32(off_f[o], in[0][j], kf[o], 0);
            v[j] = vfmaq_laneq_f32(v[j], in[1][j], kf[o], 1);
            v[j] = vfmaq_laneq_f32(v[j], in[2][j], kf[o], 2);
          }
          if constexpr (dst_float) {
            rf[o][2 * h] = v[0];
            rf[o][2 * h + 1] = v[1];
          }
          else { // (int)(v + 0.5f), clamped by the saturating narrow and vmin
            const float32x4_t half = vdupq_n_f32(0.5f);
            r16[o][h] = to_u16(vcvtq_s32_f32(vaddq_f32(v[0], half)), vcvtq_s32_f32(vaddq_f32(v[1], half)));
          }
        }
      }
    }

    UNROLL_ALL
    for (int o = 0; o < 3; o++) {
      if constexpr (dst_float) {
        float* ptr = reinterpret_cast<float*>(d[o]) + x0;
        UNROLL_ALL
        for (int q = 0; q < 2 * G; q++) vst1q_f32(ptr + 4 * q, rf[o][q]);
      }
      else if constexpr (sizeof(pixel_t_dst) == 1) {
        UNROLL_ALL
        for (int q = 0; q < G / 2; q++)
          vst1q_u8(d[o] + x0 + 16 * q, vcombine_u8(vqmovn_u16(r16[o][2 * q]), vqmovn_u16(r16[o][2 * q + 1])));
      }
      else {
        uint16_t* ptr = reinterpret_cast<uint16_t*>(d[o]) + x0;
        UNROLL_ALL
        for (int q = 0; q < G; q++) vst1q_u16(ptr + 8 * q, r16[o][q]);
      }
    }
  };

  const int width = p.width, height = p.height; // locals: the byte stores could alias p
  const int src_pitch[3] = { p.src_pitch[0], p.src_pitch[1], p.src_pitch[2] };
  const int dst_pitch[3] = { p.dst_pitch[0], p.dst_pitch[1], p.dst_pitch[2] };

  for (int y = 0; y < height; y++) {
    int x0 = 0;
    for (; x0 + LINE_PIXELS <= width; x0 += LINE_PIXELS) block(std::integral_constant<int, LINE_PIXELS / 8>(), x0);
    // the rest in 16 pixel steps; the last one may pass the width, frame rows are 64 byte aligned
    for (; x0 < width; x0 += 16) block(std::integral_constant<int, 2>(), x0);
    for (int i = 0; i < 3; i++) {
      s[i] += src_pitch[i];
      d[i] += dst_pitch[i];
    }
  }
}

// kernel for the target sample type
template<typename pixel_t, bool lessthan16bit, bool FLOAT_MATRIX, int SHIFT, bool DOWN>
void convert_to_target(const PlanesNeon& p, const MatrixNeon& mx, int bits_per_pixel_target)
{
  if (bits_per_pixel_target == 8)
    convert_matrix_neon<pixel_t, lessthan16bit, uint8_t, FLOAT_MATRIX, SHIFT, DOWN>(p, mx);
  else if (bits_per_pixel_target <= 16)
    convert_matrix_neon<pixel_t, lessthan16bit, uint16_t, FLOAT_MATRIX, SHIFT, DOWN>(p, mx);
  else if constexpr (FLOAT_MATRIX) // float target: float matrix only
    convert_matrix_neon<pixel_t, lessthan16bit, float, true, 0, false>(p, mx);
}

} // namespace

template<ConversionDirection direction, typename pixel_t_src, bool lessthan16bit>
void convert_yuv_to_planarrgb_neon(BYTE* dstp[3], int dstPitch[3], const BYTE* srcp[3], const int srcPitch[3], int width, int height,
  const ConversionMatrix& m, int bits_per_pixel, int bits_per_pixel_target, bool force_float)
{
  static_assert(direction == ConversionDirection::YUV_TO_RGB || direction == ConversionDirection::RGB_TO_YUV
    || direction == ConversionDirection::YUV_TO_YUV, "4:4:4 YUV <-> planar RGB, YUV -> YUV only");
  constexpr bool yuv_in = direction != ConversionDirection::RGB_TO_YUV;
  constexpr bool yuv_out = direction != ConversionDirection::YUV_TO_RGB;
  constexpr bool src_float = std::is_floating_point<pixel_t_src>::value;
  constexpr int INT_ARITH_SHIFT = !yuv_out ? 13 : yuv_in ? 14 : 15;
  const bool dst_float = bits_per_pixel_target == 32;
  const bool full_scale_d = m.full_scale_d;

  // the workflow of the C code: float for float input or output, when asked for, for a bit depth change to full
  // range, and for 16 bit RGB -> YUV (15 bit coefficients would overflow int32)
  const bool float_matrix = src_float || dst_float || force_float
    || (bits_per_pixel_target != bits_per_pixel && full_scale_d)
    || (!yuv_in && !src_float && !lessthan16bit);

  MatrixNeon mx = {};
  // rows: outputs G, B, R (or Y, U, V) from Y, U, V, or outputs Y, U, V from G, B, R
  const int ki[3][3] = {
    { m.y_g, yuv_in ? m.u_g : m.y_b, yuv_in ? m.v_g : m.y_r },
    { yuv_in ? m.y_b : m.u_g, m.u_b, yuv_in ? m.v_b : m.u_r },
    { yuv_in ? m.y_r : m.v_g, yuv_in ? m.u_r : m.v_b, m.v_r } };
  const float kf[3][3] = {
    { m.y_g_f, yuv_in ? m.u_g_f : m.y_b_f, yuv_in ? m.v_g_f : m.y_r_f },
    { yuv_in ? m.y_b_f : m.u_g_f, m.u_b_f, yuv_in ? m.v_b_f : m.u_r_f },
    { yuv_in ? m.y_r_f : m.v_g_f, yuv_in ? m.u_r_f : m.v_b_f, m.v_r_f } };
  const int half_pixel_offset = src_float ? 0 : 1 << (bits_per_pixel - 1);

  if (float_matrix) {
    bits_conv_constants conv;
    get_bits_conv_constants(conv, false, full_scale_d, full_scale_d, bits_per_pixel, bits_per_pixel_target);
    const float scale = conv.mul_factor;
    const float out_offset = m.offset_out_f * scale;
    const float chroma_center = dst_float ? 0.0f : (float)(1 << (bits_per_pixel_target - 1));
    for (int o = 0; o < 3; o++) {
      for (int i = 0; i < 3; i++) mx.kf[o][i] = kf[o][i] * scale;
      mx.off_f[o] = (!yuv_out || o == 0) ? out_offset : chroma_center;
    }
    for (int i = 0; i < 3; i++) {
      const bool chroma = yuv_in && i != 0;
      mx.in_off[i] = chroma ? -half_pixel_offset : m.offset_in; // integer input
      mx.in_add_f[i] = chroma ? -0.0f : m.offset_in_f;          // float input
    }
  }
  else {
    // same bit depth: plain integer matrix; other depth (limited range): folded into the shift
    const int shift = INT_ARITH_SHIFT - (bits_per_pixel_target - bits_per_pixel);
    const int rounder = 1 << (shift - 1);
    mx.shift = shift;
    for (int o = 0; o < 3; o++) {
      const bool chroma_out = yuv_out && o != 0;
      mx.round[o] = rounder + ((chroma_out ? half_pixel_offset : m.offset_out) << INT_ARITH_SHIFT);
      for (int i = 0; i < 3; i++) {
        if (ki[o][i] < -32768 || ki[o][i] > 32767) { // does not fit the 16 bit multiply-add
          convert_yuv_to_planarrgb_c<direction, pixel_t_src, lessthan16bit>(dstp, dstPitch, srcp, srcPitch, width, height, m,
            bits_per_pixel, bits_per_pixel_target, force_float);
          return;
        }
        mx.k[o][i] = (int16_t)ki[o][i];
      }
      if constexpr (!lessthan16bit) {
        // exact 16 bit pivot, as the C code: coef * (pixel + off) = coef * (pixel - 32768) + coef * (32768 + off)
        const int pivot = 32768 + m.offset_in;
        mx.round[o] += yuv_in ? pivot * ki[o][0] : pivot * (ki[o][0] + ki[o][1] + ki[o][2]);
      }
    }
    for (int i = 0; i < 3; i++) // 16 bit: the sign bit flip of the kernel replaces these
      mx.in_off[i] = (yuv_in && i != 0) ? -half_pixel_offset : m.offset_in;
  }
  mx.max_value = dst_float ? 0 : (1 << bits_per_pixel_target) - 1;

  const PlanesNeon planes = { dstp, dstPitch, srcp, srcPitch, width, height };
  if (float_matrix)
    convert_to_target<pixel_t_src, lessthan16bit, true, 0, false>(planes, mx, bits_per_pixel_target);
  else if constexpr (!src_float) {
    if (bits_per_pixel_target == bits_per_pixel)
      convert_to_target<pixel_t_src, lessthan16bit, false, INT_ARITH_SHIFT, false>(planes, mx, bits_per_pixel_target);
    else if (bits_per_pixel_target < bits_per_pixel)
      convert_to_target<pixel_t_src, lessthan16bit, false, INT_ARITH_SHIFT, true>(planes, mx, bits_per_pixel_target);
    else
      convert_to_target<pixel_t_src, lessthan16bit, false, 0, false>(planes, mx, bits_per_pixel_target);
  }
}

#define INSTANTIATE(DIR, T, LT) \
  template void convert_yuv_to_planarrgb_neon<ConversionDirection::DIR, T, LT>(BYTE* dstp[3], int dstPitch[3], \
    const BYTE* srcp[3], const int srcPitch[3], int width, int height, const ConversionMatrix& m, int bits_per_pixel, \
    int bits_per_pixel_target, bool force_float);
INSTANTIATE(YUV_TO_RGB, uint8_t, true)
INSTANTIATE(YUV_TO_RGB, uint16_t, true)
INSTANTIATE(YUV_TO_RGB, uint16_t, false)
INSTANTIATE(YUV_TO_RGB, float, false)
INSTANTIATE(RGB_TO_YUV, uint8_t, true)
INSTANTIATE(RGB_TO_YUV, uint16_t, true)
INSTANTIATE(RGB_TO_YUV, uint16_t, false)
INSTANTIATE(RGB_TO_YUV, float, false)
INSTANTIATE(YUV_TO_YUV, uint8_t, true)
INSTANTIATE(YUV_TO_YUV, uint16_t, true)
INSTANTIATE(YUV_TO_YUV, uint16_t, false)
INSTANTIATE(YUV_TO_YUV, float, false)
#undef INSTANTIATE
